"""Strictly causal, shape-preserving primitive operators for the Genesis-Evo Register-Graph DSL.

Every primitive maps one or two `[B, T, D]` tensors to `[B, T, D]` in `forward()` and
supports an exact O(1)-per-token `step()` operating on `[B, D]` tensors.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from genesis_evo.kernels import (
    MATRIX_MEMORY_MODES,
    VEC_RECURRENCE_MODES,
    alien_matrix_memory,
    alien_matrix_memory_step,
    alien_vec_recurrence,
    alien_vec_recurrence_step,
)

PRIMITIVE_SPECS: dict[str, dict[str, Any]] = {
    # Unary stateless nonlinearities and normalizations
    "silu": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    "tanh": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    "sin": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    "cos": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    "abs_smooth": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    "square_norm": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    "rational_pade": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    "rms_norm": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    "l2_norm": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    # Unary stateless learned channel mixers
    "complex_rot2d": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    "linear": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    "lowrank_linear": {"arity": 1, "default_params": {}, "choices": {}, "stateful": False},
    "swiglu_micro": {
        "arity": 1,
        "default_params": {"mult": 2.0},
        "choices": {"mult": (1.5, 2.0)},
        "stateful": False,
    },
    # Unary stateful causal temporal operators
    "causal_conv1d": {
        "arity": 1,
        "default_params": {"k": 4},
        "choices": {"k": (2, 4, 8)},
        "stateful": True,
    },
    "causal_shift": {
        "arity": 1,
        "default_params": {"lag": 1},
        "choices": {"lag": (1, 2, 4, 8)},
        "stateful": True,
    },
    "vec_recurrence": {
        "arity": 1,
        "default_params": {"mode": "signed_mingru"},
        "choices": {"mode": VEC_RECURRENCE_MODES},
        "stateful": True,
    },
    "matrix_memory": {
        "arity": 1,
        "default_params": {"mode": "householder_delta"},
        "choices": {"mode": MATRIX_MEMORY_MODES},
        "stateful": True,
    },
    "causal_local_attn": {
        "arity": 1,
        "default_params": {"window": 8},
        "choices": {"window": (8, 16)},
        "stateful": True,
    },
    # Binary combinators and hypernetwork modulation
    "add": {"arity": 2, "default_params": {}, "choices": {}, "stateful": False},
    "sub": {"arity": 2, "default_params": {}, "choices": {}, "stateful": False},
    "mul": {"arity": 2, "default_params": {}, "choices": {}, "stateful": False},
    "lerp_gate": {"arity": 2, "default_params": {}, "choices": {}, "stateful": False},
    "hyper_film": {"arity": 2, "default_params": {}, "choices": {}, "stateful": False},
}


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Use FP32 accumulation for FP16/BF16/FP32 inputs and preserve FP64 for double precision."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def rms_norm_functional(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Parameter-free RMS normalization computed in FP32/FP64 for AMP safety."""
    acc = _acc_dtype(x.dtype)
    xf = x.to(acc)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).to(x.dtype)


class RMSNorm(nn.Module):
    """Learnable-gain RMSNorm with FP32/FP64 internal reduction."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.d_model))

    def forward(self, x: Tensor) -> Tensor:
        acc = _acc_dtype(x.dtype)
        xf = x.to(acc)
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.to(acc)).to(x.dtype)


def _as_tuple(xs: tuple[Tensor, ...] | list[Tensor] | Tensor) -> tuple[Tensor, ...]:
    if isinstance(xs, torch.Tensor):
        return (xs,)
    return tuple(xs)


def _swiglu_hidden_dim(d_model: int, mult: float = 2.0) -> int:
    return max(8, int(round((d_model * float(mult)) / 4.0)) * 4)


def _lowrank_dim(d_model: int) -> int:
    return max(4, d_model // 4)


class AlienPrimitive(nn.Module):
    """Base class for all DSL primitives."""

    arity: int = 1
    stateful: bool = False

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> Any:
        return None

    def state_num_floats(self) -> int:
        return 0

    def forward(
        self,
        xs: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Any]:
        raise NotImplementedError

    def step(
        self,
        xs_t: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Any]:
        raise NotImplementedError


class _StatelessUnary(AlienPrimitive):
    arity = 1
    stateful = False

    def _apply_op(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(
        self,
        xs: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Any]:
        (x,) = _as_tuple(xs)
        return self._apply_op(x), None

    def step(
        self,
        xs_t: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Any]:
        (x_t,) = _as_tuple(xs_t)
        return self._apply_op(x_t), None


class _StatelessBinary(AlienPrimitive):
    arity = 2
    stateful = False

    def _apply_op(self, a: Tensor, b: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(
        self,
        xs: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Any]:
        a, b = _as_tuple(xs)
        return self._apply_op(a, b), None

    def step(
        self,
        xs_t: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Any]:
        a_t, b_t = _as_tuple(xs_t)
        return self._apply_op(a_t, b_t), None


class SiLUOp(_StatelessUnary):
    def _apply_op(self, x: Tensor) -> Tensor:
        return F.silu(x)


class TanhOp(_StatelessUnary):
    def _apply_op(self, x: Tensor) -> Tensor:
        return torch.tanh(x)


class SinOp(_StatelessUnary):
    def _apply_op(self, x: Tensor) -> Tensor:
        return torch.sin(x.to(_acc_dtype(x.dtype))).to(x.dtype)


class CosOp(_StatelessUnary):
    def _apply_op(self, x: Tensor) -> Tensor:
        return torch.cos(x.to(_acc_dtype(x.dtype))).to(x.dtype)


class AbsSmoothOp(_StatelessUnary):
    def _apply_op(self, x: Tensor) -> Tensor:
        xf = x.to(_acc_dtype(x.dtype))
        return (torch.sqrt(xf * xf + 1e-4) - 1e-2).to(x.dtype)


class SquareNormOp(_StatelessUnary):
    def _apply_op(self, x: Tensor) -> Tensor:
        xf = x.to(_acc_dtype(x.dtype))
        scale = xf.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        xs = xf / scale
        sq = xs * xs
        inv_rms = torch.rsqrt(sq.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (sq * inv_rms).to(x.dtype)


class RationalPadeOp(_StatelessUnary):
    def _apply_op(self, x: Tensor) -> Tensor:
        xf = x.to(_acc_dtype(x.dtype))
        return (xf / (1.0 + torch.sqrt(xf * xf + 1e-6))).to(x.dtype)


class RMSNormOp(_StatelessUnary):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)

    def _apply_op(self, x: Tensor) -> Tensor:
        return self.norm(x)


class L2NormOp(_StatelessUnary):
    def _apply_op(self, x: Tensor) -> Tensor:
        return F.normalize(x.to(_acc_dtype(x.dtype)), p=2, dim=-1, eps=1e-6).to(x.dtype)


class ComplexRot2DOp(_StatelessUnary):
    """Data-dependent orthogonal 2D Givens rotation over paired channels (2i, 2i+1)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"complex_rot2d requires even d_model, got {d_model}")
        self.d_model = d_model
        self.norm = RMSNorm(d_model)
        self.angle_proj = nn.Linear(d_model, d_model // 2, bias=True)
        nn.init.normal_(self.angle_proj.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.angle_proj.bias)

    def _apply_op(self, x: Tensor) -> Tensor:
        acc = _acc_dtype(x.dtype)
        h = self.norm(x)
        theta = math.pi * torch.tanh(self.angle_proj(h).to(acc))
        c = torch.cos(theta)
        s = torch.sin(theta)
        xf = x.to(acc)
        x0 = xf[..., 0::2]
        x1 = xf[..., 1::2]
        y0 = c * x0 - s * x1
        y1 = s * x0 + c * x1
        return torch.stack((y0, y1), dim=-1).reshape_as(xf).to(x.dtype)


class LinearOp(_StatelessUnary):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.5 * (d_model ** -0.5))

    def _apply_op(self, x: Tensor) -> Tensor:
        return self.proj(self.norm(x))


class LowRankLinearOp(_StatelessUnary):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        rank = _lowrank_dim(d_model)
        self.rank = rank
        self.norm = RMSNorm(d_model)
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.down.weight, mean=0.0, std=0.7 * (d_model ** -0.5))
        nn.init.normal_(self.up.weight, mean=0.0, std=0.7 * (rank ** -0.5))

    def _apply_op(self, x: Tensor) -> Tensor:
        return self.up(self.down(self.norm(x)))


class SwiGLUMicroOp(_StatelessUnary):
    def __init__(self, d_model: int, mult: float = 2.0) -> None:
        super().__init__()
        d_ff = _swiglu_hidden_dim(d_model, mult=mult)
        self.d_ff = d_ff
        self.norm = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        nn.init.normal_(self.w_gate_up.weight, mean=0.0, std=0.5 * (d_model ** -0.5))
        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.5 * (d_ff ** -0.5))

    def _apply_op(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        g, u = self.w_gate_up(h).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class CausalConv1DOp(AlienPrimitive):
    """Depthwise strictly causal 1D convolution with exact left-pad and step() buffer."""

    arity = 1
    stateful = True

    def __init__(self, d_model: int, k: int = 4) -> None:
        super().__init__()
        if k < 2:
            raise ValueError(f"causal_conv1d kernel size k must be >= 2, got {k}")
        self.d_model = d_model
        self.k = int(k)
        self.norm = RMSNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=self.k, groups=d_model, bias=True)
        nn.init.zeros_(self.conv.bias)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        return torch.zeros(batch_size, self.d_model, self.k - 1, device=device, dtype=dtype)

    def state_num_floats(self) -> int:
        return self.d_model * (self.k - 1)

    def forward(
        self,
        xs: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Tensor]:
        (x,) = _as_tuple(xs)
        B, T, D = x.shape
        acc = _acc_dtype(x.dtype)
        h = self.norm(x).to(acc).transpose(1, 2)  # [B, D, T]
        if state is None:
            prefix = torch.zeros(B, D, self.k - 1, device=x.device, dtype=acc)
        else:
            prefix = state.to(device=x.device, dtype=acc)
        padded = torch.cat([prefix, h], dim=-1)  # [B, D, k - 1 + T]
        w = self.conv.weight.to(acc)  # [D, 1, k]
        b = self.conv.bias.to(acc)    # [D]
        # Pure native unfold avoids cuDNN depthwise-conv stream/workspace hazards on T4
        # and is faster than cuDNN dispatch for micro widths (D<=64, k<=8).
        windows = padded.unfold(2, self.k, 1)  # [B, D, T, k]
        y = (windows * w.squeeze(1).unsqueeze(0).unsqueeze(2)).sum(dim=-1) + b.view(1, D, 1)
        next_state = padded[:, :, -(self.k - 1) :].contiguous()
        return y.transpose(1, 2).contiguous().to(x.dtype), next_state

    def step(
        self,
        xs_t: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Tensor]:
        (x_t,) = _as_tuple(xs_t)
        B, D = x_t.shape
        acc = _acc_dtype(x_t.dtype)
        if state is None:
            state = self.init_state(B, x_t.device, acc)
        h = self.norm(x_t).to(acc)  # [B, D]
        win = torch.cat([state.to(device=x_t.device, dtype=acc), h.unsqueeze(-1)], dim=-1)
        next_state = win[:, :, 1:].contiguous()
        w = self.conv.weight.squeeze(1).to(acc)  # [D, k]
        b = self.conv.bias.to(acc)
        y = (win * w.unsqueeze(0)).sum(dim=-1) + b
        return y.to(x_t.dtype), next_state


class CausalShiftOp(AlienPrimitive):
    """Zero-parameter causal delay tap (`lag in {1, 2, 4, 8}`) with exact ring buffer in step()."""

    arity = 1
    stateful = True

    def __init__(self, d_model: int, lag: int = 1) -> None:
        super().__init__()
        if lag < 1:
            raise ValueError(f"causal_shift lag must be >= 1, got {lag}")
        self.d_model = d_model
        self.lag = int(lag)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[Tensor, int]:
        buf = torch.zeros(batch_size, self.lag, self.d_model, device=device, dtype=dtype)
        return (buf, 0)

    def state_num_floats(self) -> int:
        return self.lag * self.d_model

    def forward(
        self,
        xs: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, tuple[Tensor, int]]:
        (x,) = _as_tuple(xs)
        B, T, D = x.shape
        acc = _acc_dtype(x.dtype)
        if state is None:
            prefix = torch.zeros(B, self.lag, D, device=x.device, dtype=x.dtype)
        else:
            buf, ptr = state
            idx = (torch.arange(self.lag, device=x.device) + int(ptr)) % self.lag
            prefix = buf.to(device=x.device, dtype=x.dtype)[:, idx, :]
        full = torch.cat([prefix, x], dim=1)  # [B, lag + T, D]
        y = full[:, :T, :].contiguous()
        next_buf = full[:, -self.lag :, :].to(acc).contiguous()
        return y, (next_buf, 0)

    def step(
        self,
        xs_t: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, tuple[Tensor, int]]:
        (x_t,) = _as_tuple(xs_t)
        B = x_t.shape[0]
        acc = _acc_dtype(x_t.dtype)
        if state is None:
            state = self.init_state(B, x_t.device, acc)
        buf, ptr = state
        ptr = int(ptr)
        y_t = buf[:, ptr, :].to(device=x_t.device, dtype=x_t.dtype)
        next_buf = buf.to(device=x_t.device, dtype=acc).clone()
        next_buf[:, ptr, :] = x_t.to(acc)
        next_ptr = (ptr + 1) % self.lag
        return y_t, (next_buf, next_ptr)


class VecRecurrenceOp(AlienPrimitive):
    """Vector recurrence over all 5 VEC_RECURRENCE_MODES using `alien_vec_recurrence`."""

    arity = 1
    stateful = True

    def __init__(self, d_model: int, mode: str = "signed_mingru") -> None:
        super().__init__()
        if mode not in VEC_RECURRENCE_MODES:
            raise ValueError(
                f"Unknown vec_recurrence mode {mode!r}; expected one of {VEC_RECURRENCE_MODES}"
            )
        if mode == "complex_oscillator" and d_model % 2 != 0:
            raise ValueError(f"complex_oscillator requires even d_model, got {d_model}")
        self.d_model = d_model
        self.mode = mode
        self.norm = RMSNorm(d_model)

        # Avoid allocating unused projection channels so 100% of parameters get gradients.
        if mode in ("signed_mingru", "complex_oscillator"):
            out_dim = 2 * d_model
        else:
            out_dim = 3 * d_model

        self.proj = nn.Linear(d_model, out_dim, bias=True)
        with torch.no_grad():
            # Input drive `u` at variance-preserving scale; gate/phase rows smoothly damped.
            nn.init.normal_(self.proj.weight[:d_model], mean=0.0, std=0.6 * (d_model ** -0.5))
            nn.init.normal_(self.proj.weight[d_model:], mean=0.0, std=0.1 * (d_model ** -0.5))
            self.proj.bias.zero_()
            if mode == "signed_mingru":
                # Spread initial decay across negative (oscillatory/parity) and slow positive horizons.
                self.proj.bias[d_model : 2 * d_model].copy_(
                    torch.linspace(-0.5, 2.0, d_model)
                )
            elif mode == "complex_oscillator":
                half = d_model // 2
                self.proj.bias[d_model : d_model + half].fill_(1.0)
                self.proj.bias[d_model + half :].copy_(torch.linspace(-0.5, 0.5, half))

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        return torch.zeros(batch_size, 2, self.d_model, device=device, dtype=dtype)

    def state_num_floats(self) -> int:
        return 2 * self.d_model

    def _project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        h = self.norm(x)
        raw = self.proj(h)
        D = self.d_model
        if self.mode == "signed_mingru":
            u, p1 = raw.split(D, dim=-1)
            p2 = torch.zeros_like(u)
        elif self.mode == "complex_oscillator":
            half = D // 2
            u, p1_h, p2_h = raw.split([D, half, half], dim=-1)
            p1 = p1_h.repeat_interleave(2, dim=-1)
            p2 = p2_h.repeat_interleave(2, dim=-1)
        else:
            u, p1, p2 = raw.split(D, dim=-1)
        return u, p1, p2

    def forward(
        self,
        xs: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Tensor]:
        (x,) = _as_tuple(xs)
        acc = _acc_dtype(x.dtype)
        u, p1, p2 = self._project(x)
        st = None if state is None else state.to(device=x.device, dtype=acc)
        y, final_state = alien_vec_recurrence(u, p1, p2, mode=self.mode, state=st)
        return y.to(x.dtype), final_state

    def step(
        self,
        xs_t: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Tensor]:
        (x_t,) = _as_tuple(xs_t)
        acc = _acc_dtype(x_t.dtype)
        if state is None:
            state = self.init_state(x_t.shape[0], x_t.device, acc)
        u_t, p1_t, p2_t = self._project(x_t)
        st = state.to(device=x_t.device, dtype=acc)
        y_t, next_state = alien_vec_recurrence_step(u_t, p1_t, p2_t, mode=self.mode, state=st)
        return y_t.to(x_t.dtype), next_state


class MatrixMemoryOp(AlienPrimitive):
    """Associative matrix memory over all 5 MATRIX_MEMORY_MODES with evolvable slow_head_floor."""

    arity = 1
    stateful = True

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mode: str = "householder_delta",
        slow_head_floor: float = 0.0,
    ) -> None:
        super().__init__()
        if mode not in MATRIX_MEMORY_MODES:
            raise ValueError(
                f"Unknown matrix_memory mode {mode!r}; expected one of {MATRIX_MEMORY_MODES}"
            )
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        d_head = d_model // n_heads
        if d_head % 2 != 0:
            raise ValueError(f"matrix_memory requires even d_head, got {d_head}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.mode = mode
        self.slow_head_floor = float(max(0.0, min(0.97, slow_head_floor)))

        lam_min = torch.zeros(n_heads, dtype=torch.float32)
        if self.slow_head_floor > 0.0:
            if n_heads == 1:
                lam_min[0] = self.slow_head_floor
            else:
                lam_min[-1] = self.slow_head_floor
                if n_heads >= 3:
                    lam_min[-2] = min(0.82, self.slow_head_floor * 0.85)
        lam_max = torch.full((n_heads,), 0.9995, dtype=torch.float32)
        self.register_buffer("lam_min", lam_min)
        self.register_buffer("lam_span", lam_max - lam_min)

        self.norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.qkv.weight[: 2 * d_model], mean=0.0, std=0.6 * (d_model ** -0.5))
            nn.init.normal_(self.qkv.weight[2 * d_model :], mean=0.0, std=0.5 * (d_model ** -0.5))

        self.gate_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            if n_heads > 1:
                one_minus_lam = torch.logspace(math.log10(0.45), math.log10(0.01), n_heads)
            else:
                one_minus_lam = torch.tensor([0.05])
            lam_target = (1.0 - one_minus_lam).clamp(min=lam_min + 1e-4, max=lam_max - 1e-4)
            u_lam = ((lam_target - lam_min) / (lam_max - lam_min)).clamp(1e-3, 1.0 - 1e-3)
            self.gate_proj.bias[:n_heads].copy_(torch.log(u_lam / (1.0 - u_lam)))
            self.gate_proj.bias[n_heads:].fill_(-0.7)

        if mode in ("householder_delta", "nonlinear_delta_tanh"):
            self.aux_proj: nn.Linear | None = None
        elif mode == "rotational_delta":
            self.aux_proj = nn.Linear(d_model, d_model // 2, bias=True)
            nn.init.normal_(self.aux_proj.weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.aux_proj.bias)
        else:
            self.aux_proj = nn.Linear(d_model, d_model, bias=True)
            nn.init.normal_(self.aux_proj.weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.aux_proj.bias)

        self.out_norm = RMSNorm(d_model)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        return torch.zeros(
            batch_size,
            self.n_heads,
            self.d_head,
            self.d_head,
            device=device,
            dtype=dtype,
        )

    def state_num_floats(self) -> int:
        return self.n_heads * self.d_head * self.d_head

    def _project(
        self, x: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        acc = _acc_dtype(x.dtype)
        h = self.norm(x)
        lead_shape = x.shape[:-1]
        q_raw, k_raw, v_raw = self.qkv(h).split(self.d_model, dim=-1)
        q = q_raw.view(*lead_shape, self.n_heads, self.d_head)
        k = k_raw.view(*lead_shape, self.n_heads, self.d_head)
        v = v_raw.view(*lead_shape, self.n_heads, self.d_head)

        lam_raw, beta_raw = self.gate_proj(h).split(self.n_heads, dim=-1)
        lam = (
            self.lam_min.to(acc) + self.lam_span.to(acc) * torch.sigmoid(lam_raw.to(acc))
        ).clamp(1e-4, 0.9995)
        beta = (2.0 * torch.sigmoid(beta_raw.to(acc))).clamp(1e-4, 1.9999)

        if self.aux_proj is None:
            aux = torch.zeros_like(q)
        elif self.mode == "rotational_delta":
            aux_half = self.aux_proj(h).view(*lead_shape, self.n_heads, self.d_head // 2)
            aux = aux_half.repeat_interleave(2, dim=-1)
        else:
            aux = self.aux_proj(h).view(*lead_shape, self.n_heads, self.d_head)
        return q, k, v, lam, beta, aux

    def forward(
        self,
        xs: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Tensor]:
        (x,) = _as_tuple(xs)
        B, T, D = x.shape
        acc = _acc_dtype(x.dtype)
        q, k, v, lam, beta, aux = self._project(x)
        st = None if state is None else state.to(device=x.device, dtype=acc)
        y, final_S = alien_matrix_memory(
            q, k, v, lam, beta, aux, mode=self.mode, state=st
        )
        y_flat = y.reshape(B, T, D).to(x.dtype)
        return self.out_norm(y_flat), final_S

    def step(
        self,
        xs_t: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, Tensor]:
        (x_t,) = _as_tuple(xs_t)
        B, D = x_t.shape
        acc = _acc_dtype(x_t.dtype)
        if state is None:
            state = self.init_state(B, x_t.device, acc)
        q_t, k_t, v_t, lam_t, beta_t, aux_t = self._project(x_t)
        st = state.to(device=x_t.device, dtype=acc)
        y_t, next_S = alien_matrix_memory_step(
            q_t, k_t, v_t, lam_t, beta_t, aux_t, mode=self.mode, state=st
        )
        y_flat = y_t.reshape(B, D).to(x_t.dtype)
        return self.out_norm(y_flat), next_S


class CausalLocalAttnOp(AlienPrimitive):
    """Strictly causal O(T * W) sliding-window attention with exact ring KV buffer in step()."""

    arity = 1
    stateful = True

    def __init__(self, d_model: int, n_heads: int, window: int = 8) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if window < 1:
            raise ValueError(f"causal_local_attn window must be >= 1, got {window}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window = int(window)
        self.inv_sqrt_d = self.d_head ** -0.5

        self.norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        nn.init.normal_(self.qkv.weight, mean=0.0, std=0.6 * (d_model ** -0.5))
        self.out_norm = RMSNorm(d_model)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[Tensor, Tensor, int, int]:
        k_buf = torch.zeros(
            batch_size, self.window, self.n_heads, self.d_head, device=device, dtype=dtype
        )
        v_buf = torch.zeros(
            batch_size, self.window, self.n_heads, self.d_head, device=device, dtype=dtype
        )
        return (k_buf, v_buf, 0, 0)

    def state_num_floats(self) -> int:
        return 2 * self.window * self.d_model

    def forward(
        self,
        xs: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor, int, int]]:
        (x,) = _as_tuple(xs)
        B, T, D = x.shape
        W = self.window
        H, d_h = self.n_heads, self.d_head
        acc = _acc_dtype(x.dtype)

        h = self.norm(x)
        q_raw, k_raw, v_raw = self.qkv(h).split(D, dim=-1)
        q = q_raw.to(acc).view(B, T, H, d_h)
        k = k_raw.to(acc).view(B, T, H, d_h)
        v = v_raw.to(acc).view(B, T, H, d_h)

        if state is not None and int(state[3]) > 0:
            k_buf, v_buf, ptr, count = state
            ptr = int(ptr)
            count = min(W, int(count))
            idx = (torch.arange(count, device=x.device) + (ptr - count)) % W
            k_prev = k_buf.to(device=x.device, dtype=acc)[:, idx]
            v_prev = v_buf.to(device=x.device, dtype=acc)[:, idx]
            k_all = torch.cat([k_prev, k], dim=1)
            v_all = torch.cat([v_prev, v], dim=1)
            P = count
        else:
            k_all = k
            v_all = v
            P = 0

        P_eff = min(P, W - 1)
        if P > P_eff:
            k_eff = k_all[:, P - P_eff :]
            v_eff = v_all[:, P - P_eff :]
        else:
            k_eff = k_all
            v_eff = v_all

        pad_left = (W - 1) - P_eff
        if pad_left > 0:
            z = torch.zeros(B, pad_left, H, d_h, device=x.device, dtype=acc)
            k_pad = torch.cat([z, k_eff], dim=1)
            v_pad = torch.cat([z, v_eff], dim=1)
            valid_pad = torch.cat(
                [
                    torch.zeros(pad_left, device=x.device, dtype=torch.bool),
                    torch.ones(P_eff + T, device=x.device, dtype=torch.bool),
                ],
                dim=0,
            )
        else:
            k_pad = k_eff
            v_pad = v_eff
            valid_pad = torch.ones(P_eff + T, device=x.device, dtype=torch.bool)

        k_win = k_pad.unfold(1, W, 1).permute(0, 1, 4, 2, 3)
        v_win = v_pad.unfold(1, W, 1).permute(0, 1, 4, 2, 3)
        mask_win = valid_pad.unfold(0, W, 1)  # [T, W]

        scores = (q.unsqueeze(2) * k_win).sum(dim=-1) * self.inv_sqrt_d  # [B, T, W, H]
        scores = scores.masked_fill(~mask_win[None, :, :, None], float("-inf"))
        attn = F.softmax(scores, dim=2)
        out = (attn.unsqueeze(-1) * v_win).sum(dim=2).reshape(B, T, D)
        out = self.out_norm(out.to(x.dtype))

        new_count = min(W, P + T)
        next_k = torch.zeros(B, W, H, d_h, device=x.device, dtype=acc)
        next_v = torch.zeros(B, W, H, d_h, device=x.device, dtype=acc)
        if new_count > 0:
            next_k[:, :new_count] = k_all[:, -new_count:]
            next_v[:, :new_count] = v_all[:, -new_count:]
        next_ptr = new_count % W
        return out, (next_k, next_v, next_ptr, new_count)

    def step(
        self,
        xs_t: tuple[Tensor, ...] | Tensor,
        state: Any = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor, int, int]]:
        (x_t,) = _as_tuple(xs_t)
        B, D = x_t.shape
        W = self.window
        H, d_h = self.n_heads, self.d_head
        acc = _acc_dtype(x_t.dtype)
        if state is None:
            state = self.init_state(B, x_t.device, acc)

        k_buf, v_buf, ptr, count = state
        ptr = int(ptr)
        count = int(count)

        h = self.norm(x_t)
        q_raw, k_raw, v_raw = self.qkv(h).split(D, dim=-1)
        q = q_raw.to(acc).view(B, H, d_h)
        k = k_raw.to(acc).view(B, H, d_h)
        v = v_raw.to(acc).view(B, H, d_h)

        next_k = k_buf.to(device=x_t.device, dtype=acc).clone()
        next_v = v_buf.to(device=x_t.device, dtype=acc).clone()
        next_k[:, ptr] = k
        next_v[:, ptr] = v
        next_ptr = (ptr + 1) % W
        next_count = min(W, count + 1)

        valid_idx = (torch.arange(next_count, device=x_t.device) + (next_ptr - next_count)) % W
        k_win = next_k[:, valid_idx]  # [B, next_count, H, d_h]
        v_win = next_v[:, valid_idx]  # [B, next_count, H, d_h]

        scores = (q.unsqueeze(1) * k_win).sum(dim=-1) * self.inv_sqrt_d  # [B, next_count, H]
        attn = F.softmax(scores, dim=1)
        out = (attn.unsqueeze(-1) * v_win).sum(dim=1).reshape(B, D)
        out = self.out_norm(out.to(x_t.dtype))
        return out, (next_k, next_v, next_ptr, next_count)


class AddOp(_StatelessBinary):
    def _apply_op(self, a: Tensor, b: Tensor) -> Tensor:
        return a + b


class SubOp(_StatelessBinary):
    def _apply_op(self, a: Tensor, b: Tensor) -> Tensor:
        return a - b


class MulOp(_StatelessBinary):
    """Bilinear gate `rms_norm(a) * b`."""

    def _apply_op(self, a: Tensor, b: Tensor) -> Tensor:
        acc = _acc_dtype(a.dtype)
        a_norm = rms_norm_functional(a)
        return (a_norm.to(acc) * b.to(acc)).to(a.dtype)


class LerpGateOp(_StatelessBinary):
    """Convex interpolation `(1 - g) * a + g * b` with per-channel gate from `a`."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.gate = nn.Linear(d_model, d_model, bias=True)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.gate.bias)

    def _apply_op(self, a: Tensor, b: Tensor) -> Tensor:
        acc = _acc_dtype(a.dtype)
        g = torch.sigmoid(self.gate(self.norm(a)).to(acc))
        return ((1.0 - g) * a.to(acc) + g * b.to(acc)).to(a.dtype)


class HyperFilmOp(_StatelessBinary):
    """Dynamic FiLM modulation: scale and shift predicted from reg `b` applied to `rms_norm(a)`."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm_a = RMSNorm(d_model)
        self.norm_b = RMSNorm(d_model)
        self.film = nn.Linear(d_model, 2 * d_model, bias=True)
        nn.init.normal_(self.film.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.film.bias)

    def _apply_op(self, a: Tensor, b: Tensor) -> Tensor:
        acc = _acc_dtype(a.dtype)
        a_n = self.norm_a(a).to(acc)
        b_n = self.norm_b(b)
        scale_raw, shift_raw = self.film(b_n).to(acc).chunk(2, dim=-1)
        scale = 1.0 + torch.tanh(scale_raw)
        shift = 2.0 * torch.tanh(shift_raw)
        return (scale * a_n + shift).to(a.dtype)


def estimate_primitive_params(
    op_type: str,
    d_model: int,
    n_heads: int,
    params: dict[str, Any] | None = None,
) -> int:
    """Exact analytical trainable parameter count for a single primitive module."""
    p = params or {}
    D = int(d_model)
    H = int(n_heads)

    if op_type in (
        "silu",
        "tanh",
        "sin",
        "cos",
        "abs_smooth",
        "square_norm",
        "rational_pade",
        "l2_norm",
        "causal_shift",
        "add",
        "sub",
        "mul",
    ):
        return 0
    if op_type == "rms_norm":
        return D
    if op_type == "complex_rot2d":
        half = D // 2
        return D + D * half + half
    if op_type == "linear":
        return D + D * D
    if op_type == "lowrank_linear":
        r = _lowrank_dim(D)
        return D + 2 * D * r
    if op_type == "swiglu_micro":
        mult = float(p.get("mult", 2.0))
        d_ff = _swiglu_hidden_dim(D, mult=mult)
        return D + 3 * D * d_ff
    if op_type == "causal_conv1d":
        k = int(p.get("k", p.get("kernel_size", 4)))
        return D + D * k + D
    if op_type == "vec_recurrence":
        mode = str(p.get("mode", "signed_mingru"))
        out_dim = 2 * D if mode in ("signed_mingru", "complex_oscillator") else 3 * D
        return D + D * out_dim + out_dim
    if op_type == "matrix_memory":
        mode = str(p.get("mode", "householder_delta"))
        base = D + 3 * D * D + (D * 2 * H + 2 * H) + D
        if mode in ("householder_delta", "nonlinear_delta_tanh"):
            return base
        if mode == "rotational_delta":
            half = D // 2
            return base + D * half + half
        return base + D * D + D
    if op_type == "causal_local_attn":
        return D + 3 * D * D + D
    if op_type == "lerp_gate":
        return D + D * D + D
    if op_type == "hyper_film":
        return 2 * D + D * (2 * D) + 2 * D
    raise ValueError(f"Unknown primitive op_type: {op_type!r}")


def build_primitive(
    op_type: str,
    d_model: int,
    n_heads: int,
    params: dict[str, Any] | None = None,
    slow_head_floor: float = 0.0,
) -> AlienPrimitive:
    """Instantiate a concrete `AlienPrimitive` module for a genome node."""
    p = params or {}
    if op_type == "silu":
        return SiLUOp()
    if op_type == "tanh":
        return TanhOp()
    if op_type == "sin":
        return SinOp()
    if op_type == "cos":
        return CosOp()
    if op_type == "abs_smooth":
        return AbsSmoothOp()
    if op_type == "square_norm":
        return SquareNormOp()
    if op_type == "rational_pade":
        return RationalPadeOp()
    if op_type == "rms_norm":
        return RMSNormOp(d_model)
    if op_type == "l2_norm":
        return L2NormOp()
    if op_type == "complex_rot2d":
        return ComplexRot2DOp(d_model)
    if op_type == "linear":
        return LinearOp(d_model)
    if op_type == "lowrank_linear":
        return LowRankLinearOp(d_model)
    if op_type == "swiglu_micro":
        return SwiGLUMicroOp(d_model, mult=float(p.get("mult", 2.0)))
    if op_type == "causal_conv1d":
        k = int(p.get("k", p.get("kernel_size", 4)))
        return CausalConv1DOp(d_model, k=k)
    if op_type == "causal_shift":
        lag = int(p.get("lag", p.get("shift", 1)))
        return CausalShiftOp(d_model, lag=lag)
    if op_type == "vec_recurrence":
        mode = str(p.get("mode", "signed_mingru"))
        return VecRecurrenceOp(d_model, mode=mode)
    if op_type == "matrix_memory":
        mode = str(p.get("mode", "householder_delta"))
        return MatrixMemoryOp(
            d_model,
            n_heads=n_heads,
            mode=mode,
            slow_head_floor=slow_head_floor,
        )
    if op_type == "causal_local_attn":
        window = int(p.get("window", p.get("window_size", 8)))
        return CausalLocalAttnOp(d_model, n_heads=n_heads, window=window)
    if op_type == "add":
        return AddOp()
    if op_type == "sub":
        return SubOp()
    if op_type == "mul":
        return MulOp()
    if op_type == "lerp_gate":
        return LerpGateOp(d_model)
    if op_type == "hyper_film":
        return HyperFilmOp(d_model)
    raise ValueError(f"Unknown primitive op_type: {op_type!r}")
