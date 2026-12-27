"""Unified dispatch, JIT CUDA extension loader, verification, and benchmarking
for Genesis-Evo alien recurrence, matrix memory, and fused RMSNorm+SiLU kernels.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from genesis_evo.kernels.reference import (
    MATRIX_MEMORY_MODES,
    MATRIX_MEMORY_MODE_TO_ID,
    VEC_RECURRENCE_MODES,
    VEC_RECURRENCE_MODE_TO_ID,
    _alien_matrix_memory_core_ref,
    alien_matrix_memory_analytical,
    alien_matrix_memory_step_ref,
    alien_vec_recurrence_analytical,
    alien_vec_recurrence_ref,
    alien_vec_recurrence_step_ref,
    clamp_matrix_memory_gates,
    l2_normalize_smooth,
    rms_norm_silu_analytical,
    rms_norm_silu_ref,
)

_CUDA_SRC_DIR = Path(__file__).resolve().parent / "cuda_src"
_EXT_LOCK = threading.Lock()
_EXT_MODULE: Any = None
_EXT_ATTEMPTED: bool = False
_EXT_ERROR: Optional[str] = None


def _detect_cuda_arch() -> str:
    """Detect target CUDA SM architecture string, defaulting to sm_75 (NVIDIA T4)."""
    override = os.environ.get("GENESIS_EVO_CUDA_ARCH")
    if override:
        return override
    if torch.cuda.is_available():
        try:
            major, minor = torch.cuda.get_device_capability()
            return f"sm_{major}{minor}"
        except Exception:
            pass
    return "sm_75"


def _has_nvcc() -> bool:
    if shutil.which("nvcc") is not None:
        return True
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home and (Path(cuda_home) / "bin" / "nvcc").exists():
        return True
    if Path("/usr/local/cuda/bin/nvcc").exists():
        return True
    return False


def load_cuda_extension(verbose: bool = False, force_reload: bool = False) -> Any:
    """Compile and return the combined CUDA C++ extension, or None if unavailable."""
    global _EXT_MODULE, _EXT_ATTEMPTED, _EXT_ERROR

    with _EXT_LOCK:
        if _EXT_ATTEMPTED and not force_reload:
            return _EXT_MODULE
        _EXT_ATTEMPTED = True

        if os.environ.get("GENESIS_EVO_DISABLE_CUDA_EXT", "0") == "1":
            _EXT_ERROR = "Disabled via GENESIS_EVO_DISABLE_CUDA_EXT=1"
            _EXT_MODULE = None
            return None

        if not torch.cuda.is_available():
            _EXT_ERROR = "CUDA device not available"
            _EXT_MODULE = None
            return None

        if not _has_nvcc():
            _EXT_ERROR = "nvcc compiler not found"
            _EXT_MODULE = None
            return None

        try:
            from torch.utils.cpp_extension import load as cpp_ext_load

            arch = _detect_cuda_arch()
            sources = [
                str(_CUDA_SRC_DIR / "alien_vec_recurrence.cu"),
                str(_CUDA_SRC_DIR / "alien_matrix_memory.cu"),
                str(_CUDA_SRC_DIR / "fused_ops.cu"),
            ]
            _EXT_MODULE = cpp_ext_load(
                name=f"genesis_evo_cuda_{arch}",
                sources=sources,
                extra_include_paths=[str(_CUDA_SRC_DIR)],
                extra_cflags=["-O3", "-std=c++17"],
                extra_cuda_cflags=[
                    "-O3",
                    f"-arch={arch}",
                    "--expt-relaxed-constexpr",
                ],
                verbose=verbose,
            )
            _EXT_ERROR = None
        except Exception as exc:
            _EXT_ERROR = f"{type(exc).__name__}: {exc}"
            _EXT_MODULE = None
            if verbose:
                print(f"[genesis_evo.kernels] CUDA extension build failed, falling back to PyTorch reference: {_EXT_ERROR}")

        return _EXT_MODULE


def is_cuda_extension_available() -> bool:
    """Return True if the compiled CUDA extension is loaded or loadable."""
    return load_cuda_extension(verbose=False) is not None


def get_cuda_extension_error() -> Optional[str]:
    """Return the last CUDA extension load error string, or None on success."""
    return _EXT_ERROR


# ---------------------------------------------------------------------------
# Autograd Function Wrappers for Compiled CUDA Kernels
# ---------------------------------------------------------------------------


class _AlienVecRecurrenceCUDAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        u: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        state: Optional[torch.Tensor],
        mode_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ext = load_cuda_extension()
        has_state = state is not None
        state_opt = state if has_state else u.new_empty(0)
        y, final_state, h_cache, v_cache = ext.vec_recurrence_fwd(
            u, p1, p2, state_opt, mode_id
        )
        ctx.mode_id = mode_id
        ctx.has_state = has_state
        ctx.orig_state_dtype = state.dtype if has_state else final_state.dtype
        ctx.save_for_backward(u, p1, p2, state_opt, h_cache, v_cache)
        return y, final_state

    @staticmethod
    def backward(ctx, grad_y: Optional[torch.Tensor], grad_final_state: Optional[torch.Tensor]):
        ext = load_cuda_extension()
        u, p1, p2, state_opt, h_cache, v_cache = ctx.saved_tensors
        gy = torch.zeros_like(u) if grad_y is None else grad_y
        gfs = u.new_empty(0) if grad_final_state is None else grad_final_state
        grad_u, grad_p1, grad_p2, grad_state = ext.vec_recurrence_bwd(
            u, p1, p2, state_opt, h_cache, v_cache, gy, gfs, ctx.mode_id
        )
        grad_state_out = (
            grad_state.to(ctx.orig_state_dtype) if ctx.has_state else None
        )
        return grad_u, grad_p1, grad_p2, grad_state_out, None


class _AlienMatrixMemoryCUDAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_hat: torch.Tensor,
        k_hat: torch.Tensor,
        v: torch.Tensor,
        lam: torch.Tensor,
        beta: torch.Tensor,
        aux: torch.Tensor,
        state: Optional[torch.Tensor],
        mode_id: int,
        save_ckpts: bool,
        chunk_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ext = load_cuda_extension()
        has_state = state is not None
        state_opt = state if has_state else q_hat.new_empty(0)
        y, final_S, ckpts = ext.matrix_memory_fwd(
            q_hat, k_hat, v, lam, beta, aux, state_opt, mode_id, save_ckpts, chunk_size
        )
        ctx.mode_id = mode_id
        ctx.chunk_size = chunk_size
        ctx.has_state = has_state
        ctx.orig_state_dtype = state.dtype if has_state else final_S.dtype
        ctx.save_for_backward(q_hat, k_hat, v, lam, beta, aux, ckpts)
        return y, final_S

    @staticmethod
    def backward(ctx, grad_y: Optional[torch.Tensor], grad_final_S: Optional[torch.Tensor]):
        ext = load_cuda_extension()
        q_hat, k_hat, v, lam, beta, aux, ckpts = ctx.saved_tensors
        gy = torch.zeros_like(q_hat) if grad_y is None else grad_y
        gfs = q_hat.new_empty(0) if grad_final_S is None else grad_final_S
        grad_q, grad_k, grad_v, grad_lam, grad_beta, grad_aux, grad_state = (
            ext.matrix_memory_bwd(
                q_hat, k_hat, v, lam, beta, aux, ckpts, gy, gfs, ctx.mode_id, ctx.chunk_size
            )
        )
        grad_state_out = (
            grad_state.to(ctx.orig_state_dtype) if ctx.has_state else None
        )
        return (
            grad_q,
            grad_k,
            grad_v,
            grad_lam,
            grad_beta,
            grad_aux,
            grad_state_out,
            None,
            None,
            None,
        )


class _RMSNormSiLUCUDAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        eps: float,
    ) -> torch.Tensor:
        ext = load_cuda_extension()
        has_weight = weight is not None
        weight_opt = weight if has_weight else x.new_empty(0)
        y = ext.rms_norm_silu_fwd(x, weight_opt, float(eps))
        ctx.eps = float(eps)
        ctx.has_weight = has_weight
        ctx.orig_weight_dtype = weight.dtype if has_weight else x.dtype
        ctx.save_for_backward(x, weight_opt)
        return y

    @staticmethod
    def backward(ctx, grad_y: Optional[torch.Tensor]):
        ext = load_cuda_extension()
        x, weight_opt = ctx.saved_tensors
        gy = torch.zeros_like(x) if grad_y is None else grad_y
        grad_x, grad_w = ext.rms_norm_silu_bwd(x, weight_opt, gy, ctx.eps)
        grad_w_out = grad_w.to(ctx.orig_weight_dtype) if ctx.has_weight else None
        return grad_x, grad_w_out, None


# ---------------------------------------------------------------------------
# Public Operator API
# ---------------------------------------------------------------------------


def alien_vec_recurrence(
    u: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run an evolvable vector recurrence over [B, T, D] inputs.

    Automatically dispatches to the fused T4 CUDA kernel when on CUDA and the
    extension is available, and falls back seamlessly to `reference.py` otherwise.
    """
    if mode not in VEC_RECURRENCE_MODE_TO_ID:
        raise ValueError(
            f"Unknown vec_recurrence mode {mode!r}; expected one of {VEC_RECURRENCE_MODES}"
        )
    if u.ndim != 3 or p1.shape != u.shape or p2.shape != u.shape:
        raise ValueError("u, p1, p2 must have identical shape [B, T, D]")
    if mode == "complex_oscillator" and u.shape[-1] % 2 != 0:
        raise ValueError(f"complex_oscillator requires even D, got {u.shape[-1]}")

    if (
        not force_reference
        and u.is_cuda
        and p1.is_cuda
        and p2.is_cuda
        and (state is None or state.is_cuda)
        and u.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and load_cuda_extension() is not None
    ):
        common_dtype = u.dtype
        p1_c = p1.to(common_dtype) if p1.dtype != common_dtype else p1
        p2_c = p2.to(common_dtype) if p2.dtype != common_dtype else p2
        return _AlienVecRecurrenceCUDAFn.apply(
            u, p1_c, p2_c, state, VEC_RECURRENCE_MODE_TO_ID[mode]
        )

    return alien_vec_recurrence_ref(u, p1, p2, mode, state=state)


def alien_vec_recurrence_step(
    u_t: torch.Tensor,
    p1_t: torch.Tensor,
    p2_t: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(1) single-step streaming companion for `alien_vec_recurrence`."""
    return alien_vec_recurrence_step_ref(u_t, p1_t, p2_t, mode, state=state)


def alien_matrix_memory(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lam: torch.Tensor,
    beta: torch.Tensor,
    aux: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
    force_reference: bool = False,
    chunk_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run an evolvable d_h x d_h associative matrix memory over [B, T, H, d_h].

    Unit L2 normalization of q and k (eps=1e-6) and defensive clamping of lam/beta
    are performed once in PyTorch before dispatching to the CUDA kernel or reference
    core, ensuring identical autograd behavior across both backends.
    """
    if mode not in MATRIX_MEMORY_MODE_TO_ID:
        raise ValueError(
            f"Unknown matrix_memory mode {mode!r}; expected one of {MATRIX_MEMORY_MODES}"
        )
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape or aux.shape != q.shape:
        raise ValueError("q, k, v, aux must have identical shape [B, T, H, d_h]")
    B, T, H, d_h = q.shape
    if lam.shape != (B, T, H) or beta.shape != (B, T, H):
        raise ValueError(f"lam and beta must have shape {(B, T, H)}")
    if mode == "rotational_delta" and d_h % 2 != 0:
        raise ValueError(f"rotational_delta requires even d_h, got {d_h}")

    q_hat = l2_normalize_smooth(q, eps=1e-6)
    k_hat = l2_normalize_smooth(k, eps=1e-6)
    lam_c, beta_c = clamp_matrix_memory_gates(lam, beta)

    max_cuda_dh = 48 if q.dtype == torch.float64 else 64
    can_use_cuda = (
        not force_reference
        and q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and lam.is_cuda
        and beta.is_cuda
        and aux.is_cuda
        and (state is None or state.is_cuda)
        and d_h <= max_cuda_dh
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and load_cuda_extension() is not None
    )

    if can_use_cuda:
        common_dtype = q_hat.dtype
        k_c = k_hat.to(common_dtype) if k_hat.dtype != common_dtype else k_hat
        v_c = v.to(common_dtype) if v.dtype != common_dtype else v
        lam_d = lam_c.to(common_dtype) if lam_c.dtype != common_dtype else lam_c
        beta_d = beta_c.to(common_dtype) if beta_c.dtype != common_dtype else beta_c
        aux_c = aux.to(common_dtype) if aux.dtype != common_dtype else aux
        save_ckpts = bool(
            torch.is_grad_enabled()
            and any(
                t is not None and t.requires_grad
                for t in (q_hat, k_c, v_c, lam_d, beta_d, aux_c, state)
            )
        )
        return _AlienMatrixMemoryCUDAFn.apply(
            q_hat,
            k_c,
            v_c,
            lam_d,
            beta_d,
            aux_c,
            state,
            MATRIX_MEMORY_MODE_TO_ID[mode],
            save_ckpts,
            int(chunk_size),
        )

    return _alien_matrix_memory_core_ref(
        q_hat, k_hat, v, lam_c, beta_c, aux, mode, state=state
    )


def alien_matrix_memory_step(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    lam_t: torch.Tensor,
    beta_t: torch.Tensor,
    aux_t: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(1) single-step streaming companion for `alien_matrix_memory`."""
    return alien_matrix_memory_step_ref(
        q_t, k_t, v_t, lam_t, beta_t, aux_t, mode, state=state
    )


def rms_norm_silu(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    force_reference: bool = False,
) -> torch.Tensor:
    """Fused RMSNorm followed by SiLU activation."""
    if (
        not force_reference
        and x.is_cuda
        and (weight is None or weight.is_cuda)
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and load_cuda_extension() is not None
    ):
        w_c = weight.to(x.dtype) if (weight is not None and weight.dtype != x.dtype) else weight
        return _RMSNormSiLUCUDAFn.apply(x, w_c, float(eps))
    return rms_norm_silu_ref(x, weight=weight, eps=eps)


# ---------------------------------------------------------------------------
# Verification & Benchmarking Suites
# ---------------------------------------------------------------------------


def verify_cuda_vs_reference(
    device: str = "cuda",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Verify CUDA kernels (or analytical backward on CPU fallback) against PyTorch reference.

    Checks forward outputs, final states, all input gradients, and sequential `step()`
    streaming equivalence across all 5 vector recurrence modes, all 5 matrix memory modes,
    and fused `rms_norm_silu`.
    """
    use_cuda = (
        str(device).startswith("cuda")
        and torch.cuda.is_available()
        and load_cuda_extension(verbose=verbose) is not None
    )
    dev = torch.device(device if use_cuda else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(1234)

    report: Dict[str, Any] = {
        "device": str(dev),
        "cuda_extension_used": use_cuda,
        "cuda_arch": _detect_cuda_arch() if use_cuda else "cpu",
        "cuda_error": _EXT_ERROR,
        "vec_recurrence": {},
        "matrix_memory": {},
        "fused_ops": {},
        "all_passed": True,
    }

    tol_fp32 = 1e-4

    def _grad_max_diff(ga: Optional[torch.Tensor], gb: Optional[torch.Tensor]) -> float:
        if ga is None and gb is None:
            return 0.0
        if ga is None:
            return float(gb.abs().max().item())
        if gb is None:
            return float(ga.abs().max().item())
        return float((ga - gb).abs().max().item())

    # 1. Verify all 5 VEC_RECURRENCE_MODES (T=37 spans multiple steps)
    for mode in VEC_RECURRENCE_MODES:
        B, T, D = 3, 37, 16
        u0 = torch.randn(B, T, D, generator=gen, dtype=torch.float32).to(dev)
        p10 = torch.randn(B, T, D, generator=gen, dtype=torch.float32).to(dev)
        p20 = torch.randn(B, T, D, generator=gen, dtype=torch.float32).to(dev)
        st0 = (0.3 * torch.randn(B, 2, D, generator=gen, dtype=torch.float32)).to(dev)
        gy = torch.randn(B, T, D, generator=gen, dtype=torch.float32).to(dev)
        gst = torch.randn(B, 2, D, generator=gen, dtype=torch.float32).to(dev)

        # Reference
        u_r = u0.clone().requires_grad_(True)
        p1_r = p10.clone().requires_grad_(True)
        p2_r = p20.clone().requires_grad_(True)
        st_r = st0.clone().requires_grad_(True)
        y_r, fs_r = alien_vec_recurrence_ref(u_r, p1_r, p2_r, mode, state=st_r)
        ((y_r * gy).sum() + (fs_r * gst).sum()).backward()

        # Candidate: CUDA kernel when available, else explicit analytical backward
        u_c = u0.clone().requires_grad_(True)
        p1_c = p10.clone().requires_grad_(True)
        p2_c = p20.clone().requires_grad_(True)
        st_c = st0.clone().requires_grad_(True)
        if use_cuda:
            y_c, fs_c = alien_vec_recurrence(u_c, p1_c, p2_c, mode, state=st_c, force_reference=False)
        else:
            y_c, fs_c = alien_vec_recurrence_analytical(u_c, p1_c, p2_c, mode, state=st_c)
        ((y_c * gy).sum() + (fs_c * gst).sum()).backward()

        # Streaming step equivalence
        st_s = st0.clone()
        ys_s = []
        for t in range(T):
            yt, st_s = alien_vec_recurrence_step(u0[:, t], p10[:, t], p20[:, t], mode, st_s)
            ys_s.append(yt)
        y_step = torch.stack(ys_s, dim=1)

        fwd_diff = float((y_c.detach() - y_r.detach()).abs().max().item())
        state_diff = float((fs_c.detach() - fs_r.detach()).abs().max().item())
        step_diff = float((y_step - y_r.detach()).abs().max().item())
        grad_diff = float(
            max(
                _grad_max_diff(u_c.grad, u_r.grad),
                _grad_max_diff(p1_c.grad, p1_r.grad),
                _grad_max_diff(p2_c.grad, p2_r.grad),
                _grad_max_diff(st_c.grad, st_r.grad),
            )
        )
        passed = max(fwd_diff, state_diff, step_diff, grad_diff) < tol_fp32
        report["vec_recurrence"][mode] = {
            "fwd_max_diff": fwd_diff,
            "state_max_diff": state_diff,
            "step_max_diff": step_diff,
            "grad_max_diff": grad_diff,
            "passed": passed,
        }
        report["all_passed"] = report["all_passed"] and passed
        if verbose:
            tag = "CUDA" if use_cuda else "ANALYTICAL-CPU"
            print(
                f"[verify:{tag}] vec/{mode:24s} "
                f"fwd={fwd_diff:.2e} state={state_diff:.2e} "
                f"step={step_diff:.2e} grad={grad_diff:.2e} "
                f"{'PASS' if passed else 'FAIL'}"
            )

    # 2. Verify all 5 MATRIX_MEMORY_MODES (T=37 exercises multiple C=16 chunks + partial tail)
    for mode in MATRIX_MEMORY_MODES:
        B, T, H, d_h = 2, 37, 2, 16
        q0 = torch.randn(B, T, H, d_h, generator=gen, dtype=torch.float32).to(dev)
        k0 = torch.randn(B, T, H, d_h, generator=gen, dtype=torch.float32).to(dev)
        v0 = torch.randn(B, T, H, d_h, generator=gen, dtype=torch.float32).to(dev)
        lam0 = (0.3 + 0.6 * torch.rand(B, T, H, generator=gen, dtype=torch.float32)).to(dev)
        beta0 = (0.2 + 1.5 * torch.rand(B, T, H, generator=gen, dtype=torch.float32)).to(dev)
        aux0 = torch.randn(B, T, H, d_h, generator=gen, dtype=torch.float32).to(dev)
        st0 = (0.2 * torch.randn(B, H, d_h, d_h, generator=gen, dtype=torch.float32)).to(dev)
        gy = torch.randn(B, T, H, d_h, generator=gen, dtype=torch.float32).to(dev)
        gst = torch.randn(B, H, d_h, d_h, generator=gen, dtype=torch.float32).to(dev)

        # Reference
        q_r, k_r, v_r = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
        lam_r, beta_r, aux_r, st_r = [t.clone().requires_grad_(True) for t in (lam0, beta0, aux0, st0)]
        y_r, fs_r = alien_matrix_memory(
            q_r, k_r, v_r, lam_r, beta_r, aux_r, mode, state=st_r, force_reference=True
        )
        ((y_r * gy).sum() + (fs_r * gst).sum()).backward()

        # Candidate
        q_c, k_c, v_c = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
        lam_c, beta_c, aux_c, st_c = [t.clone().requires_grad_(True) for t in (lam0, beta0, aux0, st0)]
        if use_cuda:
            y_c, fs_c = alien_matrix_memory(
                q_c, k_c, v_c, lam_c, beta_c, aux_c, mode, state=st_c, force_reference=False
            )
        else:
            y_c, fs_c = alien_matrix_memory_analytical(
                q_c, k_c, v_c, lam_c, beta_c, aux_c, mode, state=st_c, chunk_size=16
            )
        ((y_c * gy).sum() + (fs_c * gst).sum()).backward()

        # Streaming step equivalence
        st_s = st0.clone()
        ys_s = []
        for t in range(T):
            yt, st_s = alien_matrix_memory_step(
                q0[:, t], k0[:, t], v0[:, t], lam0[:, t], beta0[:, t], aux0[:, t], mode, st_s
            )
            ys_s.append(yt)
        y_step = torch.stack(ys_s, dim=1)

        fwd_diff = float((y_c.detach() - y_r.detach()).abs().max().item())
        state_diff = float((fs_c.detach() - fs_r.detach()).abs().max().item())
        step_diff = float((y_step - y_r.detach()).abs().max().item())
        grad_diff = float(
            max(
                _grad_max_diff(q_c.grad, q_r.grad),
                _grad_max_diff(k_c.grad, k_r.grad),
                _grad_max_diff(v_c.grad, v_r.grad),
                _grad_max_diff(lam_c.grad, lam_r.grad),
                _grad_max_diff(beta_c.grad, beta_r.grad),
                _grad_max_diff(aux_c.grad, aux_r.grad),
                _grad_max_diff(st_c.grad, st_r.grad),
            )
        )
        passed = max(fwd_diff, state_diff, step_diff, grad_diff) < tol_fp32
        report["matrix_memory"][mode] = {
            "fwd_max_diff": fwd_diff,
            "state_max_diff": state_diff,
            "step_max_diff": step_diff,
            "grad_max_diff": grad_diff,
            "passed": passed,
        }
        report["all_passed"] = report["all_passed"] and passed
        if verbose:
            tag = "CUDA" if use_cuda else "ANALYTICAL-CPU"
            print(
                f"[verify:{tag}] mat/{mode:24s} "
                f"fwd={fwd_diff:.2e} state={state_diff:.2e} "
                f"step={step_diff:.2e} grad={grad_diff:.2e} "
                f"{'PASS' if passed else 'FAIL'}"
            )

    # 3. Verify fused rms_norm_silu
    x0 = torch.randn(4, 32, 48, generator=gen, dtype=torch.float32).to(dev)
    w0 = torch.randn(48, generator=gen, dtype=torch.float32).to(dev)
    gy0 = torch.randn(4, 32, 48, generator=gen, dtype=torch.float32).to(dev)

    x_r = x0.clone().requires_grad_(True)
    w_r = w0.clone().requires_grad_(True)
    y_r = rms_norm_silu_ref(x_r, w_r, eps=1e-6)
    (y_r * gy0).sum().backward()

    x_c = x0.clone().requires_grad_(True)
    w_c = w0.clone().requires_grad_(True)
    if use_cuda:
        y_c = rms_norm_silu(x_c, w_c, eps=1e-6, force_reference=False)
    else:
        y_c = rms_norm_silu_analytical(x_c, w_c, eps=1e-6)
    (y_c * gy0).sum().backward()

    fwd_diff = float((y_c.detach() - y_r.detach()).abs().max().item())
    grad_diff = float(
        max(
            (x_c.grad - x_r.grad).abs().max().item(),
            (w_c.grad - w_r.grad).abs().max().item(),
        )
    )
    passed = max(fwd_diff, grad_diff) < tol_fp32
    report["fused_ops"]["rms_norm_silu"] = {
        "fwd_max_diff": fwd_diff,
        "grad_max_diff": grad_diff,
        "passed": passed,
    }
    report["all_passed"] = report["all_passed"] and passed
    if verbose:
        tag = "CUDA" if use_cuda else "ANALYTICAL-CPU"
        print(
            f"[verify:{tag}] fused/rms_norm_silu        "
            f"fwd={fwd_diff:.2e} grad={grad_diff:.2e} "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return report


def benchmark_cuda_vs_reference(
    device: str = "cuda",
    batch_size: int = 32,
    seq_len: int = 256,
    d_model: int = 64,
    n_heads: int = 4,
    d_head: int = 16,
    iters: int = 20,
    warmup: int = 5,
    dtype: torch.dtype = torch.float16,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Benchmark forward+backward wall time of CUDA kernels vs PyTorch reference."""
    use_cuda = (
        str(device).startswith("cuda")
        and torch.cuda.is_available()
        and load_cuda_extension(verbose=False) is not None
    )
    dev = torch.device(device if use_cuda else "cpu")
    run_dtype = dtype if use_cuda else torch.float32

    def _time_fn(fn) -> float:
        for _ in range(warmup):
            fn()
        if use_cuda:
            torch.cuda.synchronize(dev)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.cuda.synchronize(dev)
            return float(start.elapsed_time(end)) / iters
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / iters

    results: Dict[str, Any] = {
        "device": str(dev),
        "cuda_extension_used": use_cuda,
        "dtype": str(run_dtype),
        "config": {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "d_model": d_model,
            "n_heads": n_heads,
            "d_head": d_head,
        },
        "vec_recurrence": {},
        "matrix_memory": {},
        "fused_ops": {},
    }

    u = torch.randn(batch_size, seq_len, d_model, device=dev, dtype=run_dtype, requires_grad=True)
    p1 = torch.randn(batch_size, seq_len, d_model, device=dev, dtype=run_dtype, requires_grad=True)
    p2 = torch.randn(batch_size, seq_len, d_model, device=dev, dtype=run_dtype, requires_grad=True)

    for mode in VEC_RECURRENCE_MODES:
        def _run_ref(m=mode):
            u.grad = p1.grad = p2.grad = None
            y, _ = alien_vec_recurrence(u, p1, p2, m, force_reference=True)
            y.sum().backward()

        ref_ms = _time_fn(_run_ref)
        if use_cuda:
            def _run_cuda(m=mode):
                u.grad = p1.grad = p2.grad = None
                y, _ = alien_vec_recurrence(u, p1, p2, m, force_reference=False)
                y.sum().backward()

            cuda_ms = _time_fn(_run_cuda)
            speedup = ref_ms / max(cuda_ms, 1e-6)
        else:
            cuda_ms = ref_ms
            speedup = 1.0
        results["vec_recurrence"][mode] = {
            "ref_ms": ref_ms,
            "cuda_ms": cuda_ms,
            "speedup": speedup,
        }
        if verbose:
            print(
                f"[bench] vec/{mode:24s} ref={ref_ms:7.2f}ms "
                f"cuda={cuda_ms:6.2f}ms speedup={speedup:5.2f}x"
            )

    q = torch.randn(batch_size, seq_len, n_heads, d_head, device=dev, dtype=run_dtype, requires_grad=True)
    k = torch.randn(batch_size, seq_len, n_heads, d_head, device=dev, dtype=run_dtype, requires_grad=True)
    v = torch.randn(batch_size, seq_len, n_heads, d_head, device=dev, dtype=run_dtype, requires_grad=True)
    lam = (0.3 + 0.6 * torch.rand(batch_size, seq_len, n_heads, device=dev, dtype=run_dtype)).requires_grad_(True)
    beta = (0.2 + 1.5 * torch.rand(batch_size, seq_len, n_heads, device=dev, dtype=run_dtype)).requires_grad_(True)
    aux = torch.randn(batch_size, seq_len, n_heads, d_head, device=dev, dtype=run_dtype, requires_grad=True)

    for mode in MATRIX_MEMORY_MODES:
        def _run_ref(m=mode):
            q.grad = k.grad = v.grad = lam.grad = beta.grad = aux.grad = None
            y, _ = alien_matrix_memory(q, k, v, lam, beta, aux, m, force_reference=True)
            y.sum().backward()

        ref_ms = _time_fn(_run_ref)
        if use_cuda:
            def _run_cuda(m=mode):
                q.grad = k.grad = v.grad = lam.grad = beta.grad = aux.grad = None
                y, _ = alien_matrix_memory(q, k, v, lam, beta, aux, m, force_reference=False)
                y.sum().backward()

            cuda_ms = _time_fn(_run_cuda)
            speedup = ref_ms / max(cuda_ms, 1e-6)
        else:
            cuda_ms = ref_ms
            speedup = 1.0
        results["matrix_memory"][mode] = {
            "ref_ms": ref_ms,
            "cuda_ms": cuda_ms,
            "speedup": speedup,
        }
        if verbose:
            print(
                f"[bench] mat/{mode:24s} ref={ref_ms:7.2f}ms "
                f"cuda={cuda_ms:6.2f}ms speedup={speedup:5.2f}x"
            )

    x = torch.randn(batch_size, seq_len, d_model, device=dev, dtype=run_dtype, requires_grad=True)
    w = torch.ones(d_model, device=dev, dtype=run_dtype, requires_grad=True)

    def _run_rms_ref():
        x.grad = w.grad = None
        y = rms_norm_silu(x, w, force_reference=True)
        y.sum().backward()

    ref_ms = _time_fn(_run_rms_ref)
    if use_cuda:
        def _run_rms_cuda():
            x.grad = w.grad = None
            y = rms_norm_silu(x, w, force_reference=False)
            y.sum().backward()

        cuda_ms = _time_fn(_run_rms_cuda)
        speedup = ref_ms / max(cuda_ms, 1e-6)
    else:
        cuda_ms = ref_ms
        speedup = 1.0
    results["fused_ops"]["rms_norm_silu"] = {
        "ref_ms": ref_ms,
        "cuda_ms": cuda_ms,
        "speedup": speedup,
    }
    if verbose:
        print(
            f"[bench] fused/rms_norm_silu        ref={ref_ms:7.2f}ms "
            f"cuda={cuda_ms:6.2f}ms speedup={speedup:5.2f}x"
        )

    return results
