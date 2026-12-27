"""Pure PyTorch reference and explicit analytical backward implementations for
Genesis-Evo alien vector recurrence, matrix memory, and fused RMSNorm+SiLU operators.

All mathematical formulas mirror `cuda_src/alien_math.cuh` and the T4 CUDA kernels
bit-for-bit so double-precision `torch.autograd.gradcheck` and CUDA-vs-reference
verification test identical semantics.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

VEC_RECURRENCE_MODES: Tuple[str, ...] = (
    "signed_mingru",
    "complex_oscillator",
    "nonlinear_coupled",
    "second_order_oscillator",
    "bounded_rational",
)
VEC_RECURRENCE_MODE_TO_ID: Dict[str, int] = {
    mode: idx for idx, mode in enumerate(VEC_RECURRENCE_MODES)
}

MATRIX_MEMORY_MODES: Tuple[str, ...] = (
    "householder_delta",
    "nonlinear_delta_tanh",
    "oja_hebbian",
    "rotational_delta",
    "gated_outer_forget",
)
MATRIX_MEMORY_MODE_TO_ID: Dict[str, int] = {
    mode: idx for idx, mode in enumerate(MATRIX_MEMORY_MODES)
}


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _smooth_softplus(x: torch.Tensor) -> torch.Tensor:
    """Overflow-free smooth log(1 + exp(x)) with exact sigmoid derivative everywhere."""
    return torch.logaddexp(torch.zeros_like(x), x)


def l2_normalize_smooth(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Smooth unit L2 normalization x / sqrt(||x||_2^2 + eps) computed in FP32/FP64."""
    orig_dtype = x.dtype
    acc = _acc_dtype(orig_dtype)
    xf = x.to(acc)
    out = xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)
    return out.to(orig_dtype)


def clamp_matrix_memory_gates(
    lam: torch.Tensor, beta: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Defensively clamp decay lam in [1e-5, 0.9995] and write rate beta in [0.0, 2.0]."""
    return lam.clamp(1e-5, 0.9995), beta.clamp(0.0, 2.0)


def _validate_vec_mode(mode: str) -> int:
    if mode not in VEC_RECURRENCE_MODE_TO_ID:
        raise ValueError(
            f"Unknown vec_recurrence mode {mode!r}; expected one of {VEC_RECURRENCE_MODES}"
        )
    return VEC_RECURRENCE_MODE_TO_ID[mode]


def _validate_mat_mode(mode: str) -> int:
    if mode not in MATRIX_MEMORY_MODE_TO_ID:
        raise ValueError(
            f"Unknown matrix_memory mode {mode!r}; expected one of {MATRIX_MEMORY_MODES}"
        )
    return MATRIX_MEMORY_MODE_TO_ID[mode]


# ---------------------------------------------------------------------------
# 1. Pure PyTorch Autograd Reference: Vector Recurrence
# ---------------------------------------------------------------------------


def alien_vec_recurrence_step_ref(
    u_t: torch.Tensor,
    p1_t: torch.Tensor,
    p2_t: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-step streaming vector recurrence.

    Args:
        u_t, p1_t, p2_t: Tensors of shape [B, D].
        mode: One of VEC_RECURRENCE_MODES.
        state: Optional state tensor of shape [B, 2, D] (slot 0 = h, slot 1 = v).

    Returns:
        (y_t: [B, D], next_state: [B, 2, D]).
    """
    _validate_vec_mode(mode)
    if u_t.ndim != 2 or p1_t.shape != u_t.shape or p2_t.shape != u_t.shape:
        raise ValueError("u_t, p1_t, p2_t must have identical shape [B, D]")

    B, D = u_t.shape
    out_dtype = u_t.dtype
    acc = _acc_dtype(out_dtype)

    if state is None:
        h_prev = torch.zeros((B, D), device=u_t.device, dtype=acc)
        v_prev = torch.zeros((B, D), device=u_t.device, dtype=acc)
    else:
        if state.shape != (B, 2, D):
            raise ValueError(f"Expected state shape {(B, 2, D)}, got {tuple(state.shape)}")
        h_prev = state[:, 0, :].to(acc)
        v_prev = state[:, 1, :].to(acc)

    u_f = u_t.to(acc)
    p1_f = p1_t.to(acc)
    p2_f = p2_t.to(acc)
    v_next = v_prev

    if mode == "signed_mingru":
        a = torch.tanh(p1_f)
        abs_a = torch.sqrt(a * a + 1e-8)
        h_next = a * h_prev + (1.0 - abs_a) * u_f
    elif mode == "complex_oscillator":
        if D % 2 != 0:
            raise ValueError(f"complex_oscillator requires even D, got {D}")
        lam = 0.05 + 0.9495 * torch.sigmoid(p1_f[:, 0::2])
        theta = math.pi * torch.tanh(p2_f[:, 0::2])
        c = torch.cos(theta)
        s = torch.sin(theta)
        hr_prev = h_prev[:, 0::2]
        hi_prev = h_prev[:, 1::2]
        rr = c * hr_prev - s * hi_prev
        ri = s * hr_prev + c * hi_prev
        one_m_lam = 1.0 - lam
        hr_next = lam * rr + one_m_lam * u_f[:, 0::2]
        hi_next = lam * ri + one_m_lam * u_f[:, 1::2]
        h_next = torch.stack((hr_next, hi_next), dim=-1).reshape(B, D)
    elif mode == "nonlinear_coupled":
        alpha = 0.99 * torch.tanh(p1_f)
        beta = 0.99 * torch.tanh(p2_f)
        h_next = torch.tanh(alpha * h_prev + beta * (h_prev * u_f) + u_f)
    elif mode == "second_order_oscillator":
        mu = 0.95 * torch.sigmoid(p1_f)
        omega = 0.8 * torch.sigmoid(p2_f)
        v_next = torch.tanh(mu * v_prev - (omega * omega) * h_prev + 0.5 * u_f)
        h_next = 0.96 * h_prev + 0.5 * v_next
    elif mode == "bounded_rational":
        a = 0.99 * torch.tanh(p1_f)
        b = _smooth_softplus(p2_f) + 0.1
        r = torch.sqrt(h_prev * h_prev + 1e-6)
        h_next = (a * h_prev + u_f) / (1.0 + b * r)
    else:
        raise AssertionError(f"Unhandled mode: {mode}")

    next_state = torch.stack((h_next, v_next), dim=1)
    return h_next.to(out_dtype), next_state


def alien_vec_recurrence_ref(
    u: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sequence pure-PyTorch autograd reference for alien_vec_recurrence.

    Args:
        u, p1, p2: Tensors of shape [B, T, D].
        mode: One of VEC_RECURRENCE_MODES.
        state: Optional initial state of shape [B, 2, D].

    Returns:
        (y: [B, T, D], final_state: [B, 2, D]).
    """
    _validate_vec_mode(mode)
    if u.ndim != 3 or p1.shape != u.shape or p2.shape != u.shape:
        raise ValueError("u, p1, p2 must have identical shape [B, T, D]")

    B, T, D = u.shape
    if mode == "complex_oscillator" and D % 2 != 0:
        raise ValueError(f"complex_oscillator requires even D, got {D}")

    out_dtype = u.dtype
    acc = _acc_dtype(out_dtype)

    if state is None:
        h = torch.zeros((B, D), device=u.device, dtype=acc)
        v = torch.zeros((B, D), device=u.device, dtype=acc)
    else:
        if state.shape != (B, 2, D):
            raise ValueError(f"Expected state shape {(B, 2, D)}, got {tuple(state.shape)}")
        h = state[:, 0, :].to(acc)
        v = state[:, 1, :].to(acc)

    if T == 0:
        y_empty = torch.empty((B, 0, D), device=u.device, dtype=out_dtype)
        return y_empty, torch.stack((h, v), dim=1)

    u_f = u.to(acc)
    p1_f = p1.to(acc)
    p2_f = p2.to(acc)
    ys = []

    if mode == "signed_mingru":
        a_all = torch.tanh(p1_f)
        one_m_abs_all = 1.0 - torch.sqrt(a_all * a_all + 1e-8)
        for t in range(T):
            h = a_all[:, t, :] * h + one_m_abs_all[:, t, :] * u_f[:, t, :]
            ys.append(h)
    elif mode == "complex_oscillator":
        lam_all = 0.05 + 0.9495 * torch.sigmoid(p1_f[:, :, 0::2])
        theta_all = math.pi * torch.tanh(p2_f[:, :, 0::2])
        c_all = torch.cos(theta_all)
        s_all = torch.sin(theta_all)
        one_m_lam_all = 1.0 - lam_all
        ur_all = u_f[:, :, 0::2]
        ui_all = u_f[:, :, 1::2]
        hr = h[:, 0::2]
        hi = h[:, 1::2]
        for t in range(T):
            c = c_all[:, t, :]
            s = s_all[:, t, :]
            lam = lam_all[:, t, :]
            oml = one_m_lam_all[:, t, :]
            rr = c * hr - s * hi
            ri = s * hr + c * hi
            hr = lam * rr + oml * ur_all[:, t, :]
            hi = lam * ri + oml * ui_all[:, t, :]
            ys.append(torch.stack((hr, hi), dim=-1).reshape(B, D))
        h = ys[-1]
    elif mode == "nonlinear_coupled":
        alpha_all = 0.99 * torch.tanh(p1_f)
        beta_all = 0.99 * torch.tanh(p2_f)
        for t in range(T):
            ut = u_f[:, t, :]
            h = torch.tanh(alpha_all[:, t, :] * h + beta_all[:, t, :] * (h * ut) + ut)
            ys.append(h)
    elif mode == "second_order_oscillator":
        mu_all = 0.95 * torch.sigmoid(p1_f)
        omega = 0.8 * torch.sigmoid(p2_f)
        omega_sq_all = omega * omega
        for t in range(T):
            v = torch.tanh(
                mu_all[:, t, :] * v - omega_sq_all[:, t, :] * h + 0.5 * u_f[:, t, :]
            )
            h = 0.96 * h + 0.5 * v
            ys.append(h)
    elif mode == "bounded_rational":
        a_all = 0.99 * torch.tanh(p1_f)
        b_all = _smooth_softplus(p2_f) + 0.1
        for t in range(T):
            r = torch.sqrt(h * h + 1e-6)
            h = (a_all[:, t, :] * h + u_f[:, t, :]) / (1.0 + b_all[:, t, :] * r)
            ys.append(h)
    else:
        raise AssertionError(f"Unhandled mode: {mode}")

    y = torch.stack(ys, dim=1).to(out_dtype)
    final_state = torch.stack((h, v), dim=1)
    return y, final_state


# ---------------------------------------------------------------------------
# 2. Pure PyTorch Autograd Reference: Matrix Memory
# ---------------------------------------------------------------------------


def _rot2d_apply(x: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
    """Apply 2D paired Givens rotation with theta_m = pi * tanh(aux[..., 2m])."""
    theta = math.pi * torch.tanh(aux[..., 0::2])
    c = torch.cos(theta)
    s = torch.sin(theta)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y0 = c * x0 - s * x1
    y1 = s * x0 + c * x1
    return torch.stack((y0, y1), dim=-1).reshape_as(x)


def _alien_matrix_memory_step_core_ref(
    q_hat: torch.Tensor,
    k_hat: torch.Tensor,
    v_t: torch.Tensor,
    lam_t: torch.Tensor,
    beta_t: torch.Tensor,
    aux_t: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-step matrix memory core operating on unit q_hat, k_hat and clamped lam, beta."""
    _validate_mat_mode(mode)
    B, H, d_h = q_hat.shape
    if mode == "rotational_delta" and d_h % 2 != 0:
        raise ValueError(f"rotational_delta requires even d_h, got {d_h}")

    out_dtype = q_hat.dtype
    acc = _acc_dtype(out_dtype)

    if state is None:
        S = torch.zeros((B, H, d_h, d_h), device=q_hat.device, dtype=acc)
    else:
        if state.shape != (B, H, d_h, d_h):
            raise ValueError(f"Expected state shape {(B, H, d_h, d_h)}, got {tuple(state.shape)}")
        S = state.to(acc)

    qf = q_hat.to(acc)
    kf = k_hat.to(acc)
    vf = v_t.to(acc)
    auxf = aux_t.to(acc)
    lamf = lam_t.to(acc)
    betaf = beta_t.to(acc)
    if lamf.ndim == 3 and lamf.shape[-1] == 1:
        lamf = lamf.squeeze(-1)
    if betaf.ndim == 3 and betaf.shape[-1] == 1:
        betaf = betaf.squeeze(-1)

    if mode == "rotational_delta":
        kf = _rot2d_apply(kf, auxf)
        qf = _rot2d_apply(qf, auxf)

    lam_mat = lamf.unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
    beta_vec = betaf.unsqueeze(-1)  # [B, H, 1]

    if mode == "gated_outer_forget":
        g_row = 0.05 + 0.945 * torch.sigmoid(auxf)  # [B, H, d_h]
        decay = lam_mat * g_row.unsqueeze(-1)  # [B, H, d_h, 1]
        delta = beta_vec * vf
        S_new = decay * S + delta.unsqueeze(-1) * kf.unsqueeze(-2)
    else:
        sk = torch.einsum("bhij,bhj->bhi", S, kf)
        if mode in ("householder_delta", "rotational_delta"):
            delta = beta_vec * (vf - lamf.unsqueeze(-1) * sk)
        elif mode == "nonlinear_delta_tanh":
            delta = beta_vec * (vf - torch.tanh(sk))
        elif mode == "oja_hebbian":
            tk = torch.tanh(sk)
            alpha = 0.5 * torch.sigmoid(auxf)
            delta = beta_vec * (vf - alpha * (tk * vf))
        else:
            raise AssertionError(f"Unhandled mode: {mode}")
        S_new = lam_mat * S + delta.unsqueeze(-1) * kf.unsqueeze(-2)

    y_t = torch.einsum("bhij,bhj->bhi", S_new, qf)
    return y_t.to(out_dtype), S_new


def _alien_matrix_memory_core_ref(
    q_hat: torch.Tensor,
    k_hat: torch.Tensor,
    v: torch.Tensor,
    lam: torch.Tensor,
    beta: torch.Tensor,
    aux: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sequence matrix memory core operating on unit q_hat, k_hat and clamped lam, beta."""
    _validate_mat_mode(mode)
    B, T, H, d_h = q_hat.shape
    if mode == "rotational_delta" and d_h % 2 != 0:
        raise ValueError(f"rotational_delta requires even d_h, got {d_h}")

    out_dtype = q_hat.dtype
    acc = _acc_dtype(out_dtype)

    if state is None:
        S = torch.zeros((B, H, d_h, d_h), device=q_hat.device, dtype=acc)
    else:
        if state.shape != (B, H, d_h, d_h):
            raise ValueError(f"Expected state shape {(B, H, d_h, d_h)}, got {tuple(state.shape)}")
        S = state.to(acc)

    if T == 0:
        return torch.empty((B, 0, H, d_h), device=q_hat.device, dtype=out_dtype), S

    qf = q_hat.to(acc)
    kf = k_hat.to(acc)
    vf = v.to(acc)
    auxf = aux.to(acc)
    lamf = lam.to(acc)
    betaf = beta.to(acc)

    if mode == "rotational_delta":
        kf = _rot2d_apply(kf, auxf)
        qf = _rot2d_apply(qf, auxf)

    ys = []
    if mode == "gated_outer_forget":
        g_row_all = 0.05 + 0.945 * torch.sigmoid(auxf)
        for t in range(T):
            lt = lamf[:, t, :].unsqueeze(-1).unsqueeze(-1)
            bt = betaf[:, t, :].unsqueeze(-1)
            decay = lt * g_row_all[:, t, :, :].unsqueeze(-1)
            delta = bt * vf[:, t, :, :]
            S = decay * S + delta.unsqueeze(-1) * kf[:, t, :, :].unsqueeze(-2)
            ys.append(torch.einsum("bhij,bhj->bhi", S, qf[:, t, :, :]))
    else:
        alpha_all = 0.5 * torch.sigmoid(auxf) if mode == "oja_hebbian" else None
        for t in range(T):
            kt = kf[:, t, :, :]
            vt = vf[:, t, :, :]
            lt_sc = lamf[:, t, :]
            bt_vec = betaf[:, t, :].unsqueeze(-1)
            sk = torch.einsum("bhij,bhj->bhi", S, kt)
            if mode in ("householder_delta", "rotational_delta"):
                delta = bt_vec * (vt - lt_sc.unsqueeze(-1) * sk)
            elif mode == "nonlinear_delta_tanh":
                delta = bt_vec * (vt - torch.tanh(sk))
            else:  # oja_hebbian
                tk = torch.tanh(sk)
                delta = bt_vec * (vt - alpha_all[:, t, :, :] * (tk * vt))
            S = lt_sc.unsqueeze(-1).unsqueeze(-1) * S + delta.unsqueeze(-1) * kt.unsqueeze(-2)
            ys.append(torch.einsum("bhij,bhj->bhi", S, qf[:, t, :, :]))

    return torch.stack(ys, dim=1).to(out_dtype), S


def alien_matrix_memory_step_ref(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    lam_t: torch.Tensor,
    beta_t: torch.Tensor,
    aux_t: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-step streaming matrix memory reference (with L2 norm and defensive clamping)."""
    if q_t.ndim != 3 or k_t.shape != q_t.shape or v_t.shape != q_t.shape or aux_t.shape != q_t.shape:
        raise ValueError("q_t, k_t, v_t, aux_t must have identical shape [B, H, d_h]")
    q_hat = l2_normalize_smooth(q_t, eps=1e-6)
    k_hat = l2_normalize_smooth(k_t, eps=1e-6)
    lam_c, beta_c = clamp_matrix_memory_gates(lam_t, beta_t)
    return _alien_matrix_memory_step_core_ref(q_hat, k_hat, v_t, lam_c, beta_c, aux_t, mode, state)


def alien_matrix_memory_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lam: torch.Tensor,
    beta: torch.Tensor,
    aux: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sequence pure-PyTorch autograd reference for alien_matrix_memory."""
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape or aux.shape != q.shape:
        raise ValueError("q, k, v, aux must have identical shape [B, T, H, d_h]")
    B, T, H, _ = q.shape
    if lam.shape != (B, T, H) or beta.shape != (B, T, H):
        raise ValueError(f"lam and beta must have shape {(B, T, H)}")
    q_hat = l2_normalize_smooth(q, eps=1e-6)
    k_hat = l2_normalize_smooth(k, eps=1e-6)
    lam_c, beta_c = clamp_matrix_memory_gates(lam, beta)
    return _alien_matrix_memory_core_ref(q_hat, k_hat, v, lam_c, beta_c, aux, mode, state)


# ---------------------------------------------------------------------------
# 3. Pure PyTorch Autograd Reference: Fused RMSNorm + SiLU
# ---------------------------------------------------------------------------


def rms_norm_silu_ref(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference fused RMSNorm + SiLU computed in FP32/FP64 and cast to x.dtype."""
    orig_dtype = x.dtype
    acc = _acc_dtype(orig_dtype)
    xf = x.to(acc)
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    u = xf * inv_rms
    z = u * weight.to(acc) if weight is not None else u
    return F.silu(z).to(orig_dtype)


# ---------------------------------------------------------------------------
# 4. Explicit Analytical Backward Autograd Functions (mirrors CUDA .cu backward)
# ---------------------------------------------------------------------------


class _AlienVecRecurrenceAnalyticalFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        u: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        state: Optional[torch.Tensor],
        mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = u.shape
        out_dtype = u.dtype
        acc = _acc_dtype(out_dtype)

        has_state = state is not None
        if has_state:
            state_acc = state.to(acc)
            h = state_acc[:, 0, :].clone()
            v = state_acc[:, 1, :].clone()
        else:
            state_acc = torch.empty(0, device=u.device, dtype=acc)
            h = torch.zeros((B, D), device=u.device, dtype=acc)
            v = torch.zeros((B, D), device=u.device, dtype=acc)

        u_f = u.to(acc)
        p1_f = p1.to(acc)
        p2_f = p2.to(acc)

        h_cache = torch.empty((B, T, D), device=u.device, dtype=acc)
        v_cache = (
            torch.empty((B, T, D), device=u.device, dtype=acc)
            if mode == "second_order_oscillator"
            else torch.empty(0, device=u.device, dtype=acc)
        )

        for t in range(T):
            ut = u_f[:, t, :]
            p1t = p1_f[:, t, :]
            p2t = p2_f[:, t, :]
            if mode == "signed_mingru":
                a = torch.tanh(p1t)
                abs_a = torch.sqrt(a * a + 1e-8)
                h = a * h + (1.0 - abs_a) * ut
            elif mode == "complex_oscillator":
                lam = 0.05 + 0.9495 * torch.sigmoid(p1t[:, 0::2])
                theta = math.pi * torch.tanh(p2t[:, 0::2])
                c = torch.cos(theta)
                s = torch.sin(theta)
                hr_p = h[:, 0::2]
                hi_p = h[:, 1::2]
                rr = c * hr_p - s * hi_p
                ri = s * hr_p + c * hi_p
                hr = lam * rr + (1.0 - lam) * ut[:, 0::2]
                hi = lam * ri + (1.0 - lam) * ut[:, 1::2]
                h = torch.stack((hr, hi), dim=-1).reshape(B, D)
            elif mode == "nonlinear_coupled":
                alpha = 0.99 * torch.tanh(p1t)
                beta = 0.99 * torch.tanh(p2t)
                h = torch.tanh(alpha * h + beta * (h * ut) + ut)
            elif mode == "second_order_oscillator":
                mu = 0.95 * torch.sigmoid(p1t)
                omega = 0.8 * torch.sigmoid(p2t)
                v = torch.tanh(mu * v - (omega * omega) * h + 0.5 * ut)
                h = 0.96 * h + 0.5 * v
                v_cache[:, t, :] = v
            elif mode == "bounded_rational":
                a = 0.99 * torch.tanh(p1t)
                b = _smooth_softplus(p2t) + 0.1
                r = torch.sqrt(h * h + 1e-6)
                h = (a * h + ut) / (1.0 + b * r)
            h_cache[:, t, :] = h

        final_state = torch.stack((h, v), dim=1)
        ctx.mode = mode
        ctx.has_state = has_state
        ctx.orig_state_dtype = state.dtype if has_state else acc
        ctx.save_for_backward(u, p1, p2, state_acc, h_cache, v_cache)
        return h_cache.to(out_dtype), final_state

    @staticmethod
    def backward(ctx, grad_y: Optional[torch.Tensor], grad_final_state: Optional[torch.Tensor]):
        u, p1, p2, state_acc, h_cache, v_cache = ctx.saved_tensors
        mode = ctx.mode
        B, T, D = u.shape
        out_dtype = u.dtype
        acc = _acc_dtype(out_dtype)

        gy_f = (
            torch.zeros((B, T, D), device=u.device, dtype=acc)
            if grad_y is None
            else grad_y.to(acc)
        )
        if grad_final_state is None:
            g_h_next = torch.zeros((B, D), device=u.device, dtype=acc)
            g_v_next = torch.zeros((B, D), device=u.device, dtype=acc)
        else:
            gf = grad_final_state.to(acc)
            g_h_next = gf[:, 0, :].clone()
            g_v_next = gf[:, 1, :].clone()

        h_init = state_acc[:, 0, :] if ctx.has_state else torch.zeros((B, D), device=u.device, dtype=acc)
        v_init = state_acc[:, 1, :] if ctx.has_state else torch.zeros((B, D), device=u.device, dtype=acc)

        u_f = u.to(acc)
        p1_f = p1.to(acc)
        p2_f = p2.to(acc)
        grad_u = torch.empty((B, T, D), device=u.device, dtype=acc)
        grad_p1 = torch.zeros((B, T, D), device=u.device, dtype=acc)
        grad_p2 = torch.zeros((B, T, D), device=u.device, dtype=acc)

        for t in range(T - 1, -1, -1):
            ut = u_f[:, t, :]
            p1t = p1_f[:, t, :]
            p2t = p2_f[:, t, :]
            h_prev = h_cache[:, t - 1, :] if t > 0 else h_init
            g_h = gy_f[:, t, :] + g_h_next

            if mode == "signed_mingru":
                a = torch.tanh(p1t)
                abs_a = torch.sqrt(a * a + 1e-8)
                g_h_next = g_h * a
                grad_u[:, t, :] = g_h * (1.0 - abs_a)
                grad_p1[:, t, :] = g_h * (h_prev - ut * (a / abs_a)) * (1.0 - a * a)
            elif mode == "complex_oscillator":
                s1 = torch.sigmoid(p1t[:, 0::2])
                lam = 0.05 + 0.9495 * s1
                t2 = torch.tanh(p2t[:, 0::2])
                theta = math.pi * t2
                c = torch.cos(theta)
                s = torch.sin(theta)
                hr_p = h_prev[:, 0::2]
                hi_p = h_prev[:, 1::2]
                rr = c * hr_p - s * hi_p
                ri = s * hr_p + c * hi_p
                g_hr = g_h[:, 0::2]
                g_hi = g_h[:, 1::2]
                ur = ut[:, 0::2]
                ui = ut[:, 1::2]

                one_m_lam = 1.0 - lam
                grad_u[:, t, 0::2] = one_m_lam * g_hr
                grad_u[:, t, 1::2] = one_m_lam * g_hi

                g_rr = lam * g_hr
                g_ri = lam * g_hi
                g_hr_p = c * g_rr + s * g_ri
                g_hi_p = -s * g_rr + c * g_ri
                g_h_next = torch.stack((g_hr_p, g_hi_p), dim=-1).reshape(B, D)

                g_lam = g_hr * (rr - ur) + g_hi * (ri - ui)
                grad_p1[:, t, 0::2] = g_lam * 0.9495 * s1 * (1.0 - s1)
                g_theta = -g_rr * ri + g_ri * rr
                grad_p2[:, t, 0::2] = g_theta * math.pi * (1.0 - t2 * t2)
            elif mode == "nonlinear_coupled":
                t1 = torch.tanh(p1t)
                t2 = torch.tanh(p2t)
                alpha = 0.99 * t1
                beta = 0.99 * t2
                h_curr = h_cache[:, t, :]
                g_z = g_h * (1.0 - h_curr * h_curr)
                g_h_next = g_z * (alpha + beta * ut)
                grad_u[:, t, :] = g_z * (1.0 + beta * h_prev)
                grad_p1[:, t, :] = g_z * h_prev * 0.99 * (1.0 - t1 * t1)
                grad_p2[:, t, :] = g_z * (h_prev * ut) * 0.99 * (1.0 - t2 * t2)
            elif mode == "second_order_oscillator":
                s1 = torch.sigmoid(p1t)
                s2 = torch.sigmoid(p2t)
                mu = 0.95 * s1
                omega = 0.8 * s2
                v_prev = v_cache[:, t - 1, :] if t > 0 else v_init
                v_curr = v_cache[:, t, :]
                g_v_tot = g_v_next + 0.5 * g_h
                g_zv = g_v_tot * (1.0 - v_curr * v_curr)
                g_v_next = g_zv * mu
                g_h_next = 0.96 * g_h - g_zv * (omega * omega)
                grad_u[:, t, :] = 0.5 * g_zv
                grad_p1[:, t, :] = g_zv * v_prev * 0.95 * s1 * (1.0 - s1)
                grad_p2[:, t, :] = -g_zv * h_prev * (2.0 * omega) * 0.8 * s2 * (1.0 - s2)
            elif mode == "bounded_rational":
                t1 = torch.tanh(p1t)
                a = 0.99 * t1
                b = _smooth_softplus(p2t) + 0.1
                r = torch.sqrt(h_prev * h_prev + 1e-6)
                den = 1.0 + b * r
                h_curr = (a * h_prev + ut) / den
                g_num = g_h / den
                g_den = -g_num * h_curr
                grad_u[:, t, :] = g_num
                grad_p1[:, t, :] = g_num * h_prev * 0.99 * (1.0 - t1 * t1)
                grad_p2[:, t, :] = g_den * r * torch.sigmoid(p2t)
                g_h_next = g_num * a + g_den * b * (h_prev / r)

        grad_state = (
            torch.stack((g_h_next, g_v_next), dim=1).to(ctx.orig_state_dtype)
            if ctx.has_state
            else None
        )
        return (
            grad_u.to(out_dtype),
            grad_p1.to(out_dtype),
            grad_p2.to(out_dtype),
            grad_state,
            None,
        )


def alien_vec_recurrence_analytical(
    u: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vector recurrence using the exact analytical backward equations (for gradcheck)."""
    _validate_vec_mode(mode)
    if mode == "complex_oscillator" and u.shape[-1] % 2 != 0:
        raise ValueError(f"complex_oscillator requires even D, got {u.shape[-1]}")
    return _AlienVecRecurrenceAnalyticalFn.apply(u, p1, p2, state, mode)


def _rot2d_bwd(
    y_rot: torch.Tensor,
    aux: torch.Tensor,
    g_y_rot: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact backward of 2D paired rotation; returns (g_x, g_theta_pairs)."""
    theta = math.pi * torch.tanh(aux[..., 0::2])
    c = torch.cos(theta)
    s = torch.sin(theta)
    gy0 = g_y_rot[..., 0::2]
    gy1 = g_y_rot[..., 1::2]
    y0 = y_rot[..., 0::2]
    y1 = y_rot[..., 1::2]
    gx0 = c * gy0 + s * gy1
    gx1 = -s * gy0 + c * gy1
    g_x = torch.stack((gx0, gx1), dim=-1).reshape_as(y_rot)
    g_theta = -gy0 * y1 + gy1 * y0
    return g_x, g_theta


def _mat_step_update_only(
    S: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    lt: torch.Tensor,
    bt: torch.Tensor,
    auxt: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Single matrix state transition matching CUDA forward and chunk replay."""
    if mode == "rotational_delta":
        kt = _rot2d_apply(kt, auxt)
    if mode == "gated_outer_forget":
        g_row = 0.05 + 0.945 * torch.sigmoid(auxt)
        decay = lt.unsqueeze(-1).unsqueeze(-1) * g_row.unsqueeze(-1)
        delta = bt.unsqueeze(-1) * vt
        return decay * S + delta.unsqueeze(-1) * kt.unsqueeze(-2)
    sk = torch.einsum("bhij,bhj->bhi", S, kt)
    if mode in ("householder_delta", "rotational_delta"):
        delta = bt.unsqueeze(-1) * (vt - lt.unsqueeze(-1) * sk)
    elif mode == "nonlinear_delta_tanh":
        delta = bt.unsqueeze(-1) * (vt - torch.tanh(sk))
    else:  # oja_hebbian
        tk = torch.tanh(sk)
        alpha = 0.5 * torch.sigmoid(auxt)
        delta = bt.unsqueeze(-1) * (vt - alpha * (tk * vt))
    return lt.unsqueeze(-1).unsqueeze(-1) * S + delta.unsqueeze(-1) * kt.unsqueeze(-2)


class _AlienMatrixMemoryAnalyticalFn(torch.autograd.Function):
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
        mode: str,
        chunk_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, d_h = q_hat.shape
        out_dtype = q_hat.dtype
        acc = _acc_dtype(out_dtype)

        has_state = state is not None
        if has_state:
            S = state.to(acc).clone()
        else:
            S = torch.zeros((B, H, d_h, d_h), device=q_hat.device, dtype=acc)

        qf = q_hat.to(acc)
        kf = k_hat.to(acc)
        vf = v.to(acc)
        lamf = lam.to(acc)
        betaf = beta.to(acc)
        auxf = aux.to(acc)

        num_chunks = (T + chunk_size - 1) // chunk_size if T > 0 else 0
        ckpts = torch.empty((num_chunks, B, H, d_h, d_h), device=q_hat.device, dtype=acc)
        y = torch.empty((B, T, H, d_h), device=q_hat.device, dtype=acc)

        for t in range(T):
            if t % chunk_size == 0:
                ckpts[t // chunk_size].copy_(S)
            S = _mat_step_update_only(
                S, kf[:, t], vf[:, t], lamf[:, t], betaf[:, t], auxf[:, t], mode
            )
            qt = _rot2d_apply(qf[:, t], auxf[:, t]) if mode == "rotational_delta" else qf[:, t]
            y[:, t] = torch.einsum("bhij,bhj->bhi", S, qt)

        ctx.mode = mode
        ctx.chunk_size = chunk_size
        ctx.has_state = has_state
        ctx.orig_state_dtype = state.dtype if has_state else acc
        ctx.orig_lam_dtype = lam.dtype
        ctx.orig_beta_dtype = beta.dtype
        ctx.save_for_backward(q_hat, k_hat, v, lam, beta, aux, ckpts)
        return y.to(out_dtype), S

    @staticmethod
    def backward(ctx, grad_y: Optional[torch.Tensor], grad_final_S: Optional[torch.Tensor]):
        q_hat, k_hat, v, lam, beta, aux, ckpts = ctx.saved_tensors
        mode = ctx.mode
        chunk_size = ctx.chunk_size
        B, T, H, d_h = q_hat.shape
        out_dtype = q_hat.dtype
        acc = _acc_dtype(out_dtype)

        qf = q_hat.to(acc)
        kf = k_hat.to(acc)
        vf = v.to(acc)
        lamf = lam.to(acc)
        betaf = beta.to(acc)
        auxf = aux.to(acc)
        gyf = (
            torch.zeros((B, T, H, d_h), device=q_hat.device, dtype=acc)
            if grad_y is None
            else grad_y.to(acc)
        )
        G = (
            torch.zeros((B, H, d_h, d_h), device=q_hat.device, dtype=acc)
            if grad_final_S is None
            else grad_final_S.to(acc).clone()
        )

        grad_q = torch.empty_like(qf)
        grad_k = torch.empty_like(kf)
        grad_v = torch.empty_like(vf)
        grad_lam = torch.empty_like(lamf)
        grad_beta = torch.empty_like(betaf)
        grad_aux = torch.zeros_like(auxf)

        num_chunks = (T + chunk_size - 1) // chunk_size if T > 0 else 0
        for chunk in range(num_chunks - 1, -1, -1):
            t_start = chunk * chunk_size
            t_end = min(T, t_start + chunk_size)

            # Mini-forward replay mirroring alien_matrix_memory.cu.
            S = ckpts[chunk].clone()
            s_prev_list = []
            for t in range(t_start, t_end):
                s_prev_list.append(S.clone())
                S = _mat_step_update_only(
                    S, kf[:, t], vf[:, t], lamf[:, t], betaf[:, t], auxf[:, t], mode
                )

            # Mini-backward sweep: S currently holds S_{t_end - 1}.
            for t in range(t_end - 1, t_start - 1, -1):
                qt = qf[:, t]
                kt = kf[:, t]
                vt = vf[:, t]
                lt = lamf[:, t]
                bt = betaf[:, t]
                auxt = auxf[:, t]
                gyt = gyf[:, t]

                if mode == "rotational_delta":
                    q_eff = _rot2d_apply(qt, auxt)
                    k_eff = _rot2d_apply(kt, auxt)
                else:
                    q_eff = qt
                    k_eff = kt

                # Step A (with S = S_new)
                g_q_eff = torch.einsum("bhij,bhi->bhj", S, gyt)
                G = G + gyt.unsqueeze(-1) * q_eff.unsqueeze(-2)

                # Swap S <- S_prev
                S = s_prev_list[t - t_start]

                # Step B (with S = S_prev)
                g_delta = torch.einsum("bhij,bhj->bhi", G, k_eff)
                row_dot = (G * S).sum(dim=-1)  # [B, H, d_h]
                bt_vec = bt.unsqueeze(-1)
                lt_vec = lt.unsqueeze(-1)

                if mode == "gated_outer_forget":
                    s_a = torch.sigmoid(auxt)
                    g_row = 0.05 + 0.945 * s_a
                    decay = lt_vec * g_row  # [B, H, d_h]
                    delta = bt_vec * vt
                    g_z = torch.zeros_like(vt)
                    grad_v[:, t] = bt_vec * g_delta
                    grad_aux[:, t] = lt_vec * row_dot * 0.945 * s_a * (1.0 - s_a)
                    grad_beta[:, t] = (g_delta * vt).sum(dim=-1)
                    grad_lam[:, t] = (g_row * row_dot).sum(dim=-1)
                else:
                    sk = torch.einsum("bhij,bhj->bhi", S, k_eff)
                    decay = lt_vec.expand_as(vt)
                    if mode in ("householder_delta", "rotational_delta"):
                        diff = vt - lt_vec * sk
                        delta = bt_vec * diff
                        g_z = -bt_vec * lt_vec * g_delta
                        grad_v[:, t] = bt_vec * g_delta
                        grad_beta[:, t] = (g_delta * diff).sum(dim=-1)
                        grad_lam[:, t] = (row_dot - bt_vec * g_delta * sk).sum(dim=-1)
                    elif mode == "nonlinear_delta_tanh":
                        vp = torch.tanh(sk)
                        diff = vt - vp
                        delta = bt_vec * diff
                        g_z = -bt_vec * g_delta * (1.0 - vp * vp)
                        grad_v[:, t] = bt_vec * g_delta
                        grad_beta[:, t] = (g_delta * diff).sum(dim=-1)
                        grad_lam[:, t] = row_dot.sum(dim=-1)
                    else:  # oja_hebbian
                        tk = torch.tanh(sk)
                        s_a = torch.sigmoid(auxt)
                        alpha = 0.5 * s_a
                        w = vt * (1.0 - alpha * tk)
                        delta = bt_vec * w
                        g_z = -bt_vec * alpha * vt * (1.0 - tk * tk) * g_delta
                        grad_v[:, t] = bt_vec * g_delta * (1.0 - alpha * tk)
                        grad_aux[:, t] = (
                            -bt_vec * g_delta * tk * vt * 0.5 * s_a * (1.0 - s_a)
                        )
                        grad_beta[:, t] = (g_delta * w).sum(dim=-1)
                        grad_lam[:, t] = row_dot.sum(dim=-1)

                g_k_eff = torch.einsum("bhij,bhi->bhj", G, delta) + torch.einsum(
                    "bhij,bhi->bhj", S, g_z
                )

                if mode == "rotational_delta":
                    gq_t, gth_q = _rot2d_bwd(q_eff, auxt, g_q_eff)
                    gk_t, gth_k = _rot2d_bwd(k_eff, auxt, g_k_eff)
                    grad_q[:, t] = gq_t
                    grad_k[:, t] = gk_t
                    tm = torch.tanh(auxt[..., 0::2])
                    grad_aux[:, t, :, 0::2] = (gth_q + gth_k) * math.pi * (1.0 - tm * tm)
                    grad_aux[:, t, :, 1::2] = 0.0
                else:
                    grad_q[:, t] = g_q_eff
                    grad_k[:, t] = g_k_eff

                G = decay.unsqueeze(-1) * G + g_z.unsqueeze(-1) * k_eff.unsqueeze(-2)

        grad_state = G.to(ctx.orig_state_dtype) if ctx.has_state else None
        return (
            grad_q.to(out_dtype),
            grad_k.to(out_dtype),
            grad_v.to(out_dtype),
            grad_lam.to(ctx.orig_lam_dtype),
            grad_beta.to(ctx.orig_beta_dtype),
            grad_aux.to(out_dtype),
            grad_state,
            None,
            None,
        )


def alien_matrix_memory_analytical(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lam: torch.Tensor,
    beta: torch.Tensor,
    aux: torch.Tensor,
    mode: str,
    state: Optional[torch.Tensor] = None,
    chunk_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Matrix memory using the exact chunk-checkpointed analytical backward (for gradcheck)."""
    _validate_mat_mode(mode)
    if mode == "rotational_delta" and q.shape[-1] % 2 != 0:
        raise ValueError(f"rotational_delta requires even d_h, got {q.shape[-1]}")
    q_hat = l2_normalize_smooth(q, eps=1e-6)
    k_hat = l2_normalize_smooth(k, eps=1e-6)
    lam_c, beta_c = clamp_matrix_memory_gates(lam, beta)
    return _AlienMatrixMemoryAnalyticalFn.apply(
        q_hat, k_hat, v, lam_c, beta_c, aux, state, mode, chunk_size
    )


class _RMSNormSiLUAnalyticalFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        eps: float,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        acc = _acc_dtype(orig_dtype)
        xf = x.to(acc)
        inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
        u = xf * inv_rms
        z = u * weight.to(acc) if weight is not None else u
        s = torch.sigmoid(z)
        y = (z * s).to(orig_dtype)
        ctx.eps = eps
        ctx.has_weight = weight is not None
        ctx.orig_weight_dtype = weight.dtype if weight is not None else orig_dtype
        w_saved = weight if weight is not None else torch.empty(0, device=x.device, dtype=orig_dtype)
        ctx.save_for_backward(x, w_saved)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, w_saved = ctx.saved_tensors
        orig_dtype = x.dtype
        acc = _acc_dtype(orig_dtype)
        xf = x.to(acc)
        gyf = grad_y.to(acc)
        inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + ctx.eps)
        u = xf * inv_rms
        if ctx.has_weight:
            wf = w_saved.to(acc)
            z = u * wf
        else:
            wf = None
            z = u
        s = torch.sigmoid(z)
        dsilu = s * (1.0 + z * (1.0 - s))
        g_z = gyf * dsilu
        if ctx.has_weight:
            reduce_dims = tuple(range(xf.ndim - 1))
            grad_w = (g_z * u).sum(dim=reduce_dims).to(ctx.orig_weight_dtype)
            g_u = g_z * wf
        else:
            grad_w = None
            g_u = g_z
        mean_dot = (g_u * u).mean(dim=-1, keepdim=True)
        grad_x = (inv_rms * (g_u - u * mean_dot)).to(orig_dtype)
        return grad_x, grad_w, None


def rms_norm_silu_analytical(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused RMSNorm + SiLU using exact analytical backward (for gradcheck)."""
    return _RMSNormSiLUAnalyticalFn.apply(x, weight, eps)


# ---------------------------------------------------------------------------
# 5. Double-Precision Analytical Backward Gradcheck Helper
# ---------------------------------------------------------------------------


def run_analytical_gradcheck(
    vec_modes: Sequence[str] = VEC_RECURRENCE_MODES,
    mat_modes: Sequence[str] = MATRIX_MEMORY_MODES,
    device: str = "cpu",
    verbose: bool = True,
) -> Dict[str, bool]:
    """Run float64 `torch.autograd.gradcheck` on all analytical backward implementations."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    dev = torch.device(device)
    results: Dict[str, bool] = {}

    for mode in vec_modes:
        B, T, D = 2, 5, 6
        u = torch.randn(B, T, D, generator=gen, dtype=torch.float64).to(dev).requires_grad_(True)
        p1 = torch.randn(B, T, D, generator=gen, dtype=torch.float64).to(dev).requires_grad_(True)
        p2 = torch.randn(B, T, D, generator=gen, dtype=torch.float64).to(dev).requires_grad_(True)
        state = torch.randn(B, 2, D, generator=gen, dtype=torch.float64).to(dev).requires_grad_(True)

        ok = torch.autograd.gradcheck(
            lambda _u, _p1, _p2, _st: alien_vec_recurrence_analytical(_u, _p1, _p2, mode, _st),
            (u, p1, p2, state),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        results[f"vec/{mode}"] = bool(ok)
        if verbose:
            print(f"[gradcheck] vec/{mode}: {'PASS' if ok else 'FAIL'}")

    for mode in mat_modes:
        # Use T=5 with chunk_size=2 to explicitly exercise multi-chunk checkpoint replay.
        B, T, H, d_h = 2, 5, 2, 4
        q = torch.randn(B, T, H, d_h, generator=gen, dtype=torch.float64).to(dev).requires_grad_(True)
        k = torch.randn(B, T, H, d_h, generator=gen, dtype=torch.float64).to(dev).requires_grad_(True)
        v = torch.randn(B, T, H, d_h, generator=gen, dtype=torch.float64).to(dev).requires_grad_(True)
        lam = (0.2 + 0.7 * torch.rand(B, T, H, generator=gen, dtype=torch.float64)).to(dev).requires_grad_(True)
        beta = (0.2 + 1.5 * torch.rand(B, T, H, generator=gen, dtype=torch.float64)).to(dev).requires_grad_(True)
        aux = torch.randn(B, T, H, d_h, generator=gen, dtype=torch.float64).to(dev).requires_grad_(True)
        state = (0.3 * torch.randn(B, H, d_h, d_h, generator=gen, dtype=torch.float64)).to(dev).requires_grad_(True)

        ok = torch.autograd.gradcheck(
            lambda _q, _k, _v, _l, _b, _a, _s: alien_matrix_memory_analytical(
                _q, _k, _v, _l, _b, _a, mode, _s, chunk_size=2
            ),
            (q, k, v, lam, beta, aux, state),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        results[f"mat/{mode}"] = bool(ok)
        if verbose:
            print(f"[gradcheck] mat/{mode}: {'PASS' if ok else 'FAIL'}")

    x = torch.randn(3, 5, 8, generator=gen, dtype=torch.float64).to(dev).requires_grad_(True)
    w = torch.randn(8, generator=gen, dtype=torch.float64).to(dev).requires_grad_(True)
    ok_rms = torch.autograd.gradcheck(
        lambda _x, _w: rms_norm_silu_analytical(_x, _w, 1e-6),
        (x, w),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    results["fused/rms_norm_silu"] = bool(ok_rms)
    if verbose:
        print(f"[gradcheck] fused/rms_norm_silu: {'PASS' if ok_rms else 'FAIL'}")

    return results
