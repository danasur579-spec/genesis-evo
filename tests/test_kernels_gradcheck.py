"""Double-precision autograd gradcheck and streaming equivalence tests for genesis_evo.kernels."""

from __future__ import annotations

import pytest
import torch

from genesis_evo.kernels import (
    MATRIX_MEMORY_MODES,
    VEC_RECURRENCE_MODES,
    alien_matrix_memory,
    alien_matrix_memory_analytical,
    alien_matrix_memory_step,
    alien_vec_recurrence,
    alien_vec_recurrence_analytical,
    alien_vec_recurrence_step,
    benchmark_cuda_vs_reference,
    rms_norm_silu,
    rms_norm_silu_analytical,
    verify_cuda_vs_reference,
)


def _seeded_randn(shape: tuple[int, ...], seed: int, dtype: torch.dtype = torch.float64, scale: float = 1.0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=gen, dtype=dtype) * scale


@pytest.mark.parametrize("mode", VEC_RECURRENCE_MODES)
@pytest.mark.parametrize("use_state", [True, False])
def test_vec_recurrence_gradcheck_reference_and_analytical(mode: str, use_state: bool) -> None:
    B, T, D = 2, 7, 6
    u = _seeded_randn((B, T, D), 101, scale=0.6).requires_grad_(True)
    p1 = _seeded_randn((B, T, D), 102, scale=0.7).requires_grad_(True)
    p2 = _seeded_randn((B, T, D), 103, scale=0.7).requires_grad_(True)
    state = _seeded_randn((B, 2, D), 104, scale=0.4).requires_grad_(True) if use_state else None

    if use_state:
        inputs = (u, p1, p2, state)
        ref_fn = lambda uu, pp1, pp2, st: alien_vec_recurrence(uu, pp1, pp2, mode, state=st, force_reference=True)
        ana_fn = lambda uu, pp1, pp2, st: alien_vec_recurrence_analytical(uu, pp1, pp2, mode, state=st)
    else:
        inputs = (u, p1, p2)
        ref_fn = lambda uu, pp1, pp2: alien_vec_recurrence(uu, pp1, pp2, mode, state=None, force_reference=True)
        ana_fn = lambda uu, pp1, pp2: alien_vec_recurrence_analytical(uu, pp1, pp2, mode, state=None)

    assert torch.autograd.gradcheck(ref_fn, inputs, eps=1e-6, atol=1e-4, rtol=1e-3)
    assert torch.autograd.gradcheck(ana_fn, inputs, eps=1e-6, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("mode", VEC_RECURRENCE_MODES)
@pytest.mark.parametrize("use_state", [True, False])
def test_vec_recurrence_streaming_equivalence(mode: str, use_state: bool) -> None:
    B, T, D = 3, 25, 12
    u = _seeded_randn((B, T, D), 201, dtype=torch.float32, scale=0.7)
    p1 = _seeded_randn((B, T, D), 202, dtype=torch.float32, scale=0.8)
    p2 = _seeded_randn((B, T, D), 203, dtype=torch.float32, scale=0.8)
    init_state = _seeded_randn((B, 2, D), 204, dtype=torch.float32, scale=0.4) if use_state else None

    y_seq, final_seq = alien_vec_recurrence(u, p1, p2, mode, state=init_state)

    st = init_state.clone() if init_state is not None else None
    ys = []
    for t in range(T):
        yt, st = alien_vec_recurrence_step(u[:, t], p1[:, t], p2[:, t], mode, state=st)
        ys.append(yt)
    y_step = torch.stack(ys, dim=1)

    assert (y_seq - y_step).abs().max().item() < 1e-5
    assert (final_seq - st).abs().max().item() < 1e-5


@pytest.mark.parametrize("mode", MATRIX_MEMORY_MODES)
@pytest.mark.parametrize("use_state", [True, False])
def test_matrix_memory_gradcheck_reference_and_analytical(mode: str, use_state: bool) -> None:
    # T=11 with chunk_size=4 exercises 3 chunks (4 + 4 + 3 partial tail).
    B, T, H, d_h = 1, 11, 2, 4
    gen = torch.Generator(device="cpu").manual_seed(301)
    q = (torch.randn((B, T, H, d_h), generator=gen, dtype=torch.float64) * 0.7).requires_grad_(True)
    k = (torch.randn((B, T, H, d_h), generator=gen, dtype=torch.float64) * 0.7).requires_grad_(True)
    v = (torch.randn((B, T, H, d_h), generator=gen, dtype=torch.float64) * 0.6).requires_grad_(True)
    # Keep lam and beta strictly inside defensive clamp bounds (1e-5, 0.9995) and (0, 2)
    lam = (0.25 + 0.65 * torch.rand((B, T, H), generator=gen, dtype=torch.float64)).requires_grad_(True)
    beta = (0.25 + 1.40 * torch.rand((B, T, H), generator=gen, dtype=torch.float64)).requires_grad_(True)
    aux = (torch.randn((B, T, H, d_h), generator=gen, dtype=torch.float64) * 0.7).requires_grad_(True)
    state = (
        (torch.randn((B, H, d_h, d_h), generator=gen, dtype=torch.float64) * 0.25).requires_grad_(True)
        if use_state
        else None
    )

    if use_state:
        inputs = (q, k, v, lam, beta, aux, state)
        ref_fn = lambda qq, kk, vv, ll, bb, aa, st: alien_matrix_memory(
            qq, kk, vv, ll, bb, aa, mode, state=st, force_reference=True
        )
        ana_fn = lambda qq, kk, vv, ll, bb, aa, st: alien_matrix_memory_analytical(
            qq, kk, vv, ll, bb, aa, mode, state=st, chunk_size=4
        )
    else:
        inputs = (q, k, v, lam, beta, aux)
        ref_fn = lambda qq, kk, vv, ll, bb, aa: alien_matrix_memory(
            qq, kk, vv, ll, bb, aa, mode, state=None, force_reference=True
        )
        ana_fn = lambda qq, kk, vv, ll, bb, aa: alien_matrix_memory_analytical(
            qq, kk, vv, ll, bb, aa, mode, state=None, chunk_size=4
        )

    assert torch.autograd.gradcheck(ref_fn, inputs, eps=1e-6, atol=1e-4, rtol=1e-3)
    assert torch.autograd.gradcheck(ana_fn, inputs, eps=1e-6, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("mode", MATRIX_MEMORY_MODES)
@pytest.mark.parametrize("use_state", [True, False])
def test_matrix_memory_streaming_equivalence(mode: str, use_state: bool) -> None:
    B, T, H, d_h = 2, 23, 2, 8
    gen = torch.Generator(device="cpu").manual_seed(401)
    q = torch.randn((B, T, H, d_h), generator=gen, dtype=torch.float32)
    k = torch.randn((B, T, H, d_h), generator=gen, dtype=torch.float32)
    v = torch.randn((B, T, H, d_h), generator=gen, dtype=torch.float32)
    lam = 0.3 + 0.65 * torch.rand((B, T, H), generator=gen, dtype=torch.float32)
    beta = 0.2 + 1.6 * torch.rand((B, T, H), generator=gen, dtype=torch.float32)
    aux = torch.randn((B, T, H, d_h), generator=gen, dtype=torch.float32)
    init_state = torch.randn((B, H, d_h, d_h), generator=gen, dtype=torch.float32) * 0.2 if use_state else None

    y_seq, final_S = alien_matrix_memory(q, k, v, lam, beta, aux, mode, state=init_state)

    st = init_state.clone() if init_state is not None else None
    ys = []
    for t in range(T):
        yt, st = alien_matrix_memory_step(
            q[:, t], k[:, t], v[:, t], lam[:, t], beta[:, t], aux[:, t], mode, state=st
        )
        ys.append(yt)
    y_step = torch.stack(ys, dim=1)

    assert (y_seq - y_step).abs().max().item() < 1e-5
    assert (final_S - st).abs().max().item() < 1e-5


def test_householder_negative_eigenvalue_reflection() -> None:
    # With beta=2.0, lam=0.9995, v=0, S_new = lam * (I - 2 k k^T) S_prev -> reflection along k!
    B, T, H, d_h = 1, 1, 1, 4
    k = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]], dtype=torch.float64)
    q = k.clone()
    v = torch.zeros_like(k)
    lam = torch.full((B, T, H), 0.9995, dtype=torch.float64)
    beta = torch.full((B, T, H), 2.0, dtype=torch.float64)
    aux = torch.zeros_like(k)
    S0 = torch.eye(d_h, dtype=torch.float64).view(B, H, d_h, d_h)

    y, S1 = alien_matrix_memory(q, k, v, lam, beta, aux, "householder_delta", state=S0)
    # First diagonal entry should flip sign to -0.9995 (up to 1e-6 eps in L2 norm).
    assert abs(S1[0, 0, 0, 0].item() - (-0.9995)) < 1e-5
    assert abs(S1[0, 0, 1, 1].item() - 0.9995) < 1e-5
    assert abs(y[0, 0, 0, 0].item() - (-0.9995)) < 1e-5


def test_rms_norm_silu_gradcheck() -> None:
    x = _seeded_randn((2, 5, 8), 501, scale=0.8).requires_grad_(True)
    w = _seeded_randn((8,), 502, scale=0.8).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda xx, ww: rms_norm_silu(xx, ww, force_reference=True), (x, w), eps=1e-6, atol=1e-4, rtol=1e-3)
    assert torch.autograd.gradcheck(lambda xx, ww: rms_norm_silu_analytical(xx, ww), (x, w), eps=1e-6, atol=1e-4, rtol=1e-3)
    assert torch.autograd.gradcheck(lambda xx: rms_norm_silu_analytical(xx, None), (x,), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_empty_sequence_t0_and_verify_benchmark_helpers() -> None:
    # T = 0 edge case
    u0 = torch.empty((2, 0, 8), dtype=torch.float32)
    st0 = torch.randn((2, 2, 8), dtype=torch.float32)
    y0, fs0 = alien_vec_recurrence(u0, u0, u0, "signed_mingru", state=st0)
    assert y0.shape == (2, 0, 8)
    assert torch.allclose(fs0, st0)

    q0 = torch.empty((2, 0, 2, 4), dtype=torch.float32)
    lam0 = torch.empty((2, 0, 2), dtype=torch.float32)
    S0 = torch.randn((2, 2, 4, 4), dtype=torch.float32)
    ym0, fS0 = alien_matrix_memory(q0, q0, q0, lam0, lam0, q0, "householder_delta", state=S0)
    assert ym0.shape == (2, 0, 2, 4)
    assert torch.allclose(fS0, S0)

    report = verify_cuda_vs_reference(device="cpu", verbose=False)
    assert report["all_passed"] is True
    assert set(report["vec_recurrence"].keys()) == set(VEC_RECURRENCE_MODES)
    assert set(report["matrix_memory"].keys()) == set(MATRIX_MEMORY_MODES)

    bench = benchmark_cuda_vs_reference(
        device="cpu", batch_size=2, seq_len=8, d_model=8, n_heads=2, d_head=4, iters=1, warmup=0, verbose=False
    )
    assert set(bench["vec_recurrence"].keys()) == set(VEC_RECURRENCE_MODES)
    assert set(bench["matrix_memory"].keys()) == set(MATRIX_MEMORY_MODES)
