"""Compiler, budget width-fitter, standalone PyTorch exporter, and LaTeX exporter for AlienGenome."""

from __future__ import annotations

import copy
import math
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from genesis_evo.dsl.genome import AlienGenome, LOOP_MODES, OpNode
from genesis_evo.dsl.primitives import (
    PRIMITIVE_SPECS,
    RMSNorm,
    build_primitive,
    estimate_primitive_params,
)


def _uses_step_embed(genome: AlienGenome) -> bool:
    return genome.loop_mode in ("weight_tied", "per_loop_norms", "adaptive_halt") and genome.n_loops > 1


def _uses_loop_norms(genome: AlienGenome) -> bool:
    return genome.loop_mode == "per_loop_norms"


def _uses_adaptive_halt(genome: AlienGenome) -> bool:
    return genome.loop_mode == "adaptive_halt" and genome.n_loops > 1


def estimate_genome_params(
    genome: AlienGenome,
    d_model: int,
    n_heads: int,
    vocab_size: int = 256,
) -> int:
    """Exact analytical trainable parameter count matching `AlienLM.count_parameters()['total']`."""
    D = int(d_model)
    H = int(n_heads)
    V = int(vocab_size)

    total = V * D  # Tied input embedding & output projection
    total += D  # final_norm

    body_params = sum(
        estimate_primitive_params(node.op_type, D, H, node.params)
        for node in genome.nodes
    )
    num_unique_bodies = genome.n_loops if genome.loop_mode == "untied" else 1
    total += num_unique_bodies * body_params

    if _uses_step_embed(genome):
        total += genome.n_loops * D
    if _uses_loop_norms(genome):
        total += genome.n_loops * D
    if _uses_adaptive_halt(genome):
        total += D + (D + 1)  # halt_norm + halt_proj(D -> 1 with bias)
    if genome.use_vrl:
        total += 1  # vrl_logit
    return total


def fit_width_to_budget(
    genome: AlienGenome,
    target_params: int = 22500,
    tolerance: float = 0.12,
    vocab_size: int = 256,
) -> dict[str, int]:
    """Select `(d_model, n_heads, d_head)` so compiled `AlienLM` matches `target_params`.

    Guarantees:
    - `d_model >= 8` and even
    - `d_model % (2 * n_heads) == 0` (so `d_head = d_model // n_heads` is even and `>= 4`)
    - Prefers `d_head in {8, 16, 32}` when `matrix_memory` is present.
    """
    target = max(1, int(target_params))
    tol = max(0.0, float(tolerance))
    V = int(vocab_size)

    has_matrix = any(n.op_type == "matrix_memory" for n in genome.nodes)
    has_attn = any(n.op_type == "causal_local_attn" for n in genome.nodes)
    needs_heads = has_matrix or has_attn

    max_d_est = int((target * (1.0 + max(tol, 0.35))) // max(V, 32)) + 32
    max_d = max(128, min(512, max_d_est + (max_d_est % 2)))

    candidates: list[tuple[int, int, int, int, float]] = []
    head_pool = (1, 2, 3, 4, 5, 6, 7, 8)

    for D in range(8, max_d + 1, 2):
        h_set = set(head_pool)
        for pref_dh in (8, 16, 32):
            if D % pref_dh == 0:
                h_set.add(D // pref_dh)
        valid_hs = sorted(
            H
            for H in h_set
            if H >= 1
            and D % (2 * H) == 0
            and (D // H) >= 4
            and (not has_matrix or (D // H) <= 128)
        )
        if not valid_hs:
            continue
        min_n_at_d = None
        for H in valid_hs:
            d_h = D // H
            n_params = estimate_genome_params(genome, D, H, vocab_size=V)
            rel_err = abs(n_params - target) / float(target)
            candidates.append((D, H, d_h, n_params, rel_err))
            if min_n_at_d is None or n_params < min_n_at_d:
                min_n_at_d = n_params
        if min_n_at_d is not None and min_n_at_d > target * (1.0 + max(tol, 0.5)) and D >= 16:
            break

    within = [c for c in candidates if c[4] <= tol]

    def _score_within(c: tuple[int, int, int, int, float]) -> tuple[Any, ...]:
        D, H, d_h, n_params, rel_err = c
        if has_matrix:
            pref_dh = 0 if d_h in (8, 16, 32) else 1
            # Prefer >= 2 heads when D >= 16 so slow_head_floor has fast & slow heads.
            head_pen = 0.0 if (H >= 2 or D < 16) else 0.015
            return (pref_dh, round(rel_err + head_pen, 6), abs(n_params - target), -H)
        if has_attn:
            pref_dh = 0 if d_h in (8, 16, 32) else 1
            head_pen = 0.0 if (H >= 2 or D < 16) else 0.01
            return (round(rel_err + 0.02 * pref_dh + head_pen, 6), abs(n_params - target), -H)
        # No multi-head ops: minimize exact budget error, tie-break preferring H=2 (or 1).
        h_pref = 0 if (H == 2 and D >= 8) else (1 if H == 1 else 2)
        return (round(rel_err, 6), h_pref, abs(n_params - target))

    def _score_fallback(c: tuple[int, int, int, int, float]) -> tuple[Any, ...]:
        D, H, d_h, n_params, rel_err = c
        dh_pen = 0.02 if (has_matrix and d_h not in (8, 16, 32)) else 0.0
        h_pen = 0.005 if (needs_heads and D >= 16 and H == 1) else 0.0
        return (round(rel_err + dh_pen + h_pen, 6), abs(n_params - target), -H)

    best = min(within, key=_score_within) if within else min(candidates, key=_score_fallback)
    best_D, best_H, best_dh, best_N, _ = best
    return {
        "d_model": int(best_D),
        "n_heads": int(best_H),
        "d_head": int(best_dh),
        "param_count": int(best_N),
    }


class AlienLM(nn.Module):
    """Compiled byte-level language model from an `AlienGenome`."""

    def __init__(
        self,
        genome: AlienGenome,
        d_model: int,
        n_heads: int,
        vocab_size: int = 256,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        if d_model < 8 or d_model % 2 != 0:
            raise ValueError(f"d_model must be even and >= 8, got {d_model}")
        if n_heads < 1 or d_model % (2 * n_heads) != 0 or (d_model // n_heads) < 4:
            raise ValueError(
                f"Invalid (d_model={d_model}, n_heads={n_heads}); require d_model % (2*n_heads) == 0 and d_head >= 4"
            )
        if genome.loop_mode not in LOOP_MODES:
            raise ValueError(f"Invalid loop_mode: {genome.loop_mode!r}")

        for idx, node in enumerate(genome.nodes):
            if node.op_type not in PRIMITIVE_SPECS:
                raise ValueError(f"Node {idx} has unknown op_type {node.op_type!r}")
            expected_arity = int(PRIMITIVE_SPECS[node.op_type]["arity"])
            if len(node.inputs) != expected_arity:
                raise ValueError(
                    f"Node {idx} ({node.op_type}) expects {expected_arity} inputs, got {len(node.inputs)}"
                )

        self.genome = copy.deepcopy(genome)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.vocab_size = int(vocab_size)
        self.max_seq_len = int(max_seq_len)
        self.n_loops = int(genome.n_loops)
        self.loop_mode = str(genome.loop_mode)
        self.use_vrl = bool(genome.use_vrl)
        self.slow_head_floor = float(genome.slow_head_floor)
        self.nodes: list[OpNode] = list(self.genome.nodes)

        max_reg = max(
            [int(genome.output_reg)]
            + [r for n in self.nodes for r in (*n.inputs, n.output)]
        )
        self.num_vec_regs = max(2, int(genome.num_vec_regs), max_reg + 1)
        self.output_reg = int(genome.output_reg)

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.15)

        num_unique_bodies = self.n_loops if self.loop_mode == "untied" else 1
        self.bodies = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        build_primitive(
                            node.op_type,
                            d_model=self.d_model,
                            n_heads=self.n_heads,
                            params=node.params,
                            slow_head_floor=self.slow_head_floor,
                        )
                        for node in self.nodes
                    ]
                )
                for _ in range(num_unique_bodies)
            ]
        )

        if _uses_step_embed(self.genome):
            self.step_embed: nn.Embedding | None = nn.Embedding(self.n_loops, self.d_model)
            nn.init.zeros_(self.step_embed.weight)
        else:
            self.step_embed = None

        if _uses_loop_norms(self.genome):
            self.loop_norms: nn.ModuleList | None = nn.ModuleList(
                [RMSNorm(self.d_model) for _ in range(self.n_loops)]
            )
        else:
            self.loop_norms = None

        if _uses_adaptive_halt(self.genome):
            self.halt_norm: RMSNorm | None = RMSNorm(self.d_model)
            self.halt_proj: nn.Linear | None = nn.Linear(self.d_model, 1, bias=True)
            nn.init.normal_(self.halt_proj.weight, mean=0.0, std=0.05)
            nn.init.constant_(self.halt_proj.bias, -1.0)
        else:
            self.halt_norm = None
            self.halt_proj = None

        if self.use_vrl:
            self.vrl_logit: nn.Parameter | None = nn.Parameter(torch.tensor(-1.0))
        else:
            self.vrl_logit = None

        self.final_norm = RMSNorm(self.d_model)

    def init_states(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> list[list[Any]]:
        """Allocate per-(loop, node) streaming states."""
        states: list[list[Any]] = []
        for loop_idx in range(self.n_loops):
            body = self.bodies[loop_idx] if self.loop_mode == "untied" else self.bodies[0]
            loop_states = [prim.init_state(batch_size, device, dtype) for prim in body]
            states.append(loop_states)
        return states

    def forward(
        self,
        idx: Tensor,
        states: list[list[Any]] | None = None,
    ) -> tuple[Tensor, list[list[Any]]]:
        """Causal sequence forward pass: `idx: [B, T]` -> `(logits: [B, T, V], final_states)`."""
        B, T = idx.shape
        x_emb = self.embed(idx)
        acc = torch.float64 if x_emb.dtype == torch.float64 else torch.float32
        zeros = torch.zeros_like(x_emb)
        regs: list[Tensor] = [x_emb] + [zeros for _ in range(self.num_vec_regs - 1)]

        v0 = x_emb
        use_halt = self.halt_proj is not None and self.halt_norm is not None
        if use_halt:
            remaining = torch.ones(B, T, 1, device=x_emb.device, dtype=acc)
            out_accum = torch.zeros(B, T, self.d_model, device=x_emb.device, dtype=acc)

        new_states: list[list[Any]] = []
        for loop_idx in range(self.n_loops):
            body = self.bodies[loop_idx] if self.loop_mode == "untied" else self.bodies[0]
            in_loop_state = None if states is None else states[loop_idx]

            if self.step_embed is not None:
                regs[0] = regs[0] + self.step_embed.weight[loop_idx].to(regs[0].dtype)
            if self.loop_norms is not None:
                regs[0] = self.loop_norms[loop_idx](regs[0])

            out_loop_state: list[Any] = []
            for node_idx, node in enumerate(self.nodes):
                xs = tuple(regs[r] for r in node.inputs)
                node_st = None if in_loop_state is None else in_loop_state[node_idx]
                y, next_st = body[node_idx](xs, node_st)
                regs[node.output] = y
                out_loop_state.append(next_st)

            if self.loop_norms is not None and self.output_reg != 0:
                regs[self.output_reg] = self.loop_norms[loop_idx](regs[self.output_reg])

            if self.vrl_logit is not None:
                if loop_idx == 0 and self.n_loops > 1:
                    v0 = regs[self.output_reg]
                else:
                    alpha = torch.sigmoid(self.vrl_logit).to(regs[self.output_reg].dtype)
                    regs[self.output_reg] = (1.0 - alpha) * regs[self.output_reg] + alpha * v0

            if use_halt:
                cand = regs[self.output_reg]
                if loop_idx < self.n_loops - 1:
                    assert self.halt_proj is not None and self.halt_norm is not None
                    p_halt = torch.sigmoid(self.halt_proj(self.halt_norm(cand)).to(acc))
                    out_accum = out_accum + (remaining * p_halt) * cand.to(acc)
                    remaining = remaining * (1.0 - p_halt)
                else:
                    out_accum = out_accum + remaining * cand.to(acc)

            new_states.append(out_loop_state)

        h_out = out_accum.to(x_emb.dtype) if use_halt else regs[self.output_reg]
        logits = F.linear(self.final_norm(h_out).to(acc), self.embed.weight.to(acc))
        return logits, new_states

    def step(
        self,
        idx_t: Tensor,
        states: list[list[Any]] | None = None,
    ) -> tuple[Tensor, list[list[Any]]]:
        """Exact O(1)-per-token streaming step: `idx_t: [B]` -> `(logits_t: [B, V], next_states)`."""
        if idx_t.ndim == 2 and idx_t.shape[1] == 1:
            idx_t = idx_t.squeeze(1)
        B = idx_t.shape[0]
        x_emb = self.embed(idx_t)
        acc = torch.float64 if x_emb.dtype == torch.float64 else torch.float32
        if states is None:
            states = self.init_states(B, idx_t.device, acc)

        zeros = torch.zeros_like(x_emb)
        regs: list[Tensor] = [x_emb] + [zeros for _ in range(self.num_vec_regs - 1)]

        v0 = x_emb
        use_halt = self.halt_proj is not None and self.halt_norm is not None
        if use_halt:
            remaining = torch.ones(B, 1, device=x_emb.device, dtype=acc)
            out_accum = torch.zeros(B, self.d_model, device=x_emb.device, dtype=acc)

        new_states: list[list[Any]] = []
        for loop_idx in range(self.n_loops):
            body = self.bodies[loop_idx] if self.loop_mode == "untied" else self.bodies[0]
            in_loop_state = states[loop_idx]

            if self.step_embed is not None:
                regs[0] = regs[0] + self.step_embed.weight[loop_idx].to(regs[0].dtype)
            if self.loop_norms is not None:
                regs[0] = self.loop_norms[loop_idx](regs[0])

            out_loop_state: list[Any] = []
            for node_idx, node in enumerate(self.nodes):
                xs_t = tuple(regs[r] for r in node.inputs)
                node_st = in_loop_state[node_idx]
                y_t, next_st = body[node_idx].step(xs_t, node_st)
                regs[node.output] = y_t
                out_loop_state.append(next_st)

            if self.loop_norms is not None and self.output_reg != 0:
                regs[self.output_reg] = self.loop_norms[loop_idx](regs[self.output_reg])

            if self.vrl_logit is not None:
                if loop_idx == 0 and self.n_loops > 1:
                    v0 = regs[self.output_reg]
                else:
                    alpha = torch.sigmoid(self.vrl_logit).to(regs[self.output_reg].dtype)
                    regs[self.output_reg] = (1.0 - alpha) * regs[self.output_reg] + alpha * v0

            if use_halt:
                cand = regs[self.output_reg]
                if loop_idx < self.n_loops - 1:
                    assert self.halt_proj is not None and self.halt_norm is not None
                    p_halt = torch.sigmoid(self.halt_proj(self.halt_norm(cand)).to(acc))
                    out_accum = out_accum + (remaining * p_halt) * cand.to(acc)
                    remaining = remaining * (1.0 - p_halt)
                else:
                    out_accum = out_accum + remaining * cand.to(acc)

            new_states.append(out_loop_state)

        h_out = out_accum.to(x_emb.dtype) if use_halt else regs[self.output_reg]
        logits_t = F.linear(self.final_norm(h_out).to(acc), self.embed.weight.to(acc))
        return logits_t, new_states

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        core = total - emb
        return {
            "total": int(total),
            "embeddings": int(emb),
            "core_blocks": int(core),
            "core": int(core),
        }

    def state_kb_per_stream(self) -> float:
        floats = 0
        for loop_idx in range(self.n_loops):
            body = self.bodies[loop_idx] if self.loop_mode == "untied" else self.bodies[0]
            for prim in body:
                floats += prim.state_num_floats()
        return float((floats * 4) / 1024.0)


def compile_genome(
    genome: AlienGenome,
    target_params: int = 22500,
    tolerance: float = 0.12,
    vocab_size: int = 256,
    max_seq_len: int = 256,
) -> tuple[AlienLM, dict[str, Any]]:
    """Auto-size width to `target_params` and compile an `AlienGenome` into an `AlienLM`."""
    spec = fit_width_to_budget(
        genome,
        target_params=target_params,
        tolerance=tolerance,
        vocab_size=vocab_size,
    )
    model = AlienLM(
        genome=genome,
        d_model=spec["d_model"],
        n_heads=spec["n_heads"],
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
    )
    spec_out: dict[str, Any] = dict(spec)
    spec_out["param_count"] = model.count_parameters()["total"]
    spec_out["vocab_size"] = int(vocab_size)
    spec_out["state_kb"] = model.state_kb_per_stream()
    return model, spec_out


# ---------------------------------------------------------------------------
# Standalone PyTorch Exporter (zero external dependencies beyond PyTorch)
# ---------------------------------------------------------------------------

_STANDALONE_KERNELS_VEC = '''
def _vec_recurrence_step_fn(u_t: Tensor, p1_t: Tensor, p2_t: Tensor, mode: str, state: Tensor) -> tuple[Tensor, Tensor]:
    u = u_t.float()
    p1 = p1_t.float()
    p2 = p2_t.float()
    h_prev = state[:, 0, :].float()
    v_prev = state[:, 1, :].float()

    if mode == "signed_mingru":
        a = torch.tanh(p1)
        abs_a = torch.sqrt(a * a + 1e-8)
        h_new = a * h_prev + (1.0 - abs_a) * u
        v_new = v_prev
    elif mode == "complex_oscillator":
        lam = 0.05 + 0.9495 * torch.sigmoid(p1[..., 0::2])
        theta = math.pi * torch.tanh(p2[..., 0::2])
        c = torch.cos(theta)
        s = torch.sin(theta)
        hr = h_prev[..., 0::2]
        hi = h_prev[..., 1::2]
        ur = u[..., 0::2]
        ui = u[..., 1::2]
        nr = lam * (c * hr - s * hi) + (1.0 - lam) * ur
        ni = lam * (s * hr + c * hi) + (1.0 - lam) * ui
        h_new = torch.stack((nr, ni), dim=-1).reshape_as(h_prev)
        v_new = v_prev
    elif mode == "nonlinear_coupled":
        alpha = 0.99 * torch.tanh(p1)
        beta = 0.99 * torch.tanh(p2)
        h_new = torch.tanh(alpha * h_prev + beta * (h_prev * u) + u)
        v_new = v_prev
    elif mode == "second_order_oscillator":
        mu = 0.95 * torch.sigmoid(p1)
        omega = 0.8 * torch.sigmoid(p2)
        v_new = torch.tanh(mu * v_prev - (omega * omega) * h_prev + 0.5 * u)
        h_new = 0.96 * h_prev + 0.5 * v_new
    elif mode == "bounded_rational":
        a = 0.99 * torch.tanh(p1)
        b = torch.logaddexp(torch.zeros_like(p2), p2) + 0.1
        r = torch.sqrt(h_prev * h_prev + 1e-6)
        h_new = (a * h_prev + u) / (1.0 + b * r)
        v_new = v_prev
    else:
        raise ValueError(f"Unknown vec_recurrence mode: {mode!r}")

    next_state = torch.stack((h_new, v_new), dim=1)
    return h_new.to(u_t.dtype), next_state


def _vec_recurrence_fn(u: Tensor, p1: Tensor, p2: Tensor, mode: str, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
    B, T, D = u.shape
    st = torch.zeros(B, 2, D, device=u.device, dtype=torch.float32) if state is None else state.float()
    ys = []
    for t in range(T):
        y_t, st = _vec_recurrence_step_fn(u[:, t], p1[:, t], p2[:, t], mode, st)
        ys.append(y_t)
    return torch.stack(ys, dim=1), st
'''

_STANDALONE_KERNELS_MAT = '''
def _l2_normalize_smooth(x: Tensor, eps: float = 1e-6) -> Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


def _rot2d_pairs(x: Tensor, aux: Tensor) -> Tensor:
    theta = math.pi * torch.tanh(aux[..., 0::2].float())
    c = torch.cos(theta)
    s = torch.sin(theta)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y0 = c * x0 - s * x1
    y1 = s * x0 + c * x1
    return torch.stack((y0, y1), dim=-1).reshape_as(x)


def _matrix_memory_step_fn(
    q_t: Tensor,
    k_t: Tensor,
    v_t: Tensor,
    lam_t: Tensor,
    beta_t: Tensor,
    aux_t: Tensor,
    mode: str,
    state: Tensor,
) -> tuple[Tensor, Tensor]:
    q_hat = _l2_normalize_smooth(q_t, eps=1e-6)
    k_hat = _l2_normalize_smooth(k_t, eps=1e-6)
    v = v_t.float()
    lam = lam_t.float().clamp(1e-5, 0.9995)
    beta = beta_t.float().clamp(0.0, 2.0)
    aux = aux_t.float()
    S = state.float()

    lt = lam.unsqueeze(-1)
    bt = beta.unsqueeze(-1)

    if mode == "householder_delta":
        v_pred = torch.einsum("bhij,bhj->bhi", S, k_hat)
        delta = bt * (v - lt * v_pred)
        S_new = lt.unsqueeze(-1) * S + torch.einsum("bhi,bhj->bhij", delta, k_hat)
        y_t = torch.einsum("bhij,bhj->bhi", S_new, q_hat)
    elif mode == "nonlinear_delta_tanh":
        v_pred = torch.tanh(torch.einsum("bhij,bhj->bhi", S, k_hat))
        delta = bt * (v - v_pred)
        S_new = lt.unsqueeze(-1) * S + torch.einsum("bhi,bhj->bhij", delta, k_hat)
        y_t = torch.einsum("bhij,bhj->bhi", S_new, q_hat)
    elif mode == "oja_hebbian":
        y_k = torch.einsum("bhij,bhj->bhi", S, k_hat)
        alpha = 0.5 * torch.sigmoid(aux)
        delta = bt * (v - alpha * (torch.tanh(y_k) * v))
        S_new = lt.unsqueeze(-1) * S + torch.einsum("bhi,bhj->bhij", delta, k_hat)
        y_t = torch.einsum("bhij,bhj->bhi", S_new, q_hat)
    elif mode == "rotational_delta":
        k_rot = _rot2d_pairs(k_hat, aux)
        q_rot = _rot2d_pairs(q_hat, aux)
        v_pred = torch.einsum("bhij,bhj->bhi", S, k_rot)
        delta = bt * (v - lt * v_pred)
        S_new = lt.unsqueeze(-1) * S + torch.einsum("bhi,bhj->bhij", delta, k_rot)
        y_t = torch.einsum("bhij,bhj->bhi", S_new, q_rot)
    elif mode == "gated_outer_forget":
        g_row = 0.05 + 0.945 * torch.sigmoid(aux)
        decay = (lt * g_row).unsqueeze(-1)
        S_new = decay * S + torch.einsum("bhi,bhj->bhij", bt * v, k_hat)
        y_t = torch.einsum("bhij,bhj->bhi", S_new, q_hat)
    else:
        raise ValueError(f"Unknown matrix_memory mode: {mode!r}")

    return y_t.to(q_t.dtype), S_new


def _matrix_memory_fn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    lam: Tensor,
    beta: Tensor,
    aux: Tensor,
    mode: str,
    state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    B, T, H, d_h = q.shape
    S = torch.zeros(B, H, d_h, d_h, device=q.device, dtype=torch.float32) if state is None else state.float()
    ys = []
    for t in range(T):
        y_t, S = _matrix_memory_step_fn(
            q[:, t], k[:, t], v[:, t], lam[:, t], beta[:, t], aux[:, t], mode, S
        )
        ys.append(y_t)
    return torch.stack(ys, dim=1), S
'''


_PRIMITIVE_CLASS_SNIPPETS: dict[str, str] = {
    "silu": '''
class _SiLUOp(nn.Module):
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def forward(self, xs, state=None): return F.silu(xs[0]), None
    def step(self, xs_t, state=None): return F.silu(xs_t[0]), None
''',
    "tanh": '''
class _TanhOp(nn.Module):
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def forward(self, xs, state=None): return torch.tanh(xs[0]), None
    def step(self, xs_t, state=None): return torch.tanh(xs_t[0]), None
''',
    "sin": '''
class _SinOp(nn.Module):
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def forward(self, xs, state=None): return torch.sin(xs[0].float()).to(xs[0].dtype), None
    def step(self, xs_t, state=None): return torch.sin(xs_t[0].float()).to(xs_t[0].dtype), None
''',
    "cos": '''
class _CosOp(nn.Module):
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def forward(self, xs, state=None): return torch.cos(xs[0].float()).to(xs[0].dtype), None
    def step(self, xs_t, state=None): return torch.cos(xs_t[0].float()).to(xs_t[0].dtype), None
''',
    "abs_smooth": '''
class _AbsSmoothOp(nn.Module):
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def _apply_op(self, x: Tensor) -> Tensor:
        xf = x.float()
        return (torch.sqrt(xf * xf + 1e-4) - 1e-2).to(x.dtype)
    def forward(self, xs, state=None): return self._apply_op(xs[0]), None
    def step(self, xs_t, state=None): return self._apply_op(xs_t[0]), None
''',
    "square_norm": '''
class _SquareNormOp(nn.Module):
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def _apply_op(self, x: Tensor) -> Tensor:
        xf = x.float()
        scale = xf.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        sq = (xf / scale) ** 2
        return (sq * torch.rsqrt(sq.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
    def forward(self, xs, state=None): return self._apply_op(xs[0]), None
    def step(self, xs_t, state=None): return self._apply_op(xs_t[0]), None
''',
    "rational_pade": '''
class _RationalPadeOp(nn.Module):
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def _apply_op(self, x: Tensor) -> Tensor:
        xf = x.float()
        return (xf / (1.0 + torch.sqrt(xf * xf + 1e-6))).to(x.dtype)
    def forward(self, xs, state=None): return self._apply_op(xs[0]), None
    def step(self, xs_t, state=None): return self._apply_op(xs_t[0]), None
''',
    "rms_norm": '''
class _RMSNormOp(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def forward(self, xs, state=None): return self.norm(xs[0]), None
    def step(self, xs_t, state=None): return self.norm(xs_t[0]), None
''',
    "l2_norm": '''
class _L2NormOp(nn.Module):
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def _apply_op(self, x: Tensor) -> Tensor:
        return F.normalize(x.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
    def forward(self, xs, state=None): return self._apply_op(xs[0]), None
    def step(self, xs_t, state=None): return self._apply_op(xs_t[0]), None
''',
    "complex_rot2d": '''
class _ComplexRot2DOp(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.angle_proj = nn.Linear(d_model, d_model // 2, bias=True)
        nn.init.normal_(self.angle_proj.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.angle_proj.bias)
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def _apply_op(self, x: Tensor) -> Tensor:
        theta = math.pi * torch.tanh(self.angle_proj(self.norm(x)).float())
        c, s = torch.cos(theta), torch.sin(theta)
        xf = x.float()
        x0, x1 = xf[..., 0::2], xf[..., 1::2]
        return torch.stack((c * x0 - s * x1, s * x0 + c * x1), dim=-1).reshape_as(xf).to(x.dtype)
    def forward(self, xs, state=None): return self._apply_op(xs[0]), None
    def step(self, xs_t, state=None): return self._apply_op(xs_t[0]), None
''',
    "linear": '''
class _LinearOp(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def forward(self, xs, state=None): return self.proj(self.norm(xs[0])), None
    def step(self, xs_t, state=None): return self.proj(self.norm(xs_t[0])), None
''',
    "lowrank_linear": '''
class _LowRankLinearOp(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        rank = max(4, d_model // 4)
        self.norm = RMSNorm(d_model)
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def forward(self, xs, state=None): return self.up(self.down(self.norm(xs[0]))), None
    def step(self, xs_t, state=None): return self.up(self.down(self.norm(xs_t[0]))), None
''',
    "swiglu_micro": '''
class _SwiGLUMicroOp(nn.Module):
    def __init__(self, d_model: int, mult: float = 2.0) -> None:
        super().__init__()
        d_ff = max(8, int(round((d_model * float(mult)) / 4.0)) * 4)
        self.norm = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def _apply_op(self, x: Tensor) -> Tensor:
        g, u = self.w_gate_up(self.norm(x)).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)
    def forward(self, xs, state=None): return self._apply_op(xs[0]), None
    def step(self, xs_t, state=None): return self._apply_op(xs_t[0]), None
''',
    "causal_conv1d": '''
class _CausalConv1DOp(nn.Module):
    def __init__(self, d_model: int, k: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.k = int(k)
        self.norm = RMSNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=self.k, groups=d_model, bias=True)
    def init_state(self, batch_size: int, device, dtype=torch.float32):
        return torch.zeros(batch_size, self.d_model, self.k - 1, device=device, dtype=dtype)
    def state_num_floats(self) -> int:
        return self.d_model * (self.k - 1)
    def forward(self, xs, state=None):
        x = xs[0]
        B, T, D = x.shape
        h = self.norm(x).float().transpose(1, 2)
        prefix = torch.zeros(B, D, self.k - 1, device=x.device, dtype=torch.float32) if state is None else state.to(device=x.device, dtype=torch.float32)
        padded = torch.cat([prefix, h], dim=-1)
        windows = padded.unfold(2, self.k, 1)
        y = (windows * self.conv.weight.squeeze(1).float().unsqueeze(0).unsqueeze(2)).sum(dim=-1) + self.conv.bias.float().view(1, D, 1)
        return y.transpose(1, 2).contiguous().to(x.dtype), padded[:, :, -(self.k - 1):].contiguous()
    def step(self, xs_t, state=None):
        x_t = xs_t[0]
        B, D = x_t.shape
        if state is None:
            state = self.init_state(B, x_t.device, torch.float32)
        h = self.norm(x_t).float()
        win = torch.cat([state.to(device=x_t.device, dtype=torch.float32), h.unsqueeze(-1)], dim=-1)
        y = (win * self.conv.weight.squeeze(1).float().unsqueeze(0)).sum(dim=-1) + self.conv.bias.float()
        return y.to(x_t.dtype), win[:, :, 1:].contiguous()
''',
    "causal_shift": '''
class _CausalShiftOp(nn.Module):
    def __init__(self, d_model: int, lag: int = 1) -> None:
        super().__init__()
        self.d_model = d_model
        self.lag = int(lag)
    def init_state(self, batch_size: int, device, dtype=torch.float32):
        return (torch.zeros(batch_size, self.lag, self.d_model, device=device, dtype=dtype), 0)
    def state_num_floats(self) -> int:
        return self.lag * self.d_model
    def forward(self, xs, state=None):
        x = xs[0]
        B, T, D = x.shape
        if state is None:
            prefix = torch.zeros(B, self.lag, D, device=x.device, dtype=x.dtype)
        else:
            buf, ptr = state
            idx = (torch.arange(self.lag, device=x.device) + int(ptr)) % self.lag
            prefix = buf.to(device=x.device, dtype=x.dtype)[:, idx, :]
        full = torch.cat([prefix, x], dim=1)
        return full[:, :T, :].contiguous(), (full[:, -self.lag:, :].float().contiguous(), 0)
    def step(self, xs_t, state=None):
        x_t = xs_t[0]
        if state is None:
            state = self.init_state(x_t.shape[0], x_t.device, torch.float32)
        buf, ptr = state
        ptr = int(ptr)
        y_t = buf[:, ptr, :].to(device=x_t.device, dtype=x_t.dtype)
        next_buf = buf.to(device=x_t.device, dtype=torch.float32).clone()
        next_buf[:, ptr, :] = x_t.float()
        return y_t, (next_buf, (ptr + 1) % self.lag)
''',
    "vec_recurrence": '''
class _VecRecurrenceOp(nn.Module):
    def __init__(self, d_model: int, mode: str = "signed_mingru") -> None:
        super().__init__()
        self.d_model = d_model
        self.mode = mode
        self.norm = RMSNorm(d_model)
        out_dim = 2 * d_model if mode in ("signed_mingru", "complex_oscillator") else 3 * d_model
        self.proj = nn.Linear(d_model, out_dim, bias=True)
    def init_state(self, batch_size: int, device, dtype=torch.float32):
        return torch.zeros(batch_size, 2, self.d_model, device=device, dtype=dtype)
    def state_num_floats(self) -> int:
        return 2 * self.d_model
    def _project(self, x: Tensor):
        raw = self.proj(self.norm(x))
        D = self.d_model
        if self.mode == "signed_mingru":
            u, p1 = raw.split(D, dim=-1)
            return u, p1, torch.zeros_like(u)
        if self.mode == "complex_oscillator":
            half = D // 2
            u, p1_h, p2_h = raw.split([D, half, half], dim=-1)
            return u, p1_h.repeat_interleave(2, dim=-1), p2_h.repeat_interleave(2, dim=-1)
        return raw.split(D, dim=-1)
    def forward(self, xs, state=None):
        x = xs[0]
        u, p1, p2 = self._project(x)
        st = None if state is None else state.to(device=x.device, dtype=torch.float32)
        y, nxt = _vec_recurrence_fn(u, p1, p2, self.mode, st)
        return y.to(x.dtype), nxt
    def step(self, xs_t, state=None):
        x_t = xs_t[0]
        if state is None:
            state = self.init_state(x_t.shape[0], x_t.device, torch.float32)
        u_t, p1_t, p2_t = self._project(x_t)
        y_t, nxt = _vec_recurrence_step_fn(u_t, p1_t, p2_t, self.mode, state.to(device=x_t.device, dtype=torch.float32))
        return y_t.to(x_t.dtype), nxt
''',
    "matrix_memory": '''
class _MatrixMemoryOp(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mode: str = "householder_delta", slow_head_floor: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.mode = mode
        floor = float(max(0.0, min(0.97, slow_head_floor)))
        lam_min = torch.zeros(n_heads, dtype=torch.float32)
        if floor > 0.0:
            if n_heads == 1:
                lam_min[0] = floor
            else:
                lam_min[-1] = floor
                if n_heads >= 3:
                    lam_min[-2] = min(0.82, floor * 0.85)
        lam_max = torch.full((n_heads,), 0.9995, dtype=torch.float32)
        self.register_buffer("lam_min", lam_min)
        self.register_buffer("lam_span", lam_max - lam_min)
        self.norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        if mode in ("householder_delta", "nonlinear_delta_tanh"):
            self.aux_proj = None
        elif mode == "rotational_delta":
            self.aux_proj = nn.Linear(d_model, d_model // 2, bias=True)
        else:
            self.aux_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_norm = RMSNorm(d_model)
    def init_state(self, batch_size: int, device, dtype=torch.float32):
        return torch.zeros(batch_size, self.n_heads, self.d_head, self.d_head, device=device, dtype=dtype)
    def state_num_floats(self) -> int:
        return self.n_heads * self.d_head * self.d_head
    def _project(self, x: Tensor):
        h = self.norm(x)
        lead = x.shape[:-1]
        q_raw, k_raw, v_raw = self.qkv(h).split(self.d_model, dim=-1)
        q = q_raw.view(*lead, self.n_heads, self.d_head)
        k = k_raw.view(*lead, self.n_heads, self.d_head)
        v = v_raw.view(*lead, self.n_heads, self.d_head)
        lam_raw, beta_raw = self.gate_proj(h).split(self.n_heads, dim=-1)
        lam = (self.lam_min + self.lam_span * torch.sigmoid(lam_raw.float())).clamp(1e-4, 0.9995)
        beta = (2.0 * torch.sigmoid(beta_raw.float())).clamp(1e-4, 1.9999)
        if self.aux_proj is None:
            aux = torch.zeros_like(q)
        elif self.mode == "rotational_delta":
            aux = self.aux_proj(h).view(*lead, self.n_heads, self.d_head // 2).repeat_interleave(2, dim=-1)
        else:
            aux = self.aux_proj(h).view(*lead, self.n_heads, self.d_head)
        return q, k, v, lam, beta, aux
    def forward(self, xs, state=None):
        x = xs[0]
        B, T, D = x.shape
        q, k, v, lam, beta, aux = self._project(x)
        st = None if state is None else state.to(device=x.device, dtype=torch.float32)
        y, nxt = _matrix_memory_fn(q, k, v, lam, beta, aux, self.mode, st)
        return self.out_norm(y.reshape(B, T, D).to(x.dtype)), nxt
    def step(self, xs_t, state=None):
        x_t = xs_t[0]
        B, D = x_t.shape
        if state is None:
            state = self.init_state(B, x_t.device, torch.float32)
        q, k, v, lam, beta, aux = self._project(x_t)
        y, nxt = _matrix_memory_step_fn(q, k, v, lam, beta, aux, self.mode, state.to(device=x_t.device, dtype=torch.float32))
        return self.out_norm(y.reshape(B, D).to(x_t.dtype)), nxt
''',
    "causal_local_attn": '''
class _CausalLocalAttnOp(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window = int(window)
        self.inv_sqrt_d = self.d_head ** -0.5
        self.norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_norm = RMSNorm(d_model)
    def init_state(self, batch_size: int, device, dtype=torch.float32):
        k_buf = torch.zeros(batch_size, self.window, self.n_heads, self.d_head, device=device, dtype=dtype)
        v_buf = torch.zeros(batch_size, self.window, self.n_heads, self.d_head, device=device, dtype=dtype)
        return (k_buf, v_buf, 0, 0)
    def state_num_floats(self) -> int:
        return 2 * self.window * self.d_model
    def forward(self, xs, state=None):
        x = xs[0]
        B, T, D = x.shape
        W, H, d_h = self.window, self.n_heads, self.d_head
        q_raw, k_raw, v_raw = self.qkv(self.norm(x)).split(D, dim=-1)
        q = q_raw.float().view(B, T, H, d_h)
        k = k_raw.float().view(B, T, H, d_h)
        v = v_raw.float().view(B, T, H, d_h)
        if state is not None and int(state[3]) > 0:
            k_buf, v_buf, ptr, count = state
            ptr, count = int(ptr), min(W, int(count))
            idx = (torch.arange(count, device=x.device) + (ptr - count)) % W
            k_all = torch.cat([k_buf.to(device=x.device, dtype=torch.float32)[:, idx], k], dim=1)
            v_all = torch.cat([v_buf.to(device=x.device, dtype=torch.float32)[:, idx], v], dim=1)
            P = count
        else:
            k_all, v_all, P = k, v, 0
        P_eff = min(P, W - 1)
        k_eff = k_all[:, P - P_eff:] if P > P_eff else k_all
        v_eff = v_all[:, P - P_eff:] if P > P_eff else v_all
        pad_left = (W - 1) - P_eff
        if pad_left > 0:
            z = torch.zeros(B, pad_left, H, d_h, device=x.device, dtype=torch.float32)
            k_pad, v_pad = torch.cat([z, k_eff], dim=1), torch.cat([z, v_eff], dim=1)
            valid_pad = torch.cat([torch.zeros(pad_left, device=x.device, dtype=torch.bool), torch.ones(P_eff + T, device=x.device, dtype=torch.bool)], dim=0)
        else:
            k_pad, v_pad = k_eff, v_eff
            valid_pad = torch.ones(P_eff + T, device=x.device, dtype=torch.bool)
        k_win = k_pad.unfold(1, W, 1).permute(0, 1, 4, 2, 3)
        v_win = v_pad.unfold(1, W, 1).permute(0, 1, 4, 2, 3)
        mask_win = valid_pad.unfold(0, W, 1)
        scores = ((q.unsqueeze(2) * k_win).sum(dim=-1) * self.inv_sqrt_d).masked_fill(~mask_win[None, :, :, None], float("-inf"))
        out = (F.softmax(scores, dim=2).unsqueeze(-1) * v_win).sum(dim=2).reshape(B, T, D)
        new_count = min(W, P + T)
        next_k = torch.zeros(B, W, H, d_h, device=x.device, dtype=torch.float32)
        next_v = torch.zeros(B, W, H, d_h, device=x.device, dtype=torch.float32)
        if new_count > 0:
            next_k[:, :new_count] = k_all[:, -new_count:]
            next_v[:, :new_count] = v_all[:, -new_count:]
        return self.out_norm(out.to(x.dtype)), (next_k, next_v, new_count % W, new_count)
    def step(self, xs_t, state=None):
        x_t = xs_t[0]
        B, D = x_t.shape
        W, H, d_h = self.window, self.n_heads, self.d_head
        if state is None:
            state = self.init_state(B, x_t.device, torch.float32)
        k_buf, v_buf, ptr, count = state
        ptr, count = int(ptr), int(count)
        q_raw, k_raw, v_raw = self.qkv(self.norm(x_t)).split(D, dim=-1)
        q, k, v = q_raw.float().view(B, H, d_h), k_raw.float().view(B, H, d_h), v_raw.float().view(B, H, d_h)
        next_k = k_buf.to(device=x_t.device, dtype=torch.float32).clone()
        next_v = v_buf.to(device=x_t.device, dtype=torch.float32).clone()
        next_k[:, ptr], next_v[:, ptr] = k, v
        next_ptr, next_count = (ptr + 1) % W, min(W, count + 1)
        valid_idx = (torch.arange(next_count, device=x_t.device) + (next_ptr - next_count)) % W
        k_win, v_win = next_k[:, valid_idx], next_v[:, valid_idx]
        scores = (q.unsqueeze(1) * k_win).sum(dim=-1) * self.inv_sqrt_d
        out = (F.softmax(scores, dim=1).unsqueeze(-1) * v_win).sum(dim=1).reshape(B, D)
        return self.out_norm(out.to(x_t.dtype)), (next_k, next_v, next_ptr, next_count)
''',
    "add": '''
class _AddOp(nn.Module):
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def forward(self, xs, state=None): return xs[0] + xs[1], None
    def step(self, xs_t, state=None): return xs_t[0] + xs_t[1], None
''',
    "sub": '''
class _SubOp(nn.Module):
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def forward(self, xs, state=None): return xs[0] - xs[1], None
    def step(self, xs_t, state=None): return xs_t[0] - xs_t[1], None
''',
    "mul": '''
class _MulOp(nn.Module):
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def _apply_op(self, a: Tensor, b: Tensor) -> Tensor:
        af = a.float()
        a_norm = af * torch.rsqrt(af.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (a_norm * b.float()).to(a.dtype)
    def forward(self, xs, state=None): return self._apply_op(xs[0], xs[1]), None
    def step(self, xs_t, state=None): return self._apply_op(xs_t[0], xs_t[1]), None
''',
    "lerp_gate": '''
class _LerpGateOp(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.gate = nn.Linear(d_model, d_model, bias=True)
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def _apply_op(self, a: Tensor, b: Tensor) -> Tensor:
        g = torch.sigmoid(self.gate(self.norm(a)).float())
        return ((1.0 - g) * a.float() + g * b.float()).to(a.dtype)
    def forward(self, xs, state=None): return self._apply_op(xs[0], xs[1]), None
    def step(self, xs_t, state=None): return self._apply_op(xs_t[0], xs_t[1]), None
''',
    "hyper_film": '''
class _HyperFilmOp(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm_a = RMSNorm(d_model)
        self.norm_b = RMSNorm(d_model)
        self.film = nn.Linear(d_model, 2 * d_model, bias=True)
    def init_state(self, batch_size: int, device, dtype=torch.float32): return None
    def state_num_floats(self) -> int: return 0
    def _apply_op(self, a: Tensor, b: Tensor) -> Tensor:
        a_n = self.norm_a(a).float()
        scale_raw, shift_raw = self.film(self.norm_b(b)).float().chunk(2, dim=-1)
        scale = 1.0 + torch.tanh(scale_raw)
        shift = 2.0 * torch.tanh(shift_raw)
        return (scale * a_n + shift).to(a.dtype)
    def forward(self, xs, state=None): return self._apply_op(xs[0], xs[1]), None
    def step(self, xs_t, state=None): return self._apply_op(xs_t[0], xs_t[1]), None
''',
}


def _node_constructor_expr(node: OpNode, slow_head_floor: float) -> str:
    op = node.op_type
    p = node.params
    if op == "silu":
        return "_SiLUOp()"
    if op == "tanh":
        return "_TanhOp()"
    if op == "sin":
        return "_SinOp()"
    if op == "cos":
        return "_CosOp()"
    if op == "abs_smooth":
        return "_AbsSmoothOp()"
    if op == "square_norm":
        return "_SquareNormOp()"
    if op == "rational_pade":
        return "_RationalPadeOp()"
    if op == "rms_norm":
        return "_RMSNormOp(d_model)"
    if op == "l2_norm":
        return "_L2NormOp()"
    if op == "complex_rot2d":
        return "_ComplexRot2DOp(d_model)"
    if op == "linear":
        return "_LinearOp(d_model)"
    if op == "lowrank_linear":
        return "_LowRankLinearOp(d_model)"
    if op == "swiglu_micro":
        mult = float(p.get("mult", 2.0))
        return f"_SwiGLUMicroOp(d_model, mult={mult!r})"
    if op == "causal_conv1d":
        k = int(p.get("k", p.get("kernel_size", 4)))
        return f"_CausalConv1DOp(d_model, k={k})"
    if op == "causal_shift":
        lag = int(p.get("lag", p.get("shift", 1)))
        return f"_CausalShiftOp(d_model, lag={lag})"
    if op == "vec_recurrence":
        mode = str(p.get("mode", "signed_mingru"))
        return f"_VecRecurrenceOp(d_model, mode={mode!r})"
    if op == "matrix_memory":
        mode = str(p.get("mode", "householder_delta"))
        return f"_MatrixMemoryOp(d_model, n_heads=n_heads, mode={mode!r}, slow_head_floor={slow_head_floor!r})"
    if op == "causal_local_attn":
        window = int(p.get("window", p.get("window_size", 8)))
        return f"_CausalLocalAttnOp(d_model, n_heads=n_heads, window={window})"
    if op == "add":
        return "_AddOp()"
    if op == "sub":
        return "_SubOp()"
    if op == "mul":
        return "_MulOp()"
    if op == "lerp_gate":
        return "_LerpGateOp(d_model)"
    if op == "hyper_film":
        return "_HyperFilmOp(d_model)"
    raise ValueError(f"Unsupported op_type for standalone export: {op!r}")


def export_standalone_pytorch(
    genome: AlienGenome,
    spec_info: dict[str, Any],
    class_name: str = "DiscoveredAlienLM",
) -> str:
    """Export a self-contained PyTorch source file matching `AlienLM`'s exact `state_dict` and outputs."""
    clean_cls = re.sub(r"[^A-Za-z0-9_]", "_", str(class_name)).strip("_") or "DiscoveredAlienLM"
    if clean_cls[0].isdigit():
        clean_cls = f"Model_{clean_cls}"

    d_model = int(spec_info.get("d_model", 32))
    n_heads = int(spec_info.get("n_heads", 2))
    vocab_size = int(spec_info.get("vocab_size", 256))
    param_count = int(spec_info.get("param_count", estimate_genome_params(genome, d_model, n_heads, vocab_size)))

    used_ops = []
    for n in genome.nodes:
        if n.op_type not in used_ops:
            used_ops.append(n.op_type)

    max_reg = max(
        [int(genome.output_reg)]
        + [r for n in genome.nodes for r in (*n.inputs, n.output)]
    )
    eff_vec_regs = max(2, int(genome.num_vec_regs), max_reg + 1)
    num_unique_bodies = genome.n_loops if genome.loop_mode == "untied" else 1
    use_step_embed = _uses_step_embed(genome)
    use_loop_norms = _uses_loop_norms(genome)
    use_halt = _uses_adaptive_halt(genome)

    lines: list[str] = [
        f'"""Standalone PyTorch implementation of discovered genome `{genome.genome_id}`.',
        "",
        f"Signature : {genome.structural_signature()}",
        f"Config    : d_model={d_model}, n_heads={n_heads}, vocab_size={vocab_size}, params={param_count}",
        f"Loops     : n_loops={genome.n_loops}, loop_mode={genome.loop_mode!r}, use_vrl={genome.use_vrl}, slow_head_floor={genome.slow_head_floor}",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import math",
        "from typing import Any",
        "",
        "import torch",
        "import torch.nn as nn",
        "import torch.nn.functional as F",
        "from torch import Tensor",
        "",
        "",
        "class RMSNorm(nn.Module):",
        "    def __init__(self, d_model: int, eps: float = 1e-6) -> None:",
        "        super().__init__()",
        "        self.eps = float(eps)",
        "        self.weight = nn.Parameter(torch.ones(d_model))",
        "",
        "    def forward(self, x: Tensor) -> Tensor:",
        "        xf = x.float()",
        "        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)",
        "        return (xf * inv_rms * self.weight.float()).to(x.dtype)",
    ]

    if "vec_recurrence" in used_ops:
        lines.append(_STANDALONE_KERNELS_VEC)
    if "matrix_memory" in used_ops:
        lines.append(_STANDALONE_KERNELS_MAT)

    for op in used_ops:
        lines.append(_PRIMITIVE_CLASS_SNIPPETS[op])

    node_ctors = [_node_constructor_expr(n, genome.slow_head_floor) for n in genome.nodes]
    node_wiring = [(tuple(n.inputs), int(n.output)) for n in genome.nodes]

    lines.extend(
        [
            "",
            f"class {clean_cls}(nn.Module):",
            f'    """Standalone compiled model for genome `{genome.genome_id}`."""',
            "",
            f"    NODE_WIRING: tuple[tuple[tuple[int, ...], int], ...] = {tuple(node_wiring)!r}",
            "",
            "    def __init__(",
            "        self,",
            f"        vocab_size: int = {vocab_size},",
            f"        d_model: int = {d_model},",
            f"        n_heads: int = {n_heads},",
            "    ) -> None:",
            "        super().__init__()",
            "        self.vocab_size = int(vocab_size)",
            "        self.d_model = int(d_model)",
            "        self.n_heads = int(n_heads)",
            "        self.d_head = self.d_model // self.n_heads",
            f"        self.n_loops = {int(genome.n_loops)}",
            f"        self.loop_mode = {genome.loop_mode!r}",
            f"        self.num_vec_regs = {eff_vec_regs}",
            f"        self.output_reg = {int(genome.output_reg)}",
            f"        self.use_vrl = {bool(genome.use_vrl)!r}",
            "",
            "        self.embed = nn.Embedding(self.vocab_size, self.d_model)",
            "        nn.init.normal_(self.embed.weight, mean=0.0, std=0.15)",
            "",
            "        def _build_body() -> nn.ModuleList:",
            "            return nn.ModuleList([",
        ]
    )
    for expr in node_ctors:
        lines.append(f"                {expr},")
    lines.extend(
        [
            "            ])",
            "",
            f"        self.bodies = nn.ModuleList([_build_body() for _ in range({num_unique_bodies})])",
        ]
    )

    if use_step_embed:
        lines.extend(
            [
                "        self.step_embed = nn.Embedding(self.n_loops, self.d_model)",
                "        nn.init.zeros_(self.step_embed.weight)",
            ]
        )
    else:
        lines.append("        self.step_embed = None")

    if use_loop_norms:
        lines.append(
            "        self.loop_norms = nn.ModuleList([RMSNorm(self.d_model) for _ in range(self.n_loops)])"
        )
    else:
        lines.append("        self.loop_norms = None")

    if use_halt:
        lines.extend(
            [
                "        self.halt_norm = RMSNorm(self.d_model)",
                "        self.halt_proj = nn.Linear(self.d_model, 1, bias=True)",
                "        nn.init.normal_(self.halt_proj.weight, mean=0.0, std=0.05)",
                "        nn.init.constant_(self.halt_proj.bias, -1.0)",
            ]
        )
    else:
        lines.extend(
            [
                "        self.halt_norm = None",
                "        self.halt_proj = None",
            ]
        )

    if genome.use_vrl:
        lines.append("        self.vrl_logit = nn.Parameter(torch.tensor(-1.0))")
    else:
        lines.append("        self.vrl_logit = None")

    lines.extend(
        [
            "        self.final_norm = RMSNorm(self.d_model)",
            "",
            "    def init_states(self, batch_size: int, device, dtype: torch.dtype = torch.float32) -> list[list[Any]]:",
            "        states: list[list[Any]] = []",
            "        for loop_idx in range(self.n_loops):",
            '            body = self.bodies[loop_idx] if self.loop_mode == "untied" else self.bodies[0]',
            "            states.append([prim.init_state(batch_size, device, dtype) for prim in body])",
            "        return states",
            "",
            "    def forward(self, idx: Tensor, states: list[list[Any]] | None = None) -> tuple[Tensor, list[list[Any]]]:",
            "        B, T = idx.shape",
            "        x_emb = self.embed(idx)",
            "        zeros = torch.zeros_like(x_emb)",
            "        regs = [x_emb] + [zeros for _ in range(self.num_vec_regs - 1)]",
            "        v0 = x_emb",
            "        use_halt = self.halt_proj is not None and self.halt_norm is not None",
            "        if use_halt:",
            "            remaining = torch.ones(B, T, 1, device=x_emb.device, dtype=torch.float32)",
            "            out_accum = torch.zeros(B, T, self.d_model, device=x_emb.device, dtype=torch.float32)",
            "        new_states: list[list[Any]] = []",
            "        for loop_idx in range(self.n_loops):",
            '            body = self.bodies[loop_idx] if self.loop_mode == "untied" else self.bodies[0]',
            "            in_st = None if states is None else states[loop_idx]",
            "            if self.step_embed is not None:",
            "                regs[0] = regs[0] + self.step_embed.weight[loop_idx].to(regs[0].dtype)",
            "            if self.loop_norms is not None:",
            "                regs[0] = self.loop_norms[loop_idx](regs[0])",
            "            out_st: list[Any] = []",
            "            for node_idx, (in_regs, out_reg) in enumerate(self.NODE_WIRING):",
            "                xs = tuple(regs[r] for r in in_regs)",
            "                y, nxt = body[node_idx](xs, None if in_st is None else in_st[node_idx])",
            "                regs[out_reg] = y",
            "                out_st.append(nxt)",
            "            if self.loop_norms is not None and self.output_reg != 0:",
            "                regs[self.output_reg] = self.loop_norms[loop_idx](regs[self.output_reg])",
            "            if self.vrl_logit is not None:",
            "                if loop_idx == 0 and self.n_loops > 1:",
            "                    v0 = regs[self.output_reg]",
            "                else:",
            "                    alpha = torch.sigmoid(self.vrl_logit).to(regs[self.output_reg].dtype)",
            "                    regs[self.output_reg] = (1.0 - alpha) * regs[self.output_reg] + alpha * v0",
            "            if use_halt:",
            "                cand = regs[self.output_reg]",
            "                if loop_idx < self.n_loops - 1:",
            "                    p_halt = torch.sigmoid(self.halt_proj(self.halt_norm(cand)).float())",
            "                    out_accum = out_accum + (remaining * p_halt) * cand.float()",
            "                    remaining = remaining * (1.0 - p_halt)",
            "                else:",
            "                    out_accum = out_accum + remaining * cand.float()",
            "            new_states.append(out_st)",
            "        h_out = out_accum.to(x_emb.dtype) if use_halt else regs[self.output_reg]",
            "        logits = F.linear(self.final_norm(h_out).float(), self.embed.weight.float())",
            "        return logits, new_states",
            "",
            "    def step(self, idx_t: Tensor, states: list[list[Any]] | None = None) -> tuple[Tensor, list[list[Any]]]:",
            "        if idx_t.ndim == 2 and idx_t.shape[1] == 1:",
            "            idx_t = idx_t.squeeze(1)",
            "        B = idx_t.shape[0]",
            "        if states is None:",
            "            states = self.init_states(B, idx_t.device, torch.float32)",
            "        x_emb = self.embed(idx_t)",
            "        zeros = torch.zeros_like(x_emb)",
            "        regs = [x_emb] + [zeros for _ in range(self.num_vec_regs - 1)]",
            "        v0 = x_emb",
            "        use_halt = self.halt_proj is not None and self.halt_norm is not None",
            "        if use_halt:",
            "            remaining = torch.ones(B, 1, device=x_emb.device, dtype=torch.float32)",
            "            out_accum = torch.zeros(B, self.d_model, device=x_emb.device, dtype=torch.float32)",
            "        new_states: list[list[Any]] = []",
            "        for loop_idx in range(self.n_loops):",
            '            body = self.bodies[loop_idx] if self.loop_mode == "untied" else self.bodies[0]',
            "            in_st = states[loop_idx]",
            "            if self.step_embed is not None:",
            "                regs[0] = regs[0] + self.step_embed.weight[loop_idx].to(regs[0].dtype)",
            "            if self.loop_norms is not None:",
            "                regs[0] = self.loop_norms[loop_idx](regs[0])",
            "            out_st: list[Any] = []",
            "            for node_idx, (in_regs, out_reg) in enumerate(self.NODE_WIRING):",
            "                xs_t = tuple(regs[r] for r in in_regs)",
            "                y_t, nxt = body[node_idx].step(xs_t, in_st[node_idx])",
            "                regs[out_reg] = y_t",
            "                out_st.append(nxt)",
            "            if self.loop_norms is not None and self.output_reg != 0:",
            "                regs[self.output_reg] = self.loop_norms[loop_idx](regs[self.output_reg])",
            "            if self.vrl_logit is not None:",
            "                if loop_idx == 0 and self.n_loops > 1:",
            "                    v0 = regs[self.output_reg]",
            "                else:",
            "                    alpha = torch.sigmoid(self.vrl_logit).to(regs[self.output_reg].dtype)",
            "                    regs[self.output_reg] = (1.0 - alpha) * regs[self.output_reg] + alpha * v0",
            "            if use_halt:",
            "                cand = regs[self.output_reg]",
            "                if loop_idx < self.n_loops - 1:",
            "                    p_halt = torch.sigmoid(self.halt_proj(self.halt_norm(cand)).float())",
            "                    out_accum = out_accum + (remaining * p_halt) * cand.float()",
            "                    remaining = remaining * (1.0 - p_halt)",
            "                else:",
            "                    out_accum = out_accum + remaining * cand.float()",
            "            new_states.append(out_st)",
            "        h_out = out_accum.to(x_emb.dtype) if use_halt else regs[self.output_reg]",
            "        logits_t = F.linear(self.final_norm(h_out).float(), self.embed.weight.float())",
            "        return logits_t, new_states",
            "",
            "    def count_parameters(self) -> dict[str, int]:",
            "        total = sum(p.numel() for p in self.parameters())",
            "        emb = self.embed.weight.numel()",
            '        return {"total": int(total), "embeddings": int(emb), "core_blocks": int(total - emb), "core": int(total - emb)}',
            "",
            "    def state_kb_per_stream(self) -> float:",
            "        floats = 0",
            "        for loop_idx in range(self.n_loops):",
            '            body = self.bodies[loop_idx] if self.loop_mode == "untied" else self.bodies[0]',
            "            for prim in body:",
            "                floats += prim.state_num_floats()",
            "        return float((floats * 4) / 1024.0)",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LaTeX Mathematical Exporter
# ---------------------------------------------------------------------------

def _latex_node_equation(node: OpNode, idx: int, slow_head_floor: float) -> str:
    op = node.op_type
    p = node.params
    dst = f"r_{{{node.output}}}"
    if len(node.inputs) == 1:
        src = f"r_{{{node.inputs[0]}}}"
    else:
        src_a = f"r_{{{node.inputs[0]}}}"
        src_b = f"r_{{{node.inputs[1]}}}"

    if op == "silu":
        return rf"{dst} &\leftarrow \mathrm{{SiLU}}({src})"
    if op == "tanh":
        return rf"{dst} &\leftarrow \tanh({src})"
    if op == "sin":
        return rf"{dst} &\leftarrow \sin({src})"
    if op == "cos":
        return rf"{dst} &\leftarrow \cos({src})"
    if op == "abs_smooth":
        return rf"{dst} &\leftarrow \sqrt{{{src}^2 + 10^{{-4}}}} - 10^{{-2}}"
    if op == "square_norm":
        return rf"{dst} &\leftarrow \mathrm{{RMSNorm}}({src} \odot {src})"
    if op == "rational_pade":
        return rf"{dst} &\leftarrow \frac{{{src}}}{{1 + \sqrt{{{src}^2 + 10^{{-6}}}}}}"
    if op == "rms_norm":
        return rf"{dst} &\leftarrow \mathrm{{RMSNorm}}_{{{idx}}}({src})"
    if op == "l2_norm":
        return rf"{dst} &\leftarrow \frac{{{src}}}{{\|{src}\|_2 + 10^{{-6}}}}"
    if op == "complex_rot2d":
        return (
            rf"{dst} &\leftarrow R_{{2\mathrm{{D}}}}\!\left(\pi \tanh(W^{{(\theta)}}_{{{idx}}} "
            rf"\mathrm{{RMSNorm}}({src}))\right) {src}"
        )
    if op == "linear":
        return rf"{dst} &\leftarrow W_{{{idx}}}\,\mathrm{{RMSNorm}}({src})"
    if op == "lowrank_linear":
        return rf"{dst} &\leftarrow U_{{{idx}}} V_{{{idx}}}\,\mathrm{{RMSNorm}}({src})"
    if op == "swiglu_micro":
        return (
            rf"{dst} &\leftarrow W^{{(\mathrm{{down}})}}_{{{idx}}}\!\left("
            rf"\mathrm{{SiLU}}(W^{{(g)}}_{{{idx}}}\tilde{{{src}}}) \odot (W^{{(u)}}_{{{idx}}}\tilde{{{src}}})\right)"
        )
    if op == "causal_conv1d":
        k = int(p.get("k", p.get("kernel_size", 4)))
        return rf"{dst} &\leftarrow \mathrm{{CausalDepthwiseConv1D}}_{{k={k}}}\!\left(\mathrm{{RMSNorm}}({src})\right)"
    if op == "causal_shift":
        lag = int(p.get("lag", p.get("shift", 1)))
        return rf"{dst}[t] &\leftarrow {src}[t - {lag}]"
    if op == "vec_recurrence":
        mode = str(p.get("mode", "signed_mingru"))
        if mode == "signed_mingru":
            return (
                rf"{dst}[t] &\leftarrow h_t = \tanh(p_1) h_{{t-1}} + \left(1 - \sqrt{{\tanh(p_1)^2 + 10^{{-8}}}}\right) u_t"
                rf"\quad (\text{{from }}\mathrm{{RMSNorm}}({src}))"
            )
        if mode == "complex_oscillator":
            return (
                rf"{dst}[t] &\leftarrow h_t = \lambda R(\theta) h_{{t-1}} + (1 - \lambda) u_t,\; "
                rf"\theta = \pi \tanh(p_2)\quad (\text{{complex oscillator from }}{src})"
            )
        if mode == "nonlinear_coupled":
            return (
                rf"{dst}[t] &\leftarrow h_t = \tanh\!\left(\alpha h_{{t-1}} + \beta (h_{{t-1}} \odot u_t) + u_t\right)"
                rf"\quad (\text{{from }}{src})"
            )
        if mode == "second_order_oscillator":
            return (
                rf"{dst}[t] &\leftarrow v_t = \tanh(\mu v_{{t-1}} - \omega^2 h_{{t-1}} + \tfrac{{1}}{{2}} u_t),\; "
                rf"h_t = 0.96 h_{{t-1}} + \tfrac{{1}}{{2}} v_t\quad (\text{{from }}{src})"
            )
        return (
            rf"{dst}[t] &\leftarrow h_t = \frac{{a h_{{t-1}} + u_t}}{{1 + b \sqrt{{h_{{t-1}}^2 + 10^{{-6}}}}}}"
            rf"\quad (\text{{bounded rational from }}{src})"
        )
    if op == "matrix_memory":
        mode = str(p.get("mode", "householder_delta"))
        floor_txt = rf"\lambda_{{\min}}={slow_head_floor:.3f}"
        if mode == "householder_delta":
            return (
                rf"{dst}[t] &\leftarrow \mathrm{{RMSNorm}}(S_t \hat{{q}}_t),\; "
                rf"S_t = \lambda_t S_{{t-1}} + \beta_t (v_t - \lambda_t S_{{t-1}}\hat{{k}}_t)\hat{{k}}_t^\top "
                rf"\quad ({floor_txt}\text{{, from }}{src})"
            )
        if mode == "nonlinear_delta_tanh":
            return (
                rf"{dst}[t] &\leftarrow \mathrm{{RMSNorm}}(S_t \hat{{q}}_t),\; "
                rf"S_t = \lambda_t S_{{t-1}} + \beta_t (v_t - \tanh(S_{{t-1}}\hat{{k}}_t))\hat{{k}}_t^\top "
                rf"\quad ({floor_txt}\text{{, from }}{src})"
            )
        if mode == "oja_hebbian":
            return (
                rf"{dst}[t] &\leftarrow \mathrm{{RMSNorm}}(S_t \hat{{q}}_t),\; "
                rf"S_t = \lambda_t S_{{t-1}} + \beta_t (v_t - \alpha_t (\tanh(S_{{t-1}}\hat{{k}}_t) \odot v_t))\hat{{k}}_t^\top "
                rf"\quad ({floor_txt}\text{{, from }}{src})"
            )
        if mode == "rotational_delta":
            return (
                rf"{dst}[t] &\leftarrow \mathrm{{RMSNorm}}(S_t R(\theta_t)\hat{{q}}_t),\; "
                rf"S_t = \lambda_t S_{{t-1}} + \beta_t (v_t - \lambda_t S_{{t-1}} \tilde{{k}}_t)\tilde{{k}}_t^\top,\; "
                rf"\tilde{{k}}_t = R(\theta_t)\hat{{k}}_t \quad ({floor_txt}\text{{, from }}{src})"
            )
        return (
            rf"{dst}[t] &\leftarrow \mathrm{{RMSNorm}}(S_t \hat{{q}}_t),\; "
            rf"S_t = (\lambda_t \odot g_t) S_{{t-1}} + \beta_t v_t \hat{{k}}_t^\top "
            rf"\quad ({floor_txt}\text{{, from }}{src})"
        )
    if op == "causal_local_attn":
        w = int(p.get("window", p.get("window_size", 8)))
        return rf"{dst}[t] &\leftarrow \mathrm{{RMSNorm}}\!\left(\mathrm{{CausalLocalAttn}}_{{W={w}}}({src})\right)"
    if op == "add":
        return rf"{dst} &\leftarrow {src_a} + {src_b}"
    if op == "sub":
        return rf"{dst} &\leftarrow {src_a} - {src_b}"
    if op == "mul":
        return rf"{dst} &\leftarrow \mathrm{{RMSNorm}}({src_a}) \odot {src_b}"
    if op == "lerp_gate":
        return (
            rf"{dst} &\leftarrow (1 - g_{{{idx}}}) \odot {src_a} + g_{{{idx}}} \odot {src_b},\; "
            rf"g_{{{idx}}} = \sigma(W^{{(g)}}_{{{idx}}}\mathrm{{RMSNorm}}({src_a}))"
        )
    if op == "hyper_film":
        return (
            rf"{dst} &\leftarrow (1 + \tanh(\gamma_{{{idx}}}({src_b}))) \odot \mathrm{{RMSNorm}}({src_a}) "
            rf"+ 2\tanh(\delta_{{{idx}}}({src_b}))"
        )
    return rf"{dst} &\leftarrow \mathrm{{{op}}}({', '.join(f'r_{{{r}}}' for r in node.inputs)})"


def export_latex_equations(genome: AlienGenome) -> str:
    """Render the active computation graph of `genome` as clean LaTeX equations."""
    pruned = genome.prune_dead_nodes()
    mode_escaped = pruned.loop_mode.replace("_", r"\_")
    gid_escaped = pruned.genome_id.replace("_", r"\_")

    eq_lines: list[str] = [
        f"% Discovered AlienGenome: {pruned.genome_id}",
        f"% Signature: {pruned.structural_signature()}",
        r"\begin{align*}",
        rf"\text{{Genome}} &: \texttt{{{gid_escaped}}} \quad "
        rf"(L={pruned.n_loops},\; \text{{mode}}=\texttt{{{mode_escaped}}},\; "
        rf"R={pruned.num_vec_regs},\; \mathrm{{VRL}}={int(pruned.use_vrl)},\; "
        rf"\lambda_{{\mathrm{{floor}}}}={pruned.slow_head_floor:.3f}) \\",
        r"r_0^{(0)} &= E[x_t] \in \mathbb{R}^D, \qquad "
        rf"r_k^{{(0)}} = \mathbf{{0}} \;\; \forall k \in \{{1, \dots, {pruned.num_vec_regs - 1}\}} \\",
    ]

    if _uses_step_embed(pruned):
        eq_lines.append(r"r_0 &\leftarrow r_0 + e_{\mathrm{step}}^{(\ell)} \qquad (\ell = 0, \dots, L-1) \\")
    if _uses_loop_norms(pruned):
        eq_lines.append(r"r_0 &\leftarrow \mathrm{RMSNorm}^{(\ell)}(r_0) \\")

    for i, node in enumerate(pruned.nodes):
        eq_lines.append(_latex_node_equation(node, i, pruned.slow_head_floor) + r" \\")

    if _uses_loop_norms(pruned) and pruned.output_reg != 0:
        eq_lines.append(
            rf"r_{{{pruned.output_reg}}} &\leftarrow \mathrm{{RMSNorm}}^{{(\ell)}}(r_{{{pruned.output_reg}}}) \\"
        )

    if pruned.use_vrl:
        if pruned.n_loops > 1:
            eq_lines.append(
                rf"r_{{{pruned.output_reg}}} &\leftarrow (1 - \sigma(\eta)) r_{{{pruned.output_reg}}} "
                rf"+ \sigma(\eta) r_{{{pruned.output_reg}}}^{{(0)}} \qquad (\ell \ge 1) \\"
            )
        else:
            eq_lines.append(
                rf"r_{{{pruned.output_reg}}} &\leftarrow (1 - \sigma(\eta)) r_{{{pruned.output_reg}}} "
                rf"+ \sigma(\eta) E[x_t] \\"
            )

    if _uses_adaptive_halt(pruned):
        eq_lines.append(
            rf"h_{{\mathrm{{out}}}} &= \sum_{{\ell=0}}^{{{pruned.n_loops - 1}}} w_\ell\, r_{{{pruned.output_reg}}}^{{(\ell)}}, "
            r"\quad w_\ell = p_\ell \prod_{j<\ell}(1 - p_j), \quad \sum_\ell w_\ell = 1 \\"
        )
        eq_lines.append(r"\hat{y}_t &= E\,\mathrm{RMSNorm}(h_{\mathrm{out}}) \in \mathbb{R}^{256}")
    else:
        eq_lines.append(
            rf"\hat{{y}}_t &= E\,\mathrm{{RMSNorm}}\!\left(r_{{{pruned.output_reg}}}^{{({pruned.n_loops})}}\right) \in \mathbb{{R}}^{{256}}"
        )

    eq_lines.append(r"\end{align*}")
    return "\n".join(eq_lines)
