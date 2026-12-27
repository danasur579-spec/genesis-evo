"""Reference matched-parameter baselines (~22.5K), Markov chains, and Muon optimizer."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from genesis_evo.arena.tasks import BLIMP_LITE_PAIRS, ArenaDatasets


# ==============================================================================
# Optimizers: Muon + AdamW Hybrid & Cosine Schedule
# ==============================================================================
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate orthogonal polar factor via 5-step Newton-Schulz iteration."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.mT
        transposed = True
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class _NoOpOptimizer:
    """Safe placeholder optimizer when a parameter bucket is empty (e.g., parameterless alien graphs)."""

    def __init__(self, lr: float = 0.0) -> None:
        self.param_groups: list[dict[str, Any]] = []
        self._lr = lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        return None

    def step(self, closure: Any = None) -> None:
        return None

    def state_dict(self) -> dict[str, Any]:
        return {"state": {}, "param_groups": []}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        return None


class Muon(torch.optim.Optimizer):
    """Muon optimizer using Newton-Schulz orthogonalized momentum updates for 2D matrices."""

    def __init__(
        self,
        params,
        lr: float = 0.03,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - momentum)
                update = g.lerp(buf, momentum) if nesterov else buf
                if update.ndim == 2 and min(update.shape) >= 2:
                    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    update = update * (max(1.0, update.size(0) / update.size(1)) ** 0.5)
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss


def build_muon_adamw_optimizers(
    model: nn.Module,
    muon_lr: float = 0.03,
    adam_lr: float = 1e-2,
    weight_decay: float = 0.01,
) -> tuple[Any, Any]:
    """Split parameters into Muon (hidden 2D matrices) and AdamW (embeddings, convs, norms, biases)."""
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_nodecay: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_embed = ("embed" in name) or ("step_gate_bias" in name)
        if p.ndim == 2 and min(p.shape) >= 2 and not is_embed:
            muon_params.append(p)
        elif p.ndim >= 2 and not is_embed:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    opt_muon: Any = (
        Muon(muon_params, lr=muon_lr, momentum=0.95, nesterov=True, weight_decay=weight_decay)
        if muon_params
        else _NoOpOptimizer(lr=muon_lr)
    )

    adam_groups: list[dict[str, Any]] = []
    if adam_decay:
        adam_groups.append({"params": adam_decay, "weight_decay": weight_decay})
    if adam_nodecay:
        adam_groups.append({"params": adam_nodecay, "weight_decay": 0.0})

    opt_adam: Any = (
        torch.optim.AdamW(adam_groups, lr=adam_lr, betas=(0.9, 0.95))
        if adam_groups
        else _NoOpOptimizer(lr=adam_lr)
    )
    return opt_muon, opt_adam


def cosine_lr_factor(
    step: int,
    warmup_steps: int,
    max_steps: int,
    min_ratio: float = 0.05,
) -> float:
    """Linear warmup followed by cosine decay down to `min_ratio`."""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


# ==============================================================================
# Shared Building Blocks (RMSNorm, Parallel Signed minGRU, Chunkwise Delta Rule)
# ==============================================================================
class RMSNorm(nn.Module):
    """Root-mean-square layer normalization."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def signed_mingru_parallel_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    state: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Hillis-Steele parallel affine prefix scan for Signed minGRU (a_t in (-1, 1))."""
    in_dtype = a.dtype
    aa = a.float().clone()
    bb = b.float().clone()
    T = aa.size(1)
    if state is not None:
        bb[:, 0] = aa[:, 0] * state.float() + bb[:, 0]
    step = 1
    while step < T:
        a_prev, b_prev = aa[:, :-step], bb[:, :-step]
        a_curr, b_curr = aa[:, step:], bb[:, step:]
        aa = torch.cat([aa[:, :step], a_curr * a_prev], dim=1)
        bb = torch.cat([bb[:, :step], a_curr * b_prev + b_curr], dim=1)
        step *= 2
    return bb.to(in_dtype), bb[:, -1].to(torch.float32)


def gated_delta_rule_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lam: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
    state: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise parallel WY algorithm for Gated Delta Rule with beta in (0, 2).

    Runs internal triangular solve and state recurrence in FP32 so FP16 AMP on T4
    stays both crash-free and numerically exact.
    """
    in_dtype = q.dtype
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        qf = q.float()
        kf = k.float()
        vf = v.float()
        lamf = lam.float()
        betaf = beta.float()

        B, T, H, d_h = qf.shape
        C = min(chunk_size, T)
        pad = (C - T % C) % C
        if pad > 0:
            qf = F.pad(qf, (0, 0, 0, 0, 0, pad))
            kf = F.pad(kf, (0, 0, 0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, 0, 0, pad))
            lamf = F.pad(lamf, (0, 0, 0, pad), value=1.0)
            betaf = F.pad(betaf, (0, 0, 0, pad), value=0.0)
        T_pad = qf.shape[1]
        N = T_pad // C

        q_c = qf.transpose(1, 2).reshape(B, H, N, C, d_h)
        k_c = kf.transpose(1, 2).reshape(B, H, N, C, d_h)
        v_c = vf.transpose(1, 2).reshape(B, H, N, C, d_h)
        lam_c = lamf.transpose(1, 2).reshape(B, H, N, C)
        beta_c = betaf.transpose(1, 2).reshape(B, H, N, C)

        log_lam = torch.log(lam_c.clamp(min=1e-6))
        g = torch.cumsum(log_lam, dim=-1)
        causal_mask = torch.tril(torch.ones(C, C, device=qf.device, dtype=torch.bool))
        strict_lower = torch.tril(torch.ones(C, C, device=qf.device, dtype=torch.bool), diagonal=-1)

        g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).masked_fill(~causal_mask, -1e9)
        decay_mat = torch.exp(g_diff) * causal_mask

        KK = torch.matmul(k_c, k_c.transpose(-1, -2))
        A = (beta_c.unsqueeze(-1) * decay_mat * KK).masked_fill(~strict_lower, 0.0)
        L_mat = torch.eye(C, device=qf.device, dtype=torch.float32) + A

        exp_g = torch.exp(g).unsqueeze(-1)
        rhs_v = beta_c.unsqueeze(-1) * v_c
        rhs_k = (beta_c.unsqueeze(-1) * exp_g) * k_c

        U_val = torch.linalg.solve_triangular(L_mat, rhs_v, upper=False, unitriangular=True)
        W_key = torch.linalg.solve_triangular(L_mat, rhs_k, upper=False, unitriangular=True)
        QK_decay = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_mat

        M = (
            torch.zeros(B, H, d_h, d_h, device=qf.device, dtype=torch.float32)
            if state is None
            else state.float().transpose(-1, -2).clone()
        )

        outs = []
        g_end = g[..., -1:]
        end_decay = torch.exp(g_end - g)
        chunk_total_decay = torch.exp(g_end).unsqueeze(-1)

        for n in range(N):
            U_eff = U_val[:, :, n] - torch.matmul(W_key[:, :, n], M)
            y_inter = torch.matmul(q_c[:, :, n] * exp_g[:, :, n], M)
            y_intra = torch.matmul(QK_decay[:, :, n], U_eff)
            outs.append(y_inter + y_intra)
            k_scaled = k_c[:, :, n] * end_decay[:, :, n].unsqueeze(-1)
            M = chunk_total_decay[:, :, n] * M + torch.matmul(k_scaled.transpose(-1, -2), U_eff)

        out = torch.cat(outs, dim=2)[:, :, :T, :].transpose(1, 2).contiguous()
        S_new = M.transpose(-1, -2).contiguous()
    return out.to(in_dtype), S_new


# ==============================================================================
# Baseline 1: Statistical Byte-Level Markov Chains (1B, 2B, 3B, 5B + Backoff)
# ==============================================================================
def _to_uint8_array(data: Union[np.ndarray, torch.Tensor, bytes, bytearray]) -> np.ndarray:
    if isinstance(data, torch.Tensor):
        return data.detach().to("cpu", dtype=torch.uint8).contiguous().numpy().reshape(-1)
    if isinstance(data, (bytes, bytearray)):
        return np.frombuffer(data, dtype=np.uint8)
    arr = np.asarray(data, dtype=np.uint8).reshape(-1)
    return arr


class MarkovBaseline:
    """Exact byte-level Markov chains (orders 1, 2, 3, 5 + Witten-Bell interpolated backoff).

    Uses collision-free sorted `uint64` packing for orders up to 7 bytes (zero neural weights).
    Both fixed-order Laplace/Dirichlet probabilities and interpolated backoff probabilities
    form strictly normalized distributions over all 256 byte values.
    """

    def __init__(
        self,
        orders: Sequence[int] = (1, 2, 3, 5),
        alpha: float = 0.5,
    ) -> None:
        clean_orders = tuple(sorted(set(int(o) for o in orders)))
        for o in clean_orders:
            if o < 1 or o > 7:
                raise ValueError(f"Markov order {o} must be in [1, 7] for exact uint64 packing.")
        self.orders: tuple[int, ...] = clean_orders
        self.alpha: float = float(alpha)
        self.unigram_probs: Optional[np.ndarray] = None
        self._tables: dict[int, dict[str, np.ndarray]] = {}
        self.train_num_bytes: int = 0

    def count_parameters(self) -> dict[str, int]:
        return {"total": 0, "embeddings": 0, "core_blocks": 0}

    def num_contexts(self, order: int) -> int:
        if order not in self._tables:
            return 0
        return int(len(self._tables[order]["uniq_ctxs"]))

    def fit(self, train_bytes: Union[np.ndarray, torch.Tensor, bytes, bytearray]) -> "MarkovBaseline":
        arr = _to_uint8_array(train_bytes)
        n = len(arr)
        if n < 2:
            raise ValueError("train_bytes must contain at least 2 bytes.")
        self.train_num_bytes = n

        uni_counts = np.bincount(arr, minlength=256).astype(np.float64)
        self.unigram_probs = (uni_counts + self.alpha) / (float(n) + 256.0 * self.alpha)

        self._tables.clear()
        for k in self.orders:
            if n <= k:
                self._tables[k] = {
                    "uniq_pairs": np.empty(0, dtype=np.uint64),
                    "pair_counts": np.empty(0, dtype=np.float64),
                    "uniq_ctxs": np.empty(0, dtype=np.uint64),
                    "ctx_totals": np.empty(0, dtype=np.float64),
                    "ctx_distinct": np.empty(0, dtype=np.float64),
                }
                continue

            ctx = np.zeros(n - k, dtype=np.uint64)
            for j in range(k):
                ctx = (ctx << np.uint64(8)) | arr[j : n - k + j].astype(np.uint64)
            pair_keys = (ctx << np.uint64(8)) | arr[k:].astype(np.uint64)

            uniq_pairs, pair_counts_i = np.unique(pair_keys, return_counts=True)
            pair_counts = pair_counts_i.astype(np.float64)
            pair_ctxs = uniq_pairs >> np.uint64(8)

            change = np.empty(len(uniq_pairs), dtype=bool)
            change[0] = True
            change[1:] = pair_ctxs[1:] != pair_ctxs[:-1]
            starts = np.flatnonzero(change)

            uniq_ctxs = pair_ctxs[starts]
            ctx_totals = np.add.reduceat(pair_counts, starts)
            ctx_distinct = np.diff(np.append(starts, len(uniq_pairs))).astype(np.float64)

            self._tables[k] = {
                "uniq_pairs": uniq_pairs,
                "pair_counts": pair_counts,
                "uniq_ctxs": uniq_ctxs,
                "ctx_totals": ctx_totals,
                "ctx_distinct": ctx_distinct,
            }
        return self

    def _lookup_order(
        self,
        arr: np.ndarray,
        order: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized lookup returning `(pair_count, ctx_total, ctx_distinct)` for positions `order..N-1`."""
        n = len(arr)
        m = n - order
        if m <= 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty

        tbl = self._tables[order]
        uniq_ctxs = tbl["uniq_ctxs"]
        uniq_pairs = tbl["uniq_pairs"]
        if len(uniq_ctxs) == 0:
            zeros = np.zeros(m, dtype=np.float64)
            return zeros, zeros, zeros

        q_ctx = np.zeros(m, dtype=np.uint64)
        for j in range(order):
            q_ctx = (q_ctx << np.uint64(8)) | arr[j : n - order + j].astype(np.uint64)
        q_pair = (q_ctx << np.uint64(8)) | arr[order:].astype(np.uint64)

        c_idx = np.searchsorted(uniq_ctxs, q_ctx)
        c_valid = (c_idx < len(uniq_ctxs)) & (uniq_ctxs[np.minimum(c_idx, len(uniq_ctxs) - 1)] == q_ctx)
        ctx_total = np.where(c_valid, tbl["ctx_totals"][np.minimum(c_idx, len(uniq_ctxs) - 1)], 0.0)
        ctx_distinct = np.where(c_valid, tbl["ctx_distinct"][np.minimum(c_idx, len(uniq_ctxs) - 1)], 0.0)

        p_idx = np.searchsorted(uniq_pairs, q_pair)
        p_valid = (p_idx < len(uniq_pairs)) & (uniq_pairs[np.minimum(p_idx, len(uniq_pairs) - 1)] == q_pair)
        pair_count = np.where(p_valid, tbl["pair_counts"][np.minimum(p_idx, len(uniq_pairs) - 1)], 0.0)

        return pair_count, ctx_total, ctx_distinct

    def _transition_probs(self, arr: np.ndarray, order: Union[int, str] = "backoff") -> np.ndarray:
        """Compute exact predictive probabilities `P(arr[t] | arr[:t])` for `t = 1..len(arr)-1`."""
        if self.unigram_probs is None:
            raise RuntimeError("MarkovBaseline must be fitted via .fit(train_bytes) before scoring.")
        n = len(arr)
        if n < 2:
            return np.empty(0, dtype=np.float64)

        probs = self.unigram_probs[arr[1:]].copy()  # length n - 1 (for targets at indices 1..n-1)
        if order == "backoff":
            for k in self.orders:
                if n <= k:
                    continue
                pair_c, ctx_tot, ctx_dist = self._lookup_order(arr, k)
                # Capped Witten-Bell normalized interpolation: w depends only on context,
                # so distribution sums to 1.0 over all 256 bytes while remaining OOD-robust.
                w = np.minimum(ctx_tot / (ctx_tot + 2.0 * ctx_dist + 2.0), 0.92)
                mle = np.where(ctx_tot > 0.0, pair_c / np.maximum(ctx_tot, 1.0), 0.0)
                sl = slice(k - 1, None)
                probs[sl] = w * mle + (1.0 - w) * probs[sl]
            # Exact convex floor with unigram+uniform mix (sums to 1.0 over 256 bytes)
            floor_p = 0.5 * self.unigram_probs[arr[1:]] + 0.5 * (1.0 / 256.0)
            probs = 0.995 * probs + 0.005 * floor_p
            return np.clip(probs, 1e-12, 1.0)

        k = int(order)
        if k not in self._tables:
            raise ValueError(f"Order {k} was not fitted. Fitted orders: {self.orders}.")
        # Use available shorter orders only for prefix positions 1..k-1
        for shorter in self.orders:
            if shorter >= k or n <= shorter:
                continue
            pair_c, ctx_tot, _ = self._lookup_order(arr[:k], shorter)
            if len(pair_c) > 0:
                p_short = (pair_c + self.alpha) / (ctx_tot + 256.0 * self.alpha)
                probs[shorter - 1 : k - 1] = p_short
        if n > k:
            pair_c, ctx_tot, _ = self._lookup_order(arr, k)
            probs[k - 1 :] = (pair_c + self.alpha) / (ctx_tot + 256.0 * self.alpha)
        return np.clip(probs, 1e-12, 1.0)

    def score_bytes_bpb(
        self,
        data: Union[np.ndarray, torch.Tensor, bytes, bytearray],
        order: Union[int, str] = "backoff",
    ) -> float:
        arr = _to_uint8_array(data)
        probs = self._transition_probs(arr, order=order)
        if len(probs) == 0:
            return 8.0
        return float(-np.mean(np.log2(probs)))

    def score_sentence_bpb(self, text: str, order: Union[int, str] = "backoff") -> float:
        raw = text.encode("ascii", errors="ignore")
        return self.score_bytes_bpb(raw, order=order)

    def evaluate_blimp(
        self,
        pairs: Sequence[tuple[str, str, str]] = BLIMP_LITE_PAIRS,
        order: Union[int, str] = "backoff",
    ) -> float:
        correct = 0
        for _, good, bad in pairs:
            if self.score_sentence_bpb(good, order=order) < self.score_sentence_bpb(bad, order=order):
                correct += 1
        return float(correct / max(1, len(pairs)))

    def evaluate(self, datasets: ArenaDatasets) -> dict[str, dict[str, Any]]:
        """Evaluate every fitted Markov order and interpolated backoff on `datasets`."""
        if self.unigram_probs is None:
            self.fit(datasets.train_bytes)

        val_arr = _to_uint8_array(datasets.val_bytes)
        ood_arr = _to_uint8_array(datasets.ood_val_bytes)

        out: dict[str, dict[str, Any]] = {}
        for k in self.orders:
            key = f"markov_{k}b"
            out[key] = {
                "name": f"Markov-{k}B",
                "order": k,
                "param_count": 0,
                "num_contexts": self.num_contexts(k),
                "val_bpb": self.score_bytes_bpb(val_arr, order=k),
                "ood_bpb": self.score_bytes_bpb(ood_arr, order=k),
                "blimp_acc": self.evaluate_blimp(order=k),
            }

        out["markov_backoff"] = {
            "name": "Markov-Backoff",
            "order": "backoff",
            "param_count": 0,
            "num_contexts": sum(self.num_contexts(k) for k in self.orders),
            "val_bpb": self.score_bytes_bpb(val_arr, order="backoff"),
            "ood_bpb": self.score_bytes_bpb(ood_arr, order="backoff"),
            "blimp_acc": self.evaluate_blimp(order="backoff"),
        }
        return out


# ==============================================================================
# Baseline 2: Causal RoPE + SwiGLU Byte-Transformer (~22.5K Params)
# ==============================================================================
def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to `x: [B, H, T, d_h]`."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class _TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert self.d_head % 2 == 0, "d_head must be even for RoPE."

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv_proj(h).view(B, T, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, d_h]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.out_proj(attn_out)

        xn = self.norm2(x)
        g, u = self.w_gate_up(xn).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(g) * u)
        return x

    def step(
        self,
        x_t: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
        state: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, D = x_t.shape
        h = self.norm1(x_t)
        qkv = self.qkv_proj(h).view(B, 1, 3, self.n_heads, self.d_head)
        q = _apply_rope(qkv[:, :, 0].transpose(1, 2), cos_t, sin_t)
        k = _apply_rope(qkv[:, :, 1].transpose(1, 2), cos_t, sin_t)
        v = qkv[:, :, 2].transpose(1, 2)

        k_cache = torch.cat([state["k"], k.float()], dim=2)
        v_cache = torch.cat([state["v"], v.float()], dim=2)

        attn_out = F.scaled_dot_product_attention(q.float(), k_cache, v_cache, is_causal=False)
        attn_out = attn_out.to(x_t.dtype).transpose(1, 2).contiguous().view(B, D)
        x_t = x_t + self.out_proj(attn_out)

        xn = self.norm2(x_t)
        g, u = self.w_gate_up(xn).chunk(2, dim=-1)
        x_t = x_t + self.w_down(F.silu(g) * u)
        return x_t, {"k": k_cache, "v": v_cache}


def _auto_size_transformer(vocab_size: int, target_params: int) -> tuple[int, int, int, int]:
    """Select `(d_model, n_heads, n_layers, d_ff)` minimizing distance to `target_params`."""
    best: Optional[tuple[float, int, int, int, int]] = None
    for n_layers in (2, 3, 1, 4):
        for d_model in range(16, 129, 4):
            valid_heads = [h for h in (4, 2, 8, 1) if d_model % h == 0 and (d_model // h) % 2 == 0 and (d_model // h) >= 4]
            if not valid_heads:
                continue
            n_heads = valid_heads[0]
            base = vocab_size * d_model + d_model + n_layers * (4 * d_model * d_model + 2 * d_model)
            rem = target_params - base
            denom = 3 * n_layers * d_model
            raw_ff = int(round(rem / max(1, denom)))
            for d_ff in range(max(8, raw_ff - 4), max(8, raw_ff + 5)):
                if d_ff % 2 != 0:
                    continue
                if d_ff < int(0.75 * d_model) or d_ff > 4 * d_model:
                    continue
                total = base + denom * d_ff
                layer_pen = 0.0 if n_layers == 2 else 120.0
                score = abs(total - target_params) + layer_pen
                if best is None or score < best[0]:
                    best = (score, d_model, n_heads, n_layers, d_ff)
    assert best is not None
    return best[1], best[2], best[3], best[4]


class ByteTransformerBaseline(nn.Module):
    """Causal RoPE + SwiGLU byte-level Transformer auto-sized to `target_params` (~22.5K)."""

    def __init__(
        self,
        vocab_size: int = 256,
        target_params: int = 22500,
        d_model: Optional[int] = None,
        n_heads: Optional[int] = None,
        n_layers: Optional[int] = None,
        d_ff: Optional[int] = None,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model is None or n_heads is None or n_layers is None or d_ff is None:
            ad, ah, al, af = _auto_size_transformer(vocab_size, target_params)
            d_model = d_model or ad
            n_heads = n_heads or ah
            n_layers = n_layers or al
            d_ff = d_ff or af

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.rope_base = rope_base

        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.15)
        self.blocks = nn.ModuleList([_TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope_cos_sin(
        self,
        positions: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.outer(positions.float(), self.inv_freq.to(positions.device))
        cos = torch.cos(freqs)[None, None, :, :].to(dtype)
        sin = torch.sin(freqs)[None, None, :, :].to(dtype)
        return cos, sin

    def forward(
        self,
        idx: torch.Tensor,
        states: Optional[list[dict[str, torch.Tensor]]] = None,
    ) -> tuple[torch.Tensor, None]:
        _, T = idx.shape
        x = self.embed(idx)
        pos = torch.arange(T, device=idx.device, dtype=torch.long)
        cos, sin = self._rope_cos_sin(pos, x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h = self.final_norm(x)
        logits = F.linear(h.float(), self.embed.weight.float())
        return logits, None

    def init_states(
        self,
        batch_size: int,
        device: Union[torch.device, str],
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, Any]:
        dev = torch.device(device)
        return {
            "pos": 0,
            "layers": [
                {
                    "k": torch.empty(batch_size, self.n_heads, 0, self.d_head, device=dev, dtype=dtype),
                    "v": torch.empty(batch_size, self.n_heads, 0, self.d_head, device=dev, dtype=dtype),
                }
                for _ in range(self.n_layers)
            ],
        }

    def step(
        self,
        idx_t: torch.Tensor,
        states: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        pos_val = int(states["pos"])
        x = self.embed(idx_t)
        pos = torch.tensor([pos_val], device=idx_t.device, dtype=torch.long)
        cos_t, sin_t = self._rope_cos_sin(pos, x.dtype)
        new_layers = []
        for i, blk in enumerate(self.blocks):
            x, new_st = blk.step(x, cos_t, sin_t, states["layers"][i])
            new_layers.append(new_st)
        h = self.final_norm(x)
        logits = F.linear(h.float(), self.embed.weight.float())
        return logits, {"pos": pos_val + 1, "layers": new_layers}

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        return {"total": total, "embeddings": emb, "core_blocks": total - emb}

    def state_kb_per_stream(self, seq_len: int = 256) -> float:
        floats = 2 * self.n_layers * seq_len * self.d_model
        return (floats * 4.0) / 1024.0


# ==============================================================================
# Baseline 3: Multi-Layer Signed minGRU (~22.5K Params)
# ==============================================================================
class _SignedMinGRUBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.norm1 = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.a_bias = nn.Parameter(torch.zeros(d_model))
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def init_state(
        self,
        batch_size: int,
        device: Union[torch.device, str],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.zeros(batch_size, self.d_model, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_in = self.norm1(x)
        a_raw, h_tilde, o_gate = self.in_proj(h_in).chunk(3, dim=-1)
        a = torch.tanh(a_raw + self.a_bias)
        abs_a = torch.sqrt(a * a + 1e-8)
        b = (1.0 - abs_a) * h_tilde
        y, h_new = signed_mingru_parallel_scan(a, b, state=state)
        y = self.out_norm(y) * F.silu(o_gate)
        x = x + self.out_proj(y)

        xn = self.norm2(x)
        g, u = self.w_gate_up(xn).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(g) * u)
        return x, h_new

    def step(
        self,
        x_t: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_in = self.norm1(x_t)
        a_raw, h_tilde, o_gate = self.in_proj(h_in).chunk(3, dim=-1)
        a = torch.tanh(a_raw + self.a_bias).float()
        abs_a = torch.sqrt(a * a + 1e-8)
        b = (1.0 - abs_a) * h_tilde.float()
        h_new = a * state.float() + b
        y = self.out_norm(h_new.to(x_t.dtype)) * F.silu(o_gate)
        x_t = x_t + self.out_proj(y)

        xn = self.norm2(x_t)
        g, u = self.w_gate_up(xn).chunk(2, dim=-1)
        x_t = x_t + self.w_down(F.silu(g) * u)
        return x_t, h_new


def _auto_size_signed_mingru(vocab_size: int, target_params: int) -> tuple[int, int, int]:
    """Select `(d_model, n_layers, d_ff)` minimizing distance to `target_params`."""
    best: Optional[tuple[float, int, int, int]] = None
    for n_layers in (2, 3, 1, 4):
        for d_model in range(16, 129, 4):
            base = vocab_size * d_model + d_model + n_layers * (4 * d_model * d_model + 4 * d_model)
            rem = target_params - base
            denom = 3 * n_layers * d_model
            raw_ff = int(round(rem / max(1, denom)))
            for d_ff in range(max(8, raw_ff - 4), max(8, raw_ff + 5)):
                if d_ff % 2 != 0:
                    continue
                if d_ff < int(0.75 * d_model) or d_ff > 4 * d_model:
                    continue
                total = base + denom * d_ff
                layer_pen = 0.0 if n_layers == 2 else 120.0
                score = abs(total - target_params) + layer_pen
                if best is None or score < best[0]:
                    best = (score, d_model, n_layers, d_ff)
    assert best is not None
    return best[1], best[2], best[3]


class SignedMinGRUBaseline(nn.Module):
    """Multi-layer Signed minGRU + SwiGLU baseline auto-sized to `target_params` (~22.5K)."""

    def __init__(
        self,
        vocab_size: int = 256,
        target_params: int = 22500,
        d_model: Optional[int] = None,
        n_layers: Optional[int] = None,
        d_ff: Optional[int] = None,
    ) -> None:
        super().__init__()
        if d_model is None or n_layers is None or d_ff is None:
            ad, al, af = _auto_size_signed_mingru(vocab_size, target_params)
            d_model = d_model or ad
            n_layers = n_layers or al
            d_ff = d_ff or af

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = 1
        self.n_layers = n_layers
        self.d_ff = d_ff

        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.15)
        self.blocks = nn.ModuleList([_SignedMinGRUBlock(d_model, d_ff) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)

    def init_states(
        self,
        batch_size: int,
        device: Union[torch.device, str],
        dtype: torch.dtype = torch.float32,
    ) -> list[torch.Tensor]:
        return [blk.init_state(batch_size, device, dtype) for blk in self.blocks]

    def forward(
        self,
        idx: torch.Tensor,
        states: Optional[list[torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.embed(idx)
        new_states: list[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            st = None if states is None else states[i]
            x, new_st = blk(x, state=st)
            new_states.append(new_st)
        h = self.final_norm(x)
        logits = F.linear(h.float(), self.embed.weight.float())
        return logits, new_states

    def step(
        self,
        idx_t: torch.Tensor,
        states: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.embed(idx_t)
        new_states: list[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            x, new_st = blk.step(x, states[i])
            new_states.append(new_st)
        h = self.final_norm(x)
        logits = F.linear(h.float(), self.embed.weight.float())
        return logits, new_states

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        return {"total": total, "embeddings": emb, "core_blocks": total - emb}

    def state_kb_per_stream(self) -> float:
        floats = self.n_layers * self.d_model
        return (floats * 4.0) / 1024.0


# ==============================================================================
# Baseline 4: GenesisBlock v3.1 (Exact 22,495-param micro_24k_loop4 Port)
# ==============================================================================
class GenesisBlockV31(nn.Module):
    """Faithful port of GenesisBlock v3.1 (Anti-Collapse Floor + Dual-Hemisphere DeltaNet/minGRU)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        layer_idx: int = 0,
        chunk_size: int = 32,
        householder_enabled: bool = True,
        signed_mingru: bool = True,
        slow_head_floor: float = 0.94,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.layer_idx = layer_idx
        self.chunk_size = chunk_size
        self.householder_enabled = householder_enabled
        self.signed_mingru = signed_mingru

        lam_min = torch.zeros(n_heads)
        if n_heads >= 2 and slow_head_floor > 0.0:
            lam_min[-1] = slow_head_floor
            if n_heads >= 3:
                lam_min[-2] = min(0.82, slow_head_floor * 0.85)
        lam_max = torch.full((n_heads,), 0.9995)
        self.register_buffer("lam_min", lam_min)
        self.register_buffer("lam_span", lam_max - lam_min)

        self.norm1 = RMSNorm(d_model)
        self.fused_proj = nn.Linear(d_model, 6 * d_model, bias=False)
        self.conv_qkv = nn.Conv1d(3 * d_model, 3 * d_model, kernel_size=4, groups=3 * d_model, bias=True)
        self.v_res_logit = nn.Parameter(torch.tensor(-1.0))

        self.head_gates = nn.Linear(d_model, 3 * n_heads, bias=True)
        with torch.no_grad():
            if n_heads > 1:
                one_minus_lam = torch.logspace(math.log10(0.45), math.log10(0.002), n_heads)
            else:
                one_minus_lam = torch.tensor([0.01])
            lam_target = (1.0 - one_minus_lam).clamp(min=lam_min + 1e-4, max=lam_max - 1e-4)
            u = ((lam_target - lam_min) / (lam_max - lam_min)).clamp(1e-4, 1.0 - 1e-4)
            self.head_gates.bias[:n_heads].copy_(torch.log(u / (1.0 - u)))
            self.head_gates.bias[n_heads : 2 * n_heads].fill_(0.0)
            self.head_gates.bias[2 * n_heads :].fill_(0.0)

        self.mingru_a_bias = nn.Parameter(torch.zeros(d_model))
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def init_state(
        self,
        batch_size: int,
        device: Union[torch.device, str],
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, torch.Tensor]:
        return {
            "S": torch.zeros(batch_size, self.n_heads, self.d_head, self.d_head, device=device, dtype=dtype),
            "h_gru": torch.zeros(batch_size, self.d_model, device=device, dtype=dtype),
            "conv_buf": torch.zeros(batch_size, 3 * self.d_model, 3, device=device, dtype=dtype),
        }

    def _compute_gates(
        self,
        h_in: torch.Tensor,
        gate_bias_delta: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gates = self.head_gates(h_in)
        if gate_bias_delta is not None:
            gates = gates + gate_bias_delta
        lam_logits, beta_logits, hemi_logits = torch.split(gates, self.n_heads, dim=-1)
        lam = self.lam_min + self.lam_span * torch.sigmoid(lam_logits)
        beta_scale = 2.0 if self.householder_enabled else 1.0
        beta = beta_scale * torch.sigmoid(beta_logits)
        hemi_w = torch.sigmoid(hemi_logits)
        return lam, beta, hemi_w

    def forward(
        self,
        x: torch.Tensor,
        v0: Optional[torch.Tensor] = None,
        state: Optional[dict[str, torch.Tensor]] = None,
        gate_bias_delta: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        B, T, D = x.shape
        h_in = self.norm1(x)
        fused = self.fused_proj(h_in)
        qkv_raw, a_raw, h_tilde, o_gate = torch.split(fused, [3 * D, D, D, D], dim=-1)

        qkv_t = qkv_raw.transpose(1, 2)
        if state is not None:
            conv_in = torch.cat([state["conv_buf"].to(qkv_t.dtype), qkv_t], dim=-1)
        else:
            conv_in = F.pad(qkv_t, (3, 0))
        new_conv_buf = conv_in[:, :, -3:].detach().float()
        qkv = F.silu(self.conv_qkv(conv_in)).transpose(1, 2)
        q, k, v = torch.split(qkv, D, dim=-1)

        if v0 is None:
            v0_out = v
        else:
            alpha = torch.sigmoid(self.v_res_logit)
            v = (1.0 - alpha) * v + alpha * v0
            v0_out = v0

        lam, beta, hemi_w = self._compute_gates(h_in, gate_bias_delta=gate_bias_delta)

        qh = F.normalize(q.view(B, T, self.n_heads, self.d_head).float(), dim=-1, eps=1e-6).to(x.dtype)
        kh = F.normalize(k.view(B, T, self.n_heads, self.d_head).float(), dim=-1, eps=1e-6).to(x.dtype)
        vh = v.view(B, T, self.n_heads, self.d_head)
        S_prev = None if state is None else state["S"]
        y_left, S_new = gated_delta_rule_chunkwise(
            qh, kh, vh, lam, beta, chunk_size=self.chunk_size, state=S_prev
        )

        if self.signed_mingru:
            a_gru = torch.tanh(a_raw + self.mingru_a_bias)
        else:
            a_gru = torch.sigmoid(a_raw + self.mingru_a_bias)
        b_gru = (1.0 - a_gru.abs()) * h_tilde
        h_prev = None if state is None else state["h_gru"]
        y_right_flat, h_new = signed_mingru_parallel_scan(a_gru, b_gru, state=h_prev)
        y_right = y_right_flat.view(B, T, self.n_heads, self.d_head)

        hw = hemi_w.unsqueeze(-1).to(y_left.dtype)
        y = (hw * y_left + (1.0 - hw) * y_right).reshape(B, T, D)
        y = self.out_norm(y) * F.silu(o_gate)
        x = x + self.out_proj(y)

        xn = self.norm2(x)
        g_ff, u_ff = self.w_gate_up(xn).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(g_ff) * u_ff)

        return x, v0_out, {"S": S_new, "h_gru": h_new, "conv_buf": new_conv_buf}

    def step(
        self,
        x_t: torch.Tensor,
        v0_t: Optional[torch.Tensor],
        state: dict[str, torch.Tensor],
        gate_bias_delta: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        B, D = x_t.shape
        h_in = self.norm1(x_t)
        fused = self.fused_proj(h_in)
        qkv_raw, a_raw, h_tilde, o_gate = torch.split(fused, [3 * D, D, D, D], dim=-1)

        conv_win = torch.cat([state["conv_buf"].to(qkv_raw.dtype), qkv_raw.unsqueeze(-1)], dim=-1)
        new_conv_buf = conv_win[:, :, 1:].float()
        w = self.conv_qkv.weight.squeeze(1)
        qkv = F.silu((conv_win * w.unsqueeze(0)).sum(dim=-1) + self.conv_qkv.bias)
        q, k, v = torch.split(qkv, D, dim=-1)

        if v0_t is None:
            v0_out = v
        else:
            alpha = torch.sigmoid(self.v_res_logit)
            v = (1.0 - alpha) * v + alpha * v0_t
            v0_out = v0_t

        lam, beta, hemi_w = self._compute_gates(h_in, gate_bias_delta=gate_bias_delta)

        qh = F.normalize(q.view(B, self.n_heads, self.d_head).float(), dim=-1, eps=1e-6)
        kh = F.normalize(k.view(B, self.n_heads, self.d_head).float(), dim=-1, eps=1e-6)
        vh = v.view(B, self.n_heads, self.d_head).float()

        S = state["S"].float()
        v_pred = torch.einsum("bhij,bhj->bhi", S, kh)
        lt = lam.float().unsqueeze(-1)
        bt = beta.float().unsqueeze(-1)
        delta = bt * (vh - lt * v_pred)
        S_new = lt.unsqueeze(-1) * S + torch.einsum("bhi,bhj->bhij", delta, kh)
        y_left = torch.einsum("bhij,bhj->bhi", S_new, qh).to(x_t.dtype)

        if self.signed_mingru:
            a_gru = torch.tanh(a_raw + self.mingru_a_bias).float()
        else:
            a_gru = torch.sigmoid(a_raw + self.mingru_a_bias).float()
        b_gru = (1.0 - a_gru.abs()) * h_tilde.float()
        h_new = a_gru * state["h_gru"].float() + b_gru
        y_right = h_new.to(x_t.dtype).view(B, self.n_heads, self.d_head)

        hw = hemi_w.unsqueeze(-1).to(x_t.dtype)
        y = (hw * y_left + (1.0 - hw) * y_right).reshape(B, D)
        y = self.out_norm(y) * F.silu(o_gate)
        x_t = x_t + self.out_proj(y)

        xn = self.norm2(x_t)
        g_ff, u_ff = self.w_gate_up(xn).chunk(2, dim=-1)
        x_t = x_t + self.w_down(F.silu(g_ff) * u_ff)

        return x_t, v0_out, {"S": S_new, "h_gru": h_new, "conv_buf": new_conv_buf}


class GenesisV31Baseline(nn.Module):
    """Exact 22,495-parameter GenesisBlock v3.1 (`micro_24k_loop4`: D=32, H=2, d_h=16, 1x4 loops)."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 32,
        n_heads: int = 2,
        n_layers: int = 1,
        d_ff: int = 64,
        looped: bool = True,
        n_loops: int = 4,
        chunk_size: int = 32,
        householder_enabled: bool = True,
        signed_mingru: bool = True,
        slow_head_floor: float = 0.94,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.looped = looped
        self.n_loops = n_loops if looped else 1
        self.effective_depth = n_loops if looped else n_layers

        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.15)

        num_unique = 1 if looped else n_layers
        self.blocks = nn.ModuleList(
            [
                GenesisBlockV31(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    layer_idx=i,
                    chunk_size=chunk_size,
                    householder_enabled=householder_enabled,
                    signed_mingru=signed_mingru,
                    slow_head_floor=slow_head_floor,
                )
                for i in range(num_unique)
            ]
        )
        if looped:
            self.step_embed = nn.Embedding(n_loops, d_model)
            nn.init.zeros_(self.step_embed.weight)
            self.step_gate_bias = nn.Parameter(torch.zeros(n_loops, 3 * n_heads))
        self.final_norm = RMSNorm(d_model)

    def init_states(
        self,
        batch_size: int,
        device: Union[torch.device, str],
        dtype: torch.dtype = torch.float32,
    ) -> list[dict[str, torch.Tensor]]:
        return [
            self.blocks[0 if self.looped else i].init_state(batch_size, device, dtype)
            for i in range(self.effective_depth)
        ]

    def forward(
        self,
        idx: torch.Tensor,
        states: Optional[list[dict[str, torch.Tensor]]] = None,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        x = self.embed(idx)
        v0: Optional[torch.Tensor] = None
        new_states: list[dict[str, torch.Tensor]] = []
        for i in range(self.effective_depth):
            block = self.blocks[0] if self.looped else self.blocks[i]
            g_delta = self.step_gate_bias[i] if self.looped else None
            if self.looped:
                x = x + self.step_embed.weight[i]
            st = None if states is None else states[i]
            x, v0, new_st = block(x, v0=v0, state=st, gate_bias_delta=g_delta)
            new_states.append(new_st)
        h = self.final_norm(x)
        logits = F.linear(h.float(), self.embed.weight.float())
        return logits, new_states

    def step(
        self,
        idx_t: torch.Tensor,
        states: list[dict[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        x = self.embed(idx_t)
        v0: Optional[torch.Tensor] = None
        new_states: list[dict[str, torch.Tensor]] = []
        for i in range(self.effective_depth):
            block = self.blocks[0] if self.looped else self.blocks[i]
            g_delta = self.step_gate_bias[i] if self.looped else None
            if self.looped:
                x = x + self.step_embed.weight[i]
            x, v0, new_st = block.step(x, v0_t=v0, state=states[i], gate_bias_delta=g_delta)
            new_states.append(new_st)
        h = self.final_norm(x)
        logits = F.linear(h.float(), self.embed.weight.float())
        return logits, new_states

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        return {"total": total, "embeddings": emb, "core_blocks": total - emb}

    def state_kb_per_stream(self) -> float:
        d_h = self.d_model // self.n_heads
        floats = self.effective_depth * (self.n_heads * d_h * d_h + self.d_model + 9 * self.d_model)
        return (floats * 4.0) / 1024.0


__all__ = [
    "ByteTransformerBaseline",
    "GenesisBlockV31",
    "GenesisV31Baseline",
    "MarkovBaseline",
    "Muon",
    "RMSNorm",
    "SignedMinGRUBaseline",
    "build_muon_adamw_optimizers",
    "cosine_lr_factor",
    "gated_delta_rule_chunkwise",
    "signed_mingru_parallel_scan",
    "zeropower_via_newtonschulz5",
]
