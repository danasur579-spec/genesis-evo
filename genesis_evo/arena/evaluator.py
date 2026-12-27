"""Anti-cheat Multi-Fidelity Evaluation Arena tuned for NVIDIA T4 (sm_75) and CPU."""

from __future__ import annotations

import hashlib
import math
import queue
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, TypeVar, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from genesis_evo.arena.baselines import (
    ByteTransformerBaseline,
    GenesisV31Baseline,
    MarkovBaseline,
    SignedMinGRUBaseline,
    build_muon_adamw_optimizers,
    cosine_lr_factor,
)
from genesis_evo.arena.tasks import (
    BLIMP_LITE_PAIRS,
    ArenaDatasets,
    sample_mqar_batch,
    sample_parity_batch,
)

if TYPE_CHECKING:
    from genesis_evo.dsl import AlienGenome, AlienLM

try:
    from genesis_evo.dsl import AlienGenome, AlienLM, compile_genome
except ImportError:
    AlienGenome = Any  # type: ignore[misc, assignment]
    AlienLM = Any  # type: ignore[misc, assignment]
    compile_genome = None  # type: ignore[assignment]

T = TypeVar("T")
R = TypeVar("R")

# Transparent composite fitness weights (higher is better):
#   fitness = 0.55 * lm_score + 0.225 * parity_ood + 0.225 * mqar_acc
# where lm_score = max(-1.0, (8.0 - val_bpb) / max(8.0 - min(zlib_val_bpb, 6.0), 2.0)).
FITNESS_LM_WEIGHT: float = 0.55
FITNESS_PARITY_WEIGHT: float = 0.225
FITNESS_MQAR_WEIGHT: float = 0.225


def compute_fitness(
    val_bpb: float,
    parity_ood: float,
    mqar_acc: float,
    zlib_val_bpb: float = 2.0,
) -> float:
    """Compute composite Arena fitness (higher is better).

    Normalizes validation BPB between uniform entropy (8.0 BPB -> 0.0) and
    the corpus zlib-9 compression reference (zlib_val_bpb -> 1.0, surpassing zlib -> >1.0),
    combined with OOD running-XOR parity accuracy and multi-query associative recall.
    """
    if not (math.isfinite(val_bpb) and math.isfinite(parity_ood) and math.isfinite(mqar_acc)):
        return -1.0
    denom = max(8.0 - min(float(zlib_val_bpb), 6.0), 2.0)
    lm_score = max(-1.0, (8.0 - float(val_bpb)) / denom)
    return float(
        FITNESS_LM_WEIGHT * lm_score
        + FITNESS_PARITY_WEIGHT * float(parity_ood)
        + FITNESS_MQAR_WEIGHT * float(mqar_acc)
    )


def compute_algo_tier(parity_ood: float, mqar_acc: float) -> int:
    """Bin combined algorithmic score `0.5 * parity_ood + 0.5 * mqar_acc` into tier 0..3."""
    score = 0.5 * (float(parity_ood) + float(mqar_acc))
    if score < 0.25:
        return 0
    if score < 0.55:
        return 1
    if score < 0.80:
        return 2
    return 3


@dataclass
class EvalConfig:
    """Multi-fidelity Arena hyperparameters tuned for NVIDIA T4 (`sm_75`)."""

    target_params: int = 22500
    param_tolerance: float = 0.15
    stage1_lm_steps: int = 120
    stage1_parity_steps: int = 80
    stage1_mqar_steps: int = 120
    stage1_batch_size: int = 64
    stage1_seq_len: int = 128
    stage2_lm_steps: int = 800
    stage2_seq_len: int = 256
    use_amp_fp16: bool = True
    num_streams: int = 1
    muon_lr: float = 0.03
    adam_lr: float = 1e-2
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    stage1_eval_batches: int = 8
    stage2_batch_size: int = 64
    stage2_eval_batches: int = 16
    stage2_parity_steps: int = 160
    stage2_mqar_steps: int = 240
    parity_id_len: int = 16
    parity_ood_len: int = 32
    parity_eval_batch: int = 128
    mqar_num_pairs: int = 6
    mqar_distractor_len: int = 16
    mqar_eval_batch: int = 128
    stage0_seq_len: int = 48
    stage0_long_seq_len: int = 256
    stage0_min_grad_coverage: float = 0.65
    seed: int = 42

    @classmethod
    def fast_cpu_preset(cls) -> "EvalConfig":
        """Lightweight preset for rapid CPU unit testing and end-to-end smoke runs."""
        return cls(
            target_params=22500,
            param_tolerance=0.15,
            stage1_lm_steps=12,
            stage1_parity_steps=10,
            stage1_mqar_steps=12,
            stage1_batch_size=16,
            stage1_seq_len=64,
            stage1_eval_batches=3,
            stage2_lm_steps=24,
            stage2_batch_size=16,
            stage2_seq_len=128,
            stage2_eval_batches=4,
            stage2_parity_steps=16,
            stage2_mqar_steps=20,
            parity_id_len=16,
            parity_ood_len=32,
            parity_eval_batch=32,
            mqar_num_pairs=6,
            mqar_distractor_len=16,
            mqar_eval_batch=32,
            use_amp_fp16=False,
            num_streams=1,
            muon_lr=0.03,
            adam_lr=1e-2,
        )


@dataclass
class EvalResult:
    """Complete evaluation scorecard for a genome or reference model."""

    genome_id: str
    stage_reached: int = 0
    passed_stage0: bool = False
    fail_reason: str = ""
    param_count: int = 0
    d_model: int = 0
    n_heads: int = 0
    state_kb: float = 0.0
    val_bpb: float = 8.0
    ood_bpb: float = 8.0
    parity_id: float = 0.0
    parity_ood: float = 0.0
    mqar_acc: float = 0.0
    blimp_acc: float = 0.0
    streaming_max_diff: float = 0.0
    throughput_bps: float = 0.0
    fitness: float = -1.0
    behavior: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": str(self.genome_id),
            "stage_reached": int(self.stage_reached),
            "passed_stage0": bool(self.passed_stage0),
            "fail_reason": str(self.fail_reason),
            "param_count": int(self.param_count),
            "d_model": int(self.d_model),
            "n_heads": int(self.n_heads),
            "state_kb": float(self.state_kb),
            "val_bpb": float(self.val_bpb),
            "ood_bpb": float(self.ood_bpb),
            "parity_id": float(self.parity_id),
            "parity_ood": float(self.parity_ood),
            "mqar_acc": float(self.mqar_acc),
            "blimp_acc": float(self.blimp_acc),
            "streaming_max_diff": float(self.streaming_max_diff),
            "throughput_bps": float(self.throughput_bps),
            "fitness": float(self.fitness),
            "behavior": dict(self.behavior),
            "elapsed_s": float(self.elapsed_s),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalResult":
        return cls(
            genome_id=str(data.get("genome_id", "")),
            stage_reached=int(data.get("stage_reached", 0)),
            passed_stage0=bool(data.get("passed_stage0", False)),
            fail_reason=str(data.get("fail_reason", "")),
            param_count=int(data.get("param_count", 0)),
            d_model=int(data.get("d_model", 0)),
            n_heads=int(data.get("n_heads", 0)),
            state_kb=float(data.get("state_kb", 0.0)),
            val_bpb=float(data.get("val_bpb", 8.0)),
            ood_bpb=float(data.get("ood_bpb", 8.0)),
            parity_id=float(data.get("parity_id", 0.0)),
            parity_ood=float(data.get("parity_ood", 0.0)),
            mqar_acc=float(data.get("mqar_acc", 0.0)),
            blimp_acc=float(data.get("blimp_acc", 0.0)),
            streaming_max_diff=float(data.get("streaming_max_diff", 0.0)),
            throughput_bps=float(data.get("throughput_bps", 0.0)),
            fitness=float(data.get("fitness", -1.0)),
            behavior=dict(data.get("behavior", {}) or {}),
            elapsed_s=float(data.get("elapsed_s", 0.0)),
        )


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, tuple):
        return output[0]
    return output


def _extract_param_count(model: nn.Module) -> int:
    if hasattr(model, "count_parameters") and callable(model.count_parameters):
        cp = model.count_parameters()
        if isinstance(cp, dict) and "total" in cp:
            return int(cp["total"])
        if isinstance(cp, int):
            return cp
    return int(sum(p.numel() for p in model.parameters()))


def _extract_state_kb(model: nn.Module) -> float:
    if hasattr(model, "state_kb_per_stream") and callable(model.state_kb_per_stream):
        try:
            return float(model.state_kb_per_stream())
        except Exception:
            return 0.0
    return 0.0


def stage0_physics_check(
    model: nn.Module,
    device: Union[torch.device, str],
    seq_len: int = 48,
    *,
    long_seq_len: int = 256,
    min_grad_coverage: float = 0.65,
    causality_tol: float = 1e-5,
) -> tuple[bool, str]:
    """Anti-cheat Stage 0 physics verification before spending training compute.

    Verifies:
      1. Strict Causality Guard: perturbing `x[:, seq_len//2:]` produces `< 1e-5` change
         in `logits[:, :seq_len//2]`. Immediately rejects any future-leaking module.
      2. Finite Forward/Backward & Gradient Coverage: finite cross-entropy loss, finite
         gradients, and `>= 65%` of trainable parameters receive nonzero gradients.
      3. Long-Horizon Stability: forward pass at `T = 256` remains finite with
         `max |logits| < 1e4`.
    """
    dev = torch.device(device)
    was_training = model.training
    half = max(1, seq_len // 2)
    gen = torch.Generator(device="cpu").manual_seed(104729)

    try:
        # 1. Strict Causality Guard (FP32, eval mode)
        model.eval()
        with torch.no_grad():
            x = torch.randint(0, 256, (2, seq_len), generator=gen, dtype=torch.long).to(dev)
            delta = torch.randint(1, 255, (2, seq_len - half), generator=gen, dtype=torch.long).to(dev)
            x_pert = x.clone()
            x_pert[:, half:] = (x[:, half:] + delta) % 256

            logits_a = _extract_logits(model(x)).float()
            logits_b = _extract_logits(model(x_pert)).float()

            if logits_a.ndim != 3 or logits_a.shape[0] != 2 or logits_a.shape[1] != seq_len:
                return False, f"invalid_logits_shape: {tuple(logits_a.shape)}"
            if not torch.isfinite(logits_a).all() or not torch.isfinite(logits_b).all():
                return False, "non_finite_causality_logits"

            max_diff = float((logits_a[:, :half] - logits_b[:, :half]).abs().max().item())
            if not math.isfinite(max_diff) or max_diff >= causality_tol:
                return False, f"causality_violation: max_diff={max_diff:.3e}"

        # 2. Finite Forward/Backward & Gradient Coverage
        model.train()
        model.zero_grad(set_to_none=True)
        x_tr = torch.randint(0, 256, (2, seq_len), generator=gen, dtype=torch.long).to(dev)
        y_tr = torch.randint(0, 256, (2, seq_len), generator=gen, dtype=torch.long).to(dev)

        logits_tr = _extract_logits(model(x_tr)).float()
        if not torch.isfinite(logits_tr).all():
            return False, "non_finite_train_logits"

        loss = F.cross_entropy(logits_tr.reshape(-1, logits_tr.size(-1)), y_tr.reshape(-1))
        if not torch.isfinite(loss):
            return False, "non_finite_loss"

        loss.backward()

        total_numel = 0
        active_numel = 0
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            numel = p.numel()
            total_numel += numel
            if p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    return False, f"non_finite_grad: {name}"
                if bool((p.grad != 0).any().item()):
                    active_numel += numel

        model.zero_grad(set_to_none=True)
        if total_numel > 0:
            coverage = active_numel / float(total_numel)
            if coverage < min_grad_coverage:
                return False, f"low_grad_coverage: {coverage:.3f} < {min_grad_coverage:.2f}"

        # 3. Long-Horizon Stability (T = 256)
        model.eval()
        with torch.no_grad():
            x_long = torch.randint(0, 256, (1, long_seq_len), generator=gen, dtype=torch.long).to(dev)
            logits_long = _extract_logits(model(x_long)).float()
            if not torch.isfinite(logits_long).all():
                return False, "long_horizon_non_finite"
            max_abs = float(logits_long.abs().max().item())
            if not math.isfinite(max_abs) or max_abs >= 1e4:
                return False, f"long_horizon_instability: max_abs={max_abs:.3e}"

        return True, ""
    except Exception as exc:
        model.zero_grad(set_to_none=True)
        return False, f"runtime_error: {type(exc).__name__}: {exc}"
    finally:
        model.train(was_training)


class T4StreamPool:
    """Multi-CUDA-stream execution pool for concurrent Stage 1 evaluations on T4, with CPU fallback."""

    def __init__(self, device: torch.device, num_streams: int = 2) -> None:
        self.device = torch.device(device)
        self.num_streams = max(1, int(num_streams))
        self.use_cuda_streams = (self.device.type == "cuda") and (self.num_streams > 1)

    def map(self, fn: Callable[[T], R], items: Sequence[T]) -> list[R]:
        if not items:
            return []
        if not self.use_cuda_streams or len(items) == 1:
            return [fn(item) for item in items]

        n_workers = min(self.num_streams, len(items))
        stream_queue: queue.Queue[torch.cuda.Stream] = queue.Queue()
        for _ in range(n_workers):
            stream_queue.put(torch.cuda.Stream(device=self.device))

        def _worker(item: T) -> R:
            stream = stream_queue.get()
            try:
                with torch.cuda.stream(stream):
                    result = fn(item)
                stream.synchronize()
                return result
            finally:
                stream_queue.put(stream)

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            return list(pool.map(_worker, items))


def _seed_from_id(base_seed: int, key: str) -> int:
    digest = hashlib.blake2b(f"{base_seed}:{key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**31 - 1)


def _has_params(optimizer: Any) -> bool:
    return bool(getattr(optimizer, "param_groups", None))


def _set_lr(optimizer: Any, base_lr: float, factor: float) -> None:
    for group in getattr(optimizer, "param_groups", ()):
        group["lr"] = base_lr * factor


class ArenaEvaluator:
    """Multi-fidelity anti-cheat evaluator for AlienGenomes and reference baselines."""

    def __init__(
        self,
        datasets: ArenaDatasets,
        config: Optional[EvalConfig] = None,
        device: Optional[Union[torch.device, str]] = None,
    ) -> None:
        self.datasets = datasets
        self.config = config if config is not None else EvalConfig()
        self.device = torch.device(device) if device is not None else datasets.device
        self.stream_pool = T4StreamPool(self.device, num_streams=self.config.num_streams)

    def _use_amp(self) -> bool:
        return bool(self.config.use_amp_fp16 and self.device.type == "cuda")

    def _make_generator(self, seed: int) -> torch.Generator:
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))
        return gen

    def _train_lm(
        self,
        model: nn.Module,
        steps: int,
        batch_size: int,
        seq_len: int,
        seed: int,
    ) -> bool:
        """Train model on GPU-resident byte corpus. Returns False if training diverged."""
        cfg = self.config
        use_amp = self._use_amp()
        opt_muon, opt_adam = build_muon_adamw_optimizers(
            model,
            muon_lr=cfg.muon_lr,
            adam_lr=cfg.adam_lr,
            weight_decay=cfg.weight_decay,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
        gen = self._make_generator(seed)
        warmup = max(1, min(steps // 6, 40))

        model.train()
        nan_streak = 0
        for step in range(steps):
            factor = cosine_lr_factor(step, warmup_steps=warmup, max_steps=max(1, steps), min_ratio=0.05)
            _set_lr(opt_muon, cfg.muon_lr, factor)
            _set_lr(opt_adam, cfg.adam_lr, factor)

            xb, yb = self.datasets.sample_lm_batch("train", batch_size, seq_len, rng_or_generator=gen)
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = _extract_logits(model(xb))
                    loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1))
            else:
                logits = _extract_logits(model(xb))
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1))

            if not torch.isfinite(loss):
                nan_streak += 1
                if nan_streak >= 5:
                    return False
                continue
            nan_streak = 0

            if scaler is not None:
                scaler.scale(loss).backward()
                if _has_params(opt_muon):
                    scaler.unscale_(opt_muon)
                if _has_params(opt_adam):
                    scaler.unscale_(opt_adam)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                if _has_params(opt_muon):
                    scaler.step(opt_muon)
                if _has_params(opt_adam):
                    scaler.step(opt_adam)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt_muon.step()
                opt_adam.step()
        return True

    @torch.no_grad()
    def _eval_lm_split(
        self,
        model: nn.Module,
        split: str,
        batch_size: int,
        seq_len: int,
        num_batches: int,
        seed: int,
    ) -> tuple[float, float]:
        """Return `(bpb, oscillation_index)` on `split`."""
        model.eval()
        use_amp = self._use_amp()
        gen = self._make_generator(seed)
        losses: list[float] = []
        osc_vals: list[float] = []

        for b_idx in range(max(1, num_batches)):
            xb, yb = self.datasets.sample_lm_batch(split, batch_size, seq_len, rng_or_generator=gen)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = _extract_logits(model(xb))
            else:
                logits = _extract_logits(model(xb))
            logits_f = logits.float()
            loss = F.cross_entropy(logits_f.reshape(-1, logits_f.size(-1)), yb.reshape(-1))
            val = float(loss.item())
            if not math.isfinite(val):
                return 8.0, 0.0
            losses.append(val / math.log(2.0))

            if b_idx == 0 and logits_f.size(1) >= 2:
                centered = logits_f - logits_f.mean(dim=1, keepdim=True)
                sign_changes = ((centered[:, 1:, :] * centered[:, :-1, :]) < 0.0).float().mean().item()
                if math.isfinite(sign_changes):
                    osc_vals.append(float(sign_changes))

        bpb = float(sum(losses) / max(1, len(losses)))
        osc = float(sum(osc_vals) / max(1, len(osc_vals))) if osc_vals else 0.0
        return bpb, osc

    @torch.no_grad()
    def _eval_blimp(self, model: nn.Module) -> float:
        """Evaluate 60-pair BLiMP-Lite accuracy (fraction in `[0.0, 1.0]`)."""
        model.eval()
        correct = 0
        for _, good, bad in BLIMP_LITE_PAIRS:
            scores = []
            for text in (good, bad):
                raw = list(text.encode("ascii", errors="ignore"))
                if len(raw) < 2:
                    scores.append(8.0)
                    continue
                idx = torch.tensor([raw], device=self.device, dtype=torch.long)
                logits = _extract_logits(model(idx[:, :-1])).float()
                bpb = float(F.cross_entropy(logits[0], idx[0, 1:]).item() / math.log(2.0))
                scores.append(bpb if math.isfinite(bpb) else 8.0)
            if scores[0] < scores[1]:
                correct += 1
        return float(correct / max(1, len(BLIMP_LITE_PAIRS)))

    @torch.no_grad()
    def _check_streaming_equivalence(self, model: nn.Module, seq_len: int = 32) -> float:
        """Compare `forward(idx)` against byte-by-byte `step(idx_t, states)` in FP32."""
        if not (hasattr(model, "init_states") and hasattr(model, "step")):
            return -1.0
        model.eval()
        gen = self._make_generator(self.config.seed + 777)
        tx = torch.randint(0, 256, (2, seq_len), device=self.device, generator=gen, dtype=torch.long)
        try:
            lp = _extract_logits(model(tx)).float()
            states = model.init_states(2, self.device, dtype=torch.float32)
            step_logits = []
            for t in range(seq_len):
                lt, states = model.step(tx[:, t], states)
                step_logits.append(lt.float())
            ls = torch.stack(step_logits, dim=1)
            diff = float((lp - ls).abs().max().item())
            return diff if math.isfinite(diff) else float("inf")
        except Exception:
            return float("inf")

    @torch.no_grad()
    def _measure_throughput(
        self,
        model: nn.Module,
        batch_size: int,
        seq_len: int,
        iters: int = 4,
    ) -> float:
        """Measure inference forward throughput in bytes/second."""
        model.eval()
        use_amp = self._use_amp()
        xb, _ = self.datasets.sample_lm_batch("val", batch_size, seq_len)

        # Warmup pass
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _ = model(xb)
        else:
            _ = model(xb)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _ = model(xb)
            else:
                _ = model(xb)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        dt = max(time.perf_counter() - t0, 1e-6)
        return float((iters * batch_size * seq_len) / dt)

    def _train_and_eval_parity(
        self,
        model: nn.Module,
        steps: int,
        batch_size: int,
        seed: int,
    ) -> tuple[float, float]:
        """Train on running XOR parity at `parity_id_len` and test ID + OOD length generalization."""
        cfg = self.config
        use_amp = self._use_amp()
        opt_muon, opt_adam = build_muon_adamw_optimizers(
            model,
            muon_lr=cfg.muon_lr,
            adam_lr=cfg.adam_lr,
            weight_decay=0.0,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
        gen = self._make_generator(seed)
        warmup = max(1, min(steps // 6, 20))

        model.train()
        nan_streak = 0
        for step in range(steps):
            factor = cosine_lr_factor(step, warmup_steps=warmup, max_steps=max(1, steps), min_ratio=0.1)
            _set_lr(opt_muon, cfg.muon_lr, factor)
            _set_lr(opt_adam, cfg.adam_lr, factor)

            x_asc, y_asc = sample_parity_batch(batch_size, cfg.parity_id_len, self.device, generator=gen)
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = _extract_logits(model(x_asc))
                    loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y_asc.reshape(-1))
            else:
                logits = _extract_logits(model(x_asc))
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y_asc.reshape(-1))

            if not torch.isfinite(loss):
                nan_streak += 1
                if nan_streak >= 5:
                    return 0.5, 0.5
                continue
            nan_streak = 0

            if scaler is not None:
                scaler.scale(loss).backward()
                if _has_params(opt_muon):
                    scaler.unscale_(opt_muon)
                if _has_params(opt_adam):
                    scaler.unscale_(opt_adam)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                if _has_params(opt_muon):
                    scaler.step(opt_muon)
                if _has_params(opt_adam):
                    scaler.step(opt_adam)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt_muon.step()
                opt_adam.step()

        model.eval()
        accs: list[float] = []
        eval_gen = self._make_generator(seed + 101)
        b0, b1 = ord("0"), ord("1")
        with torch.no_grad():
            for seq_len in (cfg.parity_id_len, cfg.parity_ood_len):
                x_asc, y_asc = sample_parity_batch(cfg.parity_eval_batch, seq_len, self.device, generator=eval_gen)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = _extract_logits(model(x_asc))
                else:
                    logits = _extract_logits(model(x_asc))
                logits_f = logits.float()
                if not torch.isfinite(logits_f).all():
                    accs.append(0.5)
                    continue
                pred_bit = (logits_f[:, :, b1] > logits_f[:, :, b0]).long()
                true_bit = y_asc - b0
                accs.append(float((pred_bit == true_bit).float().mean().item()))
        return accs[0], accs[1]

    def _train_and_eval_mqar(
        self,
        model: nn.Module,
        steps: int,
        batch_size: int,
        seed: int,
    ) -> float:
        """Train and evaluate Multi-Query Associative Recall accuracy (fraction in `[0.0, 1.0]`)."""
        cfg = self.config
        use_amp = self._use_amp()
        opt_muon, opt_adam = build_muon_adamw_optimizers(
            model,
            muon_lr=cfg.muon_lr,
            adam_lr=cfg.adam_lr,
            weight_decay=0.0,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
        gen = self._make_generator(seed)
        warmup = max(1, min(steps // 6, 20))

        model.train()
        nan_streak = 0
        for step in range(steps):
            factor = cosine_lr_factor(step, warmup_steps=warmup, max_steps=max(1, steps), min_ratio=0.1)
            _set_lr(opt_muon, cfg.muon_lr, factor)
            _set_lr(opt_adam, cfg.adam_lr, factor)

            seq, qpos, tgts = sample_mqar_batch(
                batch_size,
                num_pairs=cfg.mqar_num_pairs,
                distractor_len=cfg.mqar_distractor_len,
                device=self.device,
                generator=gen,
            )
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            b_idx = torch.arange(batch_size, device=self.device).unsqueeze(1).expand_as(qpos)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = _extract_logits(model(seq[:, :-1]))
                    q_logits = logits[b_idx, qpos].float()
                    loss = F.cross_entropy(q_logits.reshape(-1, q_logits.size(-1)), tgts.reshape(-1))
            else:
                logits = _extract_logits(model(seq[:, :-1]))
                q_logits = logits[b_idx, qpos].float()
                loss = F.cross_entropy(q_logits.reshape(-1, q_logits.size(-1)), tgts.reshape(-1))

            if not torch.isfinite(loss):
                nan_streak += 1
                if nan_streak >= 5:
                    return 0.1
                continue
            nan_streak = 0

            if scaler is not None:
                scaler.scale(loss).backward()
                if _has_params(opt_muon):
                    scaler.unscale_(opt_muon)
                if _has_params(opt_adam):
                    scaler.unscale_(opt_adam)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                if _has_params(opt_muon):
                    scaler.step(opt_muon)
                if _has_params(opt_adam):
                    scaler.step(opt_adam)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt_muon.step()
                opt_adam.step()

        model.eval()
        eval_gen = self._make_generator(seed + 202)
        with torch.no_grad():
            seq, qpos, tgts = sample_mqar_batch(
                cfg.mqar_eval_batch,
                num_pairs=cfg.mqar_num_pairs,
                distractor_len=cfg.mqar_distractor_len,
                device=self.device,
                generator=eval_gen,
            )
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = _extract_logits(model(seq[:, :-1]))
            else:
                logits = _extract_logits(model(seq[:, :-1]))
            b_idx = torch.arange(cfg.mqar_eval_batch, device=self.device).unsqueeze(1).expand_as(qpos)
            q_logits = logits[b_idx, qpos].float()
            if not torch.isfinite(q_logits).all():
                return 0.1
            return float((q_logits.argmax(dim=-1) == tgts).float().mean().item())

    def evaluate_model(
        self,
        model: nn.Module,
        model_id: str,
        max_stage: int = 1,
        *,
        dynamics_class: int = 0,
        topology_class: int = 0,
        d_model: int = 0,
        n_heads: int = 0,
        enforce_param_cap: bool = True,
    ) -> EvalResult:
        """Run Stage 0 -> Stage 1 -> optional Stage 2 on any causal byte-level `nn.Module`."""
        t0 = time.perf_counter()
        cfg = self.config
        model = model.to(self.device)
        param_count = _extract_param_count(model)
        d_m = int(d_model or getattr(model, "d_model", 0))
        n_h = int(n_heads or getattr(model, "n_heads", 0))
        state_kb = _extract_state_kb(model)

        base_behavior = {
            "dynamics_class": int(dynamics_class),
            "algo_tier": 0,
            "topology_class": int(topology_class),
            "oscillation_index": 0.0,
        }

        if enforce_param_cap:
            max_allowed = int(cfg.target_params * (1.0 + cfg.param_tolerance + 0.05))
            if param_count > max_allowed:
                return EvalResult(
                    genome_id=model_id,
                    stage_reached=0,
                    passed_stage0=False,
                    fail_reason=f"param_budget_exceeded: {param_count} > {max_allowed}",
                    param_count=param_count,
                    d_model=d_m,
                    n_heads=n_h,
                    state_kb=state_kb,
                    behavior=base_behavior,
                    elapsed_s=time.perf_counter() - t0,
                )

        passed, reason = stage0_physics_check(
            model,
            self.device,
            seq_len=cfg.stage0_seq_len,
            long_seq_len=cfg.stage0_long_seq_len,
            min_grad_coverage=cfg.stage0_min_grad_coverage,
        )
        if not passed:
            return EvalResult(
                genome_id=model_id,
                stage_reached=0,
                passed_stage0=False,
                fail_reason=reason,
                param_count=param_count,
                d_model=d_m,
                n_heads=n_h,
                state_kb=state_kb,
                behavior=base_behavior,
                elapsed_s=time.perf_counter() - t0,
            )

        if max_stage <= 0:
            return EvalResult(
                genome_id=model_id,
                stage_reached=0,
                passed_stage0=True,
                param_count=param_count,
                d_model=d_m,
                n_heads=n_h,
                state_kb=state_kb,
                fitness=0.0,
                behavior=base_behavior,
                elapsed_s=time.perf_counter() - t0,
            )

        # Snapshot initial weights on device (~90 KB) to isolate LM, Parity, and MQAR probes cleanly
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        seed_base = _seed_from_id(cfg.seed, model_id)

        is_stage2 = max_stage >= 2
        lm_steps = cfg.stage2_lm_steps if is_stage2 else cfg.stage1_lm_steps
        lm_seq = cfg.stage2_seq_len if is_stage2 else cfg.stage1_seq_len
        lm_bs = cfg.stage2_batch_size if is_stage2 else cfg.stage1_batch_size
        eval_batches = cfg.stage2_eval_batches if is_stage2 else cfg.stage1_eval_batches
        parity_steps = cfg.stage2_parity_steps if is_stage2 else cfg.stage1_parity_steps
        mqar_steps = cfg.stage2_mqar_steps if is_stage2 else cfg.stage1_mqar_steps

        try:
            # 1. Byte-Level Language Modeling
            lm_ok = self._train_lm(model, steps=lm_steps, batch_size=lm_bs, seq_len=lm_seq, seed=seed_base)
            if lm_ok:
                val_bpb, osc_idx = self._eval_lm_split(
                    model, "val", batch_size=lm_bs, seq_len=lm_seq, num_batches=eval_batches, seed=seed_base + 11
                )
                throughput_bps = self._measure_throughput(model, batch_size=min(lm_bs, 32), seq_len=lm_seq)
            else:
                val_bpb, osc_idx, throughput_bps = 8.0, 0.0, 0.0

            ood_bpb = 8.0
            blimp_acc = 0.0
            streaming_diff = 0.0
            if is_stage2 and lm_ok:
                ood_bpb, _ = self._eval_lm_split(
                    model, "ood_val", batch_size=lm_bs, seq_len=lm_seq, num_batches=eval_batches, seed=seed_base + 23
                )
                blimp_acc = self._eval_blimp(model)
                streaming_diff = self._check_streaming_equivalence(model, seq_len=32)

            # 2. OOD Running-XOR Parity Probe (fresh init)
            model.load_state_dict(init_sd)
            parity_id, parity_ood = self._train_and_eval_parity(
                model, steps=parity_steps, batch_size=cfg.stage1_batch_size, seed=seed_base + 37
            )

            # 3. Byte MQAR Probe (fresh init)
            model.load_state_dict(init_sd)
            mqar_acc = self._train_and_eval_mqar(
                model, steps=mqar_steps, batch_size=cfg.stage1_batch_size, seed=seed_base + 53
            )
        except Exception as exc:
            model.zero_grad(set_to_none=True)
            if self.device.type == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            return EvalResult(
                genome_id=model_id,
                stage_reached=0,
                passed_stage0=False,
                fail_reason=f"stage_runtime_error: {type(exc).__name__}: {exc}",
                param_count=param_count,
                d_model=d_m,
                n_heads=n_h,
                state_kb=state_kb,
                behavior=base_behavior,
                elapsed_s=time.perf_counter() - t0,
            )

        fitness = compute_fitness(val_bpb, parity_ood, mqar_acc, zlib_val_bpb=self.datasets.zlib_val_bpb)
        algo_tier = compute_algo_tier(parity_ood, mqar_acc)
        behavior = {
            "dynamics_class": int(dynamics_class),
            "algo_tier": int(algo_tier),
            "topology_class": int(topology_class),
            "oscillation_index": float(osc_idx),
        }

        return EvalResult(
            genome_id=model_id,
            stage_reached=2 if is_stage2 else 1,
            passed_stage0=True,
            fail_reason="",
            param_count=param_count,
            d_model=d_m,
            n_heads=n_h,
            state_kb=state_kb,
            val_bpb=val_bpb,
            ood_bpb=ood_bpb,
            parity_id=parity_id,
            parity_ood=parity_ood,
            mqar_acc=mqar_acc,
            blimp_acc=blimp_acc,
            streaming_max_diff=streaming_diff,
            throughput_bps=throughput_bps,
            fitness=fitness,
            behavior=behavior,
            elapsed_s=time.perf_counter() - t0,
        )

    def evaluate_genome(self, genome: AlienGenome, max_stage: int = 1) -> EvalResult:
        """Compile an `AlienGenome` and evaluate it through Stage 0 -> Stage 1 -> Stage 2."""
        t0 = time.perf_counter()
        cfg = self.config
        dyn_cls = int(genome.dynamics_class())
        topo_cls = int(genome.topology_class())

        compiler_fn = compile_genome
        if compiler_fn is None:
            from genesis_evo.dsl import AlienLM as _AlienLM, compile_genome as compiler_fn
        else:
            _AlienLM = AlienLM

        try:
            model, spec_info = compiler_fn(
                genome,
                target_params=cfg.target_params,
                tolerance=cfg.param_tolerance,
                vocab_size=256,
                max_seq_len=max(cfg.stage2_seq_len, cfg.stage0_long_seq_len),
            )
        except Exception as exc:
            return EvalResult(
                genome_id=genome.genome_id,
                stage_reached=0,
                passed_stage0=False,
                fail_reason=f"compile_error: {type(exc).__name__}: {exc}",
                behavior={
                    "dynamics_class": dyn_cls,
                    "algo_tier": 0,
                    "topology_class": topo_cls,
                    "oscillation_index": 0.0,
                },
                elapsed_s=time.perf_counter() - t0,
            )

        assert isinstance(model, _AlienLM)
        d_model = int(spec_info.get("d_model", getattr(model, "d_model", 0)))
        n_heads = int(spec_info.get("n_heads", getattr(model, "n_heads", 0)))

        res = self.evaluate_model(
            model,
            model_id=genome.genome_id,
            max_stage=max_stage,
            dynamics_class=dyn_cls,
            topology_class=topo_cls,
            d_model=d_model,
            n_heads=n_heads,
            enforce_param_cap=True,
        )
        res.elapsed_s = time.perf_counter() - t0
        return res

    def evaluate_batch_stage1(self, genomes: list[AlienGenome]) -> list[EvalResult]:
        """Evaluate a batch of genomes at Stage 1 using T4 multi-CUDA-stream concurrency."""
        return self.stream_pool.map(lambda g: self.evaluate_genome(g, max_stage=1), genomes)

    def evaluate_all_baselines(self, max_stage: int = 1) -> dict[str, dict[str, Any]]:
        """Benchmark Markov (1B/2B/3B/5B + Backoff), ByteTransformer, SignedMinGRU, and GenesisV31."""
        results: dict[str, dict[str, Any]] = {}

        # 1. Pure Statistical Byte-Level Markov Chains (0 neural params)
        t_markov = time.perf_counter()
        markov = MarkovBaseline(orders=(1, 2, 3, 5))
        markov.fit(self.datasets.train_bytes)
        markov_eval = markov.evaluate(self.datasets)
        markov_elapsed = time.perf_counter() - t_markov

        for key, entry in markov_eval.items():
            # Fixed-context statistical Markov chains have random algorithmic generalization
            # beyond their window (parity=0.50, 10-way MQAR=0.10).
            parity_ood = 0.50
            mqar_acc = 0.10
            val_bpb = float(entry["val_bpb"])
            results[key] = {
                "name": entry["name"],
                "order": entry["order"],
                "param_count": 0,
                "num_contexts": int(entry["num_contexts"]),
                "state_kb": 0.0,
                "val_bpb": val_bpb,
                "ood_bpb": float(entry["ood_bpb"]),
                "parity_id": 0.50,
                "parity_ood": parity_ood,
                "mqar_acc": mqar_acc,
                "algo_score": 0.5 * (parity_ood + mqar_acc),
                "blimp_acc": float(entry["blimp_acc"]),
                "streaming_max_diff": 0.0,
                "throughput_bps": 0.0,
                "fitness": compute_fitness(
                    val_bpb, parity_ood, mqar_acc, zlib_val_bpb=self.datasets.zlib_val_bpb
                ),
                "stage_reached": max_stage,
                "passed_stage0": True,
                "elapsed_s": markov_elapsed,
            }

        # 2. Neural Matched-Parameter Reference Baselines (~22.5K params)
        neural_specs: list[tuple[str, str, nn.Module, int, int]] = [
            (
                "byte_transformer",
                "ByteTransformer (~22.5K)",
                ByteTransformerBaseline(vocab_size=256, target_params=self.config.target_params),
                0,
                0,
            ),
            (
                "signed_mingru",
                "SignedMinGRU (~22.5K)",
                SignedMinGRUBaseline(vocab_size=256, target_params=self.config.target_params),
                1,
                0,
            ),
            (
                "genesis_v31",
                "GenesisBlock v3.1 (22,495)",
                GenesisV31Baseline(vocab_size=256),
                3,
                1,
            ),
        ]

        for key, label, model, dyn_cls, topo_cls in neural_specs:
            res = self.evaluate_model(
                model,
                model_id=key,
                max_stage=max_stage,
                dynamics_class=dyn_cls,
                topology_class=topo_cls,
                enforce_param_cap=False,
            )
            entry_dict = res.to_dict()
            entry_dict["name"] = label
            entry_dict["algo_score"] = 0.5 * (res.parity_ood + res.mqar_acc)
            results[key] = entry_dict

        return results


__all__ = [
    "ArenaEvaluator",
    "EvalConfig",
    "EvalResult",
    "FITNESS_LM_WEIGHT",
    "FITNESS_MQAR_WEIGHT",
    "FITNESS_PARITY_WEIGHT",
    "T4StreamPool",
    "compute_algo_tier",
    "compute_fitness",
    "stage0_physics_check",
]
