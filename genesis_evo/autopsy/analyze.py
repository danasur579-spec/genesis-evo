"""Mechanistic autopsy, empirical dynamics probes, standalone export, and publication plots."""

from __future__ import annotations

import math
import os
import re
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from genesis_evo.arena import ArenaDatasets, EvalResult
from genesis_evo.dsl import (
    AlienGenome,
    compile_genome,
    export_latex_equations,
    export_standalone_pytorch,
)
from genesis_evo.evolution.map_elites import (
    ALGO_TIER_LABELS,
    DYNAMICS_LABELS,
    TOPOLOGY_LABELS,
    MapElitesArchive,
)

JACOBIAN_LAGS: tuple[int, ...] = (1, 4, 16, 64)


def _sanitize_identifier(raw: str, fallback: str = "alien") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw or "")).strip("_")
    return cleaned or fallback


def _camel_class_name(genome_id: str) -> str:
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", str(genome_id or "")) if t]
    if not tokens:
        return "DiscoveredAlienLM"
    camel = "".join(t[:1].upper() + t[1:] for t in tokens)
    if camel[0].isdigit():
        camel = "Alien" + camel
    if not camel.endswith("LM"):
        camel += "LM"
    return camel


def _get_val_byte_window(
    datasets: ArenaDatasets,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Extract a deterministic [B, T] int64 validation byte window directly on `device`."""
    val_tensor = getattr(datasets, "val_bytes", None)
    if isinstance(val_tensor, torch.Tensor) and val_tensor.numel() >= seq_len + 1:
        n = int(val_tensor.numel())
        max_start = max(1, n - seq_len)
        stride = max(1, max_start // max(1, batch_size))
        rows = []
        for b in range(batch_size):
            start = (b * stride) % max_start
            rows.append(val_tensor[start : start + seq_len].to(device=device, dtype=torch.long))
        return torch.stack(rows, dim=0)

    if hasattr(datasets, "sample_lm_batch"):
        x, _ = datasets.sample_lm_batch("val", batch_size=batch_size, seq_len=seq_len)
        return x.to(device=device, dtype=torch.long)

    gen = torch.Generator(device="cpu").manual_seed(1337)
    return torch.randint(32, 127, (batch_size, seq_len), generator=gen, dtype=torch.long).to(device)


def _find_embedding_module(model: nn.Module) -> nn.Module | None:
    if hasattr(model, "embed") and isinstance(getattr(model, "embed"), nn.Module):
        return getattr(model, "embed")
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            return module
    return None


def _find_final_norm_module(model: nn.Module) -> nn.Module | None:
    for attr in ("final_norm", "out_norm", "ln_f", "norm_f"):
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Module):
            return mod
    return None


@torch.no_grad()
def _probe_activation_oscillation(
    model: nn.Module,
    val_idx: torch.Tensor,
) -> dict[str, float]:
    """Measure sign-change rate across time and high-frequency spectral energy on validation bytes."""
    captured: list[torch.Tensor] = []
    hook_handle = None
    target_mod = _find_final_norm_module(model)

    if target_mod is not None:
        def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
            if isinstance(out, torch.Tensor) and out.ndim == 3:
                captured.append(out.detach().float())

        hook_handle = target_mod.register_forward_hook(_hook)

    try:
        out = model(val_idx)
        logits = out[0] if isinstance(out, tuple) else out
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    act = captured[-1] if captured else logits.detach().float()
    if act.shape[1] < 2:
        return {
            "sign_change_rate": 0.0,
            "mean_step_delta": 0.0,
            "high_freq_energy_ratio": 0.0,
        }

    # Sign-change ratio across adjacent time steps: fraction where x_t * x_{t-1} < 0.
    prod = act[:, 1:, :] * act[:, :-1, :]
    sign_change_rate = float((prod < 0.0).float().mean().item())

    # Mean normalized step delta across time.
    diffs = (act[:, 1:, :] - act[:, :-1, :]).abs().mean().item()
    scale = max(1e-6, float(act.abs().mean().item()))
    mean_step_delta = float(diffs / scale)

    # Spectral energy ratio in upper half of temporal frequencies (Nyquist / 2 .. Nyquist).
    centered = act - act.mean(dim=1, keepdim=True)
    fft_mag2 = torch.fft.rfft(centered, dim=1).abs().pow(2)
    n_freq = fft_mag2.shape[1]
    if n_freq > 2:
        # Exclude DC bin 0.
        ac_energy = fft_mag2[:, 1:, :]
        mid = max(1, ac_energy.shape[1] // 2)
        total_ac = float(ac_energy.sum().item())
        high_ac = float(ac_energy[:, mid:, :].sum().item())
        high_freq_ratio = float(high_ac / max(total_ac, 1e-12))
    else:
        high_freq_ratio = 0.0

    return {
        "sign_change_rate": round(sign_change_rate, 6),
        "mean_step_delta": round(mean_step_delta, 6),
        "high_freq_energy_ratio": round(high_freq_ratio, 6),
    }


def _probe_jacobian_sensitivity(
    model: nn.Module,
    val_idx: torch.Tensor,
    lags: tuple[int, ...] = JACOBIAN_LAGS,
    num_probes: int = 4,
) -> dict[str, Any]:
    """Measure empirical Jacobian norm ||d(logits_T) / d(emb_{T-lag})|| across lags."""
    embed_mod = _find_embedding_module(model)
    seq_len = int(val_idx.shape[1])
    valid_lags = [lag for lag in lags if 0 < lag < seq_len]
    if embed_mod is None or not valid_lags:
        return {
            "lags": {int(lag): 0.0 for lag in lags},
            "normalized_decay": {int(lag): 0.0 for lag in lags},
            "retention_64_over_1": 0.0,
            "effective_memory_horizon": 0.0,
        }

    delta_holder: dict[str, torch.Tensor] = {}

    def _embed_hook(_mod: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
        delta = torch.zeros_like(out, dtype=torch.float32, requires_grad=True)
        delta_holder["delta"] = delta
        return out.float() + delta

    handle = embed_mod.register_forward_hook(_embed_hook)
    sens_accum: dict[int, float] = {int(lag): 0.0 for lag in lags}

    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            out = model(val_idx)
            logits = (out[0] if isinstance(out, tuple) else out).float()
            delta = delta_holder.get("delta")
            if delta is None:
                raise RuntimeError("Embedding hook did not capture input tensor.")

            last_logits = logits[:, -1, :]  # [B, V]
            b_sz, vocab = last_logits.shape
            gen = torch.Generator(device="cpu").manual_seed(2026)

            for k in range(num_probes):
                probe = torch.randn((b_sz, vocab), generator=gen, dtype=torch.float32).to(logits.device)
                probe = probe / probe.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                scalar = (last_logits * probe).sum()
                grad = torch.autograd.grad(
                    scalar,
                    delta,
                    retain_graph=(k < num_probes - 1),
                    allow_unused=True,
                )[0]
                if grad is None:
                    continue
                for lag in valid_lags:
                    pos = seq_len - 1 - lag
                    # L2 norm per batch item, averaged over batch.
                    lag_norm = float(grad[:, pos, :].norm(dim=-1).mean().item())
                    if math.isfinite(lag_norm):
                        sens_accum[int(lag)] += lag_norm / float(num_probes)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    base_lag1 = max(sens_accum.get(1, 0.0), 1e-12)
    norm_decay = {
        int(lag): round(float(sens_accum[int(lag)] / base_lag1), 6) if sens_accum.get(1, 0.0) > 0 else 0.0
        for lag in lags
    }
    retention_64 = norm_decay.get(64, 0.0)

    # Interpolate effective memory horizon where normalized sensitivity crosses 1/e (~0.3679).
    threshold = math.exp(-1.0)
    horizon = 1.0
    sorted_lags = sorted(valid_lags)
    if sens_accum.get(1, 0.0) <= 1e-12:
        horizon = 0.0
    else:
        crossed = False
        for i in range(len(sorted_lags) - 1):
            l0, l1 = sorted_lags[i], sorted_lags[i + 1]
            r0, r1 = norm_decay[l0], norm_decay[l1]
            if r0 >= threshold >= r1 and (r0 - r1) > 1e-12:
                frac = (r0 - threshold) / (r0 - r1)
                horizon = float(l0) * ((float(l1) / float(l0)) ** frac)
                crossed = True
                break
        if not crossed:
            if norm_decay[sorted_lags[-1]] >= threshold:
                horizon = float(sorted_lags[-1])
            else:
                horizon = float(sorted_lags[0])

    return {
        "lags": {int(lag): round(float(sens_accum[int(lag)]), 8) for lag in lags},
        "normalized_decay": norm_decay,
        "retention_64_over_1": round(float(retention_64), 6),
        "effective_memory_horizon": round(float(horizon), 3),
    }


@torch.no_grad()
def _probe_streaming_equivalence(
    model: nn.Module,
    val_idx: torch.Tensor,
) -> dict[str, float]:
    """Compare full parallel `forward()` against O(1) byte-by-byte `step()`."""
    batch_size, seq_len = val_idx.shape
    device = val_idx.device

    out_par = model(val_idx)
    logits_par = (out_par[0] if isinstance(out_par, tuple) else out_par).float()

    if not (hasattr(model, "init_states") and hasattr(model, "step")):
        return {"streaming_max_diff": float("nan"), "streaming_mean_diff": float("nan")}

    states = model.init_states(batch_size, device=device, dtype=torch.float32)
    step_outputs: list[torch.Tensor] = []
    for t in range(seq_len):
        logits_t, states = model.step(val_idx[:, t], states)
        step_outputs.append(logits_t.float())
    logits_seq = torch.stack(step_outputs, dim=1)

    diff = (logits_par - logits_seq).abs()
    return {
        "streaming_max_diff": float(diff.max().item()),
        "streaming_mean_diff": float(diff.mean().item()),
    }


def _compute_parameter_breakdown(model: nn.Module) -> dict[str, Any]:
    raw_counts: Any = model.count_parameters() if hasattr(model, "count_parameters") else None
    by_top_module: dict[str, int] = {}
    total = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        n = int(param.numel())
        total += n
        top = name.split(".")[0]
        by_top_module[top] = by_top_module.get(top, 0) + n

    state_kb = float(model.state_kb_per_stream()) if hasattr(model, "state_kb_per_stream") else 0.0
    return {
        "total_params": total,
        "by_module": by_top_module,
        "model_count_parameters": raw_counts,
        "state_kb_per_stream": round(state_kb, 4),
    }


def _build_report_markdown(
    genome: AlienGenome,
    pruned_genome: AlienGenome,
    eval_result: EvalResult,
    spec_info: dict[str, Any],
    osc_probe: dict[str, float],
    jac_probe: dict[str, Any],
    stream_probe: dict[str, float],
    param_breakdown: dict[str, Any],
    latex_equations: str,
    model_filename: str,
) -> str:
    dyn_idx = max(0, min(len(DYNAMICS_LABELS) - 1, int(pruned_genome.dynamics_class())))
    topo_idx = max(0, min(len(TOPOLOGY_LABELS) - 1, int(pruned_genome.topology_class())))
    algo_score = 0.5 * (float(eval_result.parity_ood) + float(eval_result.mqar_acc))

    lines: list[str] = [
        f"# Mechanistic Autopsy Report: `{pruned_genome.genome_id}`",
        "",
        "## 1. Identity & Structural Summary",
        "",
        "| Property | Value |",
        "| --- | --- |",
        f"| Genome ID | `{pruned_genome.genome_id}` |",
        f"| Structural Signature | `{pruned_genome.structural_signature()}` |",
        f"| Dynamics Class | {DYNAMICS_LABELS[dyn_idx]} |",
        f"| Topology Class | {TOPOLOGY_LABELS[topo_idx]} |",
        f"| Register Bank | `{pruned_genome.num_vec_regs}` vector regs, `{pruned_genome.num_mat_regs}` matrix regs (output reg `{pruned_genome.output_reg}`) |",
        f"| Loop Configuration | `n_loops={pruned_genome.n_loops}`, `loop_mode={pruned_genome.loop_mode}` |",
        f"| Value Residual Learning (VRL) | `{pruned_genome.use_vrl}` |",
        f"| Slow Head Floor | `{pruned_genome.slow_head_floor:.4f}` |",
        f"| Nodes (raw -> pruned) | `{len(genome.nodes)}` -> `{len(pruned_genome.nodes)}` |",
        f"| Compiled Width | `d_model={spec_info.get('d_model')}`, `n_heads={spec_info.get('n_heads')}`, `d_head={spec_info.get('d_head')}` |",
        f"| Total Parameters | `{param_breakdown['total_params']:,}` |",
        f"| Streaming State Size | `{param_breakdown['state_kb_per_stream']:.3f} KB / stream` |",
        f"| Standalone Export | `{model_filename}` |",
        "",
        "## 2. Arena Evaluation Scorecard",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Stage Reached | `{eval_result.stage_reached}` (Stage 0 passed: `{eval_result.passed_stage0}`) |",
        f"| Composite Fitness | `{eval_result.fitness:.4f}` |",
        f"| Validation BPB | `{eval_result.val_bpb:.4f}` |",
        f"| OOD Validation BPB | `{eval_result.ood_bpb:.4f}` |",
        f"| Running Parity (ID / OOD) | `{eval_result.parity_id:.4f}` / `{eval_result.parity_ood:.4f}` |",
        f"| Byte MQAR Accuracy | `{eval_result.mqar_acc:.4f}` |",
        f"| Algorithmic Mean `(Parity+MQAR)/2` | `{algo_score:.4f}` |",
        f"| BLiMP-Lite Accuracy | `{eval_result.blimp_acc:.4f}` |",
        f"| Throughput | `{eval_result.throughput_bps:,.1f} bytes/s` |",
        "",
        "## 3. Pruned Register Graph",
        "",
        "| Step | Operation | Inputs | Output | Parameters |",
        "| --- | --- | --- | --- | --- |",
    ]
    for idx, node in enumerate(pruned_genome.nodes):
        in_str = ", ".join(f"r{r}" for r in node.inputs)
        p_str = ", ".join(f"{k}={v}" for k, v in sorted(node.params.items())) if node.params else "-"
        lines.append(f"| {idx} | `{node.op_type}` | `{in_str}` | `r{node.output}` | `{p_str}` |")

    lines.extend(
        [
            "",
            "## 4. Symbolic LaTeX Equations",
            "",
            "```latex",
            latex_equations.strip(),
            "```",
            "",
            "## 5. Empirical Mechanistic Probes",
            "",
            "### 5.1 Activation Dynamics & Oscillation",
            "",
            "| Probe | Value |",
            "| --- | --- |",
            f"| Temporal Sign-Change Rate (Oscillation Ratio) | `{osc_probe['sign_change_rate']:.4f}` |",
            f"| Mean Normalized Temporal Step Delta | `{osc_probe['mean_step_delta']:.4f}` |",
            f"| High-Frequency Spectral Energy Ratio | `{osc_probe['high_freq_energy_ratio']:.4f}` |",
            f"| Streaming O(1) vs Parallel Max Diff | `{stream_probe['streaming_max_diff']:.3e}` |",
            f"| Streaming O(1) vs Parallel Mean Diff | `{stream_probe['streaming_mean_diff']:.3e}` |",
            "",
            "### 5.2 Jacobian Sensitivity Decay (Empirical Memory Horizon)",
            "",
            "| Lag (bytes) | Jacobian Norm | Normalized Decay (vs lag 1) |",
            "| --- | --- | --- |",
        ]
    )
    for lag in JACOBIAN_LAGS:
        j_val = jac_probe["lags"].get(lag, 0.0)
        d_val = jac_probe["normalized_decay"].get(lag, 0.0)
        lines.append(f"| `{lag}` | `{j_val:.6e}` | `{d_val:.4f}` |")

    lines.extend(
        [
            "",
            f"- **64-byte Retention Ratio (`lag 64 / lag 1`)**: `{jac_probe['retention_64_over_1']:.4f}`",
            f"- **Effective Memory Horizon (`1/e` decay lag)**: `{jac_probe['effective_memory_horizon']:.2f} bytes`",
            "",
            "## 6. Parameter Breakdown",
            "",
            "| Module Group | Parameters | Share |",
            "| --- | --- | --- |",
        ]
    )
    total_p = max(1, int(param_breakdown["total_params"]))
    for mod_name, count in sorted(param_breakdown["by_module"].items(), key=lambda kv: -kv[1]):
        pct = 100.0 * float(count) / float(total_p)
        lines.append(f"| `{mod_name}` | `{count:,}` | `{pct:.1f}%` |")
    lines.append("")
    return "\n".join(lines)


def autopsy_genome(
    genome: AlienGenome,
    eval_result: EvalResult,
    datasets: ArenaDatasets,
    device: Any,
    out_dir: str,
    target_params: int = 22500,
) -> dict[str, Any]:
    """Prune, probe, and export a discovered alien architecture as standalone PyTorch + report."""
    os.makedirs(out_dir, exist_ok=True)
    torch_device = torch.device(device)

    pruned_genome = genome.prune_dead_nodes()
    model, spec_info = compile_genome(pruned_genome, target_params=target_params)
    model = model.to(torch_device).float()
    model.eval()

    val_osc_idx = _get_val_byte_window(datasets, batch_size=4, seq_len=64, device=torch_device)
    val_jac_idx = _get_val_byte_window(datasets, batch_size=2, seq_len=80, device=torch_device)
    val_stream_idx = _get_val_byte_window(datasets, batch_size=2, seq_len=32, device=torch_device)

    osc_probe = _probe_activation_oscillation(model, val_osc_idx)
    jac_probe = _probe_jacobian_sensitivity(model, val_jac_idx, lags=JACOBIAN_LAGS)
    stream_probe = _probe_streaming_equivalence(model, val_stream_idx)
    param_breakdown = _compute_parameter_breakdown(model)

    safe_id = _sanitize_identifier(pruned_genome.genome_id, fallback="alien_genome")
    class_name = _camel_class_name(pruned_genome.genome_id)

    standalone_code = export_standalone_pytorch(
        pruned_genome,
        spec_info,
        class_name=class_name,
    )
    latex_eqs = export_latex_equations(pruned_genome)

    model_filename = f"{safe_id}_model.py"
    report_filename = f"{safe_id}_report.md"
    model_py_path = os.path.join(out_dir, model_filename)
    report_md_path = os.path.join(out_dir, report_filename)

    with open(model_py_path, "w", encoding="utf-8") as fh:
        fh.write(standalone_code)

    report_md = _build_report_markdown(
        genome=genome,
        pruned_genome=pruned_genome,
        eval_result=eval_result,
        spec_info=spec_info,
        osc_probe=osc_probe,
        jac_probe=jac_probe,
        stream_probe=stream_probe,
        param_breakdown=param_breakdown,
        latex_equations=latex_eqs,
        model_filename=model_filename,
    )
    with open(report_md_path, "w", encoding="utf-8") as fh:
        fh.write(report_md)

    return {
        "genome_id": pruned_genome.genome_id,
        "structural_signature": pruned_genome.structural_signature(),
        "nodes_before_prune": len(genome.nodes),
        "nodes_after_prune": len(pruned_genome.nodes),
        "dynamics_class": int(pruned_genome.dynamics_class()),
        "topology_class": int(pruned_genome.topology_class()),
        "spec_info": dict(spec_info),
        "oscillation_probe": osc_probe,
        "jacobian_sensitivity": jac_probe,
        "streaming_probe": stream_probe,
        "parameter_breakdown": param_breakdown,
        "latex_equations": latex_eqs,
        "model_py_path": model_py_path,
        "report_md_path": report_md_path,
        "pruned_genome": pruned_genome.to_dict(),
    }


# ---------------------------------------------------------------------------
# Publication-Quality 3-Panel Visualization
# ---------------------------------------------------------------------------


def _extract_baseline_records(baseline_results: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Normalize baseline_results dicts into a uniform list for plotting."""
    if not baseline_results:
        return []

    records: list[dict[str, Any]] = []

    def _to_float(val: Any) -> float | None:
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            return float(val)
        return None

    def _extract_entry(label: str, obj: Any) -> dict[str, Any] | None:
        if isinstance(obj, dict):
            bpb = _to_float(obj.get("val_bpb"))
            if bpb is None:
                return None
            display_name = str(obj.get("name") or label)
            algo = _to_float(obj.get("algo_score"))
            if algo is None:
                parity = _to_float(obj.get("parity_ood", obj.get("parity_id", 0.0))) or 0.0
                mqar = _to_float(obj.get("mqar_acc", 0.0)) or 0.0
                algo = 0.5 * (parity + mqar)
            fitness = _to_float(obj.get("fitness"))
            return {
                "name": display_name,
                "val_bpb": bpb,
                "algo_score": algo,
                "fitness": fitness,
            }
        if hasattr(obj, "val_bpb"):
            bpb = _to_float(getattr(obj, "val_bpb", None))
            if bpb is None:
                return None
            display_name = str(getattr(obj, "name", None) or label)
            parity = _to_float(getattr(obj, "parity_ood", 0.0)) or 0.0
            mqar = _to_float(getattr(obj, "mqar_acc", 0.0)) or 0.0
            fitness = _to_float(getattr(obj, "fitness", None))
            return {
                "name": display_name,
                "val_bpb": bpb,
                "algo_score": 0.5 * (parity + mqar),
                "fitness": fitness,
            }
        return None

    for key, val in baseline_results.items():
        key_l = str(key).lower()
        if "markov" in key_l and isinstance(val, dict) and "val_bpb" not in val:
            # Prefer interpolated backoff or lowest-BPB Markov order for clean reference line.
            best_sub: dict[str, Any] | None = None
            for sub_k, sub_v in val.items():
                entry = _extract_entry(f"Markov ({sub_k})", sub_v)
                if entry is None:
                    continue
                if "backoff" in str(sub_k).lower():
                    best_sub = entry
                    break
                if best_sub is None or entry["val_bpb"] < best_sub["val_bpb"]:
                    best_sub = entry
            if best_sub is not None:
                best_sub["canonical"] = "markov"
                records.append(best_sub)
            continue

        entry = _extract_entry(str(key), val)
        if entry is None:
            continue
        if "markov" in key_l:
            entry["canonical"] = "markov"
        elif "transformer" in key_l:
            entry["canonical"] = "transformer"
        elif "mingru" in key_l or "gru" in key_l:
            entry["canonical"] = "mingru"
        elif "genesis" in key_l or "v31" in key_l or "v3.1" in key_l:
            entry["canonical"] = "genesis"
        else:
            entry["canonical"] = key_l
        records.append(entry)

    # Deduplicate canonical Markov if both order entries and backoff exist, keeping the best one.
    deduped: list[dict[str, Any]] = []
    markov_entries = [r for r in records if r.get("canonical") == "markov"]
    non_markov = [r for r in records if r.get("canonical") != "markov"]
    if markov_entries:
        preferred = [r for r in markov_entries if "backoff" in r["name"].lower()]
        best_markov = preferred[0] if preferred else min(markov_entries, key=lambda r: r["val_bpb"])
        deduped.append(best_markov)
    deduped.extend(non_markov)
    return deduped


def _compute_pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-dominated frontier minimizing x (Val BPB) and maximizing y (Algo Score)."""
    valid = [(x, y) for x, y in points if math.isfinite(x) and math.isfinite(y)]
    if not valid:
        return []
    # Sort by BPB ascending, then Algo Score descending.
    valid.sort(key=lambda pt: (pt[0], -pt[1]))
    frontier: list[tuple[float, float]] = []
    best_y = float("-inf")
    for x, y in valid:
        if y > best_y + 1e-12:
            frontier.append((x, y))
            best_y = y
    return frontier


def plot_archive_and_pareto(
    archive: MapElitesArchive,
    history: list[dict[str, Any]],
    baseline_results: dict[str, Any] | None,
    out_path: str,
) -> str:
    """Render a 3-panel publication figure: MAP-Elites heatmap, evolution curve, and Pareto frontier."""
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), dpi=180)
    ax_map, ax_traj, ax_pareto = axes

    # ------------------------------------------------------------------
    # Panel (a): MAP-Elites 2D Fitness Heatmap (Dynamics vs Algo Tier)
    # ------------------------------------------------------------------
    grid_2d = archive.fitness_grid_2d()
    counts_2d = archive.cell_counts_2d()
    masked = np.ma.masked_invalid(grid_2d)

    cmap = plt.get_cmap("viridis").with_extremes(bad="#eceff4")

    if np.isfinite(grid_2d).any():
        vmin = float(np.nanmin(grid_2d))
        vmax = float(np.nanmax(grid_2d))
        if abs(vmax - vmin) < 1e-6:
            vmin -= 0.1
            vmax += 0.1
    else:
        vmin, vmax = 0.0, 1.0

    im = ax_map.imshow(masked, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04)
    cbar.set_label("Max Niche Fitness", fontsize=8.5)

    ax_map.set_xticks(range(4))
    ax_map.set_xticklabels(["Low\n(<0.25)", "Basic\n(0.25-0.55)", "Strong\n(0.55-0.80)", "Master\n(>=0.80)"], fontsize=8)
    ax_map.set_yticks(range(4))
    ax_map.set_yticklabels(["FFN/Conv\n/Attn", "Monotonic\nSigned Rec", "Oscillatory\nNonlin Rec", "Matrix-Mem\n/ Hyper"], fontsize=8)
    ax_map.set_xlabel("Algorithmic Tier (Parity + MQAR)")
    ax_map.set_ylabel("Dynamics Class")
    ax_map.set_title(
        f"(a) MAP-Elites Archive ({len(archive)}/{archive.total_cells} cells, {100.0 * archive.coverage():.0f}%)"
    )

    mid_val = 0.5 * (vmin + vmax)
    for r in range(grid_2d.shape[0]):
        for c in range(grid_2d.shape[1]):
            val = grid_2d[r, c]
            cnt = int(counts_2d[r, c])
            if math.isfinite(val):
                txt_color = "white" if val < mid_val else "#111827"
                ax_map.text(
                    c,
                    r,
                    f"{val:.2f}\n({cnt}/3)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=8,
                    fontweight="bold",
                )
            else:
                ax_map.text(c, r, "-", ha="center", va="center", color="#9ca3af", fontsize=9)

    ax_map.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax_map.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax_map.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax_map.tick_params(which="minor", bottom=False, left=False)

    # ------------------------------------------------------------------
    # Panel (b): Evolution Trajectory + Horizontal Baseline Lines
    # ------------------------------------------------------------------
    baselines = _extract_baseline_records(baseline_results)
    baseline_styles: dict[str, tuple[str, str, str]] = {
        "markov": ("#6b7280", ":", "s"),
        "transformer": ("#2563eb", "--", "D"),
        "mingru": ("#d97706", "-.", "^"),
        "genesis": ("#dc2626", "--", "*"),
    }

    gens = [int(h.get("generation", idx)) for idx, h in enumerate(history or [])]
    bpbs = [float(h.get("best_val_bpb", float("nan"))) for h in (history or [])]
    fits = [float(h.get("best_fitness", float("nan"))) for h in (history or [])]

    bpb_line_handles = []
    if gens and any(math.isfinite(v) for v in bpbs):
        l1 = ax_traj.plot(
            gens,
            bpbs,
            color="#0f766e",
            marker="o",
            markersize=4.5,
            linewidth=2.0,
            label="Best Alien Val BPB (↓)",
        )
        bpb_line_handles.extend(l1)

    for b in baselines:
        canon = b.get("canonical", "")
        color, ls, _ = baseline_styles.get(canon, ("#4b5563", "--", "P"))
        h_line = ax_traj.axhline(
            b["val_bpb"],
            color=color,
            linestyle=ls,
            linewidth=1.4,
            alpha=0.9,
            label=f"{b['name']} ({b['val_bpb']:.2f})",
        )
        bpb_line_handles.append(h_line)

    ax_traj.set_xlabel("Generation")
    ax_traj.set_ylabel("Validation BPB (↓ better)", color="#0f766e")
    ax_traj.tick_params(axis="y", labelcolor="#0f766e")
    ax_traj.grid(True, linestyle=":", alpha=0.45)
    ax_traj.set_title("(b) Tabula Rasa Evolution Trajectory")

    ax_fit = ax_traj.twinx()
    ax_fit.spines["top"].set_visible(False)
    if gens and any(math.isfinite(v) for v in fits):
        l2 = ax_fit.plot(
            gens,
            fits,
            color="#7c3aed",
            marker="s",
            markersize=3.8,
            linewidth=1.6,
            alpha=0.85,
            label="Best Fitness (↑)",
        )
        bpb_line_handles.extend(l2)
    ax_fit.set_ylabel("Composite Fitness (↑ better)", color="#7c3aed")
    ax_fit.tick_params(axis="y", labelcolor="#7c3aed")

    if bpb_line_handles:
        labels = [h.get_label() for h in bpb_line_handles]
        ax_traj.legend(bpb_line_handles, labels, loc="best", fontsize=7.5, framealpha=0.9)

    # ------------------------------------------------------------------
    # Panel (c): Pareto Scatter (Val BPB ↓ vs Algorithmic Score ↑)
    # ------------------------------------------------------------------
    dyn_colors = ("#64748b", "#0ea5e9", "#f59e0b", "#10b981")
    dyn_short = ("FFN/Conv/Attn", "Monotonic/Signed", "Oscillatory/Nonlin", "Matrix-Mem/Hyper")

    alien_points: list[tuple[float, float]] = []
    elites = archive.all_elites()
    for dyn_id in range(4):
        xs: list[float] = []
        ys: list[float] = []
        for g, res in elites:
            g_dyn = int((res.behavior or {}).get("dynamics_class", g.dynamics_class()))
            if g_dyn != dyn_id:
                continue
            bpb = float(res.val_bpb)
            algo = 0.5 * (float(res.parity_ood) + float(res.mqar_acc))
            if math.isfinite(bpb) and math.isfinite(algo):
                xs.append(bpb)
                ys.append(algo)
                alien_points.append((bpb, algo))
        if xs:
            ax_pareto.scatter(
                xs,
                ys,
                c=dyn_colors[dyn_id],
                s=65,
                alpha=0.88,
                edgecolors="#111827",
                linewidths=0.6,
                label=f"Alien: {dyn_short[dyn_id]}",
                zorder=4,
            )

    frontier = _compute_pareto_frontier(alien_points)
    if len(frontier) >= 2:
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax_pareto.plot(fx, fy, color="#111827", linestyle="-", linewidth=1.3, alpha=0.7, label="Alien Pareto Frontier", zorder=3)

    for b in baselines:
        canon = b.get("canonical", "")
        color, _, marker = baseline_styles.get(canon, ("#374151", "--", "P"))
        size = 150 if marker == "*" else 95
        ax_pareto.scatter(
            [b["val_bpb"]],
            [b["algo_score"]],
            c=color,
            marker=marker,
            s=size,
            edgecolors="black",
            linewidths=0.9,
            label=f"Baseline: {b['name']}",
            zorder=6,
        )
        ax_pareto.annotate(
            b["name"],
            (b["val_bpb"], b["algo_score"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=7.5,
            fontweight="bold",
            color=color,
        )

    ax_pareto.set_xlabel("Validation BPB (↓ left is better)")
    ax_pareto.set_ylabel("Algorithmic Score (Parity + MQAR) / 2 (↑ better)")
    ax_pareto.set_ylim(-0.05, 1.08)
    ax_pareto.grid(True, linestyle=":", alpha=0.45)
    ax_pareto.set_title("(c) Pareto Front: Alien Species vs Baselines")
    if elites or baselines:
        ax_pareto.legend(loc="best", fontsize=7.2, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)
