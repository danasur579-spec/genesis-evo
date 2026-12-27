"""3D MAP-Elites Quality-Diversity archive with structural novelty scoring."""

from __future__ import annotations

from collections import Counter
import dataclasses
import math
from typing import Any

import numpy as np

from genesis_evo.arena import EvalResult
from genesis_evo.dsl import AlienGenome
from genesis_evo.evolution.mutations import _RNGAdapter

GRID_SHAPE: tuple[int, int, int] = (4, 4, 3)
TOTAL_CELLS: int = GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]

DYNAMICS_LABELS: tuple[str, ...] = (
    "0: FFN / Conv / Attn",
    "1: Monotonic / Signed Rec",
    "2: Oscillatory / Nonlinear Rec",
    "3: Matrix-Mem / Hyper",
)

ALGO_TIER_LABELS: tuple[str, ...] = (
    "0: Low (<0.25)",
    "1: Basic (0.25-0.55)",
    "2: Strong (0.55-0.80)",
    "3: Master (>=0.80)",
)

TOPOLOGY_LABELS: tuple[str, ...] = (
    "0: Untied Shallow",
    "1: Deep Looped",
    "2: Adaptive / Branched",
)


def _clamp_int(val: Any, lo: int, hi: int) -> int:
    try:
        iv = int(val)
    except (TypeError, ValueError):
        iv = lo
    return max(lo, min(hi, iv))


def _algo_tier_from_scores(parity_ood: float, mqar_acc: float) -> int:
    score = 0.5 * (float(parity_ood) + float(mqar_acc))
    if score < 0.25:
        return 0
    if score < 0.55:
        return 1
    if score < 0.80:
        return 2
    return 3


def _eval_result_to_dict(res: EvalResult) -> dict[str, Any]:
    if hasattr(res, "to_dict") and callable(res.to_dict):
        return dict(res.to_dict())
    if dataclasses.is_dataclass(res):
        return dataclasses.asdict(res)
    return dict(vars(res))


def _eval_result_from_dict(data: dict[str, Any]) -> EvalResult:
    if hasattr(EvalResult, "from_dict") and callable(EvalResult.from_dict):
        return EvalResult.from_dict(data)
    if dataclasses.is_dataclass(EvalResult):
        valid_fields = {f.name for f in dataclasses.fields(EvalResult)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return EvalResult(**filtered)
    return EvalResult(**data)


def _genome_feature_histogram(genome: AlienGenome) -> dict[str, float]:
    """Normalized structural histogram over op types, recurrence modes, and macro topology."""
    counts: Counter[str] = Counter()
    n_nodes = max(1, len(genome.nodes))
    for node in genome.nodes:
        counts[f"op:{node.op_type}"] += 1
        mode = node.params.get("mode") if node.params else None
        if mode:
            counts[f"mode:{node.op_type}:{mode}"] += 1

    hist: dict[str, float] = {k: v / float(n_nodes) for k, v in counts.items()}
    hist[f"loop_mode:{genome.loop_mode}"] = 0.5
    hist["n_loops"] = float(genome.n_loops) / 6.0
    hist["num_vec_regs"] = float(genome.num_vec_regs) / 6.0
    hist["use_vrl"] = 0.35 if genome.use_vrl else 0.0
    hist["slow_head_floor"] = 0.35 * float(genome.slow_head_floor)
    return hist


def _histogram_cosine_distance(h1: dict[str, float], h2: dict[str, float]) -> float:
    dot = 0.0
    norm1 = 0.0
    norm2 = 0.0
    for k, v1 in h1.items():
        norm1 += v1 * v1
        v2 = h2.get(k)
        if v2 is not None:
            dot += v1 * v2
    for v2 in h2.values():
        norm2 += v2 * v2
    denom = math.sqrt(norm1) * math.sqrt(norm2)
    if denom <= 1e-12:
        return 0.0
    cos_sim = max(-1.0, min(1.0, dot / denom))
    return 1.0 - cos_sim


class MapElitesArchive:
    """3D Quality-Diversity archive over (dynamics_class x algo_tier x topology_class)."""

    def __init__(self, grid_shape: tuple[int, int, int] = GRID_SHAPE) -> None:
        self.grid_shape: tuple[int, int, int] = (
            int(grid_shape[0]),
            int(grid_shape[1]),
            int(grid_shape[2]),
        )
        self.cells: dict[tuple[int, int, int], tuple[AlienGenome, EvalResult]] = {}
        self.total_evaluated: int = 0
        self.total_inserted: int = 0
        self.total_improved: int = 0

    def __len__(self) -> int:
        return len(self.cells)

    @property
    def total_cells(self) -> int:
        return self.grid_shape[0] * self.grid_shape[1] * self.grid_shape[2]

    def cell_key(self, genome: AlienGenome, eval_result: EvalResult) -> tuple[int, int, int]:
        """Extract clamped 3D behavior niche coordinates (dynamics, algo_tier, topology)."""
        beh = getattr(eval_result, "behavior", None) or {}
        dyn = beh.get("dynamics_class", genome.dynamics_class())
        algo = beh.get(
            "algo_tier",
            _algo_tier_from_scores(
                getattr(eval_result, "parity_ood", 0.0),
                getattr(eval_result, "mqar_acc", 0.0),
            ),
        )
        topo = beh.get("topology_class", genome.topology_class())
        return (
            _clamp_int(dyn, 0, self.grid_shape[0] - 1),
            _clamp_int(algo, 0, self.grid_shape[1] - 1),
            _clamp_int(topo, 0, self.grid_shape[2] - 1),
        )

    def try_insert(
        self,
        genome: AlienGenome,
        eval_result: EvalResult,
    ) -> tuple[bool, tuple[int, int, int]]:
        """Insert `(genome, eval_result)` if its niche is empty or fitness strictly improves."""
        self.total_evaluated += 1
        key = self.cell_key(genome, eval_result)
        if not getattr(eval_result, "passed_stage0", False):
            return False, key
        fitness = float(getattr(eval_result, "fitness", float("-inf")))
        if not math.isfinite(fitness):
            return False, key

        existing = self.cells.get(key)
        if existing is None:
            self.cells[key] = (genome, eval_result)
            self.total_inserted += 1
            return True, key

        _, existing_res = existing
        if fitness > float(existing_res.fitness):
            self.cells[key] = (genome, eval_result)
            self.total_improved += 1
            return True, key
        return False, key

    def add(self, genome: AlienGenome, eval_result: EvalResult) -> bool:
        """Convenience wrapper returning True when the archive was updated."""
        inserted, _ = self.try_insert(genome, eval_result)
        return inserted

    def structural_novelty(
        self,
        genome: AlienGenome,
        *,
        exclude_genome_id: str | None = None,
        k_neighbors: int = 5,
    ) -> float:
        """Compute structural novelty in [0, 1] via signature uniqueness and k-NN op-histogram distance."""
        peers = [
            g
            for g, _ in self.cells.values()
            if exclude_genome_id is None or g.genome_id != exclude_genome_id
        ]
        if not peers:
            return 1.0

        sig = genome.structural_signature()
        same_sig_count = sum(1 for g in peers if g.structural_signature() == sig)
        sig_novelty = 1.0 / (1.0 + float(same_sig_count))

        target_hist = _genome_feature_histogram(genome)
        distances = sorted(
            _histogram_cosine_distance(target_hist, _genome_feature_histogram(peer))
            for peer in peers
        )
        k = max(1, min(int(k_neighbors), len(distances)))
        knn_dist = sum(distances[:k]) / float(k)

        novelty = 0.4 * sig_novelty + 0.6 * knn_dist
        return max(0.0, min(1.0, float(novelty)))

    def sample_parent(self, rng: Any, novelty_weight: float = 0.2) -> AlienGenome:
        """Sample an elite parent weighted by rank-normalized fitness + structural novelty bonus."""
        if not self.cells:
            raise ValueError("Cannot sample parent from an empty MapElitesArchive.")
        ra = _RNGAdapter(rng)
        nw = max(0.0, min(1.0, float(novelty_weight)))

        entries = list(self.cells.values())
        if len(entries) == 1:
            return entries[0][0]

        # Rank-normalize fitness to [0, 1] so extreme scores never collapse exploration.
        order = sorted(range(len(entries)), key=lambda i: float(entries[i][1].fitness))
        rank_scores = [0.0] * len(entries)
        denom = float(max(1, len(entries) - 1))
        for rank, idx in enumerate(order):
            rank_scores[idx] = float(rank) / denom

        weights: list[float] = []
        for idx, (genome, _) in enumerate(entries):
            nov = (
                self.structural_novelty(genome, exclude_genome_id=genome.genome_id)
                if nw > 0.0
                else 0.0
            )
            combined = (1.0 - nw) * rank_scores[idx] + nw * nov
            # Exponential emphasis with positive floor so all occupied niches stay reachable.
            weights.append(0.15 + math.exp(2.0 * combined))

        chosen_idx = int(ra.weighted_choice(list(range(len(entries))), weights))
        return entries[chosen_idx][0]

    def top_k(self, k: int = 5) -> list[tuple[AlienGenome, EvalResult]]:
        """Return up to `k` highest-fitness `(AlienGenome, EvalResult)` pairs."""
        ranked = sorted(
            self.cells.values(),
            key=lambda item: float(item[1].fitness),
            reverse=True,
        )
        return ranked[: max(0, int(k))]

    def best(self) -> tuple[AlienGenome, EvalResult] | None:
        top = self.top_k(1)
        return top[0] if top else None

    def all_elites(self) -> list[tuple[AlienGenome, EvalResult]]:
        return self.top_k(len(self.cells))

    def coverage(self) -> float:
        """Fraction of the 48 niche cells currently occupied."""
        return float(len(self.cells)) / float(self.total_cells)

    def qd_score(self) -> float:
        """Quality-Diversity score: sum of positive fitnesses across occupied cells."""
        return float(sum(max(0.0, float(res.fitness)) for _, res in self.cells.values()))

    def fitness_grid_2d(self) -> np.ndarray:
        """Project 3D archive to (4, 4) [dynamics_class x algo_tier] taking max over topology."""
        grid = np.full((self.grid_shape[0], self.grid_shape[1]), np.nan, dtype=np.float64)
        for (dyn, algo, _), (_, res) in self.cells.items():
            f = float(res.fitness)
            if math.isnan(grid[dyn, algo]) or f > grid[dyn, algo]:
                grid[dyn, algo] = f
        return grid

    def cell_counts_2d(self) -> np.ndarray:
        """Count how many topology niches (0..3) are occupied per (dynamics_class, algo_tier)."""
        counts = np.zeros((self.grid_shape[0], self.grid_shape[1]), dtype=np.int32)
        for dyn, algo, _ in self.cells:
            counts[dyn, algo] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        serialized_cells: dict[str, dict[str, Any]] = {}
        for (dyn, algo, topo), (genome, res) in self.cells.items():
            key_str = f"{dyn},{algo},{topo}"
            serialized_cells[key_str] = {
                "genome": genome.to_dict(),
                "eval_result": _eval_result_to_dict(res),
            }
        return {
            "grid_shape": list(self.grid_shape),
            "total_evaluated": int(self.total_evaluated),
            "total_inserted": int(self.total_inserted),
            "total_improved": int(self.total_improved),
            "cells": serialized_cells,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MapElitesArchive:
        shape_raw = data.get("grid_shape", GRID_SHAPE)
        archive = cls(grid_shape=(int(shape_raw[0]), int(shape_raw[1]), int(shape_raw[2])))
        archive.total_evaluated = int(data.get("total_evaluated", 0))
        archive.total_inserted = int(data.get("total_inserted", 0))
        archive.total_improved = int(data.get("total_improved", 0))

        raw_cells = data.get("cells", {})
        for key_str, payload in raw_cells.items():
            parts = [int(p.strip()) for p in str(key_str).split(",")]
            if len(parts) != 3:
                continue
            key = (parts[0], parts[1], parts[2])
            genome = AlienGenome.from_dict(payload["genome"])
            eval_res = _eval_result_from_dict(payload["eval_result"])
            archive.cells[key] = (genome, eval_res)
        return archive
