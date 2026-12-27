"""100% blind Tabula Rasa 3-Island MAP-Elites Quality-Diversity Evolution Engine."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import math
import os
import random
import time
from typing import Any

from genesis_evo.arena import ArenaEvaluator, EvalResult
from genesis_evo.dsl import AlienGenome
from genesis_evo.evolution.map_elites import (
    MapElitesArchive,
    _eval_result_from_dict,
    _eval_result_to_dict,
)
from genesis_evo.evolution.mutations import (
    crossover_genomes,
    mutate_genome,
    mutate_genome_chain,
    repair_genome,
)


@dataclass(frozen=True)
class IslandStrategy:
    """Search strategy profile for one evolution island."""

    name: str
    temperature: float
    min_mutations: int
    max_mutations: int
    crossover_rate: float
    exotic_bias: bool
    novelty_weight: float
    tabula_rasa_immigration_rate: float


ISLAND_STRATEGIES: tuple[IslandStrategy, ...] = (
    IslandStrategy(
        name="conservative",
        temperature=0.7,
        min_mutations=1,
        max_mutations=1,
        crossover_rate=0.10,
        exotic_bias=False,
        novelty_weight=0.15,
        tabula_rasa_immigration_rate=0.0,
    ),
    IslandStrategy(
        name="radical",
        temperature=1.8,
        min_mutations=2,
        max_mutations=3,
        crossover_rate=0.10,
        exotic_bias=True,
        novelty_weight=0.35,
        tabula_rasa_immigration_rate=0.10,
    ),
    IslandStrategy(
        name="recombiner",
        temperature=1.0,
        min_mutations=1,
        max_mutations=1,
        crossover_rate=0.45,
        exotic_bias=False,
        novelty_weight=0.25,
        tabula_rasa_immigration_rate=0.0,
    ),
)


@dataclass
class EvolutionConfig:
    """Configuration for the 3-Island Tabula Rasa MAP-Elites engine."""

    num_islands: int = 3
    init_seeds_per_island: int = 6
    offspring_per_island: int = 6
    generations: int = 20
    migration_interval: int = 4
    stage2_top_k: int = 3
    target_params: int = 22500
    checkpoint_path: str = "evo_checkpoint.json"
    seed: int = 42
    island_pop_size: int = 12
    novelty_weight: float = 0.2
    periodic_stage2_interval: int = 0
    verbose: bool = True


def _serialize_rng_state(rng: random.Random) -> list[Any]:
    version, internal_state, gauss_next = rng.getstate()
    return [int(version), list(internal_state), gauss_next]


def _deserialize_rng_state(state_data: Any) -> tuple[int, tuple[int, ...], Any]:
    version, internal_list, gauss_next = state_data
    return (int(version), tuple(int(x) for x in internal_list), gauss_next)


def _best_baseline_bpb(baseline_results: dict[str, Any] | None) -> tuple[str, float] | None:
    if not baseline_results:
        return None
    best_name: str | None = None
    best_bpb = float("inf")
    for name, payload in baseline_results.items():
        if isinstance(payload, dict):
            if "val_bpb" in payload and isinstance(payload["val_bpb"], (int, float)):
                val = float(payload["val_bpb"])
                if math.isfinite(val) and val < best_bpb:
                    best_bpb = val
                    best_name = str(payload.get("name") or name)
            else:
                # Handle nested structures such as Markov orders dict.
                for sub_k, sub_v in payload.items():
                    if isinstance(sub_v, dict) and isinstance(sub_v.get("val_bpb"), (int, float)):
                        val = float(sub_v["val_bpb"])
                        if math.isfinite(val) and val < best_bpb:
                            best_bpb = val
                            best_name = str(sub_v.get("name") or f"{name}:{sub_k}")
        elif hasattr(payload, "val_bpb"):
            val = float(getattr(payload, "val_bpb"))
            if math.isfinite(val) and val < best_bpb:
                best_bpb = val
                best_name = str(name)
    if best_name is None:
        return None
    return best_name, best_bpb


class EvolutionEngine:
    """100% blind Tabula Rasa 3-Island MAP-Elites evolution engine with atomic checkpointing."""

    def __init__(
        self,
        evaluator: ArenaEvaluator,
        config: EvolutionConfig | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.config = config if config is not None else EvolutionConfig()
        self.rng = random.Random(int(self.config.seed))

        self.num_islands = max(1, int(self.config.num_islands))
        self.strategies: list[IslandStrategy] = [
            ISLAND_STRATEGIES[i % len(ISLAND_STRATEGIES)] for i in range(self.num_islands)
        ]

        self.archive = MapElitesArchive()
        self.islands: list[list[tuple[AlienGenome, EvalResult]]] = [
            [] for _ in range(self.num_islands)
        ]
        self.history: list[dict[str, Any]] = []
        self.stage2_results: list[tuple[AlienGenome, EvalResult]] = []
        self.generation: int = 0
        self.initialized: bool = False

    # ------------------------------------------------------------------
    # Tabula Rasa initialization (100% blind, ZERO human templates)
    # ------------------------------------------------------------------

    def _spawn_tabula_rasa_genome(self, island_idx: int, generation: int) -> AlienGenome:
        genome = AlienGenome.random_tabula_rasa(self.rng)
        repair_genome(genome, self.rng)
        genome.metadata = dict(genome.metadata or {})
        genome.metadata["origin"] = "tabula_rasa"
        genome.metadata["island"] = self.strategies[island_idx].name
        genome.metadata["island_idx"] = island_idx
        genome.metadata["generation"] = generation
        return genome

    def _initialize_tabula_rasa(self, baseline_results: dict[str, Any] | None = None) -> None:
        t0 = time.perf_counter()
        seeds: list[AlienGenome] = []
        seed_islands: list[int] = []
        for i in range(self.num_islands):
            for _ in range(int(self.config.init_seeds_per_island)):
                seeds.append(self._spawn_tabula_rasa_genome(i, generation=0))
                seed_islands.append(i)

        results = self.evaluator.evaluate_batch_stage1(seeds)
        self._ingest_batch(seeds, results, seed_islands)

        elapsed = time.perf_counter() - t0
        rec = self._record_generation(
            generation=0,
            batch_results=results,
            elapsed_s=elapsed,
        )
        self.initialized = True
        self.generation = 0
        self.save_checkpoint()
        self._log_progress(rec, baseline_results=baseline_results, tag="INIT")

    # ------------------------------------------------------------------
    # Island population & migration management
    # ------------------------------------------------------------------

    def _ingest_batch(
        self,
        genomes: list[AlienGenome],
        results: list[EvalResult],
        island_indices: list[int],
    ) -> None:
        for genome, res, isl_idx in zip(genomes, results, island_indices):
            self.archive.try_insert(genome, res)
            if getattr(res, "passed_stage0", False) and math.isfinite(float(res.fitness)):
                self.islands[isl_idx].append((genome, res))

        for isl_idx in range(self.num_islands):
            self._prune_island_population(isl_idx)

    def _prune_island_population(self, island_idx: int) -> None:
        pop = self.islands[island_idx]
        if not pop:
            return
        # Deduplicate by structural_signature keeping highest fitness per structure.
        best_by_sig: dict[str, tuple[AlienGenome, EvalResult]] = {}
        for g, res in pop:
            sig = g.structural_signature()
            prev = best_by_sig.get(sig)
            if prev is None or float(res.fitness) > float(prev[1].fitness):
                best_by_sig[sig] = (g, res)

        ranked = sorted(
            best_by_sig.values(),
            key=lambda item: float(item[1].fitness),
            reverse=True,
        )
        cap = max(2, int(self.config.island_pop_size))
        self.islands[island_idx] = ranked[:cap]

    def _migrate_elites(self) -> int:
        """Ring-migrate top elites across islands and feed elites into the recombiner island."""
        if self.num_islands <= 1:
            return 0
        migrants_moved = 0
        snapshots = [list(pop) for pop in self.islands]

        # Ring migration: island i sends its best elite to (i + 1) % num_islands.
        for src in range(self.num_islands):
            if not snapshots[src]:
                continue
            dst = (src + 1) % self.num_islands
            elite_g, elite_r = snapshots[src][0]
            migrated_g = AlienGenome.from_dict(elite_g.to_dict())
            migrated_g.metadata = dict(migrated_g.metadata or {})
            migrated_g.metadata["migrated_from"] = self.strategies[src].name
            self.islands[dst].append((migrated_g, copy.deepcopy(elite_r)))
            migrants_moved += 1

        # Recombiner island (index 2 if present) additionally receives top elites from all other islands.
        recombiner_indices = [
            i for i, strat in enumerate(self.strategies) if strat.name == "recombiner"
        ]
        for rec_idx in recombiner_indices:
            for src in range(self.num_islands):
                if src == rec_idx or not snapshots[src]:
                    continue
                for elite_g, elite_r in snapshots[src][:2]:
                    migrated_g = AlienGenome.from_dict(elite_g.to_dict())
                    migrated_g.metadata = dict(migrated_g.metadata or {})
                    migrated_g.metadata["migrated_from"] = self.strategies[src].name
                    self.islands[rec_idx].append((migrated_g, copy.deepcopy(elite_r)))
                    migrants_moved += 1

        for isl_idx in range(self.num_islands):
            self._prune_island_population(isl_idx)
        return migrants_moved

    # ------------------------------------------------------------------
    # Parent selection & offspring synthesis
    # ------------------------------------------------------------------

    def _select_parent_from_island(self, island_idx: int, strategy: IslandStrategy) -> AlienGenome:
        pop = self.islands[island_idx]
        # Blend local island selection with global MAP-Elites archive sampling.
        use_archive = (not pop) or (len(self.archive) > 0 and self.rng.random() < 0.35)
        if use_archive and len(self.archive) > 0:
            nw = 0.5 * (float(self.config.novelty_weight) + float(strategy.novelty_weight))
            return self.archive.sample_parent(self.rng, novelty_weight=nw)
        if pop:
            # Tournament selection (size 3) over island population.
            k = min(3, len(pop))
            contenders = self.rng.sample(pop, k)
            contenders.sort(key=lambda item: float(item[1].fitness), reverse=True)
            return contenders[0][0]
        # Fallback if neither island nor archive has any Stage-0 survivor yet.
        return self._spawn_tabula_rasa_genome(island_idx, generation=self.generation + 1)

    def _select_second_parent(self, island_idx: int, primary_id: str) -> AlienGenome | None:
        candidates: list[AlienGenome] = []
        for g, _ in self.islands[island_idx]:
            if g.genome_id != primary_id:
                candidates.append(g)
        for g, _ in self.archive.all_elites():
            if g.genome_id != primary_id:
                candidates.append(g)
        if not candidates:
            return None
        if len(self.archive) >= 2 and self.rng.random() < 0.6:
            p = self.archive.sample_parent(self.rng, novelty_weight=float(self.config.novelty_weight))
            if p.genome_id != primary_id:
                return p
        return self.rng.choice(candidates)

    def _produce_offspring(
        self,
        island_idx: int,
        generation: int,
        batch_signatures: set[str],
    ) -> AlienGenome:
        strategy = self.strategies[island_idx]
        child: AlienGenome | None = None

        for _attempt in range(4):
            if (
                strategy.tabula_rasa_immigration_rate > 0.0
                and self.rng.random() < strategy.tabula_rasa_immigration_rate
            ):
                candidate = self._spawn_tabula_rasa_genome(island_idx, generation=generation)
            else:
                parent_a = self._select_parent_from_island(island_idx, strategy)
                do_crossover = self.rng.random() < strategy.crossover_rate
                if do_crossover:
                    parent_b = self._select_second_parent(island_idx, parent_a.genome_id)
                else:
                    parent_b = None

                if parent_b is not None:
                    candidate = crossover_genomes(parent_a, parent_b, self.rng)
                    # Follow crossover with a gentle refinement mutation half the time.
                    if self.rng.random() < 0.5:
                        candidate, ref_op = mutate_genome(
                            candidate,
                            self.rng,
                            temperature=0.85 * strategy.temperature,
                            exotic_bias=strategy.exotic_bias,
                        )
                        candidate.metadata["parent_ids"] = [parent_a.genome_id, parent_b.genome_id]
                        candidate.metadata["mutation_op"] = f"crossover+{ref_op}"
                elif strategy.max_mutations > 1:
                    n_steps = self.rng.randint(strategy.min_mutations, strategy.max_mutations)
                    candidate, _ = mutate_genome_chain(
                        parent_a,
                        self.rng,
                        n_steps=n_steps,
                        temperature=strategy.temperature,
                        exotic_bias=strategy.exotic_bias,
                    )
                else:
                    candidate, _ = mutate_genome(
                        parent_a,
                        self.rng,
                        temperature=strategy.temperature,
                        exotic_bias=strategy.exotic_bias,
                    )

            candidate.metadata = dict(candidate.metadata or {})
            candidate.metadata["island"] = strategy.name
            candidate.metadata["island_idx"] = island_idx
            candidate.metadata["generation"] = generation
            child = candidate
            sig = candidate.structural_signature()
            if sig not in batch_signatures:
                batch_signatures.add(sig)
                break

        assert child is not None
        return child

    # ------------------------------------------------------------------
    # Stage 2 Promotion
    # ------------------------------------------------------------------

    def promote_top_to_stage2(self, top_k: int | None = None) -> list[tuple[AlienGenome, EvalResult]]:
        """Promote any un-evaluated genomes among the current top-k unique archive elites to Stage 2."""
        k = int(self.config.stage2_top_k if top_k is None else top_k)
        if k <= 0 or len(self.archive) == 0:
            return list(self.stage2_results)

        already_ids = {g.genome_id for g, _ in self.stage2_results}
        already_sigs = {g.structural_signature() for g, _ in self.stage2_results}

        # Collect the current top-k unique elites by structural signature.
        top_unique: list[AlienGenome] = []
        seen_top_sigs: set[str] = set()
        for genome, _ in self.archive.all_elites():
            sig = genome.structural_signature()
            if sig in seen_top_sigs:
                continue
            seen_top_sigs.add(sig)
            top_unique.append(genome)
            if len(top_unique) >= k:
                break

        selected = [
            g
            for g in top_unique
            if g.genome_id not in already_ids and g.structural_signature() not in already_sigs
        ]
        if not selected:
            return list(self.stage2_results)

        if self.config.verbose:
            print(f"[Stage 2] Promoting {len(selected)} unique archive elites to full verification...")

        for genome in selected:
            res2 = self.evaluator.evaluate_genome(genome, max_stage=2)
            self.stage2_results.append((genome, res2))
            self.archive.try_insert(genome, res2)
            if self.config.verbose:
                print(
                    f"  [Stage 2] {genome.genome_id} | fit={res2.fitness:.3f} | "
                    f"val_bpb={res2.val_bpb:.3f} | ood_bpb={res2.ood_bpb:.3f} | "
                    f"parity_ood={res2.parity_ood:.3f} | mqar={res2.mqar_acc:.3f} | "
                    f"blimp={res2.blimp_acc:.3f} | stream_diff={res2.streaming_max_diff:.2e}"
                )

        self.stage2_results.sort(key=lambda item: float(item[1].fitness), reverse=True)
        self.save_checkpoint()
        return list(self.stage2_results)

    # ------------------------------------------------------------------
    # Logging & History
    # ------------------------------------------------------------------

    def _record_generation(
        self,
        generation: int,
        batch_results: list[EvalResult],
        elapsed_s: float,
    ) -> dict[str, Any]:
        passed = [r for r in batch_results if getattr(r, "passed_stage0", False) and math.isfinite(float(r.fitness))]
        pass_rate = float(len(passed)) / float(max(1, len(batch_results)))
        mean_fit = (
            float(sum(float(r.fitness) for r in passed) / len(passed))
            if passed
            else float("nan")
        )

        best_entry = self.archive.best()
        if best_entry is not None:
            best_g, best_r = best_entry
            best_fitness = float(best_r.fitness)
            best_val_bpb = float(best_r.val_bpb)
            best_parity_ood = float(best_r.parity_ood)
            best_mqar_acc = float(best_r.mqar_acc)
            best_id = best_g.genome_id
            best_dyn = int(best_g.dynamics_class())
        else:
            best_fitness = float("nan")
            best_val_bpb = float("nan")
            best_parity_ood = 0.0
            best_mqar_acc = 0.0
            best_id = ""
            best_dyn = -1

        island_best = {
            self.strategies[i].name: (float(pop[0][1].fitness) if pop else None)
            for i, pop in enumerate(self.islands)
        }

        rec: dict[str, Any] = {
            "generation": int(generation),
            "best_fitness": best_fitness,
            "best_val_bpb": best_val_bpb,
            "best_parity_ood": best_parity_ood,
            "best_mqar_acc": best_mqar_acc,
            "mean_batch_fitness": mean_fit,
            "pass_rate": pass_rate,
            "batch_size": len(batch_results),
            "archive_occupied": len(self.archive),
            "archive_total_cells": self.archive.total_cells,
            "archive_coverage": self.archive.coverage(),
            "qd_score": self.archive.qd_score(),
            "best_genome_id": best_id,
            "best_dynamics_class": best_dyn,
            "island_best_fitness": island_best,
            "elapsed_s": round(float(elapsed_s), 3),
        }
        self.history.append(rec)
        return rec

    def _log_progress(
        self,
        rec: dict[str, Any],
        baseline_results: dict[str, Any] | None = None,
        tag: str = "GEN",
    ) -> None:
        if not self.config.verbose:
            return
        gen = rec["generation"]
        fit = rec["best_fitness"]
        bpb = rec["best_val_bpb"]
        par = rec["best_parity_ood"]
        mqar = rec["best_mqar_acc"]
        occ = rec["archive_occupied"]
        tot = rec["archive_total_cells"]
        qd = rec["qd_score"]
        pr = 100.0 * rec["pass_rate"]
        dt = rec["elapsed_s"]

        base_str = ""
        best_base = _best_baseline_bpb(baseline_results)
        if best_base is not None and math.isfinite(bpb):
            b_name, b_val = best_base
            delta = bpb - b_val
            base_str = f" | vs {b_name} {delta:+.3f} bpb"

        fit_s = f"{fit:.3f}" if math.isfinite(fit) else "n/a"
        bpb_s = f"{bpb:.3f}" if math.isfinite(bpb) else "n/a"
        print(
            f"[{tag} {gen:02d}] best_fit={fit_s} | val_bpb={bpb_s} | "
            f"parity={par:.2f} | mqar={mqar:.2f} | "
            f"archive={occ}/{tot} (QD={qd:.2f}) | pass={pr:.0f}% | {dt:.1f}s{base_str}"
        )

    # ------------------------------------------------------------------
    # Atomic JSON Checkpointing
    # ------------------------------------------------------------------

    def to_checkpoint_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "generation": int(self.generation),
            "initialized": bool(self.initialized),
            "seed": int(self.config.seed),
            "rng_state": _serialize_rng_state(self.rng),
            "archive": self.archive.to_dict(),
            "islands": [
                [
                    {
                        "genome": g.to_dict(),
                        "eval_result": _eval_result_to_dict(r),
                    }
                    for g, r in pop
                ]
                for pop in self.islands
            ],
            "history": copy.deepcopy(self.history),
            "stage2_results": [
                {
                    "genome": g.to_dict(),
                    "eval_result": _eval_result_to_dict(r),
                }
                for g, r in self.stage2_results
            ],
        }

    def save_checkpoint(self, path: str | None = None) -> str:
        """Atomically write engine state as JSON via temp file + fsync + os.replace."""
        target = str(path if path is not None else self.config.checkpoint_path)
        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{target}.tmp.{os.getpid()}"
        payload = self.to_checkpoint_dict()
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        return target

    def load_checkpoint(self, path: str | None = None) -> bool:
        """Restore engine state from JSON checkpoint if present. Returns True if loaded."""
        target = str(path if path is not None else self.config.checkpoint_path)
        if not os.path.isfile(target):
            return False
        with open(target, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        self.generation = int(data.get("generation", 0))
        self.initialized = bool(data.get("initialized", True))
        if "rng_state" in data:
            self.rng.setstate(_deserialize_rng_state(data["rng_state"]))
        self.archive = MapElitesArchive.from_dict(data.get("archive", {}))

        raw_islands = data.get("islands", [])
        self.islands = [[] for _ in range(self.num_islands)]
        for i in range(min(self.num_islands, len(raw_islands))):
            self.islands[i] = [
                (
                    AlienGenome.from_dict(item["genome"]),
                    _eval_result_from_dict(item["eval_result"]),
                )
                for item in raw_islands[i]
            ]

        self.history = list(data.get("history", []))
        self.stage2_results = [
            (
                AlienGenome.from_dict(item["genome"]),
                _eval_result_from_dict(item["eval_result"]),
            )
            for item in data.get("stage2_results", [])
        ]
        return True

    # ------------------------------------------------------------------
    # Main Evolution Loop
    # ------------------------------------------------------------------

    def run(
        self,
        generations: int | None = None,
        resume: bool = True,
        baseline_results: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run the 100%-blind Tabula Rasa 3-Island MAP-Elites evolution loop."""
        target_gens = int(self.config.generations if generations is None else generations)

        if resume and self.config.checkpoint_path and os.path.isfile(self.config.checkpoint_path):
            loaded = self.load_checkpoint(self.config.checkpoint_path)
            if loaded and self.config.verbose:
                print(
                    f"[RESUME] Loaded checkpoint '{self.config.checkpoint_path}' at "
                    f"generation {self.generation} ({len(self.archive)}/{self.archive.total_cells} niches)."
                )
        elif not resume:
            self.rng = random.Random(int(self.config.seed))
            self.archive = MapElitesArchive()
            self.islands = [[] for _ in range(self.num_islands)]
            self.history = []
            self.stage2_results = []
            self.generation = 0
            self.initialized = False

        if not self.initialized:
            self._initialize_tabula_rasa(baseline_results=baseline_results)

        start_gen = self.generation + 1
        for gen in range(start_gen, target_gens + 1):
            t0 = time.perf_counter()
            batch_genomes: list[AlienGenome] = []
            batch_islands: list[int] = []
            batch_signatures: set[str] = set()

            for isl_idx in range(self.num_islands):
                for _ in range(int(self.config.offspring_per_island)):
                    child = self._produce_offspring(isl_idx, generation=gen, batch_signatures=batch_signatures)
                    batch_genomes.append(child)
                    batch_islands.append(isl_idx)

            results = self.evaluator.evaluate_batch_stage1(batch_genomes)
            self._ingest_batch(batch_genomes, results, batch_islands)

            if self.config.migration_interval > 0 and (gen % int(self.config.migration_interval) == 0):
                moved = self._migrate_elites()
                if self.config.verbose and moved > 0:
                    print(f"  [MIGRATE gen={gen:02d}] Exchanged {moved} elites across {self.num_islands} islands.")

            self.generation = gen
            elapsed = time.perf_counter() - t0
            rec = self._record_generation(generation=gen, batch_results=results, elapsed_s=elapsed)
            self.save_checkpoint()
            self._log_progress(rec, baseline_results=baseline_results, tag="GEN")

            if (
                self.config.periodic_stage2_interval > 0
                and gen < target_gens
                and (gen % int(self.config.periodic_stage2_interval) == 0)
            ):
                self.promote_top_to_stage2(top_k=1)

        if self.config.stage2_top_k > 0:
            self.promote_top_to_stage2(top_k=int(self.config.stage2_top_k))

        best_entry = self.archive.best()
        best_genome = best_entry[0] if best_entry is not None else None
        best_eval = best_entry[1] if best_entry is not None else None

        return {
            "generations_completed": int(self.generation),
            "archive": self.archive,
            "archive_coverage": self.archive.coverage(),
            "archive_occupied": len(self.archive),
            "qd_score": self.archive.qd_score(),
            "best_genome": best_genome,
            "best_eval": best_eval,
            "top_elites": self.archive.top_k(max(5, int(self.config.stage2_top_k))),
            "stage2_results": list(self.stage2_results),
            "history": list(self.history),
            "checkpoint_path": self.config.checkpoint_path,
            "baseline_results": baseline_results,
        }
