"""Genesis-Evo: Tabula Rasa evolution of micro-scale byte-level language models."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_EXPORTS: dict[str, tuple[str, str]] = {
    # Kernels
    "VEC_RECURRENCE_MODES": ("genesis_evo.kernels", "VEC_RECURRENCE_MODES"),
    "MATRIX_MEMORY_MODES": ("genesis_evo.kernels", "MATRIX_MEMORY_MODES"),
    "alien_vec_recurrence": ("genesis_evo.kernels", "alien_vec_recurrence"),
    "alien_vec_recurrence_step": ("genesis_evo.kernels", "alien_vec_recurrence_step"),
    "alien_matrix_memory": ("genesis_evo.kernels", "alien_matrix_memory"),
    "alien_matrix_memory_step": ("genesis_evo.kernels", "alien_matrix_memory_step"),
    "verify_cuda_vs_reference": ("genesis_evo.kernels", "verify_cuda_vs_reference"),
    "benchmark_cuda_vs_reference": ("genesis_evo.kernels", "benchmark_cuda_vs_reference"),
    # DSL & Compiler
    "OpNode": ("genesis_evo.dsl", "OpNode"),
    "AlienGenome": ("genesis_evo.dsl", "AlienGenome"),
    "PRIMITIVE_SPECS": ("genesis_evo.dsl", "PRIMITIVE_SPECS"),
    "AlienLM": ("genesis_evo.dsl", "AlienLM"),
    "compile_genome": ("genesis_evo.dsl", "compile_genome"),
    "fit_width_to_budget": ("genesis_evo.dsl", "fit_width_to_budget"),
    "export_standalone_pytorch": ("genesis_evo.dsl", "export_standalone_pytorch"),
    "export_latex_equations": ("genesis_evo.dsl", "export_latex_equations"),
    # Arena & Baselines
    "ArenaDatasets": ("genesis_evo.arena", "ArenaDatasets"),
    "load_arena_datasets": ("genesis_evo.arena", "load_arena_datasets"),
    "MarkovBaseline": ("genesis_evo.arena", "MarkovBaseline"),
    "ByteTransformerBaseline": ("genesis_evo.arena", "ByteTransformerBaseline"),
    "SignedMinGRUBaseline": ("genesis_evo.arena", "SignedMinGRUBaseline"),
    "GenesisV31Baseline": ("genesis_evo.arena", "GenesisV31Baseline"),
    "Muon": ("genesis_evo.arena", "Muon"),
    "build_muon_adamw_optimizers": ("genesis_evo.arena", "build_muon_adamw_optimizers"),
    "EvalConfig": ("genesis_evo.arena", "EvalConfig"),
    "EvalResult": ("genesis_evo.arena", "EvalResult"),
    "ArenaEvaluator": ("genesis_evo.arena", "ArenaEvaluator"),
    "stage0_physics_check": ("genesis_evo.arena", "stage0_physics_check"),
    # Evolution
    "mutate_genome": ("genesis_evo.evolution", "mutate_genome"),
    "crossover_genomes": ("genesis_evo.evolution", "crossover_genomes"),
    "MapElitesArchive": ("genesis_evo.evolution", "MapElitesArchive"),
    "EvolutionConfig": ("genesis_evo.evolution", "EvolutionConfig"),
    "EvolutionEngine": ("genesis_evo.evolution", "EvolutionEngine"),
    # Autopsy
    "autopsy_genome": ("genesis_evo.autopsy", "autopsy_genome"),
    "plot_archive_and_pareto": ("genesis_evo.autopsy", "plot_archive_and_pareto"),
}

__all__ = ["__version__", *_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
