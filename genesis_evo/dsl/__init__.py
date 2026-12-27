"""Typed Register-Graph Genome DSL, primitives, compiler, and exporters."""

from __future__ import annotations

from genesis_evo.dsl.compiler import (
    AlienLM,
    compile_genome,
    estimate_genome_params,
    export_latex_equations,
    export_standalone_pytorch,
    fit_width_to_budget,
)
from genesis_evo.dsl.genome import AlienGenome, LOOP_MODES, OpNode
from genesis_evo.dsl.primitives import (
    AlienPrimitive,
    PRIMITIVE_SPECS,
    RMSNorm,
    build_primitive,
    estimate_primitive_params,
)

__all__ = [
    "AlienGenome",
    "AlienLM",
    "AlienPrimitive",
    "LOOP_MODES",
    "OpNode",
    "PRIMITIVE_SPECS",
    "RMSNorm",
    "build_primitive",
    "compile_genome",
    "estimate_genome_params",
    "estimate_primitive_params",
    "export_latex_equations",
    "export_standalone_pytorch",
    "fit_width_to_budget",
]
