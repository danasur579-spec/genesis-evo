"""Comprehensive fuzzing, causality, streaming, pruning, and export tests for genesis_evo.dsl."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from genesis_evo.arena import stage0_physics_check
from genesis_evo.dsl import (
    AlienGenome,
    AlienLM,
    LOOP_MODES,
    OpNode,
    PRIMITIVE_SPECS,
    compile_genome,
    estimate_genome_params,
    export_latex_equations,
    export_standalone_pytorch,
    fit_width_to_budget,
)
from genesis_evo.evolution import (
    MUTATION_OPERATORS,
    crossover_genomes,
    mutate_genome,
)
from genesis_evo.kernels import MATRIX_MEMORY_MODES, VEC_RECURRENCE_MODES


def _all_primitive_test_cases() -> list[tuple[str, dict]]:
    """Enumerate all 23 primitives across every mode / kernel / lag / window setting."""
    cases: list[tuple[str, dict]] = []
    for op_type, spec in PRIMITIVE_SPECS.items():
        if op_type == "vec_recurrence":
            for mode in VEC_RECURRENCE_MODES:
                cases.append((op_type, {"mode": mode}))
        elif op_type == "matrix_memory":
            for mode in MATRIX_MEMORY_MODES:
                cases.append((op_type, {"mode": mode}))
        elif op_type == "causal_conv1d":
            key = "kernel_size" if "kernel_size" in spec.get("default_params", {}) else "k"
            for k in (2, 4, 8):
                cases.append((op_type, {key: k}))
        elif op_type == "causal_shift":
            key = "shift" if "shift" in spec.get("default_params", {}) else "lag"
            for lag in (1, 2, 4, 8):
                cases.append((op_type, {key: lag}))
        elif op_type == "causal_local_attn":
            key = "window_size" if "window_size" in spec.get("default_params", {}) else "window"
            for w in (8, 16):
                cases.append((op_type, {key: w}))
        else:
            cases.append((op_type, dict(spec.get("default_params", {}))))
    return cases


def test_fuzz_320_tabula_rasa_mutations_and_crossovers_compile_cleanly() -> None:
    """Fuzz 320 random Tabula Rasa genomes + all 12 mutation ops + 40 crossovers."""
    py_rng = random.Random(2026)
    np_rng = np.random.default_rng(2026)

    genomes: list[AlienGenome] = []
    dyn_classes: set[int] = set()
    topo_classes: set[int] = set()

    # 320 random Tabula Rasa genomes (mix of Python random.Random and numpy Generator)
    for i in range(320):
        rng = py_rng if i % 2 == 0 else np_rng
        g = AlienGenome.random_tabula_rasa(rng, max_nodes=8)
        genomes.append(g)
        dyn_classes.add(g.dynamics_class())
        topo_classes.add(g.topology_class())

    assert dyn_classes == {0, 1, 2, 3}, f"Missing dynamics classes: {dyn_classes}"
    assert topo_classes == {0, 1, 2}, f"Missing topology classes: {topo_classes}"

    # Apply all 12 mutation operators explicitly + random temperature mutations
    mutated: list[AlienGenome] = []
    for idx, op_name in enumerate(MUTATION_OPERATORS):
        for rep in range(3):
            parent = genomes[(idx * 3 + rep) % len(genomes)]
            child, used = mutate_genome(parent, py_rng, temperature=1.2, op_name=op_name)
            assert isinstance(used, str)
            mutated.append(child)

    # Apply 40 subgraph-grafting crossovers
    crossed: list[AlienGenome] = []
    for i in range(40):
        pa = genomes[i]
        pb = genomes[i + 50]
        crossed.append(crossover_genomes(pa, pb, py_rng))

    all_candidates = genomes + mutated + crossed
    assert len(all_candidates) == 320 + 36 + 40

    # 100% must fit budget and compile with exact analytical param count & valid shapes
    budgets = (10000, 22500, 50000, 100000)
    x_probe = torch.randint(0, 256, (2, 16), dtype=torch.long)

    for idx, g in enumerate(all_candidates):
        budget = budgets[idx % len(budgets)] if idx < 40 else 22500
        spec = fit_width_to_budget(g, target_params=budget, tolerance=0.12)
        D = spec["d_model"]
        H = spec["n_heads"]
        d_h = spec["d_head"]
        assert D >= 8 and D % 2 == 0
        assert H >= 1 and D % (2 * H) == 0
        assert d_h == D // H and d_h >= 4 and d_h % 2 == 0

        # Compile and verify param estimate exactness for first 120 genomes (covers all budgets, mutations, crossovers)
        if idx < 60 or idx >= 320:
            model, info = compile_genome(g, target_params=budget, tolerance=0.12)
            actual_params = model.count_parameters()["total"]
            est_params = estimate_genome_params(g, D, H, vocab_size=256)
            assert actual_params == est_params == info["param_count"]

            # Spot-check forward pass on 60 diverse compiled models
            if idx % 3 == 0:
                model.eval()
                with torch.no_grad():
                    logits, _ = model(x_probe)
                assert logits.shape == (2, 16, 256)
                assert torch.isfinite(logits).all()


@pytest.mark.parametrize("op_type,params", _all_primitive_test_cases())
def test_every_primitive_causality_and_streaming_equivalence(op_type: str, params: dict) -> None:
    """Every primitive configuration must be strictly causal (0.0 leak) and match O(1) step() < 1e-4."""
    arity = int(PRIMITIVE_SPECS[op_type]["arity"])
    if arity == 1:
        nodes = [OpNode(op_type=op_type, inputs=(0,), output=0, params=params)]
        num_regs = 2
    else:
        nodes = [
            OpNode(op_type="causal_shift", inputs=(0,), output=1, params={"lag": 1}),
            OpNode(op_type=op_type, inputs=(0, 1), output=0, params=params),
        ]
        num_regs = 2

    genome = AlienGenome(
        genome_id=f"prim_{op_type}",
        num_vec_regs=num_regs,
        num_mat_regs=1 if op_type == "matrix_memory" else 0,
        nodes=nodes,
        n_loops=2,
        loop_mode="per_loop_norms",
        output_reg=0,
        use_vrl=True,
        slow_head_floor=0.92,
    )
    model, _ = compile_genome(genome, target_params=22500, tolerance=0.15)
    model.eval()

    # 1. Stage 0 physics + strict causality check
    passed, reason = stage0_physics_check(model, device="cpu", seq_len=32, long_seq_len=64)
    assert passed, f"Primitive {op_type} ({params}) failed stage0: {reason}"

    # 2. Exact 0.0 future leakage check
    gen = torch.Generator(device="cpu").manual_seed(99)
    x = torch.randint(0, 256, (2, 24), generator=gen, dtype=torch.long)
    x_pert = x.clone()
    x_pert[:, 12:] = (x[:, 12:] + 13) % 256
    with torch.no_grad():
        la, _ = model(x)
        lb, _ = model(x_pert)
    leak = (la[:, :12] - lb[:, :12]).abs().max().item()
    assert leak < 1e-6, f"Future leak detected in {op_type} ({params}): {leak}"

    # 3. forward() vs byte-by-byte O(1) step() equivalence
    with torch.no_grad():
        logits_par, _ = model(x)
        states = model.init_states(2, device="cpu", dtype=torch.float32)
        step_out = []
        for t in range(x.shape[1]):
            lt, states = model.step(x[:, t], states)
            step_out.append(lt)
        logits_seq = torch.stack(step_out, dim=1)

    max_diff = (logits_par - logits_seq).abs().max().item()
    assert max_diff < 1e-4, f"Streaming mismatch in {op_type} ({params}): {max_diff}"


@pytest.mark.parametrize("loop_mode", LOOP_MODES)
@pytest.mark.parametrize("use_vrl", [False, True])
def test_all_loop_modes_and_vrl_streaming_equivalence(loop_mode: str, use_vrl: bool) -> None:
    genome = AlienGenome(
        genome_id=f"loop_{loop_mode}_{int(use_vrl)}",
        num_vec_regs=3,
        num_mat_regs=1,
        nodes=[
            OpNode("causal_conv1d", (0,), 1, {"k": 4}),
            OpNode("vec_recurrence", (1,), 1, {"mode": "second_order_oscillator"}),
            OpNode("matrix_memory", (1,), 2, {"mode": "rotational_delta"}),
            OpNode("hyper_film", (2, 0), 0, {}),
        ],
        n_loops=3,
        loop_mode=loop_mode,
        output_reg=0,
        use_vrl=use_vrl,
        slow_head_floor=0.90,
    )
    model, _ = compile_genome(genome, target_params=22500)
    model.eval()

    x = torch.randint(0, 256, (2, 20), dtype=torch.long)
    with torch.no_grad():
        logits_par, _ = model(x)
        states = model.init_states(2, device="cpu", dtype=torch.float32)
        ys = []
        for t in range(x.shape[1]):
            lt, states = model.step(x[:, t], states)
            ys.append(lt)
        logits_seq = torch.stack(ys, dim=1)

    assert (logits_par - logits_seq).abs().max().item() < 1e-4


def test_stage0_rejects_deliberately_leaky_module() -> None:
    """Anti-cheat causality guard must reject a module that peeks at future tokens."""

    class LeakyToyLM(nn.Module):
        def __init__(self, vocab_size: int = 256, d_model: int = 16) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.proj = nn.Linear(d_model, vocab_size)

        def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, None]:
            h = self.embed(idx)
            # Deliberate future leak: global mean across entire sequence T!
            leaked = h + 0.25 * h.mean(dim=1, keepdim=True)
            return self.proj(leaked), None

    leaky = LeakyToyLM()
    passed, reason = stage0_physics_check(leaky, device="cpu", seq_len=32)
    assert passed is False
    assert "causality" in reason.lower(), f"Expected causality rejection, got: {reason}"


def test_json_roundtrip_and_dead_node_pruning_exactness() -> None:
    genome = AlienGenome(
        genome_id="prune_test_01",
        num_vec_regs=4,
        num_mat_regs=1,
        nodes=[
            OpNode("linear", (0,), 1, {}),
            # Dead branch writing to reg 2 and 3, never read by output_reg 0
            OpNode("vec_recurrence", (0,), 2, {"mode": "complex_oscillator"}),
            OpNode("sin", (2,), 3, {}),
            # Live branch feeding reg 0
            OpNode("matrix_memory", (1,), 1, {"mode": "householder_delta"}),
            OpNode("add", (0, 1), 0, {}),
        ],
        n_loops=2,
        loop_mode="weight_tied",
        output_reg=0,
        use_vrl=False,
        slow_head_floor=0.94,
        metadata={"origin": "test", "gen": 0},
    )

    # JSON round-trip
    raw_json = genome.to_json(indent=2)
    restored = AlienGenome.from_json(raw_json)
    assert restored.to_dict() == genome.to_dict()
    assert restored.structural_signature() == genome.structural_signature()

    # Dead-node pruning
    pruned = genome.prune_dead_nodes()
    assert len(genome.nodes) == 5
    assert len(pruned.nodes) == 3
    assert [n.op_type for n in pruned.nodes] == ["linear", "matrix_memory", "add"]
    assert pruned.structural_signature() == genome.structural_signature()

    # Exact functional equivalence when copying live weights
    D, H = 16, 2
    m_full = AlienLM(genome, d_model=D, n_heads=H)
    m_pruned = AlienLM(pruned, d_model=D, n_heads=H)

    with torch.no_grad():
        m_pruned.embed.weight.copy_(m_full.embed.weight)
        m_pruned.final_norm.weight.copy_(m_full.final_norm.weight)
        assert m_pruned.step_embed is not None and m_full.step_embed is not None
        m_pruned.step_embed.weight.copy_(m_full.step_embed.weight)
        # Alive indices in m_full.bodies[0] are 0, 3, 4 -> mapped to 0, 1, 2 in m_pruned
        for dst_i, src_i in enumerate((0, 3, 4)):
            m_pruned.bodies[0][dst_i].load_state_dict(m_full.bodies[0][src_i].state_dict())

    m_full.eval()
    m_pruned.eval()
    x = torch.randint(0, 256, (2, 18), dtype=torch.long)
    with torch.no_grad():
        y_full, _ = m_full(x)
        y_pruned, _ = m_pruned(x)
    assert (y_full - y_pruned).abs().max().item() < 1e-6


def test_standalone_pytorch_export_and_latex(tmp_path: Path) -> None:
    genome = AlienGenome(
        genome_id="export_alien_42",
        num_vec_regs=3,
        num_mat_regs=1,
        nodes=[
            OpNode("causal_conv1d", (0,), 1, {"k": 4}),
            OpNode("vec_recurrence", (1,), 1, {"mode": "complex_oscillator"}),
            OpNode("matrix_memory", (1,), 2, {"mode": "oja_hebbian"}),
            OpNode("lerp_gate", (0, 2), 0, {}),
        ],
        n_loops=2,
        loop_mode="adaptive_halt",
        output_reg=0,
        use_vrl=True,
        slow_head_floor=0.91,
    )
    model, spec = compile_genome(genome, target_params=22500)
    model.eval()

    code = export_standalone_pytorch(genome, spec, class_name="DiscoveredAlien42LM")
    assert "genesis_evo" not in code, "Exported standalone code must have zero genesis_evo imports"

    latex = export_latex_equations(genome)
    assert len(latex.strip()) > 20
    assert "\\" in latex

    py_path = tmp_path / "exported_alien.py"
    py_path.write_text(code, encoding="utf-8")

    module_spec = importlib.util.spec_from_file_location("exported_alien_mod", str(py_path))
    assert module_spec is not None and module_spec.loader is not None
    mod = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(mod)

    exported_cls = getattr(mod, "DiscoveredAlien42LM")
    exported_model = exported_cls()
    exported_model.load_state_dict(model.state_dict(), strict=True)
    exported_model.eval()

    x = torch.randint(0, 256, (2, 20), dtype=torch.long)
    with torch.no_grad():
        y_orig, _ = model(x)
        y_exp, _ = exported_model(x)
        assert (y_orig - y_exp).abs().max().item() < 1e-5

        st_exp = exported_model.init_states(2, device="cpu", dtype=torch.float32)
        step_ys = []
        for t in range(x.shape[1]):
            yt, st_exp = exported_model.step(x[:, t], st_exp)
            step_ys.append(yt)
        y_exp_step = torch.stack(step_ys, dim=1)
        assert (y_orig - y_exp_step).abs().max().item() < 1e-4
