"""Unconstrained mutation and subgraph-grafting crossover operators for AlienGenome."""

from __future__ import annotations

import copy
import random
from typing import Any, Sequence

from genesis_evo.dsl import AlienGenome, OpNode, PRIMITIVE_SPECS
from genesis_evo.kernels import MATRIX_MEMORY_MODES, VEC_RECURRENCE_MODES

LOOP_MODES: tuple[str, ...] = (
    "untied",
    "weight_tied",
    "per_loop_norms",
    "adaptive_halt",
)

HYPER_OR_OSCILLATOR_OPS: tuple[str, ...] = (
    "hyper_film",
    "complex_rot2d",
    "sin",
    "cos",
)

EXOTIC_PRIMITIVES: tuple[str, ...] = (
    "vec_recurrence",
    "matrix_memory",
    "hyper_film",
    "complex_rot2d",
    "sin",
    "cos",
    "rational_pade",
    "square_norm",
    "causal_shift",
    "lerp_gate",
    "mul",
)

MUTATION_OPERATORS: tuple[str, ...] = (
    "insert_node",
    "delete_node",
    "swap_primitive",
    "mutate_recurrence_mode",
    "rewire_input_or_output",
    "mutate_loop_depth",
    "mutate_loop_mode",
    "mutate_slow_head_floor",
    "toggle_vrl",
    "inject_hyper_or_oscillator",
    "mutate_register_bank",
    "duplicate_subgraph",
)

MIN_NODES = 1
MAX_NODES = 16
MIN_VEC_REGS = 2
MAX_VEC_REGS = 6
MIN_LOOPS = 1
MAX_LOOPS = 6
MIN_SLOW_FLOOR = 0.0
MAX_SLOW_FLOOR = 0.97


class _RNGAdapter:
    """Thin adapter supporting Python random.Random, numpy.random.Generator, or None."""

    def __init__(self, rng: Any) -> None:
        if rng is None:
            self._rng: Any = random.Random()
            self._is_np = False
        elif isinstance(rng, random.Random):
            self._rng = rng
            self._is_np = False
        elif hasattr(rng, "integers") and hasattr(rng, "random"):
            self._rng = rng
            self._is_np = True
        else:
            self._rng = rng
            self._is_np = False

    def random(self) -> float:
        if self._is_np:
            return float(self._rng.random())
        return float(self._rng.random())

    def randint(self, low: int, high: int) -> int:
        if low >= high:
            return int(low)
        if self._is_np:
            return int(self._rng.integers(low, high + 1))
        return int(self._rng.randint(low, high))

    def choice(self, seq: Sequence[Any]) -> Any:
        if not seq:
            raise ValueError("Cannot choose from an empty sequence.")
        idx = self.randint(0, len(seq) - 1)
        return seq[idx]

    def weighted_choice(self, items: Sequence[Any], weights: Sequence[float]) -> Any:
        total = float(sum(max(0.0, w) for w in weights))
        if total <= 0.0:
            return self.choice(items)
        r = self.random() * total
        acc = 0.0
        for item, w in zip(items, weights):
            acc += max(0.0, float(w))
            if r <= acc:
                return item
        return items[-1]

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        if self._is_np:
            return float(self._rng.normal(mu, sigma))
        return float(self._rng.gauss(mu, sigma))

    def new_id(self, prefix: str = "alien") -> str:
        val = self.randint(0, 0xFFFFFFFF)
        return f"{prefix}_{val:08x}"


def _get_spec(op_type: str) -> Any:
    return PRIMITIVE_SPECS[op_type]


def _spec_arity(op_type: str) -> int:
    spec = _get_spec(op_type)
    if isinstance(spec, dict):
        return int(spec.get("arity", 1))
    return int(getattr(spec, "arity", 1))


def _spec_default_params(op_type: str) -> dict[str, Any]:
    spec = _get_spec(op_type)
    if isinstance(spec, dict):
        raw = spec.get("default_params", spec.get("params", {}))
    else:
        raw = getattr(spec, "default_params", getattr(spec, "params", {}))
    return copy.deepcopy(dict(raw)) if raw else {}


def _all_primitives() -> list[str]:
    return list(PRIMITIVE_SPECS.keys())


def _sample_primitive(rng: _RNGAdapter, exotic_bias: bool = False, exclude: str | None = None) -> str:
    ops = [op for op in _all_primitives() if op != exclude]
    if not ops:
        ops = _all_primitives()
    if not exotic_bias:
        return str(rng.choice(ops))
    exotic_set = set(EXOTIC_PRIMITIVES)
    weights = [3.0 if op in exotic_set else 1.0 for op in ops]
    return str(rng.weighted_choice(ops, weights))


def _sample_vec_mode(rng: _RNGAdapter, exclude: str | None = None, exotic_bias: bool = False) -> str:
    candidates = [m for m in VEC_RECURRENCE_MODES if m != exclude] or list(VEC_RECURRENCE_MODES)
    if not exotic_bias:
        return str(rng.choice(candidates))
    weights = [1.0 if m == "signed_mingru" else 2.5 for m in candidates]
    return str(rng.weighted_choice(candidates, weights))


def _sample_matrix_mode(rng: _RNGAdapter, exclude: str | None = None, exotic_bias: bool = False) -> str:
    candidates = [m for m in MATRIX_MEMORY_MODES if m != exclude] or list(MATRIX_MEMORY_MODES)
    if not exotic_bias:
        return str(rng.choice(candidates))
    weights = [1.0 if m == "householder_delta" else 2.0 for m in candidates]
    return str(rng.weighted_choice(candidates, weights))


def _sample_params_for_op(op_type: str, rng: _RNGAdapter, exotic_bias: bool = False) -> dict[str, Any]:
    params = _spec_default_params(op_type)
    spec = _get_spec(op_type)
    choices_map = spec.get("choices", {}) if isinstance(spec, dict) else getattr(spec, "choices", {})
    if isinstance(choices_map, dict):
        for key, vals in choices_map.items():
            if vals:
                params[key] = rng.choice(tuple(vals))

    if op_type == "vec_recurrence":
        params["mode"] = _sample_vec_mode(rng, exotic_bias=exotic_bias)
    elif op_type == "matrix_memory":
        params["mode"] = _sample_matrix_mode(rng, exotic_bias=exotic_bias)
    elif op_type == "causal_conv1d":
        k_val = int(rng.choice((2, 4, 8)))
        if "kernel_size" in params:
            params["kernel_size"] = k_val
        else:
            params["k"] = k_val
    elif op_type == "causal_shift":
        lag_val = int(rng.choice((1, 2, 4, 8)))
        if "shift" in params:
            params["shift"] = lag_val
        else:
            params["lag"] = lag_val
    elif op_type == "causal_local_attn":
        win_val = int(rng.choice((8, 16)))
        if "window_size" in params:
            params["window_size"] = win_val
        else:
            params["window"] = win_val
    return params


def _clone_genome(genome: AlienGenome, rng: _RNGAdapter) -> AlienGenome:
    nodes_copy = [
        OpNode(
            op_type=n.op_type,
            inputs=tuple(int(r) for r in n.inputs),
            output=int(n.output),
            params=copy.deepcopy(dict(n.params)),
        )
        for n in genome.nodes
    ]
    meta_copy = copy.deepcopy(dict(genome.metadata)) if genome.metadata else {}
    return AlienGenome(
        genome_id=rng.new_id("alien"),
        num_vec_regs=int(genome.num_vec_regs),
        num_mat_regs=int(genome.num_mat_regs),
        nodes=nodes_copy,
        n_loops=int(genome.n_loops),
        loop_mode=str(genome.loop_mode),
        output_reg=int(genome.output_reg),
        use_vrl=bool(genome.use_vrl),
        slow_head_floor=float(genome.slow_head_floor),
        metadata=meta_copy,
    )


def _active_registers_before(nodes: list[OpNode], pos: int, num_vec_regs: int) -> list[int]:
    """Registers that carry non-zero signal up to index `pos` (always includes reg 0)."""
    active = {0}
    for n in nodes[:pos]:
        if 0 <= n.output < num_vec_regs:
            active.add(n.output)
    return sorted(active)


def _make_random_node(
    op_type: str,
    num_vec_regs: int,
    rng: _RNGAdapter,
    active_regs: Sequence[int] | None = None,
    exotic_bias: bool = False,
) -> OpNode:
    arity = _spec_arity(op_type)
    all_regs = list(range(num_vec_regs))
    pool = list(active_regs) if active_regs else all_regs
    inputs: list[int] = []
    for slot in range(arity):
        if slot == 0 and pool and rng.random() < 0.75:
            reg = int(rng.choice(pool))
        elif rng.random() < 0.5 and pool:
            reg = int(rng.choice(pool))
        else:
            reg = int(rng.choice(all_regs))
        inputs.append(reg)
    if arity == 2 and num_vec_regs >= 2 and inputs[0] == inputs[1] and rng.random() < 0.65:
        other = [r for r in all_regs if r != inputs[0]]
        inputs[1] = int(rng.choice(other))
    output = int(rng.choice(all_regs))
    params = _sample_params_for_op(op_type, rng, exotic_bias=exotic_bias)
    return OpNode(op_type=op_type, inputs=tuple(inputs), output=output, params=params)


def repair_genome(genome: AlienGenome, rng: Any = None) -> AlienGenome:
    """Enforce all structural and register invariants so a genome is guaranteed compilable."""
    ra = rng if isinstance(rng, _RNGAdapter) else _RNGAdapter(rng)

    genome.num_vec_regs = max(MIN_VEC_REGS, min(MAX_VEC_REGS, int(genome.num_vec_regs)))
    genome.n_loops = max(MIN_LOOPS, min(MAX_LOOPS, int(genome.n_loops)))
    if genome.loop_mode not in LOOP_MODES:
        genome.loop_mode = str(ra.choice(LOOP_MODES))
    genome.slow_head_floor = round(
        max(MIN_SLOW_FLOOR, min(MAX_SLOW_FLOOR, float(genome.slow_head_floor))), 4
    )
    genome.use_vrl = bool(genome.use_vrl)

    # Ensure at least one valid node and cap at MAX_NODES.
    if not genome.nodes:
        op = _sample_primitive(ra)
        genome.nodes = [_make_random_node(op, genome.num_vec_regs, ra, active_regs=[0])]
    if len(genome.nodes) > MAX_NODES:
        genome.nodes = genome.nodes[:MAX_NODES]

    repaired_nodes: list[OpNode] = []
    all_ops = _all_primitives()
    for node in genome.nodes:
        op_type = node.op_type if node.op_type in PRIMITIVE_SPECS else str(ra.choice(all_ops))
        arity = _spec_arity(op_type)
        in_regs = [int(r) % genome.num_vec_regs for r in node.inputs]
        while len(in_regs) < arity:
            in_regs.append(ra.randint(0, genome.num_vec_regs - 1))
        if len(in_regs) > arity:
            in_regs = in_regs[:arity]
        out_reg = int(node.output) % genome.num_vec_regs

        # Merge with default params to ensure required parameter keys exist.
        params = _spec_default_params(op_type)
        if node.params:
            params.update(copy.deepcopy(dict(node.params)))
        if op_type == "vec_recurrence" and params.get("mode") not in VEC_RECURRENCE_MODES:
            params["mode"] = _sample_vec_mode(ra)
        elif op_type == "matrix_memory" and params.get("mode") not in MATRIX_MEMORY_MODES:
            params["mode"] = _sample_matrix_mode(ra)

        repaired_nodes.append(
            OpNode(
                op_type=op_type,
                inputs=tuple(in_regs),
                output=out_reg,
                params=params,
            )
        )
    genome.nodes = repaired_nodes

    genome.output_reg = int(genome.output_reg) % genome.num_vec_regs
    node_outputs = {n.output for n in genome.nodes}
    if node_outputs and genome.output_reg not in node_outputs:
        genome.output_reg = genome.nodes[-1].output

    n_mat = sum(1 for n in genome.nodes if n.op_type == "matrix_memory")
    if n_mat > 0:
        genome.num_mat_regs = max(1, min(2, max(int(genome.num_mat_regs), n_mat)))
    else:
        genome.num_mat_regs = max(0, min(2, int(genome.num_mat_regs)))

    return genome


# ---------------------------------------------------------------------------
# Individual mutation operators (12 unconstrained operators)
# ---------------------------------------------------------------------------


def _op_insert_node(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    if len(g.nodes) >= MAX_NODES:
        return _op_swap_primitive(g, rng, temperature, exotic_bias)
    pos = rng.randint(0, len(g.nodes))
    active = _active_registers_before(g.nodes, pos, g.num_vec_regs)
    op_type = _sample_primitive(rng, exotic_bias=exotic_bias)
    node = _make_random_node(op_type, g.num_vec_regs, rng, active_regs=active, exotic_bias=exotic_bias)
    g.nodes.insert(pos, node)
    # Occasionally route output_reg to the newly added node if inserted at end.
    if pos == len(g.nodes) - 1 and rng.random() < 0.35:
        g.output_reg = node.output
    return "insert_node"


def _op_delete_node(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    if len(g.nodes) <= MIN_NODES:
        return _op_swap_primitive(g, rng, temperature, exotic_bias)
    idx = rng.randint(0, len(g.nodes) - 1)
    g.nodes.pop(idx)
    return "delete_node"


def _op_swap_primitive(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    idx = rng.randint(0, len(g.nodes) - 1)
    old_node = g.nodes[idx]
    new_op = _sample_primitive(rng, exotic_bias=exotic_bias, exclude=old_node.op_type)
    new_arity = _spec_arity(new_op)
    inputs = list(old_node.inputs)
    while len(inputs) < new_arity:
        active = _active_registers_before(g.nodes, idx, g.num_vec_regs)
        candidates = [r for r in active if r not in inputs] or list(range(g.num_vec_regs))
        inputs.append(int(rng.choice(candidates)))
    if len(inputs) > new_arity:
        inputs = [int(rng.choice(inputs))] if new_arity == 1 else inputs[:new_arity]
    new_params = _sample_params_for_op(new_op, rng, exotic_bias=exotic_bias)
    g.nodes[idx] = OpNode(
        op_type=new_op,
        inputs=tuple(inputs),
        output=old_node.output,
        params=new_params,
    )
    return "swap_primitive"


def _op_mutate_recurrence_mode(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    rec_indices = [
        i for i, n in enumerate(g.nodes) if n.op_type in ("vec_recurrence", "matrix_memory")
    ]
    if rec_indices:
        idx = int(rng.choice(rec_indices))
        node = g.nodes[idx]
        cur_mode = node.params.get("mode")
        if node.op_type == "vec_recurrence":
            new_mode = _sample_vec_mode(rng, exclude=cur_mode, exotic_bias=exotic_bias)
        else:
            new_mode = _sample_matrix_mode(rng, exclude=cur_mode, exotic_bias=exotic_bias)
        new_params = copy.deepcopy(dict(node.params))
        new_params["mode"] = new_mode
        g.nodes[idx] = OpNode(
            op_type=node.op_type,
            inputs=node.inputs,
            output=node.output,
            params=new_params,
        )
        return "mutate_recurrence_mode"

    # No recurrence/memory node yet: promote or insert one with a random mode.
    target_op = str(rng.choice(("vec_recurrence", "matrix_memory")))
    if len(g.nodes) < MAX_NODES and rng.random() < 0.5:
        pos = rng.randint(0, len(g.nodes))
        active = _active_registers_before(g.nodes, pos, g.num_vec_regs)
        node = _make_random_node(target_op, g.num_vec_regs, rng, active_regs=active, exotic_bias=exotic_bias)
        g.nodes.insert(pos, node)
    else:
        idx = rng.randint(0, len(g.nodes) - 1)
        old = g.nodes[idx]
        in0 = old.inputs[0] if old.inputs else 0
        g.nodes[idx] = OpNode(
            op_type=target_op,
            inputs=(in0,),
            output=old.output,
            params=_sample_params_for_op(target_op, rng, exotic_bias=exotic_bias),
        )
    return "mutate_recurrence_mode"


def _op_rewire_input_or_output(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    all_regs = list(range(g.num_vec_regs))
    if rng.random() < 0.2:
        written = sorted({0} | {n.output for n in g.nodes})
        choices = [r for r in written if r != g.output_reg]
        if choices:
            g.output_reg = int(rng.choice(choices))
            return "rewire_input_or_output"

    idx = rng.randint(0, len(g.nodes) - 1)
    node = g.nodes[idx]
    inputs = list(node.inputs)
    output = node.output

    if rng.random() < 0.65 and inputs:
        slot = rng.randint(0, len(inputs) - 1)
        others = [r for r in all_regs if r != inputs[slot]]
        if others:
            inputs[slot] = int(rng.choice(others))
    else:
        others = [r for r in all_regs if r != output]
        if others:
            output = int(rng.choice(others))

    g.nodes[idx] = OpNode(
        op_type=node.op_type,
        inputs=tuple(inputs),
        output=output,
        params=copy.deepcopy(dict(node.params)),
    )
    return "rewire_input_or_output"


def _op_mutate_loop_depth(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    cur = g.n_loops
    if temperature < 1.0:
        deltas = [d for d in (-1, 1) if MIN_LOOPS <= cur + d <= MAX_LOOPS]
        g.n_loops = cur + int(rng.choice(deltas)) if deltas else cur
    else:
        choices = [k for k in range(MIN_LOOPS, MAX_LOOPS + 1) if k != cur]
        g.n_loops = int(rng.choice(choices)) if choices else cur
    return "mutate_loop_depth"


def _op_mutate_loop_mode(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    choices = [m for m in LOOP_MODES if m != g.loop_mode]
    g.loop_mode = str(rng.choice(choices)) if choices else g.loop_mode
    return "mutate_loop_mode"


def _op_mutate_slow_head_floor(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    roll = rng.random()
    if roll < 0.12:
        new_val = 0.0
    elif roll < 0.25 and temperature >= 1.2:
        new_val = rng.random() * MAX_SLOW_FLOOR
    else:
        sigma = 0.10 * max(0.3, float(temperature))
        new_val = g.slow_head_floor + rng.gauss(0.0, sigma)
    g.slow_head_floor = round(max(MIN_SLOW_FLOOR, min(MAX_SLOW_FLOOR, new_val)), 4)
    return "mutate_slow_head_floor"


def _op_toggle_vrl(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    g.use_vrl = not g.use_vrl
    return "toggle_vrl"


def _op_inject_hyper_or_oscillator(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    available = [op for op in HYPER_OR_OSCILLATOR_OPS if op in PRIMITIVE_SPECS]
    if not available:
        available = _all_primitives()
    op_type = str(rng.choice(available))
    pos = rng.randint(0, len(g.nodes))
    active = _active_registers_before(g.nodes, pos, g.num_vec_regs)
    node = _make_random_node(op_type, g.num_vec_regs, rng, active_regs=active, exotic_bias=exotic_bias)
    if len(g.nodes) < MAX_NODES:
        g.nodes.insert(pos, node)
    else:
        replace_idx = rng.randint(0, len(g.nodes) - 1)
        g.nodes[replace_idx] = node
    return "inject_hyper_or_oscillator"


def _op_mutate_register_bank(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    cur = g.num_vec_regs
    candidates = [r for r in (cur - 1, cur + 1) if MIN_VEC_REGS <= r <= MAX_VEC_REGS]
    if temperature >= 1.4:
        candidates = [r for r in range(MIN_VEC_REGS, MAX_VEC_REGS + 1) if r != cur]
    new_n = int(rng.choice(candidates)) if candidates else cur
    g.num_vec_regs = new_n
    if new_n < cur:
        # Remap out-of-range registers cleanly.
        remapped: list[OpNode] = []
        for n in g.nodes:
            remapped.append(
                OpNode(
                    op_type=n.op_type,
                    inputs=tuple(r % new_n for r in n.inputs),
                    output=n.output % new_n,
                    params=copy.deepcopy(dict(n.params)),
                )
            )
        g.nodes = remapped
        g.output_reg = g.output_reg % new_n
    elif new_n > cur and g.nodes:
        # Route a random node into the newly added register so it becomes usable immediately.
        new_reg = new_n - 1
        idx = rng.randint(0, len(g.nodes) - 1)
        n = g.nodes[idx]
        g.nodes[idx] = OpNode(
            op_type=n.op_type,
            inputs=n.inputs,
            output=new_reg,
            params=copy.deepcopy(dict(n.params)),
        )
        # If there is a later node, optionally read from the new register to close the branch.
        if idx + 1 < len(g.nodes):
            later_idx = rng.randint(idx + 1, len(g.nodes) - 1)
            ln = g.nodes[later_idx]
            ln_in = list(ln.inputs)
            if ln_in:
                ln_in[rng.randint(0, len(ln_in) - 1)] = new_reg
                g.nodes[later_idx] = OpNode(
                    op_type=ln.op_type,
                    inputs=tuple(ln_in),
                    output=ln.output,
                    params=copy.deepcopy(dict(ln.params)),
                )
    return "mutate_register_bank"


def _op_duplicate_subgraph(g: AlienGenome, rng: _RNGAdapter, temperature: float, exotic_bias: bool) -> str:
    n_nodes = len(g.nodes)
    room = MAX_NODES - n_nodes
    if room <= 0:
        return _op_rewire_input_or_output(g, rng, temperature, exotic_bias)
    motif_len = rng.randint(1, min(3, n_nodes, room))
    start = rng.randint(0, n_nodes - motif_len)
    motif = g.nodes[start : start + motif_len]

    reg_shift = rng.randint(1, max(1, g.num_vec_regs - 1))
    cloned: list[OpNode] = []
    for k, node in enumerate(motif):
        # Keep the motif's entry input connected to an existing register on the first node.
        if k == 0:
            new_inputs = tuple(node.inputs)
        else:
            new_inputs = tuple((r + reg_shift) % g.num_vec_regs for r in node.inputs)
        new_output = (node.output + reg_shift) % g.num_vec_regs
        cloned.append(
            OpNode(
                op_type=node.op_type,
                inputs=new_inputs,
                output=new_output,
                params=copy.deepcopy(dict(node.params)),
            )
        )
    insert_pos = rng.randint(start + motif_len, n_nodes)
    g.nodes[insert_pos:insert_pos] = cloned
    return "duplicate_subgraph"


_OP_DISPATCH = {
    "insert_node": _op_insert_node,
    "delete_node": _op_delete_node,
    "swap_primitive": _op_swap_primitive,
    "mutate_recurrence_mode": _op_mutate_recurrence_mode,
    "rewire_input_or_output": _op_rewire_input_or_output,
    "mutate_loop_depth": _op_mutate_loop_depth,
    "mutate_loop_mode": _op_mutate_loop_mode,
    "mutate_slow_head_floor": _op_mutate_slow_head_floor,
    "toggle_vrl": _op_toggle_vrl,
    "inject_hyper_or_oscillator": _op_inject_hyper_or_oscillator,
    "mutate_register_bank": _op_mutate_register_bank,
    "duplicate_subgraph": _op_duplicate_subgraph,
}


def _operator_weights(
    genome: AlienGenome,
    temperature: float,
    exotic_bias: bool,
) -> list[float]:
    temp = max(0.2, float(temperature))
    has_rec = any(n.op_type in ("vec_recurrence", "matrix_memory") for n in genome.nodes)
    can_delete = len(genome.nodes) > MIN_NODES
    can_grow = len(genome.nodes) < MAX_NODES

    base: dict[str, float] = {
        "insert_node": 1.4 if can_grow else 0.0,
        "delete_node": 1.0 if can_delete else 0.0,
        "swap_primitive": 1.6,
        "mutate_recurrence_mode": 1.8 if has_rec else (1.3 if exotic_bias else 0.7),
        "rewire_input_or_output": 1.5,
        "mutate_loop_depth": 1.1,
        "mutate_loop_mode": 0.9,
        "mutate_slow_head_floor": 1.0,
        "toggle_vrl": 0.7,
        "inject_hyper_or_oscillator": 1.1 if can_grow else 0.5,
        "mutate_register_bank": 0.8,
        "duplicate_subgraph": 0.9 if can_grow else 0.0,
    }

    if temp < 1.0:
        # Conservative refinement: emphasize local tweaks and mode/parameter tuning.
        base["rewire_input_or_output"] *= 1.5
        base["mutate_slow_head_floor"] *= 1.5
        base["mutate_loop_depth"] *= 1.3
        base["mutate_recurrence_mode"] *= 1.3
        base["duplicate_subgraph"] *= 0.6
        base["mutate_register_bank"] *= 0.6
    elif temp > 1.2 or exotic_bias:
        # Radical exploration: emphasize structural leaps, exotic recurrences, oscillators, and matrix ops.
        base["insert_node"] *= 1.4
        base["swap_primitive"] *= 1.4
        base["mutate_recurrence_mode"] *= 1.8
        base["inject_hyper_or_oscillator"] *= 2.0
        base["duplicate_subgraph"] *= 1.5
        base["mutate_register_bank"] *= 1.3

    return [base[name] for name in MUTATION_OPERATORS]


def mutate_genome(
    genome: AlienGenome,
    rng: Any,
    temperature: float = 1.0,
    *,
    op_name: str | None = None,
    exotic_bias: bool = False,
) -> tuple[AlienGenome, str]:
    """Apply one unconstrained mutation to `genome` and return `(child, op_used)`."""
    ra = _RNGAdapter(rng)
    child = _clone_genome(genome, ra)

    if op_name is not None:
        if op_name not in _OP_DISPATCH:
            raise ValueError(f"Unknown mutation operator: {op_name!r}")
        chosen = op_name
    else:
        weights = _operator_weights(child, temperature=temperature, exotic_bias=exotic_bias)
        chosen = str(ra.weighted_choice(MUTATION_OPERATORS, weights))

    actual_op = _OP_DISPATCH[chosen](child, ra, float(temperature), bool(exotic_bias))
    repair_genome(child, ra)

    child.metadata["parent_ids"] = [genome.genome_id]
    child.metadata["mutation_op"] = actual_op
    return child, actual_op


def mutate_genome_chain(
    genome: AlienGenome,
    rng: Any,
    n_steps: int = 2,
    temperature: float = 1.8,
    *,
    exotic_bias: bool = True,
) -> tuple[AlienGenome, list[str]]:
    """Apply `n_steps` chained mutations (used by the radical exploration island)."""
    ra = _RNGAdapter(rng)
    steps = max(1, int(n_steps))
    cur = genome
    ops_used: list[str] = []
    for _ in range(steps):
        cur, op = mutate_genome(cur, ra, temperature=temperature, exotic_bias=exotic_bias)
        ops_used.append(op)
    cur.metadata["parent_ids"] = [genome.genome_id]
    cur.metadata["mutation_op"] = "+".join(ops_used)
    return cur, ops_used


def _extract_coherent_subgraph(parent_b: AlienGenome, rng: _RNGAdapter) -> list[OpNode]:
    """Extract a dependency-coherent 1..4 node motif from `parent_b` in topological order."""
    n = len(parent_b.nodes)
    if n == 0:
        return []
    max_take = min(4, n)
    target_size = rng.randint(1, max_take)

    # Seed from either a producer of output_reg or a random node.
    out_producers = [i for i, node in enumerate(parent_b.nodes) if node.output == parent_b.output_reg]
    if out_producers and rng.random() < 0.5:
        seed_idx = int(rng.choice(out_producers))
    else:
        seed_idx = rng.randint(0, n - 1)

    selected: set[int] = {seed_idx}
    needed_regs: set[int] = set(parent_b.nodes[seed_idx].inputs)

    # Walk backward collecting direct dataflow predecessors.
    for idx in range(seed_idx - 1, -1, -1):
        if len(selected) >= target_size:
            break
        node = parent_b.nodes[idx]
        if node.output in needed_regs:
            selected.add(idx)
            needed_regs.update(node.inputs)

    # If still smaller than target_size, grab adjacent nodes to form a contiguous block.
    if len(selected) < target_size:
        lo = min(selected)
        hi = max(selected)
        while len(selected) < target_size and (lo > 0 or hi < n - 1):
            if hi < n - 1 and (lo == 0 or rng.random() < 0.5):
                hi += 1
                selected.add(hi)
            elif lo > 0:
                lo -= 1
                selected.add(lo)

    return [
        OpNode(
            op_type=parent_b.nodes[i].op_type,
            inputs=tuple(int(r) for r in parent_b.nodes[i].inputs),
            output=int(parent_b.nodes[i].output),
            params=copy.deepcopy(dict(parent_b.nodes[i].params)),
        )
        for i in sorted(selected)
    ]


def crossover_genomes(parent_a: AlienGenome, parent_b: AlienGenome, rng: Any) -> AlienGenome:
    """Graft a coherent subgraph from `parent_b` into `parent_a`, repairing all registers cleanly."""
    ra = _RNGAdapter(rng)
    child = _clone_genome(parent_a, ra)

    # Choose register bank capacity cleanly between parent A and parent B.
    if ra.random() < 0.5:
        child.num_vec_regs = max(MIN_VEC_REGS, min(MAX_VEC_REGS, max(parent_a.num_vec_regs, parent_b.num_vec_regs)))
    else:
        child.num_vec_regs = max(MIN_VEC_REGS, min(MAX_VEC_REGS, parent_a.num_vec_regs))

    motif = _extract_coherent_subgraph(parent_b, ra)
    if motif:
        n_a = len(child.nodes)
        splice_pos = ra.randint(0, n_a)
        active_at_splice = _active_registers_before(child.nodes, splice_pos, child.num_vec_regs)

        # Build a consistent register remapping table from parent_b's registers into child's bank.
        b_regs = sorted(
            {r for node in motif for r in node.inputs} | {node.output for node in motif}
        )
        reg_map: dict[int, int] = {}
        entry_reg = motif[0].inputs[0] if motif[0].inputs else 0
        reg_map[entry_reg] = int(ra.choice(active_at_splice))
        for r in b_regs:
            if r not in reg_map:
                reg_map[r] = r % child.num_vec_regs

        # Connect the motif's exit register to either a live downstream register or child.output_reg.
        exit_b_reg = motif[-1].output
        if splice_pos < n_a and child.nodes[splice_pos].inputs and ra.random() < 0.6:
            target_exit = child.nodes[splice_pos].inputs[0] % child.num_vec_regs
            reg_map[exit_b_reg] = target_exit
        elif splice_pos == n_a and ra.random() < 0.6:
            reg_map[exit_b_reg] = child.output_reg % child.num_vec_regs

        grafted: list[OpNode] = []
        for node in motif:
            grafted.append(
                OpNode(
                    op_type=node.op_type,
                    inputs=tuple(reg_map[r] % child.num_vec_regs for r in node.inputs),
                    output=reg_map[node.output] % child.num_vec_regs,
                    params=copy.deepcopy(dict(node.params)),
                )
            )

        # Replace a 0..2 node slice (or more if needed to stay within MAX_NODES).
        max_replace = min(2, n_a - splice_pos)
        replace_len = ra.randint(0, max_replace) if max_replace > 0 else 0
        new_nodes = child.nodes[:splice_pos] + grafted + child.nodes[splice_pos + replace_len :]
        if len(new_nodes) > MAX_NODES:
            # Trim excess outside the grafted motif where possible.
            excess = len(new_nodes) - MAX_NODES
            tail_start = splice_pos + len(grafted)
            tail_trim = min(excess, len(new_nodes) - tail_start)
            if tail_trim > 0:
                new_nodes = new_nodes[: len(new_nodes) - tail_trim]
                excess -= tail_trim
            if excess > 0:
                head_trim = min(excess, splice_pos)
                new_nodes = new_nodes[head_trim:]
        child.nodes = new_nodes[:MAX_NODES]

    # Blend global architectural genes cleanly between Parent A and Parent B.
    if ra.random() < 0.45:
        child.n_loops = int(parent_b.n_loops)
    if ra.random() < 0.45:
        child.loop_mode = str(parent_b.loop_mode)
    if ra.random() < 0.45:
        child.use_vrl = bool(parent_b.use_vrl)
    if ra.random() < 0.5:
        alpha = ra.random()
        child.slow_head_floor = round(
            alpha * float(parent_a.slow_head_floor) + (1.0 - alpha) * float(parent_b.slow_head_floor),
            4,
        )

    repair_genome(child, ra)
    child.metadata["parent_ids"] = [parent_a.genome_id, parent_b.genome_id]
    child.metadata["mutation_op"] = "crossover"
    return child
