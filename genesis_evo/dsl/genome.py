"""Typed Register-Graph Genome representation for Tabula Rasa architecture discovery."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from typing import Any, Sequence

from genesis_evo.dsl.primitives import PRIMITIVE_SPECS
from genesis_evo.kernels import MATRIX_MEMORY_MODES, VEC_RECURRENCE_MODES

LOOP_MODES: tuple[str, ...] = (
    "untied",
    "weight_tied",
    "per_loop_norms",
    "adaptive_halt",
)

_STATEFUL_TEMPORAL_OPS: frozenset[str] = frozenset(
    {
        "vec_recurrence",
        "matrix_memory",
        "causal_conv1d",
        "causal_shift",
        "causal_local_attn",
    }
)

_EXOTIC_VEC_MODES: frozenset[str] = frozenset(
    {
        "complex_oscillator",
        "nonlinear_coupled",
        "second_order_oscillator",
        "bounded_rational",
    }
)


class _RngWrapper:
    """Thin adapter accepting Python random.Random, numpy.random.Generator, int seed, or None."""

    def __init__(self, rng: Any) -> None:
        if rng is None:
            self._rng: Any = random.Random()
            self._is_np = False
        elif isinstance(rng, int):
            self._rng = random.Random(rng)
            self._is_np = False
        elif hasattr(rng, "integers") and hasattr(rng, "random"):
            self._rng = rng
            self._is_np = True
        else:
            self._rng = rng
            self._is_np = False

    def random(self) -> float:
        return float(self._rng.random())

    def randint(self, low: int, high: int) -> int:
        if low >= high:
            return int(low)
        if self._is_np:
            return int(self._rng.integers(low, high + 1))
        return int(self._rng.randint(low, high))

    def choice(self, seq: Sequence[Any]) -> Any:
        idx = self.randint(0, len(seq) - 1)
        return seq[idx]

    def uniform(self, low: float, high: float) -> float:
        return low + (high - low) * self.random()

    def hex_id(self, prefix: str = "tr") -> str:
        val = self.randint(0, 0xFFFFFFFF)
        return f"{prefix}_{val:08x}"


@dataclass
class OpNode:
    """A single register-graph instruction: `reg[output] = op_type(*[reg[i] for i in inputs], **params)`."""

    op_type: str
    inputs: tuple[int, ...]
    output: int
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.op_type = str(self.op_type)
        self.inputs = tuple(int(i) for i in self.inputs)
        self.output = int(self.output)
        self.params = dict(self.params) if self.params is not None else {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_type": self.op_type,
            "inputs": list(self.inputs),
            "output": self.output,
            "params": copy.deepcopy(self.params),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> OpNode:
        return cls(
            op_type=str(d["op_type"]),
            inputs=tuple(int(i) for i in d["inputs"]),
            output=int(d["output"]),
            params=copy.deepcopy(dict(d.get("params", {}))),
        )


@dataclass
class AlienGenome:
    """Unconstrained typed Register-Graph Genome for micro-scale byte-level language models."""

    genome_id: str
    num_vec_regs: int
    num_mat_regs: int
    nodes: list[OpNode]
    n_loops: int
    loop_mode: str
    output_reg: int
    use_vrl: bool
    slow_head_floor: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.genome_id = str(self.genome_id)
        self.num_vec_regs = max(2, min(6, int(self.num_vec_regs)))
        self.num_mat_regs = max(0, min(2, int(self.num_mat_regs)))
        self.nodes = [
            n if isinstance(n, OpNode) else OpNode.from_dict(n)
            for n in self.nodes
        ]
        self.n_loops = max(1, min(6, int(self.n_loops)))
        self.loop_mode = str(self.loop_mode)
        if self.loop_mode not in LOOP_MODES:
            raise ValueError(
                f"Invalid loop_mode {self.loop_mode!r}; expected one of {LOOP_MODES}"
            )
        self.output_reg = max(0, min(self.num_vec_regs - 1, int(self.output_reg)))
        self.use_vrl = bool(self.use_vrl)
        self.slow_head_floor = float(max(0.0, min(0.97, float(self.slow_head_floor))))
        self.metadata = dict(self.metadata) if self.metadata is not None else {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "num_vec_regs": self.num_vec_regs,
            "num_mat_regs": self.num_mat_regs,
            "nodes": [n.to_dict() for n in self.nodes],
            "n_loops": self.n_loops,
            "loop_mode": self.loop_mode,
            "output_reg": self.output_reg,
            "use_vrl": self.use_vrl,
            "slow_head_floor": self.slow_head_floor,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AlienGenome:
        return cls(
            genome_id=str(d["genome_id"]),
            num_vec_regs=int(d["num_vec_regs"]),
            num_mat_regs=int(d.get("num_mat_regs", 0)),
            nodes=[OpNode.from_dict(n) for n in d.get("nodes", [])],
            n_loops=int(d["n_loops"]),
            loop_mode=str(d["loop_mode"]),
            output_reg=int(d["output_reg"]),
            use_vrl=bool(d.get("use_vrl", False)),
            slow_head_floor=float(d.get("slow_head_floor", 0.0)),
            metadata=copy.deepcopy(dict(d.get("metadata", {}))),
        )

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> AlienGenome:
        return cls.from_dict(json.loads(s))

    def prune_dead_nodes(self) -> AlienGenome:
        """Return a semantically identical genome with dead register-graph nodes removed.

        Performs exact multi-loop backward liveness analysis over `n_loops` iterations,
        accounting for cross-loop register carryover, `adaptive_halt`, and `use_vrl`.
        """
        n_nodes = len(self.nodes)
        if n_nodes == 0:
            return copy.deepcopy(self)

        alive = [False] * n_nodes
        live_exit: set[int] = {self.output_reg}

        for loop_idx in range(self.n_loops - 1, -1, -1):
            live = set(live_exit)
            if loop_idx == self.n_loops - 1:
                live.add(self.output_reg)
            if self.loop_mode == "adaptive_halt" and self.n_loops > 1:
                live.add(self.output_reg)
            if self.use_vrl and self.n_loops > 1 and loop_idx == 0:
                live.add(self.output_reg)

            for i in range(n_nodes - 1, -1, -1):
                node = self.nodes[i]
                if node.output in live:
                    alive[i] = True
                    live.discard(node.output)
                    live.update(node.inputs)

            live_exit = live

        kept_nodes = [copy.deepcopy(self.nodes[i]) for i in range(n_nodes) if alive[i]]
        return AlienGenome(
            genome_id=self.genome_id,
            num_vec_regs=self.num_vec_regs,
            num_mat_regs=self.num_mat_regs,
            nodes=kept_nodes,
            n_loops=self.n_loops,
            loop_mode=self.loop_mode,
            output_reg=self.output_reg,
            use_vrl=self.use_vrl,
            slow_head_floor=self.slow_head_floor,
            metadata=copy.deepcopy(self.metadata),
        )

    def _effective_nodes(self) -> list[OpNode]:
        pruned = self.prune_dead_nodes()
        return pruned.nodes if pruned.nodes else self.nodes

    def structural_signature(self) -> str:
        """Canonical structural signature over active (pruned) computation."""
        p = self.prune_dead_nodes()
        header = (
            f"L{p.n_loops}:{p.loop_mode}:vr{p.num_vec_regs}:mr{p.num_mat_regs}:"
            f"vrl{int(p.use_vrl)}:out{p.output_reg}"
        )
        parts: list[str] = []
        for n in p.nodes:
            ins = ",".join(str(r) for r in n.inputs)
            if n.params:
                kv = ",".join(f"{k}={n.params[k]}" for k in sorted(n.params.keys()))
                parts.append(f"{n.op_type}({ins})->{n.output}[{kv}]")
            else:
                parts.append(f"{n.op_type}({ins})->{n.output}")
        return f"{header}|" + ";".join(parts)

    def dynamics_class(self) -> int:
        """Behavioral niche axis 0 (4 classes):
        0 = feedforward / conv / local attn only
        1 = monotonic / signed vector recurrence (`signed_mingru`)
        2 = oscillatory / nonlinear / 2nd-order / rational vector recurrence
        3 = matrix memory or hypernetwork hybrid
        """
        nodes = self._effective_nodes()
        has_matrix = any(n.op_type == "matrix_memory" for n in nodes)
        if has_matrix:
            return 3

        has_hyper = any(n.op_type == "hyper_film" for n in nodes)
        has_temporal = any(n.op_type in _STATEFUL_TEMPORAL_OPS for n in nodes)
        if has_hyper and has_temporal:
            return 3

        vec_modes = [
            str(n.params.get("mode", "signed_mingru"))
            for n in nodes
            if n.op_type == "vec_recurrence"
        ]
        if any(m in _EXOTIC_VEC_MODES for m in vec_modes):
            return 2
        if vec_modes:
            return 1
        return 0

    def topology_class(self) -> int:
        """Behavioral niche axis 2 (3 classes):
        0 = shallow (`n_loops <= 2`, non-branching, non-adaptive-halt)
        1 = deep looped (`n_loops >= 3`, non-branching, non-adaptive-halt)
        2 = `adaptive_halt` or multi-register branching
        """
        if self.loop_mode == "adaptive_halt":
            return 2

        nodes = self._effective_nodes()
        written_regs = {n.output for n in nodes}
        has_distinct_binary = any(
            len(n.inputs) == 2 and n.inputs[0] != n.inputs[1] for n in nodes
        )
        if len(written_regs) >= 3 or (
            len(written_regs) >= 2 and has_distinct_binary and self.num_vec_regs >= 3
        ):
            return 2

        if self.n_loops >= 3:
            return 1
        return 0

    @classmethod
    def random_tabula_rasa(cls, rng: Any, max_nodes: int = 8) -> AlienGenome:
        """100% blind random Tabula Rasa genome generator with zero pre-baked human templates.

        Generates 2..min(7, max_nodes) random primitive nodes wired randomly over 2..6 registers
        with uniform selection over all primitives, recurrence modes, loop depths, and loop modes.
        """
        r = _RngWrapper(rng)
        num_vec_regs = r.randint(2, 6)
        hi_nodes = max(2, min(7, int(max_nodes)))
        num_nodes = r.randint(2, hi_nodes)
        n_loops = r.randint(1, 6)
        loop_mode = str(r.choice(LOOP_MODES))
        use_vrl = bool(r.randint(0, 1))
        slow_head_floor = 0.0 if r.random() < 0.25 else round(r.uniform(0.0, 0.97), 4)

        all_ops = list(PRIMITIVE_SPECS.keys())
        defined_regs: list[int] = [0]
        nodes: list[OpNode] = []

        for _ in range(num_nodes):
            op_type = str(r.choice(all_ops))
            spec = PRIMITIVE_SPECS[op_type]
            arity = int(spec["arity"])
            params: dict[str, Any] = copy.deepcopy(dict(spec.get("default_params", {})))
            choices: dict[str, Sequence[Any]] = spec.get("choices", {})
            for param_key, options in choices.items():
                params[param_key] = r.choice(options)

            if arity == 1:
                inputs = (int(r.choice(defined_regs)),)
            else:
                in0 = int(r.choice(defined_regs))
                if len(defined_regs) >= 2 and r.random() < 0.75:
                    other = [reg for reg in defined_regs if reg != in0]
                    in1 = int(r.choice(other))
                else:
                    in1 = int(r.choice(defined_regs))
                inputs = (in0, in1)

            output = r.randint(0, num_vec_regs - 1)
            nodes.append(OpNode(op_type=op_type, inputs=inputs, output=output, params=params))
            if output not in defined_regs:
                defined_regs.append(output)

        output_reg = nodes[-1].output
        num_mat_regs = min(2, sum(1 for n in nodes if n.op_type == "matrix_memory"))

        return cls(
            genome_id=r.hex_id("tr"),
            num_vec_regs=num_vec_regs,
            num_mat_regs=num_mat_regs,
            nodes=nodes,
            n_loops=n_loops,
            loop_mode=loop_mode,
            output_reg=output_reg,
            use_vrl=use_vrl,
            slow_head_floor=slow_head_floor,
            metadata={"origin": "tabula_rasa"},
        )
