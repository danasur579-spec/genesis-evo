# Genesis-Evo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danasur579-spec/genesis-evo/blob/main/notebooks/genesis_evo_t4_colab.ipynb)

Tabula Rasa Quality-Diversity evolution of micro-scale (`~22.5K` parameters, byte-level `V = 256`) neural language models, powered by custom NVIDIA T4 (`sm_75`) CUDA C++ kernels and an anti-cheat multi-fidelity evaluation arena.

## Highlights

- **100% Blind Tabula Rasa Discovery**: All 3 evolutionary islands (`conservative`, `radical`, `recombiner`) initialize strictly from unconstrained random register-graph genomes with zero pre-baked human architecture templates.
- **Custom T4 (`sm_75`) CUDA C++ Kernels**: Fused forward and exact analytical backward kernels for 5 vector recurrence dynamics (`signed_mingru`, `complex_oscillator`, `nonlinear_coupled`, `second_order_oscillator`, `bounded_rational`), 5 associative matrix memories (`householder_delta`, `nonlinear_delta_tanh`, `oja_hebbian`, `rotational_delta`, `gated_outer_forget` with `C=16` chunk checkpointing in bank-conflict-free shared memory), and fused `rms_norm_silu`, with automatic fallback to mathematically identical PyTorch references on CPU.
- **23 Strictly Causal DSL Primitives & Exact `O(1)` Streaming**: Every compiled `AlienLM` auto-fits its width `(d_model, n_heads, d_head)` to the parameter budget, enforces zero future leakage, and guarantees `forward()` matches byte-by-byte `step()` within `< 1e-4`.
- **Anti-Cheat Multi-Fidelity Arena & Matched-Parameter Baselines**: Evaluates every candidate through Stage 0 physics guards (strict causality `< 1e-5`, gradient coverage `>= 65%`, `T=256` stability), Stage 1 joint Byte-LM + OOD Running-XOR Parity + Byte MQAR, and Stage 2 full verification (OOD BPB, 60-pair BLiMP-Lite, streaming equivalence, throughput) alongside 4 reference baselines:
  - **Markov Chains** (`1B`, `2B`, `3B`, `5B`, and Witten-Bell Interpolated Backoff; `0` neural params)
  - **ByteTransformer** (`~22.5K` params, causal RoPE + SwiGLU)
  - **SignedMinGRU** (`~22.5K` params, multi-layer signed recurrence)
  - **GenesisBlock v3.1** (exact `22,495`-param `micro_24k_loop4` reference)
- **Mechanistic Autopsy & Standalone Export**: Prunes dead register-graph nodes, measures temporal oscillation spectra and Jacobian memory horizons across lags `1, 4, 16, 64`, exports zero-dependency standalone PyTorch modules + symbolic LaTeX reports, and plots the 3-panel MAP-Elites / trajectory / Pareto figure.

## Repository Layout

```text
genesis-evo/
├── genesis_evo/
│   ├── kernels/          # T4 CUDA C++ sources (.cuh/.cu), PyTorch reference, JIT loader, verify & benchmark
│   ├── dsl/              # Register-graph AlienGenome, 23 causal primitives, budget compiler, exporters
│   ├── arena/            # GPU-resident datasets, 4 reference baselines, Muon+AdamW, anti-cheat evaluator
│   ├── evolution/        # 12 unconstrained mutations, subgraph crossover, 3D MAP-Elites, 3-island engine
│   └── autopsy/          # Mechanistic probes, standalone .py/.md exporter, 3-panel publication plots
├── notebooks/
│   └── genesis_evo_t4_colab.ipynb   # Turnkey Google Colab NVIDIA T4 (sm_75) notebook
├── tests/
│   ├── cuda_cpu_harness.h           # C++17 host shim for compiling alien_math.cuh without nvcc
│   ├── test_cuda_math_cpp.cpp       # Finite-difference check for all C++ forward/backward steps
│   ├── test_kernels_gradcheck.py    # Float64 autograd gradcheck & streaming equivalence
│   ├── test_dsl_compiler.py         # 300+ genome fuzzing, causality guard, pruning, standalone export
│   └── test_evolution_e2e.py        # Baselines, 4-gen Tabula Rasa evolution, resume, autopsy & plots
├── pyproject.toml
└── requirements.txt
```

## Quickstart

### Local Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

### Google Colab (NVIDIA T4)

Open [`notebooks/genesis_evo_t4_colab.ipynb`](https://colab.research.google.com/github/danasur579-spec/genesis-evo/blob/main/notebooks/genesis_evo_t4_colab.ipynb) on a **T4 GPU** runtime and run all cells — no token or manual setup required. The notebook clones the repository, JIT-compiles the `sm_75` CUDA C++ kernels, verifies numerical accuracy and speedup, benchmarks all 4 baselines, runs 100%-blind 3-island MAP-Elites evolution with automatic checkpoint resume (and optional Google Drive persistence), and generates autopsy exports and plots.

### Minimal Python API

```python
from genesis_evo import (
    ArenaEvaluator,
    EvalConfig,
    EvolutionConfig,
    EvolutionEngine,
    autopsy_genome,
    load_arena_datasets,
    plot_archive_and_pareto,
)

device = "cuda"
datasets = load_arena_datasets(device=device, max_corpus_bytes=4_000_000, val_bytes=100_000)
evaluator = ArenaEvaluator(datasets, config=EvalConfig(target_params=22_500), device=device)
baselines = evaluator.evaluate_all_baselines(max_stage=2)

engine = EvolutionEngine(evaluator, EvolutionConfig(generations=20, checkpoint_path="evo_checkpoint.json"))
result = engine.run(resume=True, baseline_results=baselines)

autopsy_genome(result["best_genome"], result["best_eval"], datasets, device=device, out_dir="autopsy_out")
plot_archive_and_pareto(result["archive"], result["history"], baselines, out_path="archive_pareto.png")
```

## Verification Suite

```bash
# 1. C++17 strict host verification of CUDA forward & analytical backward math (< 1e-4 vs finite diff)
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
    -I tests -I genesis_evo/kernels/cuda_src \
    tests/test_cuda_math_cpp.cpp -o tests/test_cuda_math_cpp && ./tests/test_cuda_math_cpp

# 2. Full PyTorch test suite (float64 gradcheck, 300+ DSL fuzzing, causality guard, E2E evolution)
pytest -v
```

## License

MIT
