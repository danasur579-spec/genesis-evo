"""End-to-end integration tests: baselines, 4-gen Tabula Rasa evolution, checkpoint resume, autopsy, plots."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch

import genesis_evo
from genesis_evo import (
    ArenaEvaluator,
    ByteTransformerBaseline,
    EvalConfig,
    EvolutionConfig,
    EvolutionEngine,
    GenesisV31Baseline,
    MarkovBaseline,
    SignedMinGRUBaseline,
    autopsy_genome,
    load_arena_datasets,
    plot_archive_and_pareto,
)


def test_top_level_package_reexports() -> None:
    """Every symbol in genesis_evo.__all__ must resolve cleanly."""
    for symbol in genesis_evo.__all__:
        assert hasattr(genesis_evo, symbol), f"Missing top-level export: {symbol}"
        assert getattr(genesis_evo, symbol) is not None


def test_all_four_baselines_valid_metrics() -> None:
    """Verify Markov (1B/2B/3B/5B+Backoff), ByteTransformer, SignedMinGRU, and GenesisBlock v3.1."""
    datasets = load_arena_datasets(
        device="cpu",
        max_corpus_bytes=160_000,
        val_bytes=20_000,
        offline_fallback=True,
        force_synthetic=True,
    )
    cfg = EvalConfig.fast_cpu_preset()
    evaluator = ArenaEvaluator(datasets, config=cfg, device="cpu")

    # Verify parameter counts directly first
    bt = ByteTransformerBaseline(vocab_size=256, target_params=22500)
    mg = SignedMinGRUBaseline(vocab_size=256, target_params=22500)
    gv = GenesisV31Baseline(vocab_size=256)

    assert 19_000 <= bt.count_parameters()["total"] <= 26_000
    assert 19_000 <= mg.count_parameters()["total"] <= 26_000
    assert gv.count_parameters()["total"] == 22_495, (
        f"Expected exact 22,495 params for GenesisBlock v3.1, got {gv.count_parameters()['total']}"
    )

    # Verify Markov standalone API
    mk = MarkovBaseline(orders=(1, 2, 3, 5))
    mk.fit(datasets.train_bytes)
    mk_res = mk.evaluate(datasets)
    for k in ("markov_1b", "markov_2b", "markov_3b", "markov_5b", "markov_backoff"):
        assert k in mk_res
        assert 0.1 < mk_res[k]["val_bpb"] < 8.0
        assert 0.1 < mk_res[k]["ood_bpb"] < 8.5
        assert 0.0 <= mk_res[k]["blimp_acc"] <= 1.0

    # Verify full ArenaEvaluator.evaluate_all_baselines()
    baselines = evaluator.evaluate_all_baselines(max_stage=2)
    expected_keys = {
        "markov_1b",
        "markov_2b",
        "markov_3b",
        "markov_5b",
        "markov_backoff",
        "byte_transformer",
        "signed_mingru",
        "genesis_v31",
    }
    assert expected_keys.issubset(set(baselines.keys()))

    for key in expected_keys:
        entry = baselines[key]
        assert entry["passed_stage0"] is True
        assert math.isfinite(entry["val_bpb"]) and 0.1 < entry["val_bpb"] < 8.0
        assert math.isfinite(entry["ood_bpb"]) and 0.1 < entry["ood_bpb"] < 9.0
        assert math.isfinite(entry["fitness"])
        assert 0.0 <= entry["parity_ood"] <= 1.0
        assert 0.0 <= entry["mqar_acc"] <= 1.0
        assert 0.0 <= entry["blimp_acc"] <= 1.0

    assert baselines["genesis_v31"]["param_count"] == 22_495
    assert baselines["genesis_v31"]["streaming_max_diff"] < 1e-4
    assert baselines["signed_mingru"]["streaming_max_diff"] < 1e-4
    assert baselines["byte_transformer"]["streaming_max_diff"] < 1e-4


def test_four_gen_tabula_rasa_evolution_checkpoint_resume_autopsy_and_plot(tmp_path: Path) -> None:
    """Run a 4-gen 100%-blind 3-island MAP-Elites evolution with checkpoint resume, autopsy, and plots."""
    datasets = load_arena_datasets(
        device="cpu",
        max_corpus_bytes=120_000,
        val_bytes=16_000,
        offline_fallback=True,
        force_synthetic=True,
    )
    eval_cfg = EvalConfig.fast_cpu_preset()
    eval_cfg.stage1_lm_steps = 4
    eval_cfg.stage1_parity_steps = 4
    eval_cfg.stage1_mqar_steps = 4
    eval_cfg.stage1_batch_size = 8
    eval_cfg.stage1_seq_len = 32
    eval_cfg.stage1_eval_batches = 2
    eval_cfg.stage2_lm_steps = 6
    eval_cfg.stage2_parity_steps = 5
    eval_cfg.stage2_mqar_steps = 5
    eval_cfg.stage2_batch_size = 8
    eval_cfg.stage2_seq_len = 48
    eval_cfg.stage2_eval_batches = 2
    eval_cfg.parity_eval_batch = 16
    eval_cfg.mqar_eval_batch = 16

    evaluator = ArenaEvaluator(datasets, config=eval_cfg, device="cpu")
    baseline_results = evaluator.evaluate_all_baselines(max_stage=1)

    ckpt_path = tmp_path / "evo_ckpt.json"
    evo_cfg = EvolutionConfig(
        num_islands=3,
        init_seeds_per_island=2,
        offspring_per_island=2,
        generations=4,
        migration_interval=2,
        stage2_top_k=1,
        target_params=22500,
        checkpoint_path=str(ckpt_path),
        seed=77,
        verbose=False,
    )

    # Phase A: Run generations 0 -> 2 and verify atomic checkpoint written
    engine1 = EvolutionEngine(evaluator=evaluator, config=evo_cfg)
    out_part1 = engine1.run(generations=2, resume=False, baseline_results=baseline_results)
    assert ckpt_path.is_file()
    assert out_part1["generations_completed"] == 2
    assert len(out_part1["history"]) == 3  # gen 0, 1, 2
    assert out_part1["archive_occupied"] >= 1

    # Verify 100% blind Tabula Rasa initialization (no human templates)
    for g, _ in engine1.archive.all_elites():
        if g.metadata.get("generation") == 0:
            assert g.metadata.get("origin") == "tabula_rasa"

    # Phase B: Resume from checkpoint in a brand-new engine instance through generation 4
    engine2 = EvolutionEngine(evaluator=evaluator, config=evo_cfg)
    out_full = engine2.run(generations=4, resume=True, baseline_results=baseline_results)
    assert out_full["generations_completed"] == 4
    assert len(out_full["history"]) == 5  # gen 0, 1, 2, 3, 4
    assert out_full["archive_occupied"] >= out_part1["archive_occupied"]
    assert out_full["best_genome"] is not None
    assert out_full["best_eval"] is not None
    assert len(out_full["stage2_results"]) >= 1

    # Phase C: Mechanistic autopsy -> verify valid .py and .md exports
    best_genome = out_full["best_genome"]
    best_eval = out_full["best_eval"]
    autopsy_dir = tmp_path / "autopsy"
    autopsy = autopsy_genome(
        genome=best_genome,
        eval_result=best_eval,
        datasets=datasets,
        device="cpu",
        out_dir=str(autopsy_dir),
        target_params=22500,
    )

    model_py = Path(autopsy["model_py_path"])
    report_md = Path(autopsy["report_md_path"])
    assert model_py.is_file() and model_py.stat().st_size > 200
    assert report_md.is_file() and report_md.stat().st_size > 200

    report_text = report_md.read_text(encoding="utf-8")
    assert "```latex" in report_text
    assert "Jacobian" in report_text
    assert autopsy["streaming_probe"]["streaming_max_diff"] < 1e-4

    # Verify exported .py file imports standalone and produces valid logits
    spec = importlib.util.spec_from_file_location("autopsy_exported_lm", str(model_py))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lm_classes = [
        v for k, v in vars(mod).items()
        if isinstance(v, type) and issubclass(v, torch.nn.Module) and k.endswith("LM")
    ]
    assert lm_classes, "Exported model .py must define a standalone *LM class"
    inst = lm_classes[0]()
    with torch.no_grad():
        logits, _ = inst(torch.randint(0, 256, (1, 16), dtype=torch.long))
    assert logits.shape == (1, 16, 256) and torch.isfinite(logits).all()

    # Phase D: 3-panel publication plot -> verify valid PNG output
    plot_path = tmp_path / "archive_pareto.png"
    returned_path = plot_archive_and_pareto(
        archive=out_full["archive"],
        history=out_full["history"],
        baseline_results=baseline_results,
        out_path=str(plot_path),
    )
    assert Path(returned_path) == plot_path
    assert plot_path.is_file() and plot_path.stat().st_size > 10_000
    assert plot_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
