"""Unit tests for Milestone M6: Phase 5 alignment (H2), H1 mechanisms, H3 exploratory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aaai_rlvr_llc.eval import (
    classify_h1_mechanisms,
    evaluate_h2_alignment,
    evaluate_h3_exploratory,
    run_phase5_evaluation,
)


def _sample_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = [
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": s, "tokens_seen": s * 100, "eval_acc": 0.2 + 0.05 * i, "eval_reward": 0.2 + 0.05 * i, "checkpoint_path": f"/tmp/ckpt_{s}.pt", "is_supplemental_near_change": False}
        for i, s in enumerate([0, 4, 8, 12, 16])
    ]
    causal = [
        # L0.H0: strengthening (baseline target role + increases at step 8)
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 0, "split": "eval", "component_id": "L0.H0", "component_type": "head", "metric_type": "act_patch", "replacement_type": "symmetric_contrast", "effect_mean": 0.15, "effect_ci_low": 0.10, "effect_ci_high": 0.20, "is_random_control": False, "change_detected": False},
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 4, "split": "eval", "component_id": "L0.H0", "component_type": "head", "metric_type": "act_patch", "replacement_type": "symmetric_contrast", "effect_mean": 0.16, "effect_ci_low": 0.11, "effect_ci_high": 0.21, "is_random_control": False, "change_detected": False},
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 8, "split": "eval", "component_id": "L0.H0", "component_type": "head", "metric_type": "act_patch", "replacement_type": "symmetric_contrast", "effect_mean": 0.45, "effect_ci_low": 0.35, "effect_ci_high": 0.55, "is_random_control": False, "change_detected": True},
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 12, "split": "eval", "component_id": "L0.H0", "component_type": "head", "metric_type": "act_patch", "replacement_type": "symmetric_contrast", "effect_mean": 0.46, "effect_ci_low": 0.36, "effect_ci_high": 0.56, "is_random_control": False, "change_detected": False},
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 16, "split": "eval", "component_id": "L0.H0", "component_type": "head", "metric_type": "act_patch", "replacement_type": "symmetric_contrast", "effect_mean": 0.47, "effect_ci_low": 0.37, "effect_ci_high": 0.57, "is_random_control": False, "change_detected": False},
        # L1.MLP: recruitment (related role at step 0, weak target at step 0, strong target at step 12)
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 0, "split": "related", "component_id": "L1.MLP", "component_type": "mlp", "metric_type": "path_patch", "replacement_type": "mean_ablation", "effect_mean": 0.25, "effect_ci_low": 0.18, "effect_ci_high": 0.32, "is_random_control": False, "change_detected": False},
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 0, "split": "eval", "component_id": "L1.MLP", "component_type": "mlp", "metric_type": "act_patch", "replacement_type": "mean_ablation", "effect_mean": 0.01, "effect_ci_low": -0.02, "effect_ci_high": 0.04, "is_random_control": False, "change_detected": False},
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 12, "split": "eval", "component_id": "L1.MLP", "component_type": "mlp", "metric_type": "act_patch", "replacement_type": "mean_ablation", "effect_mean": 0.30, "effect_ci_low": 0.22, "effect_ci_high": 0.38, "is_random_control": False, "change_detected": True},
        # L0.H1: ablation-only -> MUST be unresolved
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 0, "split": "eval", "component_id": "L0.H1", "component_type": "head", "metric_type": "ablation", "replacement_type": "mean_ablation", "effect_mean": 0.05, "effect_ci_low": 0.02, "effect_ci_high": 0.08, "is_random_control": False, "change_detected": False},
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 12, "split": "eval", "component_id": "L0.H1", "component_type": "head", "metric_type": "ablation", "replacement_type": "mean_ablation", "effect_mean": 0.40, "effect_ci_low": 0.30, "effect_ci_high": 0.50, "is_random_control": False, "change_detected": False},
    ]
    llc = [
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 0, "objective": "regret", "refinement": "wdrLLC", "component_id": "L0.H0", "data_slice": "train", "llc_mean": 2.0, "llc_std": 0.1, "per_chain_llc": [1.9, 2.1], "nbeta0_passed": True, "stationarity_passed": True, "gamma_sweep_consistent": True, "conclusive": True, "change_detected": False},
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 8, "objective": "regret", "refinement": "wdrLLC", "component_id": "L0.H0", "data_slice": "train", "llc_mean": 4.5, "llc_std": 0.1, "per_chain_llc": [4.4, 4.6], "nbeta0_passed": True, "stationarity_passed": True, "gamma_sweep_consistent": True, "conclusive": True, "change_detected": True},
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 0, "objective": "regret", "refinement": "wdrLLC", "component_id": "L1.MLP", "data_slice": "train", "llc_mean": 1.0, "llc_std": 0.1, "per_chain_llc": [0.9, 1.1], "nbeta0_passed": True, "stationarity_passed": True, "gamma_sweep_consistent": True, "conclusive": True, "change_detected": False},
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 12, "objective": "regret", "refinement": "wdrLLC", "component_id": "L1.MLP", "data_slice": "train", "llc_mean": 5.0, "llc_std": 0.1, "per_chain_llc": [4.9, 5.1], "nbeta0_passed": True, "stationarity_passed": True, "gamma_sweep_consistent": True, "conclusive": True, "change_detected": True},
        # Inconclusive record must be excluded from matches and logged in disagreements
        {"run_id": "r1", "condition": "rlvr", "seed": 42, "step": 16, "objective": "regret", "refinement": "wdrLLC", "component_id": "L0.H0", "data_slice": "train", "llc_mean": 9.9, "llc_std": 5.0, "per_chain_llc": [2.0, 17.8], "nbeta0_passed": False, "stationarity_passed": False, "gamma_sweep_consistent": False, "conclusive": False, "change_detected": True},
    ]
    return manifest, causal, llc


def test_h2_h1_h3_pipeline_and_artifacts(tmp_path: Path) -> None:
    manifest, causal, llc = _sample_records()

    h2, disagreements = evaluate_h2_alignment(
        causal, llc, manifest, matching_window_checkpoints=1, num_permutations=50, seed=42
    )
    reg = h2["by_objective"]["regret"]
    assert reg["matches"] == 2
    assert reg["missed_causal_changes"] == 0
    assert reg["unmatched_llc_signals"] == 0
    assert reg["f1"] == 1.0
    assert h2["inconclusive_llc_count"] == 1
    assert any(d["type"] == "inconclusive_llc" for d in disagreements)

    h1, unresolved = classify_h1_mechanisms(causal)
    assert h1["counts"]["strengthening"] == 1
    assert h1["counts"]["recruitment"] == 1
    assert h1["counts"]["unresolved"] == 1
    assert unresolved[0]["reason"] == "ablation_only_insufficient"

    h3 = evaluate_h3_exploratory(h1["classifications"], llc, manifest)
    assert h3["status"] == "evaluated"
    assert "regret:train" in h3["task_specific_llc_comparisons"]

    # End-to-end runner test
    prereg_p = tmp_path / "preregistration.json"
    prereg_p.write_text(json.dumps({"matching_window_checkpoints": 1}), encoding="utf-8")
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    (out_dir / "causal_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in causal) + "\n", encoding="utf-8"
    )
    (out_dir / "llc_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in llc) + "\n", encoding="utf-8"
    )
    res_dir = tmp_path / "results"
    fail_dir = tmp_path / "failure_cases"

    res = run_phase5_evaluation(
        preregistration_path=prereg_p,
        manifest_path=manifest_p,
        outputs_dir=out_dir,
        results_dir=res_dir,
        failure_cases_dir=fail_dir,
        seed=42,
    )
    assert Path(res["summary_path"]).is_file()
    assert Path(res["failure_cases_path"]).is_file()
    assert (res_dir / "h2_alignment_table.csv").is_file()
    assert (res_dir / "h1_mechanisms_table.csv").is_file()
    assert (res_dir / "paper_tables.md").is_file()
