"""Unit tests for Milestone M2: Phase 0 controlled toy pilot & preregistration lock."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from aaai_rlvr_llc.pilot import (
    load_preregistration,
    run_phase0_pilot,
    validate_phase0_config,
)


def _smoke_pilot_cfg(tmp_path: Path) -> dict[str, Any]:
    return {
        "seed": 42,
        "seeds": [42, 43, 44],
        "device": "cpu",
        "dtype": "float32",
        "paths": {
            "remote_root": str(tmp_path / "remote"),
            "hf_cache_dir": str(tmp_path / "hf_cache"),
            "data_dir": str(tmp_path / "data"),
            "checkpoints_dir": str(tmp_path / "checkpoints"),
            "manifest_path": str(tmp_path / "checkpoints" / "manifest.json"),
            "logs_dir": str(tmp_path / "logs"),
            "outputs_dir": str(tmp_path / "outputs"),
            "artifacts_dir": str(tmp_path / "artifacts"),
            "results_dir": str(tmp_path / "artifacts" / "results"),
            "failure_cases_dir": str(tmp_path / "artifacts" / "failure_cases"),
            "preregistration_path": str(tmp_path / "artifacts" / "preregistration.json"),
        },
        "task": {
            "name": "toy_algebraic_base_addition",
            "base": 7,
            "num_digits": 2,
            "train_size": 48,
            "calibration_size": 16,
            "discovery_size": 16,
            "eval_size": 16,
            "related_size": 16,
            "contrast_size": 12,
        },
        "model": {
            "type": "toy_transformer",
            "d_model": 32,
            "n_layers": 2,
            "n_heads": 2,
            "d_head": 16,
            "d_mlp": 64,
            "vocab_size": 64,
            "max_seq_len": 32,
        },
        "training": {
            "sft_steps": 4,
            "rlvr_steps": 4,
            "batch_size": 8,
            "group_size": 4,
            "lr": 1.0e-3,
            "checkpoint_interval_steps": 2,
            "num_runs_per_condition": 3,
            "fallback_mode": False,
        },
        "sgld": {
            "num_chains": 2,
            "num_burnin_steps": 4,
            "num_draws": 8,
            "gamma_grid": [10.0, 50.0],
            "nll": {"lr": 1.0e-4, "n_beta": 20.0, "gamma": 50.0, "num_chains": 2, "burnin": 4, "draws": 8},
            "regret": {"lr": 1.0e-4, "n_beta": 30.0, "gamma": 50.0, "num_chains": 2, "burnin": 4, "draws": 8},
            "nbeta0_separation_threshold": 0.05,
            "max_chain_cv": 0.5,
        },
        "preregistration": {
            "matching_window_checkpoints": 1,
            "max_candidate_components": 4,
            "change_point_rule": {
                "llc": {
                    "method": "zscore_delta",
                    "statistic": "llc_mean",
                    "threshold": 1.5,
                    "min_delta": 0.1,
                    "persistence_steps": 1,
                },
                "causal": {
                    "method": "zscore_delta",
                    "statistic": "effect_mean",
                    "threshold": 1.5,
                    "min_delta": 0.05,
                    "persistence_steps": 1,
                },
            },
        },
    }


def test_phase0_pilot_runs_and_locks_preregistration(tmp_path: Path) -> None:
    cfg = _smoke_pilot_cfg(tmp_path)
    cfg_path = tmp_path / "phase0_pilot.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    res = run_phase0_pilot(cfg_path)
    prereg_path = Path(res["preregistration_path"])
    assert prereg_path.is_file()
    locked = load_preregistration(prereg_path)
    assert locked["matching_window_checkpoints"] == 1
    assert locked["budgets"]["num_runs_per_condition"] == 3
    assert locked["budgets"]["max_candidate_components"] == 4
    assert "nll" in locked["sgld_calibration"] and "regret" in locked["sgld_calibration"]
    assert Path(res["calibration_path"]).is_file()
    manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
    assert len(manifest) >= 4
    assert {m["condition"] for m in manifest} >= {"original", "prepared", "rlvr"}

    # Re-running without force_overwrite must refuse to overwrite locked preregistration
    with pytest.raises(FileExistsError):
        run_phase0_pilot(cfg_path, force_overwrite=False)


def test_phase0_pilot_fallback_mode_branches_sft_control(tmp_path: Path) -> None:
    cfg = _smoke_pilot_cfg(tmp_path)
    cfg["training"]["fallback_mode"] = True
    res = run_phase0_pilot(cfg)
    manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
    assert "sft" in {m["condition"] for m in manifest}


def test_phase0_config_validation_rejects_invalid_values(tmp_path: Path) -> None:
    base = _smoke_pilot_cfg(tmp_path)
    validate_phase0_config(base)

    bad_window = copy.deepcopy(base)
    bad_window["preregistration"]["matching_window_checkpoints"] = -1
    with pytest.raises(ValueError):
        validate_phase0_config(bad_window)

    bad_runs = copy.deepcopy(base)
    bad_runs["training"]["num_runs_per_condition"] = 2
    with pytest.raises(ValueError):
        validate_phase0_config(bad_runs)
