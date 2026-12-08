"""Tier 2 E2E Boundary, Edge-Case, and Negative/Rejection Tests (80 tests: 5 x F1-F16).

Strictly opaque-box tests covering all critical boundary conditions, failure modes,
and methodological safeguards from:
- ORIGINAL_REQUEST.md
- PROJECT.md
- spec_proposal.md (§ Edge Cases)
- spec_llc_and_repo.md (§ Edge Cases)
- TEST_INFRA.md

Zero ``pytest.skip``, zero ``pytest.xfail``, and zero permissive
``try/except ImportError`` or ``FileNotFoundError`` passes.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.e2e.conftest import read_json, read_yaml


# ---------------------------------------------------------------------------
# Local Opaque-Box Test Helpers
# ---------------------------------------------------------------------------


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    """Serialize *payload* as YAML to *path* and return *path*."""
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write *rows* as JSONL to *path* and return *path*."""
    lines = [json.dumps(row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_valid_preregistration(e2e_workspace: dict[str, Path]) -> tuple[dict[str, Any], str]:
    """Write a valid ``preregistration.json`` and return (payload, sha256_hex)."""
    core = {
        "locked_at_utc": "2026-12-02T11:00:00Z",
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
        "matching_window_checkpoints": 1,
        "sgld_calibration": {
            "nll": {
                "lr": 1e-4,
                "n_beta": 30.0,
                "gamma": 50.0,
                "num_chains": 4,
                "burnin": 10,
                "draws": 20,
            },
            "regret": {
                "lr": 1e-4,
                "n_beta": 50.0,
                "gamma": 50.0,
                "num_chains": 4,
                "burnin": 10,
                "draws": 20,
            },
            "nbeta0_separation_threshold": 0.05,
            "max_chain_cv": 0.5,
        },
        "budgets": {
            "num_runs_per_condition": 3,
            "checkpoint_interval_steps": 4,
            "max_candidate_components": 4,
        },
    }
    digest = hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()
    payload = dict(core)
    payload["preregistration_hash"] = digest
    e2e_workspace["preregistration"].write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload, digest


def _seed_minimal_manifest(e2e_workspace: dict[str, Path], prereg_hash: str) -> Path:
    """Create a valid minimal prepared + 3-seed rlvr/sft manifest in *e2e_workspace*."""
    ckpt_dir = e2e_workspace["checkpoints"]
    prep = ckpt_dir / "prepared.pt"
    prep.write_bytes(b"prepared-weights-v1")
    entries: list[dict[str, Any]] = [
        {
            "run_id": "prep_0",
            "condition": "prepared",
            "seed": 42,
            "step": 0,
            "tokens_seen": 0,
            "eval_acc": 0.25,
            "eval_reward": 0.25,
            "checkpoint_path": str(prep),
            "is_supplemental_near_change": False,
        }
    ]
    for cond in ("rlvr", "sft"):
        for seed in (42, 43, 44):
            for step in (4, 8):
                ckpt = ckpt_dir / f"{cond}_s{seed}_step{step}.pt"
                ckpt.write_bytes(f"{cond}:{seed}:{step}".encode("utf-8"))
                entries.append(
                    {
                        "run_id": f"{cond}_s{seed}",
                        "condition": cond,
                        "seed": seed,
                        "step": step,
                        "tokens_seen": step * 32,
                        "eval_acc": 0.5,
                        "eval_reward": 0.5,
                        "checkpoint_path": str(ckpt),
                        "is_supplemental_near_change": False,
                    }
                )
    manifest_path = ckpt_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "prepared_checkpoint_path": str(prep),
                "prepared_checkpoint_hash": hashlib.sha256(prep.read_bytes()).hexdigest(),
                "preregistration_hash": prereg_hash,
                "entries": entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


# ---------------------------------------------------------------------------
# Feature F1: Remote /mnt/sdb1 env & SSH orchestration (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f1_rejects_path_escaping_mnt_sdb1(pkg_importer: Any) -> None:
    """F1 (ORIGINAL_REQUEST R3): Rejects paths on / or escaping /mnt/sdb1 via traversal."""
    env_mod = pkg_importer("env")
    for bad_path in (
        "/root/checkpoints",
        "/home/manas/hf_cache",
        "/tmp/aaai_ckpt",
        "/mnt/sdb1/aaai_rlvr_llc/../../etc/passwd",
    ):
        with pytest.raises(ValueError):
            env_mod.validate_remote_path(bad_path)


def test_f1_ssh_config_untouched_and_protected(
    scripts_dir: Path, pkg_importer: Any, tmp_path: Path
) -> None:
    """F1 (ORIGINAL_REQUEST R3): ~/.ssh/config remains untouched by env helpers and setup."""
    env_mod = pkg_importer("env")
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    cfg = ssh_dir / "config"
    sentinel = "Host untouched\n  User alice\n"
    cfg.write_text(sentinel, encoding="utf-8")
    key = ssh_dir / "manas"
    key.write_text("KEY", encoding="utf-8")

    _ = env_mod.build_ssh_command("echo ok", host="manas@10.68.98.4", identity_file=str(key))
    assert cfg.read_text(encoding="utf-8") == sentinel

    setup_text = (scripts_dir / "remote_setup.sh").read_text(encoding="utf-8")
    assert ">> ~/.ssh/config" not in setup_text
    assert "> ~/.ssh/config" not in setup_text


def test_f1_gtx1080_sm61_rejects_bf16(pkg_importer: Any) -> None:
    """F1 (PROJECT.md Architecture): GTX 1080 (sm_61) rejects bf16 dtype request."""
    env_mod = pkg_importer("env")
    with pytest.raises(ValueError):
        env_mod.select_gpu_config("GTX 1080", requested_dtype="bf16")


def test_f1_rejects_low_disk_headroom_on_root_or_sdb1(pkg_importer: Any) -> None:
    """F1 (ORIGINAL_REQUEST R3): Rejects dangerously low headroom on / or /mnt/sdb1."""
    env_mod = pkg_importer("env")
    low_root = (
        "Filesystem     1G-blocks  Used Available Use% Mounted on\n"
        "/dev/sda2           110G  110G        0G 100% /\n"
        "/dev/sdb1           916G  232G      684G  26% /mnt/sdb1\n"
    )
    with pytest.raises((RuntimeError, ValueError)):
        env_mod.check_disk_headroom(low_root, min_root_gb=1.0, min_sdb1_gb=50.0)


def test_f1_rejects_invalid_remote_host_or_key(pkg_importer: Any, tmp_path: Path) -> None:
    """F1 (ORIGINAL_REQUEST R3): Rejects unauthorized host or empty/missing SSH key."""
    env_mod = pkg_importer("env")
    with pytest.raises(ValueError):
        env_mod.build_ssh_command("ls", host="", identity_file=str(tmp_path / "missing"))
    with pytest.raises(ValueError):
        env_mod.build_ssh_command("ls", host="badhost@1.2.3.4", identity_file="")


# ---------------------------------------------------------------------------
# Feature F2: Deterministic dataset & split generator (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f2_rejects_overlapping_discovery_and_eval_splits(
    pkg_importer: Any,
) -> None:
    """F2 (spec_proposal §3.2): Validator rejects overlapping discovery & eval splits."""
    data_mod = pkg_importer("data")
    splits = data_mod.generate_dataset_splits(seed=42, base=7, num_digits=2)
    leaked = dict(splits["eval"][0])
    leaked["split"] = "discovery"
    splits["discovery"].append(leaked)
    with pytest.raises(ValueError):
        data_mod.validate_dataset_splits(splits)


def test_f2_verify_answer_rejects_missing_eos_trailing_garbage_extra_tokens_wrong_base(
    pkg_importer: Any,
) -> None:
    """F2 (PROJECT.md § Interface Contracts, spec_llc_and_repo §4): Strict verify_answer == 0.0."""
    data_mod = pkg_importer("data")
    assert data_mod.verify_answer("24<|eos|>", "24") == 1.0 or data_mod.verify_answer("24", "24") == 1.0
    for bad in ("24 trailing", "24\nAnswer: 24", "24 extra tokens", "18", "", "  "):
        assert data_mod.verify_answer(bad, "24") == 0.0
    # Missing EOS / truncated answer prefix
    assert data_mod.verify_answer("2", "24") == 0.0


def test_f2_rejects_zero_digit_or_invalid_base(pkg_importer: Any) -> None:
    """F2 (PROJECT.md § Interface Contracts): Rejects num_digits <= 0 or base < 2."""
    data_mod = pkg_importer("data")
    with pytest.raises(ValueError):
        data_mod.generate_dataset_splits(seed=42, base=1, num_digits=2)
    with pytest.raises(ValueError):
        data_mod.generate_dataset_splits(seed=42, base=7, num_digits=0)


def test_f2_rejects_carry_no_carry_mismatch(pkg_importer: Any) -> None:
    """F2 (spec_proposal §3.1): Rejects inconsistent has_carry labels inside carry/no_carry."""
    data_mod = pkg_importer("data")
    splits = data_mod.generate_dataset_splits(seed=42, base=7, num_digits=2)
    corrupted = dict(splits["carry"][0])
    corrupted["has_carry"] = False
    splits["carry"][0] = corrupted
    with pytest.raises(ValueError):
        data_mod.validate_dataset_splits(splits)


def test_f2_rejects_contrast_pair_missing_corruption(pkg_importer: Any) -> None:
    """F2 (PROJECT.md § Interface Contracts): Rejects contrast record lacking corruption."""
    data_mod = pkg_importer("data")
    splits = data_mod.generate_dataset_splits(seed=42, base=7, num_digits=2)
    bad = dict(splits["contrast"][0])
    bad["corrupted_prompt"] = None
    splits["contrast"][0] = bad
    with pytest.raises(ValueError):
        data_mod.validate_dataset_splits(splits)


# ---------------------------------------------------------------------------
# Feature F3: Phase 0 controlled toy transformer pilot (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f3_rejects_zero_pilot_budget(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    tmp_path: Path,
) -> None:
    """F3 (spec_proposal §3.1): Rejects zero pilot training budget (0 SFT and 0 RLVR steps)."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cfg = read_yaml(smoke_configs["phase0_pilot.yaml"])
    cfg["training"]["sft_steps"] = 0
    cfg["training"]["rlvr_steps"] = 0
    bad_cfg = _write_yaml(tmp_path / "zero_budget.yaml", cfg)
    cli_runner("run_phase0_pilot.py", ["--config", str(bad_cfg)], expect_success=False)


def test_f3_rejects_degenerate_zero_checkpoint_config(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    tmp_path: Path,
) -> None:
    """F3 (spec_proposal §3.1): Rejects degenerate checkpoint_interval_steps <= 0."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cfg = read_yaml(smoke_configs["phase0_pilot.yaml"])
    cfg["training"]["checkpoint_interval_steps"] = 0
    bad_cfg = _write_yaml(tmp_path / "zero_ckpt.yaml", cfg)
    cli_runner("run_phase0_pilot.py", ["--config", str(bad_cfg)], expect_success=False)


def test_f3_fallback_mode_enforces_bounds(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    tmp_path: Path,
) -> None:
    """F3 (spec_proposal §3.1): Fallback mode rejects invalid negative pilot budget."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cfg = read_yaml(smoke_configs["phase0_pilot.yaml"])
    cfg["training"]["fallback_mode"] = True
    cfg["training"]["rlvr_steps"] = -2
    bad_cfg = _write_yaml(tmp_path / "bad_fallback.yaml", cfg)
    cli_runner("run_phase0_pilot.py", ["--config", str(bad_cfg)], expect_success=False)


def test_f3_rejects_malformed_algebraic_answer_and_invalid_task(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    tmp_path: Path,
) -> None:
    """F3 (spec_proposal §3.1): Malformed algebraic answer gets 0.0; unknown task rejected."""
    data_mod = pkg_importer("data")
    assert data_mod.verify_answer("x = ?? +", "13") == 0.0

    data_mod.generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cfg = read_yaml(smoke_configs["phase0_pilot.yaml"])
    cfg["task"]["name"] = "nonexistent_invalid_task_xyz"
    bad_cfg = _write_yaml(tmp_path / "bad_task.yaml", cfg)
    cli_runner("run_phase0_pilot.py", ["--config", str(bad_cfg)], expect_success=False)


def test_f3_flags_non_reproducible_seed_mismatch(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    tmp_path: Path,
) -> None:
    """F3 (ORIGINAL_REQUEST Acceptance): Seed mismatch in pilot verification is flagged."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cfg = read_yaml(smoke_configs["phase0_pilot.yaml"])
    cfg["seed"] = 42
    cli_runner(
        "run_phase0_pilot.py",
        ["--config", str(_write_yaml(tmp_path / "p_42.yaml", cfg))],
    )
    sum_42 = read_json(e2e_workspace["outputs"] / "phase0_pilot_summary.json")
    assert sum_42["seed"] == 42

    cfg_99 = read_yaml(smoke_configs["phase0_pilot.yaml"])
    cfg_99["seed"] = 99
    cli_runner(
        "run_phase0_pilot.py",
        ["--config", str(_write_yaml(tmp_path / "p_99.yaml", cfg_99))],
    )
    sum_99 = read_json(e2e_workspace["outputs"] / "phase0_pilot_summary.json")
    assert sum_99["seed"] == 99
    assert sum_42 != sum_99


# ---------------------------------------------------------------------------
# Feature F4: Preregistered change-point & window lock (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f4_downstream_clis_fail_when_preregistration_missing(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F4 (PROJECT.md): Missing preregistration.json fails causal, llc, and phase5 CLIs."""
    assert not e2e_workspace["preregistration"].exists()
    cli_runner(
        "run_causal.py",
        ["--config", str(smoke_configs["causal_patching.yaml"])],
        expect_success=False,
    )
    cli_runner(
        "run_llc.py",
        ["--config", str(smoke_configs["llc_sgld.yaml"])],
        expect_success=False,
    )
    cli_runner(
        "run_phase5_eval.py",
        ["--config", str(smoke_configs["phase0_pilot.yaml"])],
        expect_success=False,
    )


def test_f4_rejects_invalid_iso8601_locked_at_utc(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F4 (PROJECT.md § Interface Contracts): Rejects non-ISO8601 locked_at_utc."""
    pilot_mod = pkg_importer("pilot")
    prereg, _ = _make_valid_preregistration(e2e_workspace)
    prereg["locked_at_utc"] = "not-an-iso-timestamp"
    with pytest.raises(ValueError):
        pilot_mod.validate_preregistration(prereg)


def test_f4_rejects_num_runs_per_condition_below_three(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F4 (PROJECT.md § Interface Contracts): Rejects num_runs_per_condition < 3."""
    pilot_mod = pkg_importer("pilot")
    prereg, _ = _make_valid_preregistration(e2e_workspace)
    prereg["budgets"]["num_runs_per_condition"] = 2
    with pytest.raises(ValueError):
        pilot_mod.validate_preregistration(prereg)


def test_f4_rejects_negative_matching_window_checkpoints(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F4 (PROJECT.md § Interface Contracts): Rejects negative matching_window_checkpoints."""
    pilot_mod = pkg_importer("pilot")
    prereg, _ = _make_valid_preregistration(e2e_workspace)
    prereg["matching_window_checkpoints"] = -1
    with pytest.raises(ValueError):
        pilot_mod.validate_preregistration(prereg)


def test_f4_detects_tampered_preregistration_mismatch(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F4 (spec_proposal §4): Detects tampered preregistration rule against locked hash."""
    pilot_mod = pkg_importer("pilot")
    prereg, expected_hash = _make_valid_preregistration(e2e_workspace)
    prereg["matching_window_checkpoints"] = 99
    with pytest.raises(ValueError):
        pilot_mod.validate_preregistration(prereg, expected_hash=expected_hash)


# ---------------------------------------------------------------------------
# Feature F5: Pretrained task & GRPO calibration (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f5_zero_percent_reward_calibration_triggers_brief_sft_prep(
    pkg_importer: Any,
) -> None:
    """F5 (spec_proposal §3.1, § Edge Cases): 0% reward triggers brief SFT preparation."""
    train_mod = pkg_importer("training")
    cal = train_mod.evaluate_grpo_calibration(
        rewards_per_group=[[0.0, 0.0, 0.0, 0.0] for _ in range(4)],
        min_mixed_reward_fraction=0.1,
    )
    assert cal["mean_reward"] == 0.0
    assert cal["mixed_group_fraction"] == 0.0
    assert cal["needs_sft_prep"] is True


def test_f5_hundred_percent_reward_zero_variance_triggers_warning_or_error(
    pkg_importer: Any,
) -> None:
    """F5 (spec_llc_and_repo §6 Edge Case 8): 100% reward yields zero variance & flags issue."""
    train_mod = pkg_importer("training")
    cal = train_mod.evaluate_grpo_calibration(
        rewards_per_group=[[1.0, 1.0, 1.0, 1.0] for _ in range(4)],
        min_mixed_reward_fraction=0.1,
    )
    assert cal["mean_reward"] == 1.0
    assert cal["mixed_group_fraction"] == 0.0
    assert cal["zero_variance"] is True
    assert cal["room_for_improvement"] == 0.0


def test_f5_rejects_non_unique_answer_format(pkg_importer: Any) -> None:
    """F5 (spec_proposal §3.1, spec_llc_and_repo §4): Rejects non-unique answer format."""
    data_mod = pkg_importer("data")
    splits = data_mod.generate_dataset_splits(seed=42, base=7, num_digits=2)
    dup = dict(splits["calibration"][0])
    dup["canonical_answer"] = dup["canonical_answer"] + "_ALT"
    splits["calibration"].append(dup)
    with pytest.raises(ValueError):
        data_mod.validate_dataset_splits(splits)


def test_f5_flags_out_of_tier_model_config(pkg_importer: Any) -> None:
    """F5 (ORIGINAL_REQUEST R1): Rejects out-of-tier (>500M / <135M) model config."""
    train_mod = pkg_importer("training")
    with pytest.raises(ValueError):
        train_mod.validate_model_tier(
            {"name_or_path": "Llama-3-70B", "tier": "70B", "use_toy_smoke_backbone": False}
        )


def test_f5_rejects_empty_calibration_split(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F5 (spec_proposal §3.1): Empty calibration split fails both API and CLI."""
    train_mod = pkg_importer("training")
    with pytest.raises(ValueError):
        train_mod.evaluate_grpo_calibration([], min_mixed_reward_fraction=0.1)

    _make_valid_preregistration(e2e_workspace)
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    (e2e_workspace["data"] / "calibration.jsonl").write_text("", encoding="utf-8")
    cli_runner(
        "run_training.py",
        ["--config", str(smoke_configs["pretrained_grpo.yaml"])],
        expect_success=False,
    )


# ---------------------------------------------------------------------------
# Feature F6: Branched RLVR (GRPO) vs. SFT training (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f6_rejects_branching_rlvr_and_sft_from_different_prepared_checkpoints(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F6 (spec_proposal §3.1): Rejects RLVR & SFT branching from different prepared ckpts."""
    train_mod = pkg_importer("training")
    _, prereg_hash = _make_valid_preregistration(e2e_workspace)
    manifest_path = _seed_minimal_manifest(e2e_workspace, prereg_hash)
    manifest = read_json(manifest_path)
    other_prep = e2e_workspace["checkpoints"] / "other_prepared.pt"
    other_prep.write_bytes(b"different-prepared-ckpt")
    for entry in manifest["entries"]:
        if entry["condition"] == "sft":
            entry["parent_checkpoint_path"] = str(other_prep)
        elif entry["condition"] == "rlvr":
            entry["parent_checkpoint_path"] = manifest["prepared_checkpoint_path"]
    with pytest.raises(ValueError):
        train_mod.validate_manifest(manifest["entries"])


def test_f6_rejects_fewer_than_three_seeds_per_condition(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F6 (spec_proposal §3.1): Rejects < 3 independent seeds per condition."""
    train_mod = pkg_importer("training")
    _, prereg_hash = _make_valid_preregistration(e2e_workspace)
    manifest_path = _seed_minimal_manifest(e2e_workspace, prereg_hash)
    manifest = read_json(manifest_path)
    filtered = [
        e for e in manifest["entries"] if not (e["condition"] == "rlvr" and e["seed"] == 44)
    ]
    with pytest.raises(ValueError):
        train_mod.validate_manifest(filtered)


def test_f6_rejects_conflated_matched_perf_and_matched_compute(
    pkg_importer: Any,
) -> None:
    """F6 (spec_proposal §3.1): Rejects comparison summary lacking separate regimes."""
    train_mod = pkg_importer("training")
    with pytest.raises(ValueError):
        train_mod.validate_comparison_summary({"combined": {"rlvr": 0.8, "sft": 0.7}})


def test_f6_rejects_empty_or_corrupt_checkpoint_path_in_manifest(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F6 (PROJECT.md § Interface Contracts): Rejects missing/empty checkpoint file in manifest."""
    train_mod = pkg_importer("training")
    _, prereg_hash = _make_valid_preregistration(e2e_workspace)
    manifest_path = _seed_minimal_manifest(e2e_workspace, prereg_hash)
    manifest = read_json(manifest_path)
    corrupt_path = Path(manifest["entries"][1]["checkpoint_path"])
    corrupt_path.unlink()
    with pytest.raises(ValueError):
        train_mod.validate_manifest(manifest["entries"])


def test_f6_rejects_non_monotonic_steps_with_supplemental_near_change(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F6 (PROJECT.md § Interface Contracts): Rejects decreasing step or negative tokens_seen."""
    train_mod = pkg_importer("training")
    _, prereg_hash = _make_valid_preregistration(e2e_workspace)
    manifest_path = _seed_minimal_manifest(e2e_workspace, prereg_hash)
    manifest = read_json(manifest_path)
    for e in manifest["entries"]:
        if e["run_id"] == "rlvr_s42" and e["step"] == 8:
            e["tokens_seen"] = -10
            e["is_supplemental_near_change"] = True
    with pytest.raises(ValueError):
        train_mod.validate_manifest(manifest["entries"])


# ---------------------------------------------------------------------------
# Feature F7: Attribution patching screening (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f7_rejects_zero_max_candidate_components(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    tmp_path: Path,
) -> None:
    """F7 (PROJECT.md F4/F7): Rejects max_candidate_components <= 0."""
    _, prereg_hash = _make_valid_preregistration(e2e_workspace)
    _seed_minimal_manifest(e2e_workspace, prereg_hash)
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cfg = read_yaml(smoke_configs["causal_patching.yaml"])
    cfg["screening"]["max_candidate_components"] = 0
    bad_cfg = _write_yaml(tmp_path / "zero_cand.yaml", cfg)
    cli_runner("run_causal.py", ["--config", str(bad_cfg)], expect_success=False)


def test_f7_rejects_missing_discovery_split(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F7 (spec_proposal §3.2): run_causal.py exits non-zero if discovery split is missing."""
    _, prereg_hash = _make_valid_preregistration(e2e_workspace)
    _seed_minimal_manifest(e2e_workspace, prereg_hash)
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    (e2e_workspace["data"] / "discovery.jsonl").unlink()
    cli_runner(
        "run_causal.py",
        ["--config", str(smoke_configs["causal_patching.yaml"])],
        expect_success=False,
    )


def test_f7_rejects_non_finite_attribution_score(pkg_importer: Any) -> None:
    """F7 (PROJECT.md § Interface Contracts): Rejects NaN/Inf gradient or attribution score."""
    causal_mod = pkg_importer("causal")
    bad_record = {
        "run_id": "rlvr_s42",
        "condition": "rlvr",
        "seed": 42,
        "step": 4,
        "split": "discovery",
        "component_id": "L0.H0",
        "component_type": "head",
        "metric_type": "eap",
        "replacement_type": "mean_ablation",
        "effect_mean": float("nan"),
        "effect_ci_low": 0.0,
        "effect_ci_high": 0.1,
        "is_random_control": False,
        "change_detected": False,
    }
    with pytest.raises(ValueError):
        causal_mod.validate_causal_results([bad_record])


def test_f7_rejects_eap_only_substituting_for_exact_patching(
    pkg_importer: Any,
) -> None:
    """F7 (spec_proposal §3.2): EAP screening alone cannot substitute for exact patching."""
    causal_mod = pkg_importer("causal")
    eap_only = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 4,
            "split": "discovery",
            "component_id": "L0.H0",
            "component_type": "head",
            "metric_type": "eap",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.3,
            "effect_ci_low": 0.25,
            "effect_ci_high": 0.35,
            "is_random_control": False,
            "change_detected": True,
        }
    ]
    with pytest.raises(ValueError):
        causal_mod.validate_causal_results(eap_only, require_exact_patching=True)


def test_f7_validates_head_and_mlp_boundary_component_ids(
    pkg_importer: Any,
) -> None:
    """F7 (PROJECT.md § Interface Contracts): Rejects invalid component_type or bad ID."""
    causal_mod = pkg_importer("causal")
    bad_record = {
        "run_id": "rlvr_s42",
        "condition": "rlvr",
        "seed": 42,
        "step": 4,
        "split": "discovery",
        "component_id": "",
        "component_type": "embedding",
        "metric_type": "eap",
        "replacement_type": "mean_ablation",
        "effect_mean": 0.2,
        "effect_ci_low": 0.1,
        "effect_ci_high": 0.3,
        "is_random_control": False,
        "change_detected": False,
    }
    with pytest.raises(ValueError):
        causal_mod.validate_causal_results([bad_record])


# ---------------------------------------------------------------------------
# Feature F8: Exact activation/path patching & ablations (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f8_run_causal_rejects_overlapping_discovery_and_eval(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F8 (spec_proposal §3.2): run_causal.py rejects overlapping discovery & eval prompts."""
    _, prereg_hash = _make_valid_preregistration(e2e_workspace)
    _seed_minimal_manifest(e2e_workspace, prereg_hash)
    splits = pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    leaked = dict(splits["discovery"][0])
    leaked["split"] = "eval"
    eval_path = e2e_workspace["data"] / "eval.jsonl"
    eval_path.write_text(
        eval_path.read_text(encoding="utf-8") + json.dumps(leaked) + "\n",
        encoding="utf-8",
    )
    cli_runner(
        "run_causal.py",
        ["--config", str(smoke_configs["causal_patching.yaml"])],
        expect_success=False,
    )


def test_f8_rejects_missing_contrast_pair_corruption(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F8 (PROJECT.md § Interface Contracts): Rejects contrast split missing corrupted fields."""
    _, prereg_hash = _make_valid_preregistration(e2e_workspace)
    _seed_minimal_manifest(e2e_workspace, prereg_hash)
    splits = pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    broken = dict(splits["contrast"][0])
    broken["corrupted_prompt"] = None
    _write_jsonl(e2e_workspace["data"] / "contrast.jsonl", [broken])
    cli_runner(
        "run_causal.py",
        ["--config", str(smoke_configs["causal_patching.yaml"])],
        expect_success=False,
    )


def test_f8_rejects_ci_inversion(pkg_importer: Any) -> None:
    """F8 (PROJECT.md § Interface Contracts): Rejects effect_ci_low > effect_mean or > high."""
    causal_mod = pkg_importer("causal")
    inverted = {
        "run_id": "rlvr_s42",
        "condition": "rlvr",
        "seed": 42,
        "step": 4,
        "split": "eval",
        "component_id": "L0.H0",
        "component_type": "head",
        "metric_type": "act_patch",
        "replacement_type": "mean_ablation",
        "effect_mean": 0.4,
        "effect_ci_low": 0.5,
        "effect_ci_high": 0.6,
        "is_random_control": False,
        "change_detected": False,
    }
    with pytest.raises(ValueError):
        causal_mod.validate_causal_results([inverted])


def test_f8_flags_missing_random_control(pkg_importer: Any) -> None:
    """F8 (spec_proposal §3.2): Validator flags/rejects missing is_random_control baseline."""
    causal_mod = pkg_importer("causal")
    no_ctrl = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 4,
            "split": "eval",
            "component_id": "L0.H0",
            "component_type": "head",
            "metric_type": "act_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.4,
            "effect_ci_low": 0.35,
            "effect_ci_high": 0.45,
            "is_random_control": False,
            "change_detected": False,
        }
    ]
    with pytest.raises(ValueError):
        causal_mod.validate_causal_results(no_ctrl, require_random_control=True)


def test_f8_rejects_empty_component_list(pkg_importer: Any) -> None:
    """F8 (spec_proposal §3.2): Rejects empty causal results / empty component list."""
    causal_mod = pkg_importer("causal")
    with pytest.raises(ValueError):
        causal_mod.validate_causal_results([])


# ---------------------------------------------------------------------------
# Feature F9: Causal reliability controls (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f9_rejects_missing_alternative_replacement_type(
    pkg_importer: Any,
) -> None:
    """F9 (spec_proposal §3.2): Rejects causal results with < 2 replacement_types."""
    causal_mod = pkg_importer("causal")
    single_repl = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 4,
            "split": "eval",
            "component_id": "L0.H0",
            "component_type": "head",
            "metric_type": "act_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.4,
            "effect_ci_low": 0.35,
            "effect_ci_high": 0.45,
            "is_random_control": False,
            "change_detected": False,
        },
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 4,
            "split": "eval",
            "component_id": "L0.RAND",
            "component_type": "head",
            "metric_type": "act_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.02,
            "effect_ci_low": 0.00,
            "effect_ci_high": 0.04,
            "is_random_control": True,
            "change_detected": False,
        },
    ]
    with pytest.raises(ValueError):
        causal_mod.validate_causal_results(
            single_repl, require_multiple_replacements=True
        )


def test_f9_rejects_missing_is_random_control_baseline(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    tmp_path: Path,
) -> None:
    """F9 (spec_proposal §3.2): run_causal.py rejects num_random_controls == 0."""
    _, prereg_hash = _make_valid_preregistration(e2e_workspace)
    _seed_minimal_manifest(e2e_workspace, prereg_hash)
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cfg = read_yaml(smoke_configs["causal_patching.yaml"])
    cfg["interventions"]["num_random_controls"] = 0
    bad_cfg = _write_yaml(tmp_path / "no_rand_ctrl.yaml", cfg)
    cli_runner("run_causal.py", ["--config", str(bad_cfg)], expect_success=False)


def test_f9_flags_zhang_nanda_failure_when_random_exceeds_circuit_signal(
    pkg_importer: Any,
) -> None:
    """F9 (spec_proposal §3.2): Flags reliability failure when random control >= circuit."""
    causal_mod = pkg_importer("causal")
    records = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 8,
            "split": "eval",
            "component_id": "L0.H0",
            "component_type": "head",
            "metric_type": "act_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.10,
            "effect_ci_low": 0.08,
            "effect_ci_high": 0.12,
            "is_random_control": False,
            "change_detected": True,
        },
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 8,
            "split": "eval",
            "component_id": "L0.RAND",
            "component_type": "head",
            "metric_type": "act_patch",
            "replacement_type": "symmetric_contrast",
            "effect_mean": 0.25,
            "effect_ci_low": 0.20,
            "effect_ci_high": 0.30,
            "is_random_control": True,
            "change_detected": False,
        },
    ]
    report = causal_mod.evaluate_reliability_controls(records)
    assert report["reliability_passed"] is False


def test_f9_rejects_leaked_discovery_samples_in_eval(
    pkg_importer: Any,
) -> None:
    """F9 (spec_proposal §3.2): Explicit discovery/eval leakage triggers reliability failure."""
    causal_mod = pkg_importer("causal")
    with pytest.raises(ValueError):
        causal_mod.assert_disjoint_discovery_eval(
            discovery_ids={"p1", "p2"}, eval_ids={"p2", "p3"}
        )


def test_f9_rejects_single_replacement_only_config(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    tmp_path: Path,
) -> None:
    """F9 (spec_proposal §3.2): Single replacement_type config rejected by run_causal.py."""
    _, prereg_hash = _make_valid_preregistration(e2e_workspace)
    _seed_minimal_manifest(e2e_workspace, prereg_hash)
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cfg = read_yaml(smoke_configs["causal_patching.yaml"])
    cfg["interventions"]["replacement_types"] = ["mean_ablation"]
    bad_cfg = _write_yaml(tmp_path / "single_repl.yaml", cfg)
    cli_runner("run_causal.py", ["--config", str(bad_cfg)], expect_success=False)


# ---------------------------------------------------------------------------
# Feature F10: Localized SGLD LLC estimator (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f10_missing_eos_strictly_differs_from_included_eos_on_non_terminated(
    pkg_importer: Any,
) -> None:
    """F10 (spec_llc_and_repo §4/§6): Omitting EOS underestimates R(theta) when EOS < 0."""
    llc_mod = pkg_importer("llc")
    tok_logprobs = [-0.05, -0.05]
    eos_logprob = -2.0  # model continues generating extra tokens instead of terminating
    r_with_eos = llc_mod.compute_expected_regret(
        tok_logprobs, eos_logprob=eos_logprob, include_eos=True
    )
    r_without_eos = llc_mod.compute_expected_regret(
        tok_logprobs, eos_logprob=eos_logprob, include_eos=False
    )
    assert r_with_eos > r_without_eos


def test_f10_regret_vanishing_gradient_bounded_0_1_while_nll_grows_large(
    pkg_importer: Any,
) -> None:
    """F10 (spec_llc_and_repo §4): As p_theta -> 0, R(theta) stays in [0,1] while NLL >> 1."""
    llc_mod = pkg_importer("llc")
    tok_logprobs = [-10.0, -10.0]
    eos_logprob = -5.0
    regret = llc_mod.compute_expected_regret(
        tok_logprobs, eos_logprob=eos_logprob, include_eos=True
    )
    nll = -(sum(tok_logprobs) + eos_logprob)
    assert 0.0 <= regret <= 1.0
    assert regret > 0.999999
    assert nll >= 25.0


def test_f10_flags_negative_lambda_from_loose_gamma(pkg_importer: Any) -> None:
    """F10 (spec_llc_and_repo §6 Edge Case 1): Negative lambda from loose gamma flagged."""
    llc_mod = pkg_importer("llc")
    diag = llc_mod.run_llc_diagnostics(
        per_chain_llc=[-1.2, -0.8, -1.5, -1.0],
        loss_traces=[[0.8, 0.40, 0.35, 0.30, 0.25] for _ in range(4)],
        nbeta0_mean_loss=0.95,
        active_mean_loss=0.30,
        gamma_sweep_llcs={1.0: [-1.1], 50.0: [1.2]},
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["conclusive"] is False


def test_f10_rejects_nan_inf_divergent_sgld_lr(pkg_importer: Any) -> None:
    """F10 (spec_llc_and_repo §5.2/§6): NaN/Inf loss trace marks inconclusive or raises."""
    llc_mod = pkg_importer("llc")
    with pytest.raises(ValueError):
        llc_mod.compute_llc_from_losses(
            init_loss=0.5, sampled_losses=[0.6, float("nan")], n_beta=30.0
        )


def test_f10_nbeta_not_double_scaled_by_n_over_log_n(pkg_importer: Any) -> None:
    """F10 (spec_llc_and_repo §2.2/§6): n_beta is NOT double-multiplied by n / log(n)."""
    llc_mod = pkg_importer("llc")
    val = llc_mod.compute_llc_from_losses(
        init_loss=1.0, sampled_losses=[1.2, 1.4], n_beta=30.0
    )
    # Exact formula: n_beta * (1.3 - 1.0) == 9.0 (not scaled by n or 1/log(n))
    assert math.isclose(val, 9.0, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# Feature F11: Component-refined & Data-refined LLC (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f11_wrllc_rejects_empty_or_unknown_component_mask(
    pkg_importer: Any,
) -> None:
    """F11 (spec_llc_and_repo §3): wrLLC rejects empty or unknown component_id mask."""
    llc_mod = pkg_importer("llc")
    with pytest.raises(ValueError):
        llc_mod.validate_refinement_spec(
            refinement="wrLLC",
            component_id="",
            data_slice="train",
            valid_components={"L0.H0", "L0.MLP"},
        )
    with pytest.raises(ValueError):
        llc_mod.validate_refinement_spec(
            refinement="wrLLC",
            component_id="L99.UNKNOWN",
            data_slice="train",
            valid_components={"L0.H0", "L0.MLP"},
        )


def test_f11_wrllc_freezing_preserves_non_target_weights_bitwise(
    pkg_importer: Any,
) -> None:
    """F11 (spec_llc_and_repo §3): wrLLC leaves W \\ V weights bitwise identical."""
    llc_mod = pkg_importer("llc")
    import torch

    torch.manual_seed(42)
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 4),
    )
    frozen_before = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("0.")
    }
    x = torch.randn(4, 8)
    y = torch.randn(4, 4)

    def loss_fn(m: torch.nn.Module) -> torch.Tensor:
        return torch.nn.functional.mse_loss(m(x), y)

    _ = llc_mod.run_wrllc_sgld_chains(
        model=model,
        loss_fn=loss_fn,
        target_param_prefixes=["0."],
        lr=1e-3,
        n_beta=10.0,
        gamma=50.0,
        num_chains=2,
        burnin=2,
        draws=4,
    )
    for k, before_tensor in frozen_before.items():
        after_tensor = model.state_dict()[k]
        assert torch.equal(before_tensor, after_tensor), (
            f"Frozen weight '{k}' mutated during wrLLC SGLD"
        )


def test_f11_drllc_rejects_empty_or_too_small_slice(pkg_importer: Any) -> None:
    """F11 (spec_llc_and_repo §6): drLLC rejects empty or undersized data slice."""
    llc_mod = pkg_importer("llc")
    with pytest.raises(ValueError):
        llc_mod.validate_data_slice([], min_samples=2)
    with pytest.raises(ValueError):
        llc_mod.validate_data_slice([{"prompt": "1+1"}], min_samples=2)


def test_f11_wdrllc_rejects_missing_component_id_or_data_slice(
    pkg_importer: Any,
) -> None:
    """F11 (PROJECT.md § Interface Contracts): wdrLLC rejects missing component_id/data_slice."""
    llc_mod = pkg_importer("llc")
    with pytest.raises(ValueError):
        llc_mod.validate_refinement_spec(
            refinement="wdrLLC",
            component_id=None,
            data_slice="carry",
            valid_components={"L0.H0"},
        )
    with pytest.raises(ValueError):
        llc_mod.validate_refinement_spec(
            refinement="wdrLLC",
            component_id="L0.H0",
            data_slice="",
            valid_components={"L0.H0"},
        )


def test_f11_flags_uncalibrated_identical_nbeta_for_regret_and_nll(
    pkg_importer: Any,
) -> None:
    """F11 (spec_llc_and_repo §5.1): Flags identical uncalibrated n_beta across regret & nll."""
    llc_mod = pkg_importer("llc")
    with pytest.raises(ValueError):
        llc_mod.validate_sgld_objective_calibration(
            nll_cfg={"lr": 1e-4, "n_beta": 30.0, "gamma": 50.0},
            regret_cfg={"lr": 1e-4, "n_beta": 30.0, "gamma": 50.0},
            require_separate_calibration=True,
        )


# ---------------------------------------------------------------------------
# Feature F12: SGLD calibration & stability diagnostics (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f12_detects_nbeta0_zero_gradient_trap(pkg_importer: Any) -> None:
    """F12 (spec_llc_and_repo §5.2/§6): Zero-gradient trap sets nbeta0_passed=False."""
    llc_mod = pkg_importer("llc")
    diag = llc_mod.run_llc_diagnostics(
        per_chain_llc=[2.0, 2.05, 1.98, 2.02],
        loss_traces=[[0.8, 0.50, 0.50, 0.50, 0.50] for _ in range(4)],
        nbeta0_mean_loss=0.51,
        active_mean_loss=0.50,  # separation 0.01 < threshold 0.05
        gamma_sweep_llcs={10.0: [1.0, 2.0], 50.0: [1.1, 2.1]},
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["nbeta0_passed"] is False
    assert diag["conclusive"] is False


def test_f12_non_stationary_loss_trace_forces_conclusive_false(
    pkg_importer: Any,
) -> None:
    """F12 (spec_llc_and_repo §5.2): Drifting post-burn-in trace forces conclusive=False."""
    llc_mod = pkg_importer("llc")
    drifting = [0.9, 0.5, 0.7, 0.95, 1.25, 1.6, 2.0]
    diag = llc_mod.run_llc_diagnostics(
        per_chain_llc=[2.0, 2.1, 1.9, 2.05],
        loss_traces=[drifting for _ in range(4)],
        nbeta0_mean_loss=0.95,
        active_mean_loss=0.50,
        gamma_sweep_llcs={10.0: [1.0, 2.0], 50.0: [1.1, 2.1]},
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["stationarity_passed"] is False
    assert diag["conclusive"] is False


def test_f12_unstable_gamma_sweep_forces_conclusive_false(
    pkg_importer: Any,
) -> None:
    """F12 (spec_llc_and_repo §5.2): Order reversal across gamma forces conclusive=False."""
    llc_mod = pkg_importer("llc")
    diag = llc_mod.run_llc_diagnostics(
        per_chain_llc=[2.0, 2.1, 1.9, 2.05],
        loss_traces=[[0.9, 0.50, 0.51, 0.49, 0.50] for _ in range(4)],
        nbeta0_mean_loss=0.95,
        active_mean_loss=0.50,
        gamma_sweep_llcs={10.0: [1.0, 3.0], 50.0: [3.5, 1.0]},  # rank flipped
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["gamma_sweep_consistent"] is False
    assert diag["conclusive"] is False


def test_f12_high_multichain_cv_forces_conclusive_false(
    pkg_importer: Any,
) -> None:
    """F12 (spec_proposal §3.2): High chain CV > max_chain_cv forces conclusive=False."""
    llc_mod = pkg_importer("llc")
    diag = llc_mod.run_llc_diagnostics(
        per_chain_llc=[0.2, 5.0, 0.5, 4.5],
        loss_traces=[[0.9, 0.50, 0.51, 0.49, 0.50] for _ in range(4)],
        nbeta0_mean_loss=0.95,
        active_mean_loss=0.50,
        gamma_sweep_llcs={10.0: [1.0, 2.0], 50.0: [1.1, 2.1]},
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["chain_cv"] > 0.5
    assert diag["conclusive"] is False


def test_f12_single_chain_insufficient_for_dispersion_check(
    pkg_importer: Any,
) -> None:
    """F12 (spec_llc_and_repo §5.1): num_chains=1 cannot validate multi-chain dispersion."""
    llc_mod = pkg_importer("llc")
    diag = llc_mod.run_llc_diagnostics(
        per_chain_llc=[2.0],
        loss_traces=[[0.9, 0.50, 0.50, 0.50, 0.50]],
        nbeta0_mean_loss=0.95,
        active_mean_loss=0.50,
        gamma_sweep_llcs={10.0: [1.0, 2.0], 50.0: [1.1, 2.1]},
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["conclusive"] is False


# ---------------------------------------------------------------------------
# Feature F13: H2 primary alignment evaluation & baselines (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f13_shifted_timeline_null_exceeding_observed_fails_h2_significance(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F13 (spec_proposal §4 Edge Case 8): Fails H2 significance if shifted null >= observed."""
    eval_mod = pkg_importer("eval")
    prereg, _ = _make_valid_preregistration(e2e_workspace)
    prereg["matching_window_checkpoints"] = 0

    # Causal only at step 4; LLC only at step 12 (0 exact matches, but shifted offsets hit!)
    causal_rows = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": step,
            "split": "eval",
            "component_id": "L0.H0",
            "component_type": "head",
            "metric_type": "act_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.4 if step == 4 else 0.1,
            "effect_ci_low": 0.05,
            "effect_ci_high": 0.45,
            "is_random_control": False,
            "change_detected": step == 4,
        }
        for step in (4, 8, 12, 16)
    ]
    llc_rows = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": step,
            "objective": "regret",
            "refinement": "wrLLC",
            "component_id": "L0.H0",
            "data_slice": "train",
            "llc_mean": 2.0,
            "llc_std": 0.05,
            "per_chain_llc": [2.0, 2.0, 2.0, 2.0],
            "nbeta0_passed": True,
            "stationarity_passed": True,
            "gamma_sweep_consistent": True,
            "conclusive": True,
            "change_detected": step == 12,
        }
        for step in (4, 8, 12, 16)
    ]
    h2 = eval_mod.evaluate_h2_alignment(
        causal_records=causal_rows,
        llc_records=llc_rows,
        preregistration=prereg,
        manifest_entries=[],
    )
    assert h2["matched_transitions"] == 0
    assert h2["baselines"]["shifted_timeline"]["exceeds_shifted_null"] is False


def test_f13_inconclusive_llc_excluded_from_valid_matches(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F13 (spec_proposal §3.2): Inconclusive LLC never counts as a valid H2 match."""
    eval_mod = pkg_importer("eval")
    prereg, _ = _make_valid_preregistration(e2e_workspace)
    causal_rows = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 8,
            "split": "eval",
            "component_id": "L0.H0",
            "component_type": "head",
            "metric_type": "act_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.5,
            "effect_ci_low": 0.45,
            "effect_ci_high": 0.55,
            "is_random_control": False,
            "change_detected": True,
        }
    ]
    llc_rows = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 8,
            "objective": "regret",
            "refinement": "wrLLC",
            "component_id": "L0.H0",
            "data_slice": "train",
            "llc_mean": 2.5,
            "llc_std": 1.9,
            "per_chain_llc": [0.1, 5.0, 0.2, 4.7],
            "nbeta0_passed": False,
            "stationarity_passed": False,
            "gamma_sweep_consistent": True,
            "conclusive": False,
            "change_detected": True,
        }
    ]
    h2 = eval_mod.evaluate_h2_alignment(
        causal_records=causal_rows,
        llc_records=llc_rows,
        preregistration=prereg,
        manifest_entries=[],
    )
    assert h2["matched_transitions"] == 0
    assert h2["inconclusive_llc_count"] >= 1


def test_f13_rejects_missing_reward_or_evenly_spaced_baseline(
    pkg_importer: Any,
) -> None:
    """F13 (spec_proposal §4): H2 report validator rejects missing required baselines."""
    eval_mod = pkg_importer("eval")
    with pytest.raises(ValueError):
        eval_mod.validate_h2_report(
            {
                "matched_transitions": 2,
                "missed_causal_changes": 0,
                "unmatched_llc_signals": 0,
                "method_disagreements": 0,
                "baselines": {"reward": {"matched_transitions": 1}},
            }
        )


def test_f13_empty_timeline_zero_transitions_no_division_by_zero(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F13 (spec_proposal §4): Empty timeline/zero transitions returns finite zero metrics."""
    eval_mod = pkg_importer("eval")
    prereg, _ = _make_valid_preregistration(e2e_workspace)
    h2 = eval_mod.evaluate_h2_alignment(
        causal_records=[],
        llc_records=[],
        preregistration=prereg,
        manifest_entries=[],
    )
    assert h2["matched_transitions"] == 0
    assert h2["missed_causal_changes"] == 0
    assert h2["unmatched_llc_signals"] == 0


def test_f13_weak_agreement_regime_logged_transparently(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F13 (spec_proposal §5 Edge Case 11): Weak agreement is explicitly logged, not inflated."""
    eval_mod = pkg_importer("eval")
    prereg, _ = _make_valid_preregistration(e2e_workspace)
    prereg["matching_window_checkpoints"] = 0
    causal_rows = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 4,
            "split": "eval",
            "component_id": "L0.H0",
            "component_type": "head",
            "metric_type": "act_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.5,
            "effect_ci_low": 0.4,
            "effect_ci_high": 0.6,
            "is_random_control": False,
            "change_detected": True,
        }
    ]
    llc_rows = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 20,
            "objective": "regret",
            "refinement": "wrLLC",
            "component_id": "L0.H0",
            "data_slice": "train",
            "llc_mean": 3.0,
            "llc_std": 0.05,
            "per_chain_llc": [2.95, 3.0, 3.02, 3.03],
            "nbeta0_passed": True,
            "stationarity_passed": True,
            "gamma_sweep_consistent": True,
            "conclusive": True,
            "change_detected": True,
        }
    ]
    h2 = eval_mod.evaluate_h2_alignment(
        causal_records=causal_rows,
        llc_records=llc_rows,
        preregistration=prereg,
        manifest_entries=[],
    )
    assert h2["matched_transitions"] == 0
    assert h2["missed_causal_changes"] >= 1
    assert h2["unmatched_llc_signals"] >= 1
    assert h2["weak_agreement"] is True


# ---------------------------------------------------------------------------
# Feature F14: H1 mechanistic classification (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f14_larger_ablation_alone_must_not_classify_strengthening(
    pkg_importer: Any,
) -> None:
    """F14 (spec_proposal §4 Edge Case 1): Larger ablation alone MUST NOT yield strengthening."""
    eval_mod = pkg_importer("eval")
    records = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 8,
            "split": "eval",
            "component_id": "L0.H0",
            "component_type": "head",
            "metric_type": "ablation",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.90,
            "effect_ci_low": 0.85,
            "effect_ci_high": 0.95,
            "is_random_control": False,
            "change_detected": True,
        }
    ]
    h1 = eval_mod.classify_h1_mechanisms(records)
    assert len(h1["strengthening"]) == 0
    assert len(h1["unresolved"]) == 1


def test_f14_undetected_baseline_role_must_not_conclude_absence(
    pkg_importer: Any,
) -> None:
    """F14 (spec_proposal §4 Edge Case 2): Undetected baseline role != absence of role."""
    eval_mod = pkg_importer("eval")
    records = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 4,
            "split": "eval",
            "component_id": "L0.MLP",
            "component_type": "mlp",
            "metric_type": "path_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.0,
            "effect_ci_low": 0.0,
            "effect_ci_high": 0.0,
            "is_random_control": False,
            "change_detected": False,
        },
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 8,
            "split": "eval",
            "component_id": "L0.MLP",
            "component_type": "mlp",
            "metric_type": "path_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.5,
            "effect_ci_low": 0.45,
            "effect_ci_high": 0.55,
            "is_random_control": False,
            "change_detected": True,
        },
    ]
    h1 = eval_mod.classify_h1_mechanisms(records)
    assert not any(c["component_id"] == "L0.MLP" for c in h1["strengthening"])
    assert not any(c["component_id"] == "L0.MLP" for c in h1["recruitment"])
    assert any(c["component_id"] == "L0.MLP" for c in h1["unresolved"])


def test_f14_ambiguous_transition_classified_unresolved_and_reported_separately(
    pkg_importer: Any,
) -> None:
    """F14 (spec_proposal §4 Edge Case 3): Ambiguous transition goes to unresolved."""
    eval_mod = pkg_importer("eval")
    records = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 8,
            "split": "eval",
            "component_id": "L1.H1",
            "component_type": "head",
            "metric_type": "act_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.25,
            "effect_ci_low": 0.20,
            "effect_ci_high": 0.30,
            "is_random_control": False,
            "change_detected": True,
        }
    ]
    h1 = eval_mod.classify_h1_mechanisms(records)
    assert [c["component_id"] for c in h1["unresolved"]] == ["L1.H1"]


def test_f14_missing_related_task_baseline_prevents_recruitment_claim(
    pkg_importer: Any,
) -> None:
    """F14 (spec_proposal §4): Cannot claim recruitment without established related-task role."""
    eval_mod = pkg_importer("eval")
    records = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 8,
            "split": "contrast",
            "component_id": "L1.H0",
            "component_type": "head",
            "metric_type": "path_patch",
            "replacement_type": "symmetric_contrast",
            "effect_mean": 0.45,
            "effect_ci_low": 0.40,
            "effect_ci_high": 0.50,
            "is_random_control": False,
            "change_detected": True,
        }
    ]
    h1 = eval_mod.classify_h1_mechanisms(records)
    assert len(h1["recruitment"]) == 0


def test_f14_rejects_forced_binary_classification_without_unresolved_bucket(
    pkg_importer: Any,
) -> None:
    """F14 (spec_proposal §4): H1 schema validator rejects forced binary output missing unresolved."""
    eval_mod = pkg_importer("eval")
    with pytest.raises(ValueError):
        eval_mod.validate_h1_report({"strengthening": [], "recruitment": []})


# ---------------------------------------------------------------------------
# Feature F15: H3 exploratory task-specific LLC test (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f15_empty_recruitment_or_strengthening_stratum_keeps_h2_assessable(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F15 (spec_proposal §4): Empty recruitment stratum does not break H2 or crash H3."""
    eval_mod = pkg_importer("eval")
    prereg, _ = _make_valid_preregistration(e2e_workspace)
    h1_empty_rec = {"strengthening": [{"component_id": "L0.H0"}], "recruitment": [], "unresolved": []}
    h3 = eval_mod.evaluate_h3_exploratory(
        h1_results=h1_empty_rec,
        llc_records=[],
        manifest_entries=[],
        heldout_seeds=[43, 44],
    )
    h2 = eval_mod.evaluate_h2_alignment([], [], prereg, [])
    assert h2["assessable"] is True
    assert h3["insufficient_strata"] is True


def test_f15_null_h3_separation_does_not_fail_h2(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F15 (spec_proposal §4 Edge Case 9): Null H3 separation leaves H2 fully assessable."""
    eval_mod = pkg_importer("eval")
    prereg, _ = _make_valid_preregistration(e2e_workspace)
    causal_rows = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 8,
            "split": "eval",
            "component_id": "L0.H0",
            "component_type": "head",
            "metric_type": "path_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.5,
            "effect_ci_low": 0.45,
            "effect_ci_high": 0.55,
            "is_random_control": False,
            "change_detected": True,
        }
    ]
    llc_rows = [
        {
            "run_id": f"rlvr_s{s}",
            "condition": "rlvr",
            "seed": s,
            "step": 8,
            "objective": obj,
            "refinement": "wdrLLC",
            "component_id": comp,
            "data_slice": sl,
            "llc_mean": 2.0,  # identical across recruitment & strengthening -> null H3
            "llc_std": 0.05,
            "per_chain_llc": [2.0, 2.0, 2.0, 2.0],
            "nbeta0_passed": True,
            "stationarity_passed": True,
            "gamma_sweep_consistent": True,
            "conclusive": True,
            "change_detected": True,
        }
        for s in (42, 43, 44)
        for obj in ("regret", "nll")
        for comp in ("L0.H0", "L1.MLP")
        for sl in ("train", "related")
    ]
    h2 = eval_mod.evaluate_h2_alignment(causal_rows, llc_rows, prereg, [])
    h3 = eval_mod.evaluate_h3_exploratory(
        h1_results={
            "strengthening": [{"component_id": "L0.H0"}],
            "recruitment": [{"component_id": "L1.MLP"}],
            "unresolved": [],
        },
        llc_records=llc_rows,
        manifest_entries=[],
        heldout_seeds=[43, 44],
    )
    assert h2["assessable"] is True and h2["matched_transitions"] >= 1
    assert h3["by_objective"]["regret"]["effect_size"] == 0.0


def test_f15_rejects_missing_behavioral_support_metrics(pkg_importer: Any) -> None:
    """F15 (spec_proposal §4): Rejects H3 report missing accuracy/probs/carry/no-carry."""
    eval_mod = pkg_importer("eval")
    with pytest.raises(ValueError):
        eval_mod.validate_h3_report(
            {
                "by_objective": {"regret": {}, "nll": {}},
                "behavioral_support": {"accuracy": 0.7},  # missing answer_probs, carry/no_carry
            }
        )


def test_f15_flags_same_run_reuse_instead_of_separate_runs(
    pkg_importer: Any,
) -> None:
    """F15 (spec_proposal §4): Rejects H3 reusing discovery run_ids/seeds instead of separate runs."""
    eval_mod = pkg_importer("eval")
    with pytest.raises(ValueError):
        eval_mod.evaluate_h3_exploratory(
            h1_results={
                "strengthening": [{"component_id": "L0.H0", "seed": 42}],
                "recruitment": [{"component_id": "L1.MLP", "seed": 42}],
                "unresolved": [],
            },
            llc_records=[],
            manifest_entries=[],
            discovery_seeds=[42],
            heldout_seeds=[42],
        )


def test_f15_prevents_mixed_regret_nll_conflation(pkg_importer: Any) -> None:
    """F15 (spec_proposal §3.2): Rejects H3 report conflating regret and nll into single key."""
    eval_mod = pkg_importer("eval")
    with pytest.raises(ValueError):
        eval_mod.validate_h3_report(
            {
                "by_objective": {"combined": {"effect_size": 0.5}},
                "behavioral_support": {
                    "accuracy": 0.7,
                    "answer_probabilities": 0.6,
                    "carry_accuracy": 0.55,
                    "no_carry_accuracy": 0.85,
                },
            }
        )


# ---------------------------------------------------------------------------
# Feature F16: Reproducible artifact bundle & failure logs (Boundary / Negative)
# ---------------------------------------------------------------------------


def test_f16_reproduce_all_detects_seed_mismatch_or_tampered_checkpoint_hash(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
    tmp_path: Path,
) -> None:
    """F16 (ORIGINAL_REQUEST Acceptance): reproduce_all.py rejects tampered hash or seed mismatch."""
    _, prereg_hash = _make_valid_preregistration(e2e_workspace)
    manifest_path = _seed_minimal_manifest(e2e_workspace, prereg_hash)
    manifest = read_json(manifest_path)

    causal_row = {
        "run_id": "rlvr_s42",
        "condition": "rlvr",
        "seed": 42,
        "step": 4,
        "split": "eval",
        "component_id": "L0.H0",
        "component_type": "head",
        "metric_type": "path_patch",
        "replacement_type": "mean_ablation",
        "effect_mean": 0.2,
        "effect_ci_low": 0.15,
        "effect_ci_high": 0.25,
        "is_random_control": False,
        "change_detected": False,
    }
    schema_validators.causal_record(causal_row)
    _write_jsonl(e2e_workspace["outputs"] / "causal_results.jsonl", [causal_row])

    llc_row = {
        "run_id": "rlvr_s42",
        "condition": "rlvr",
        "seed": 42,
        "step": 4,
        "objective": "regret",
        "refinement": "wdrLLC",
        "component_id": "L0.H0",
        "data_slice": "train",
        "llc_mean": 1.5,
        "llc_std": 0.05,
        "per_chain_llc": [1.45, 1.5, 1.52, 1.53],
        "nbeta0_passed": True,
        "stationarity_passed": True,
        "gamma_sweep_consistent": True,
        "conclusive": True,
        "change_detected": False,
    }
    schema_validators.llc_record(llc_row)
    _write_jsonl(e2e_workspace["outputs"] / "llc_results.jsonl", [llc_row])

    cfg = read_yaml(smoke_configs["phase0_pilot.yaml"])
    orig_seed = int(cfg.get("seed", 42))
    (e2e_workspace["results"] / "phase5_summary.json").write_text(
        json.dumps(
            {
                "h1": {"strengthening": [], "recruitment": [], "unresolved": []},
                "h2": {
                    "matched_transitions": 0,
                    "missed_causal_changes": 0,
                    "unmatched_llc_signals": 0,
                    "method_disagreements": 0,
                    "inconclusive_llc_count": 0,
                    "assessable": True,
                    "baselines": {
                        "reward": {"matched_transitions": 0},
                        "evenly_spaced": {"matched_transitions": 0},
                        "shifted_timeline": {
                            "null_mean_matches": 0.0,
                            "p_value": 1.0,
                            "exceeds_shifted_null": False,
                        },
                    },
                },
                "h3": {
                    "by_objective": {"regret": {}, "nll": {}},
                    "separate_runs_used": True,
                    "insufficient_strata": True,
                    "behavioral_support": {
                        "accuracy": 0.5,
                        "answer_probabilities": 0.5,
                        "carry_accuracy": 0.5,
                        "no_carry_accuracy": 0.5,
                    },
                },
                "rlvr_vs_sft_comparisons": {"matched_performance": {}, "matched_compute": {}},
                "provenance": {
                    "seed": orig_seed,
                    "preregistration_hash": prereg_hash,
                    "reproduction_command": "python scripts/reproduce_all.py --config configs/phase0_pilot.yaml",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (e2e_workspace["failure_cases"] / "disagreements_and_failures.json").write_text(
        json.dumps(
            {
                "method_disagreements": [],
                "missed_causal_changes": [],
                "unmatched_llc_signals": [],
                "inconclusive_llc": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Tamper prepared checkpoint contents without updating prepared_checkpoint_hash
    Path(manifest["prepared_checkpoint_path"]).write_bytes(b"TAMPERED_WEIGHTS")

    cfg["seed"] = orig_seed + 999  # seed mismatch against provenance
    bad_cfg = _write_yaml(tmp_path / "tampered_repro.yaml", cfg)
    cli_runner("reproduce_all.py", ["--config", str(bad_cfg)], expect_success=False)


def test_f16_rejects_missing_failure_cases_when_disagreements_exist(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F16 (spec_proposal §5): Rejects empty failure_cases dir when disagreements exist."""
    eval_mod = pkg_importer("eval")
    (e2e_workspace["results"] / "phase5_summary.json").write_text(
        json.dumps(
            {
                "h2": {"method_disagreements": 2, "missed_causal_changes": 1},
                "rlvr_vs_sft_comparisons": {"matched_performance": {}, "matched_compute": {}},
                "provenance": {"seed": 42, "preregistration_hash": "a" * 64},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        eval_mod.validate_artifact_bundle(
            results_dir=e2e_workspace["results"],
            failure_cases_dir=e2e_workspace["failure_cases"],
        )


def test_f16_rejects_empty_results_directory(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F16 (PROJECT.md § Code Layout): Rejects empty artifacts/results/ directory."""
    eval_mod = pkg_importer("eval")
    with pytest.raises(ValueError):
        eval_mod.validate_artifact_bundle(
            results_dir=e2e_workspace["results"],
            failure_cases_dir=e2e_workspace["failure_cases"],
        )


def test_f16_rejects_conflated_matched_perf_and_matched_compute_tables(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F16 (spec_proposal §3.1): Rejects summary merging matched-perf & matched-compute."""
    eval_mod = pkg_importer("eval")
    (e2e_workspace["results"] / "phase5_summary.json").write_text(
        json.dumps(
            {
                "h2": {"method_disagreements": 0, "missed_causal_changes": 0},
                "rlvr_vs_sft_comparisons": {"single_merged_table": {}},
                "provenance": {"seed": 42, "preregistration_hash": "a" * 64},
            }
        ),
        encoding="utf-8",
    )
    (e2e_workspace["failure_cases"] / "disagreements_and_failures.json").write_text(
        json.dumps({"method_disagreements": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        eval_mod.validate_artifact_bundle(
            results_dir=e2e_workspace["results"],
            failure_cases_dir=e2e_workspace["failure_cases"],
        )


def test_f16_rejects_missing_preregistration_hash_in_provenance(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F16 (TEST_INFRA.md): Rejects artifact bundle missing preregistration_hash in provenance."""
    eval_mod = pkg_importer("eval")
    (e2e_workspace["results"] / "phase5_summary.json").write_text(
        json.dumps(
            {
                "h2": {"method_disagreements": 0, "missed_causal_changes": 0},
                "rlvr_vs_sft_comparisons": {"matched_performance": {}, "matched_compute": {}},
                "provenance": {"seed": 42},
            }
        ),
        encoding="utf-8",
    )
    (e2e_workspace["failure_cases"] / "disagreements_and_failures.json").write_text(
        json.dumps({"method_disagreements": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        eval_mod.validate_artifact_bundle(
            results_dir=e2e_workspace["results"],
            failure_cases_dir=e2e_workspace["failure_cases"],
        )
