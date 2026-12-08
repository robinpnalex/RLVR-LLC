"""Tier 1 E2E Feature Coverage Tests (80 tests: 5 per feature across F1-F16).

Strictly opaque-box, requirement-driven happy-path tests derived from:
- ORIGINAL_REQUEST.md
- PROJECT.md
- spec_proposal.md
- spec_llc_and_repo.md
- TEST_INFRA.md

Zero ``pytest.skip``, zero ``pytest.xfail``, and zero permissive
``try/except ImportError`` or ``FileNotFoundError`` passes.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import yaml

from tests.e2e.conftest import read_json, read_records, read_yaml


# ---------------------------------------------------------------------------
# Local Opaque-Box Test Helpers
# ---------------------------------------------------------------------------


def _find_records_file(directory: Path, stem: str) -> Path:
    """Return existing ``<stem>.jsonl`` or ``<stem>.parquet`` in *directory*."""
    for ext in (".jsonl", ".parquet"):
        candidate = directory / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    raise AssertionError(
        f"Expected '{stem}.jsonl' or '{stem}.parquet' in {directory}, "
        f"found: {[p.name for p in directory.iterdir()] if directory.exists() else 'missing dir'}"
    )


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    """Serialize *payload* as YAML to *path* and return *path*."""
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write *rows* as JSONL to *path* and return *path*."""
    lines = [json.dumps(row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _parse_int_in_base(text: str, base: int) -> int:
    """Parse an integer token in numeral *base* using standard base-k digits."""
    return int(text.strip(), base)


def _has_addition_carry(a: int, b: int, base: int) -> bool:
    """Return True iff adding *a* + *b* in *base* produces at least one carry."""
    carry = 0
    while a > 0 or b > 0:
        total = (a % base) + (b % base) + carry
        if total >= base:
            return True
        carry = 0
        a //= base
        b //= base
    return False


def _extract_two_base_operands(prompt: str, base: int) -> tuple[int, int] | None:
    """Extract two base-*k* integer operands from an addition prompt."""
    import re

    for match in re.finditer(r"([0-9A-Za-z]+)\s*\+\s*([0-9A-Za-z]+)", prompt):
        left_tok, right_tok = match.group(1), match.group(2)
        try:
            return int(left_tok, base), int(right_tok, base)
        except ValueError:
            continue

    cleaned = re.sub(r"(?i)\bbase[\s\-]*\d+\b|\b\d+[\s\-]*digits?\b", " ", prompt)
    tokens = re.findall(r"[0-9A-Za-z]+", cleaned)
    parsed: list[int] = []
    for tok in tokens:
        try:
            parsed.append(int(tok, base))
        except ValueError:
            continue
    if len(parsed) >= 2:
        return parsed[-2], parsed[-1]
    return None


def _run_pilot_and_training(
    cli_runner: Any,
    smoke_configs: dict[str, Path],
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute data generation, Phase 0 pilot, and branched GRPO+SFT training."""
    data_mod = pkg_importer("data")
    data_mod.generate_dataset_splits(
        seed=42,
        base=7,
        num_digits=2,
        related_base=10,
        output_dir=e2e_workspace["data"],
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_grpo.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_sft.yaml"])])
    prereg = read_json(e2e_workspace["preregistration"])
    manifest_payload = read_json(e2e_workspace["checkpoints"] / "manifest.json")
    entries = manifest_payload.get("entries", manifest_payload.get("checkpoints", []))
    assert isinstance(entries, list) and len(entries) > 0
    return prereg, entries


def _write_planted_pipeline_state(
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
    *,
    include_inconclusive: bool = False,
    include_disagreement: bool = True,
    h3_distinct: bool = True,
) -> dict[str, Path]:
    """Create valid schema-compliant preregistration, manifest, causal, and LLC files."""
    prereg_path = e2e_workspace["preregistration"]
    prereg = {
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
    schema_validators.preregistration(prereg)
    prereg_bytes = json.dumps(prereg, sort_keys=True).encode("utf-8")
    prereg_hash = hashlib.sha256(prereg_bytes).hexdigest()
    prereg["preregistration_hash"] = prereg_hash
    prereg_path.write_text(json.dumps(prereg, indent=2), encoding="utf-8")

    ckpt_dir = e2e_workspace["checkpoints"]
    prep_ckpt = ckpt_dir / "prepared.pt"
    prep_ckpt.write_bytes(b"prepared-checkpoint-v1")
    prep_hash = hashlib.sha256(prep_ckpt.read_bytes()).hexdigest()

    manifest_entries: list[dict[str, Any]] = [
        {
            "run_id": "prep_0",
            "condition": "prepared",
            "seed": 42,
            "step": 0,
            "tokens_seen": 0,
            "eval_acc": 0.25,
            "eval_reward": 0.25,
            "checkpoint_path": str(prep_ckpt),
            "is_supplemental_near_change": False,
        }
    ]
    steps = [4, 8, 12, 16, 20]
    causal_rows: list[dict[str, Any]] = []
    llc_rows: list[dict[str, Any]] = []

    for cond in ("rlvr", "sft"):
        for seed in (42, 43, 44):
            run_id = f"{cond}_s{seed}"
            for idx, step in enumerate(steps):
                ckpt_file = ckpt_dir / f"{run_id}_step{step}.pt"
                ckpt_file.write_bytes(f"{run_id}:{step}".encode("utf-8"))
                reward_val = min(0.95, 0.30 + 0.14 * idx)
                m_entry = {
                    "run_id": run_id,
                    "condition": cond,
                    "seed": seed,
                    "step": step,
                    "tokens_seen": step * 64,
                    "eval_acc": reward_val,
                    "eval_reward": reward_val,
                    "checkpoint_path": str(ckpt_file),
                    "is_supplemental_near_change": step == 12,
                }
                schema_validators.manifest_entry(m_entry)
                manifest_entries.append(m_entry)

                # Component 1: strengthening on L0.H0 at step 8 (with eval + contrast evidence)
                c1_change = step == 8
                c1_effect = 0.45 if step >= 8 else 0.10
                for split_name in ("eval", "contrast"):
                    for mtype in ("act_patch", "path_patch", "ablation"):
                        row = {
                            "run_id": run_id,
                            "condition": cond,
                            "seed": seed,
                            "step": step,
                            "split": split_name,
                            "component_id": "L0.H0",
                            "component_type": "head",
                            "metric_type": mtype,
                            "replacement_type": "mean_ablation",
                            "effect_mean": c1_effect,
                            "effect_ci_low": c1_effect - 0.03,
                            "effect_ci_high": c1_effect + 0.03,
                            "is_random_control": False,
                            "change_detected": c1_change and split_name == "eval",
                        }
                        schema_validators.causal_record(row)
                        causal_rows.append(row)

                # Component 2: recruitment on L1.MLP at step 12 (related baseline role)
                c2_change = step == 12
                c2_effect = 0.38 if step >= 12 else 0.05
                for split_name in ("eval", "related", "contrast"):
                    rel_eff = 0.35 if split_name == "related" else c2_effect
                    row = {
                        "run_id": run_id,
                        "condition": cond,
                        "seed": seed,
                        "step": step,
                        "split": split_name,
                        "component_id": "L1.MLP",
                        "component_type": "mlp",
                        "metric_type": "path_patch",
                        "replacement_type": "symmetric_contrast",
                        "effect_mean": rel_eff,
                        "effect_ci_low": rel_eff - 0.03,
                        "effect_ci_high": rel_eff + 0.03,
                        "is_random_control": False,
                        "change_detected": c2_change and split_name == "eval",
                    }
                    schema_validators.causal_record(row)
                    causal_rows.append(row)

                # Component 3: missed causal / unresolved case on L0.H1 at step 16
                c3_change = include_disagreement and (step == 16 and seed == 42)
                c3_row = {
                    "run_id": run_id,
                    "condition": cond,
                    "seed": seed,
                    "step": step,
                    "split": "eval",
                    "component_id": "L0.H1",
                    "component_type": "head",
                    "metric_type": "ablation",
                    "replacement_type": "mean_ablation",
                    "effect_mean": 0.28 if step >= 16 else 0.06,
                    "effect_ci_low": (0.28 if step >= 16 else 0.06) - 0.02,
                    "effect_ci_high": (0.28 if step >= 16 else 0.06) + 0.02,
                    "is_random_control": False,
                    "change_detected": c3_change,
                }
                schema_validators.causal_record(c3_row)
                causal_rows.append(c3_row)

                # Random control baseline
                rand_row = {
                    "run_id": run_id,
                    "condition": cond,
                    "seed": seed,
                    "step": step,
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
                }
                schema_validators.causal_record(rand_row)
                causal_rows.append(rand_row)

                # LLC estimates for wrLLC, drLLC, wdrLLC across regret & nll
                for obj in ("regret", "nll"):
                    for comp_id, chg_step in (("L0.H0", 8), ("L1.MLP", 12)):
                        llc_val = 2.4 if step >= chg_step else 1.2
                        if h3_distinct and comp_id == "L1.MLP":
                            llc_val += 0.9
                        for slice_name in ("train", "related", "carry", "no_carry"):
                            slice_val = llc_val + (0.6 if (h3_distinct and comp_id == "L1.MLP" and slice_name == "related") else 0.0)
                            is_inc = include_inconclusive and (step == 20 and comp_id == "L0.H0")
                            l_row = {
                                "run_id": run_id,
                                "condition": cond,
                                "seed": seed,
                                "step": step,
                                "objective": obj,
                                "refinement": "wdrLLC",
                                "component_id": comp_id,
                                "data_slice": slice_name,
                                "llc_mean": slice_val,
                                "llc_std": 0.08 if not is_inc else 1.8,
                                "per_chain_llc": [
                                    slice_val - 0.05,
                                    slice_val,
                                    slice_val + 0.02,
                                    slice_val + 0.03,
                                ],
                                "nbeta0_passed": not is_inc,
                                "stationarity_passed": True,
                                "gamma_sweep_consistent": True,
                                "conclusive": not is_inc,
                                "change_detected": (step == chg_step) or (include_disagreement and step == 20 and comp_id == "L1.MLP" and seed == 42),
                            }
                            schema_validators.llc_record(l_row)
                            llc_rows.append(l_row)

    manifest_path = ckpt_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "prepared_checkpoint_path": str(prep_ckpt),
                "prepared_checkpoint_hash": prep_hash,
                "preregistration_hash": prereg_hash,
                "entries": manifest_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    causal_path = _write_jsonl(e2e_workspace["outputs"] / "causal_results.jsonl", causal_rows)
    llc_path = _write_jsonl(e2e_workspace["outputs"] / "llc_results.jsonl", llc_rows)
    return {
        "preregistration": prereg_path,
        "manifest": manifest_path,
        "causal_results": causal_path,
        "llc_results": llc_path,
    }


# ---------------------------------------------------------------------------
# Feature F1: Remote /mnt/sdb1 env & SSH orchestration
# ---------------------------------------------------------------------------


def test_f1_remote_setup_script_exports_mnt_sdb1_layout(
    scripts_dir: Path,
) -> None:
    """F1 (ORIGINAL_REQUEST R3, PROJECT.md F1): remote_setup.sh provisions /mnt/sdb1 layout."""
    script_path = scripts_dir / "remote_setup.sh"
    assert script_path.is_file(), f"Missing script: {script_path}"
    content = script_path.read_text(encoding="utf-8")

    proc = subprocess.run(
        ["bash", "-n", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"bash -n failed for remote_setup.sh: {proc.stderr}"

    for subdir in (
        "repo",
        "conda_envs",
        "conda_pkgs",
        "hf_cache",
        "checkpoints",
        "logs",
        "outputs",
    ):
        assert subdir in content, f"remote_setup.sh missing subdirectory '{subdir}'"
    assert "/mnt/sdb1/aaai_rlvr_llc" in content
    for env_var in ("CONDA_ENVS_DIRS", "CONDA_PKGS_DIRS", "HF_HOME"):
        assert env_var in content, f"remote_setup.sh missing export '{env_var}'"
    assert "~/.ssh/config" not in content or "never modify" in content.lower()


def test_f1_path_guard_accepts_valid_mnt_sdb1_paths(pkg_importer: Any) -> None:
    """F1 (ORIGINAL_REQUEST R3): Path guard accepts /mnt/sdb1/aaai_rlvr_llc paths."""
    env_mod = pkg_importer("env")
    for sub in ("repo", "conda_envs", "conda_pkgs", "hf_cache", "checkpoints", "logs", "outputs"):
        candidate = f"/mnt/sdb1/aaai_rlvr_llc/{sub}/run_seed_42"
        resolved = env_mod.validate_remote_path(candidate)
        assert str(resolved).startswith("/mnt/sdb1/aaai_rlvr_llc")


def test_f1_ssh_command_builder_uses_manas_key_without_modifying_config(
    pkg_importer: Any, tmp_path: Path
) -> None:
    """F1 (ORIGINAL_REQUEST R3): SSH command builder uses ~/.ssh/manas for manas@10.68.98.4."""
    env_mod = pkg_importer("env")
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    ssh_config = ssh_dir / "config"
    original_cfg = "Host example\n  HostName 127.0.0.1\n"
    ssh_config.write_text(original_cfg, encoding="utf-8")
    key_file = ssh_dir / "manas"
    key_file.write_text("DUMMY_KEY_MARKER", encoding="utf-8")

    cmd = env_mod.build_ssh_command(
        "nvidia-smi",
        host="manas@10.68.98.4",
        identity_file=str(key_file),
    )
    cmd_str = " ".join(cmd)
    assert "manas@10.68.98.4" in cmd_str
    assert str(key_file) in cmd_str
    assert "-i" in cmd
    assert ssh_config.read_text(encoding="utf-8") == original_cfg


def test_f1_gpu_selector_distinguishes_rtx3070_and_gtx1080(
    pkg_importer: Any,
) -> None:
    """F1 (PROJECT.md Architecture): Distinguishes RTX 3070 bf16 vs GTX 1080 sm_61."""
    env_mod = pkg_importer("env")
    rtx = env_mod.select_gpu_config("RTX 3070", requested_dtype="bf16")
    gtx = env_mod.select_gpu_config("GTX 1080", requested_dtype="fp32")
    assert rtx["dtype"] in ("bf16", "bfloat16")
    assert rtx.get("supports_bf16", True) is True
    assert gtx["dtype"] in ("fp32", "float32", "fp16", "float16")
    assert gtx.get("supports_bf16", False) is False


def test_f1_disk_headroom_check_accepts_healthy_sdb1(pkg_importer: Any) -> None:
    """F1 (ORIGINAL_REQUEST R3): Disk headroom parser accepts healthy /mnt/sdb1."""
    env_mod = pkg_importer("env")
    df_sample = (
        "Filesystem     1G-blocks  Used Available Use% Mounted on\n"
        "/dev/sda2           110G   99G        9G  92% /\n"
        "/dev/sdb1           916G  232G      684G  26% /mnt/sdb1\n"
    )
    report = env_mod.check_disk_headroom(df_sample, min_root_gb=2.0, min_sdb1_gb=50.0)
    assert report["sdb1_free_gb"] >= 680.0
    assert report["healthy"] is True


# ---------------------------------------------------------------------------
# Feature F2: Deterministic dataset & split generator
# ---------------------------------------------------------------------------


def test_f2_generate_all_required_splits_conforming_to_schema(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F2 (spec_proposal §3.1/§3.2/§4, PROJECT.md F2): Emits all 8 valid DatasetSplit splits."""
    data_mod = pkg_importer("data")
    splits = data_mod.generate_dataset_splits(
        seed=42,
        base=7,
        num_digits=2,
        related_base=10,
        output_dir=e2e_workspace["data"],
    )
    expected = {
        "train",
        "calibration",
        "discovery",
        "eval",
        "related",
        "carry",
        "no_carry",
        "contrast",
    }
    assert expected.issubset(set(splits.keys()))
    for split_name in expected:
        records = splits[split_name]
        assert len(records) > 0, f"Split '{split_name}' is empty"
        for rec in records:
            schema_validators.dataset_record(rec)
            assert rec["split"] == split_name


def test_f2_deterministic_generation_identical_seeds(
    pkg_importer: Any, tmp_path: Path
) -> None:
    """F2 (PROJECT.md F2): Identical seeds yield byte-identical dataset JSONL files."""
    data_mod = pkg_importer("data")
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    dir_b.mkdir()
    data_mod.generate_dataset_splits(seed=123, base=7, num_digits=2, output_dir=dir_a)
    data_mod.generate_dataset_splits(seed=123, base=7, num_digits=2, output_dir=dir_b)

    files_a = sorted(p.name for p in dir_a.glob("*.jsonl"))
    files_b = sorted(p.name for p in dir_b.glob("*.jsonl"))
    assert files_a and files_a == files_b
    for name in files_a:
        assert (dir_a / name).read_bytes() == (dir_b / name).read_bytes()


def test_f2_unfamiliar_base_unique_canonical_answer_verified(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F2 (spec_proposal §3.1, PROJECT.md): Unique canonical y*(x) verified == 1.0."""
    data_mod = pkg_importer("data")
    splits = data_mod.generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    for rec in splits["train"] + splits["eval"]:
        ans = rec["canonical_answer"]
        assert data_mod.verify_answer(ans, ans) == 1.0
        operands = _extract_two_base_operands(rec["prompt"], rec["base"])
        assert operands is not None, (
            f"Could not extract two base-{rec['base']} operands from prompt: {rec['prompt']!r}"
        )
        a, b = operands
        assert _parse_int_in_base(ans, rec["base"]) == a + b


def test_f2_carry_and_no_carry_splits_match_digitwise_arithmetic(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F2 (spec_proposal §3.1): carry and no_carry splits match exact base-k carry check."""
    data_mod = pkg_importer("data")
    splits = data_mod.generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    for rec in splits["carry"]:
        assert rec["has_carry"] is True
        operands = _extract_two_base_operands(rec["prompt"], rec["base"])
        assert operands is not None, (
            f"Could not extract two base-{rec['base']} operands from prompt: {rec['prompt']!r}"
        )
        assert _has_addition_carry(operands[0], operands[1], rec["base"]) is True
    for rec in splits["no_carry"]:
        assert rec["has_carry"] is False
        operands = _extract_two_base_operands(rec["prompt"], rec["base"])
        assert operands is not None, (
            f"Could not extract two base-{rec['base']} operands from prompt: {rec['prompt']!r}"
        )
        assert _has_addition_carry(operands[0], operands[1], rec["base"]) is False


def test_f2_contrast_pairs_have_corrupted_prompt_and_answer(
    pkg_importer: Any, e2e_workspace: dict[str, Path]
) -> None:
    """F2 (spec_proposal §4, PROJECT.md): Contrast pairs specify corrupted prompt & answer."""
    data_mod = pkg_importer("data")
    splits = data_mod.generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    for rec in splits["contrast"]:
        assert rec["contrast_pair_id"]
        assert rec["corrupted_prompt"] and rec["corrupted_prompt"] != rec["prompt"]
        assert rec["corrupted_answer"]
        assert data_mod.verify_answer(rec["corrupted_answer"], rec["corrupted_answer"]) == 1.0


# ---------------------------------------------------------------------------
# Feature F3: Phase 0 controlled toy transformer pilot
# ---------------------------------------------------------------------------


def test_f3_phase0_config_exists_and_pilot_runs_sft_then_rlvr(
    configs_dir: Path,
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F3 (spec_proposal §3.1, PROJECT.md F3): phase0_pilot.yaml valid & CLI executes SFT->RLVR."""
    repo_cfg = read_yaml(configs_dir / "phase0_pilot.yaml")
    assert "training" in repo_cfg and "sgld" in repo_cfg

    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    assert e2e_workspace["preregistration"].is_file()


def test_f3_pilot_emits_checkpoints_reproducibility_stability_and_cost(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F3 (spec_proposal §3.1): Emits pilot checkpoints, reproducibility, stability, & cost logs."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])

    summary_path = e2e_workspace["outputs"] / "phase0_pilot_summary.json"
    summary = read_json(summary_path)
    for key in ("intervention_reproducibility", "llc_stability", "measurement_cost"):
        assert key in summary, f"Pilot summary missing '{key}'"
    ckpts = list(e2e_workspace["checkpoints"].glob("*pilot*"))
    assert len(ckpts) >= 1, "Phase 0 pilot did not save any checkpoints"


def test_f3_pilot_evaluates_candidate_carry_components_across_checkpoints(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F3 (spec_proposal §3.1): Evaluates candidate carry components across pilot checkpoints."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    summary = read_json(e2e_workspace["outputs"] / "phase0_pilot_summary.json")
    carry_evals = summary.get("candidate_carry_components", [])
    assert isinstance(carry_evals, list) and len(carry_evals) > 0


def test_f3_pilot_supports_fallback_mode(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    tmp_path: Path,
) -> None:
    """F3 (spec_proposal §3.1): Supports fallback_mode when pretrained budget is exceeded."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cfg = read_yaml(smoke_configs["phase0_pilot.yaml"])
    cfg["training"]["fallback_mode"] = True
    fb_cfg = _write_yaml(tmp_path / "phase0_fallback.yaml", cfg)
    cli_runner("run_phase0_pilot.py", ["--config", str(fb_cfg)])
    summary = read_json(e2e_workspace["outputs"] / "phase0_pilot_summary.json")
    assert summary.get("fallback_mode") is True


def test_f3_pilot_rlvr_optimizes_verifiable_reward_for_complete_answers(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F3 (spec_proposal §3.1): RLVR optimizes reward=1 for complete canonical answers."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    summary = read_json(e2e_workspace["outputs"] / "phase0_pilot_summary.json")
    rlvr_metrics = summary.get("rlvr_metrics", {})
    mean_reward = rlvr_metrics.get("mean_reward", summary.get("final_rlvr_reward"))
    assert isinstance(mean_reward, (int, float))
    assert 0.0 <= float(mean_reward) <= 1.0


# ---------------------------------------------------------------------------
# Feature F4: Preregistered change-point & window lock
# ---------------------------------------------------------------------------


def test_f4_pilot_emits_valid_preregistration_schema(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F4 (spec_proposal §4, PROJECT.md § Interface Contracts): Emits valid preregistration.json."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    prereg = read_json(e2e_workspace["preregistration"])
    schema_validators.preregistration(prereg)


def test_f4_preregistration_independent_llc_and_causal_rules(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F4 (spec_proposal §4): Locks independent change_point_rule entries for llc & causal."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    prereg = read_json(e2e_workspace["preregistration"])
    rules = prereg["change_point_rule"]
    assert set(rules.keys()) >= {"llc", "causal"}
    assert rules["llc"]["statistic"] != rules["causal"]["statistic"]


def test_f4_preregistration_separate_nll_and_regret_sgld_calibration(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F4 (spec_llc_and_repo §5, PROJECT.md): Locks separate nll and regret sgld_calibration."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    prereg = read_json(e2e_workspace["preregistration"])
    sgld_cal = prereg["sgld_calibration"]
    for obj in ("nll", "regret"):
        assert set(sgld_cal[obj].keys()) >= {"lr", "n_beta", "gamma", "num_chains", "burnin", "draws"}
    assert "nbeta0_separation_threshold" in sgld_cal
    assert "max_chain_cv" in sgld_cal


def test_f4_preregistration_budgets_enforce_min_runs_and_component_caps(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F4 (spec_proposal §3.1, PROJECT.md): Locks budgets with >=3 runs/condition."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    prereg = read_json(e2e_workspace["preregistration"])
    budgets = prereg["budgets"]
    assert budgets["num_runs_per_condition"] >= 3
    assert budgets["checkpoint_interval_steps"] >= 1
    assert budgets["max_candidate_components"] >= 1


def test_f4_downstream_scripts_load_and_honor_locked_preregistration(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F4 (PROJECT.md): Downstream run_causal.py, run_llc.py, run_phase5_eval.py honor lock."""
    prereg, _ = _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    cli_runner("run_phase5_eval.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])

    causal_rows = read_records(_find_records_file(e2e_workspace["outputs"], "causal_results"))
    non_ctrl_comps = {
        r["component_id"]
        for r in causal_rows
        if r["metric_type"] != "eap" and not r["is_random_control"]
    }
    assert 1 <= len(non_ctrl_comps) <= prereg["budgets"]["max_candidate_components"]
    llc_rows = read_records(_find_records_file(e2e_workspace["outputs"], "llc_results"))
    expected_chains = prereg["sgld_calibration"][llc_rows[0]["objective"]]["num_chains"]
    assert len(llc_rows[0]["per_chain_llc"]) == expected_chains


# ---------------------------------------------------------------------------
# Feature F5: Pretrained task & GRPO calibration
# ---------------------------------------------------------------------------


def test_f5_calibration_checks_mixed_reward_group_viability(
    pkg_importer: Any,
) -> None:
    """F5 (spec_proposal §3.1): Calibration checks mixed-reward GRPO group viability."""
    train_mod = pkg_importer("training")
    cal = train_mod.evaluate_grpo_calibration(
        rewards_per_group=[
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ],
        min_mixed_reward_fraction=0.25,
    )
    assert math.isclose(cal["mixed_group_fraction"], 0.5)
    assert cal["needs_sft_prep"] is False
    assert 0.0 < cal["mean_reward"] < 1.0


def test_f5_pretrained_configs_target_135m_500m_tier(configs_dir: Path) -> None:
    """F5 (ORIGINAL_REQUEST R1, PROJECT.md F5): Pretrained YAMLs target 135M-500M tier."""
    grpo_cfg = read_yaml(configs_dir / "pretrained_grpo.yaml")
    sft_cfg = read_yaml(configs_dir / "pretrained_sft.yaml")
    for cfg in (grpo_cfg, sft_cfg):
        model_cfg = cfg["model"]
        name_or_tier = f"{model_cfg.get('name_or_path', '')} {model_cfg.get('tier', '')}"
        assert any(
            marker in name_or_tier
            for marker in ("135M", "360M", "500M", "0.5B", "Qwen2.5-0.5B", "SmolLM2-360M")
        ), f"Pretrained config does not reference 135M-500M model tier: {model_cfg}"


def test_f5_brief_sft_prep_triggers_when_mixed_groups_insufficient(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    tmp_path: Path,
) -> None:
    """F5 (spec_proposal §3.1): Brief SFT prep creates 'prepared' checkpoint when needed."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    cfg = read_yaml(smoke_configs["pretrained_grpo.yaml"])
    cfg["calibration"]["min_mixed_reward_fraction"] = 0.99
    cfg["calibration"]["brief_sft_prep_steps"] = 3
    grpo_cfg = _write_yaml(tmp_path / "grpo_force_prep.yaml", cfg)

    cli_runner("run_training.py", ["--config", str(grpo_cfg)])
    manifest = read_json(e2e_workspace["checkpoints"] / "manifest.json")
    entries = manifest.get("entries", manifest.get("checkpoints", []))
    conditions = {e["condition"] for e in entries}
    assert "prepared" in conditions


def test_f5_calibration_confirms_unique_format_and_room_for_improvement(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F5 (spec_proposal §3.1): Calibration verifies unique format & <100% baseline acc."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_grpo.yaml"])])
    cal_report = read_json(e2e_workspace["outputs"] / "calibration_summary.json")
    assert cal_report["unique_answer_format"] is True
    assert float(cal_report["baseline_acc"]) < 1.0


def test_f5_calibration_logs_checkpoint_and_component_budgets(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F5 (spec_proposal §3.1): Calibration logs checkpoint and component budgets."""
    pkg_importer("data").generate_dataset_splits(
        seed=42, base=7, num_digits=2, output_dir=e2e_workspace["data"]
    )
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_grpo.yaml"])])
    cal_report = read_json(e2e_workspace["outputs"] / "calibration_summary.json")
    assert cal_report["checkpoint_interval_steps"] >= 1
    assert cal_report["max_candidate_components"] >= 1


# ---------------------------------------------------------------------------
# Feature F6: Branched RLVR (GRPO) vs. SFT training
# ---------------------------------------------------------------------------


def test_f6_rlvr_and_sft_branch_from_identical_prepared_checkpoint(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F6 (spec_proposal §3.1, PROJECT.md F6): RLVR & SFT branch from same prepared ckpt."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    manifest = read_json(e2e_workspace["checkpoints"] / "manifest.json")
    entries = manifest.get("entries", manifest.get("checkpoints", []))
    prep_entries = [e for e in entries if e["condition"] == "prepared"]
    assert len(prep_entries) >= 1
    rlvr_parents = {
        e.get("parent_checkpoint_path", manifest.get("prepared_checkpoint_path"))
        for e in entries
        if e["condition"] == "rlvr"
    }
    sft_parents = {
        e.get("parent_checkpoint_path", manifest.get("prepared_checkpoint_path"))
        for e in entries
        if e["condition"] == "sft"
    }
    assert len(rlvr_parents) == 1 and rlvr_parents == sft_parents


def test_f6_training_saves_manifest_conforming_to_schema(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F6 (PROJECT.md § Interface Contracts): manifest.json entries pass schema validator."""
    _, entries = _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    for entry in entries:
        schema_validators.manifest_entry(entry)
        assert Path(entry["checkpoint_path"]).exists()


def test_f6_supports_at_least_three_seeds_per_condition(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F6 (spec_proposal §3.1): Saves >= 3 independent seeds for both rlvr and sft."""
    _, entries = _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    rlvr_seeds = {e["seed"] for e in entries if e["condition"] == "rlvr"}
    sft_seeds = {e["seed"] for e in entries if e["condition"] == "sft"}
    assert len(rlvr_seeds) >= 3
    assert len(sft_seeds) >= 3


def test_f6_saves_regular_and_supplemental_near_change_checkpoints(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F6 (spec_proposal §3.1): Saves regular and supplemental near-change checkpoints."""
    _, entries = _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    flags = {e["is_supplemental_near_change"] for e in entries if e["condition"] in ("rlvr", "sft")}
    assert False in flags
    assert True in flags


def test_f6_generates_separate_matched_performance_and_matched_compute_summaries(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F6 (spec_proposal §3.1): Reports matched-performance & matched-compute separately."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    comp = read_json(e2e_workspace["outputs"] / "training_comparison_summary.json")
    assert "matched_performance" in comp and "matched_compute" in comp
    assert comp["matched_performance"] is not comp["matched_compute"]


# ---------------------------------------------------------------------------
# Feature F7: Attribution patching screening
# ---------------------------------------------------------------------------


def test_f7_causal_config_exists_and_configures_eap_heads_and_mlps(
    configs_dir: Path,
) -> None:
    """F7 (spec_proposal §3.2, PROJECT.md F7): causal_patching.yaml configures EAP screening."""
    cfg = read_yaml(configs_dir / "causal_patching.yaml")
    screening = cfg["screening"]
    assert screening["method"] == "eap"
    assert set(screening["component_types"]) == {"head", "mlp"}


def test_f7_run_causal_emits_eap_for_heads_and_mlps(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F7 (spec_proposal §3.2): run_causal.py emits EAP records for both head and mlp."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "causal_results"))
    eap_types = {r["component_type"] for r in rows if r["metric_type"] == "eap"}
    assert eap_types == {"head", "mlp"}


def test_f7_eap_respects_max_candidate_components_budget(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F7 (PROJECT.md F4/F7): Screened candidates selected for exact patching stay within budget."""
    prereg, _ = _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "causal_results"))
    exact_comps = {
        r["component_id"]
        for r in rows
        if r["metric_type"] in ("act_patch", "path_patch", "ablation") and not r["is_random_control"]
    }
    assert 1 <= len(exact_comps) <= prereg["budgets"]["max_candidate_components"]


def test_f7_eap_records_have_finite_scores_and_valid_ci(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F7 (PROJECT.md § Interface Contracts): EAP records have finite effect_mean and ordered CI."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "causal_results"))
    eap_rows = [r for r in rows if r["metric_type"] == "eap"]
    assert len(eap_rows) > 0
    for row in eap_rows:
        schema_validators.causal_record(row)


def test_f7_eap_distinguishes_digit_and_carry_probes_on_discovery(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F7 (spec_proposal §3.2): Screening runs on discovery split & records digit/carry probes."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "causal_results"))
    eap_splits = {r["split"] for r in rows if r["metric_type"] == "eap"}
    assert "discovery" in eap_splits
    meta = read_json(e2e_workspace["outputs"] / "causal_control_summary.json")
    assert set(meta.get("screened_operations", [])) >= {"digit", "carry"}


# ---------------------------------------------------------------------------
# Feature F8: Exact activation/path patching & ablations
# ---------------------------------------------------------------------------


def test_f8_runs_act_patch_path_patch_and_ablation(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F8 (spec_proposal §3.2): Emits act_patch, path_patch, and ablation records."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "causal_results"))
    metrics = {r["metric_type"] for r in rows}
    assert {"act_patch", "path_patch", "ablation"}.issubset(metrics)


def test_f8_evaluates_on_eval_and_contrast_splits(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F8 (spec_proposal §3.2/§4): Evaluates exact interventions on eval and contrast splits."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "causal_results"))
    exact_splits = {
        r["split"]
        for r in rows
        if r["metric_type"] in ("act_patch", "path_patch", "ablation")
    }
    assert {"eval", "contrast"}.issubset(exact_splits)


def test_f8_causal_results_conform_to_schema(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F8 (PROJECT.md § Interface Contracts): All causal_results rows pass schema validation."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "causal_results"))
    for row in rows:
        schema_validators.causal_record(row)


def test_f8_detects_causal_change_points_via_preregistered_rule(
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F8 (spec_proposal §4, PROJECT.md): Detects causal change_detected using locked rule."""
    causal_mod = pkg_importer("causal")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators)
    prereg = read_json(paths["preregistration"])
    rows = read_records(paths["causal_results"])
    for row in rows:
        row["change_detected"] = False
    updated = causal_mod.detect_causal_change_points(rows, prereg["change_point_rule"]["causal"])
    assert len(updated) == len(rows)

    l0_h0_step8 = [
        r for r in updated if r["component_id"] == "L0.H0" and r["step"] == 8 and r["split"] == "eval"
    ]
    l1_mlp_step12 = [
        r for r in updated if r["component_id"] == "L1.MLP" and r["step"] == 12 and r["split"] == "eval"
    ]
    pre_step4 = [r for r in updated if r["step"] == 4]
    rand_rows = [r for r in updated if r["component_id"] == "L0.RAND"]

    assert l0_h0_step8 and any(r["change_detected"] is True for r in l0_h0_step8)
    assert l1_mlp_step12 and any(r["change_detected"] is True for r in l1_mlp_step12)
    assert pre_step4 and all(r["change_detected"] is False for r in pre_step4)
    assert rand_rows and all(r["change_detected"] is False for r in rand_rows)


def test_f8_preserves_trajectories_across_all_conditions(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F8 (spec_proposal §3.1): Preserves causal trajectories across prepared, rlvr, and sft."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "causal_results"))
    conditions = {r["condition"] for r in rows}
    assert {"prepared", "rlvr", "sft"}.issubset(conditions)


# ---------------------------------------------------------------------------
# Feature F9: Causal reliability controls (Zhang & Nanda 2024)
# ---------------------------------------------------------------------------


def test_f9_enforces_disjoint_discovery_and_eval_splits(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F9 (spec_proposal §3.2): Discovery and eval problem sets remain strictly disjoint."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    disc = read_records(_find_records_file(e2e_workspace["data"], "discovery"))
    ev = read_records(_find_records_file(e2e_workspace["data"], "eval"))
    assert {r["prompt"] for r in disc}.isdisjoint({r["prompt"] for r in ev})


def test_f9_executes_multiple_replacement_types(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F9 (spec_proposal §3.2): Executes >= 2 alternative replacement_type corruptions."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "causal_results"))
    replacements = {r["replacement_type"] for r in rows}
    assert len(replacements) >= 2


def test_f9_evaluates_random_component_controls(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F9 (spec_proposal §3.2): Evaluates is_random_control=True alongside candidates."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "causal_results"))
    assert any(r["is_random_control"] is True for r in rows)
    assert any(r["is_random_control"] is False for r in rows)


def test_f9_reports_circuit_signal_relative_to_random_control(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F9 (spec_proposal §3.2): Summarizes circuit effect vs random control distribution."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    ctrl_summary = read_json(e2e_workspace["outputs"] / "causal_control_summary.json")
    assert "random_control_mean" in ctrl_summary
    assert "candidate_vs_random_delta" in ctrl_summary


def test_f9_records_control_verification_metadata(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F9 (spec_proposal §3.2): Records Zhang & Nanda control verification metadata."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    ctrl_summary = read_json(e2e_workspace["outputs"] / "causal_control_summary.json")
    assert isinstance(ctrl_summary["disjoint_discovery_eval"], bool)
    assert ctrl_summary["disjoint_discovery_eval"] is True
    assert isinstance(ctrl_summary["reliability_passed"], bool)


# ---------------------------------------------------------------------------
# Feature F10: Localized SGLD LLC estimator (NLL & R(theta))
# ---------------------------------------------------------------------------


def test_f10_llc_config_exists_and_runs_both_regret_and_nll(
    configs_dir: Path,
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F10 (spec_proposal §3.2, PROJECT.md F10): llc_sgld.yaml valid; emits regret and nll."""
    repo_cfg = read_yaml(configs_dir / "llc_sgld.yaml")
    assert set(repo_cfg["objectives"]) == {"regret", "nll"}

    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "llc_results"))
    assert {r["objective"] for r in rows} == {"regret", "nll"}


def test_f10_expected_regret_includes_eos_and_bounded_0_1(
    pkg_importer: Any,
) -> None:
    """F10 (spec_llc_and_repo §4): R(theta)=E[1-p(y*|x)] includes EOS & lies in [0, 1]."""
    llc_mod = pkg_importer("llc")
    tok_logprobs = [-0.2, -0.3]
    eos_logprob = -0.5
    regret = llc_mod.compute_expected_regret(
        tok_logprobs, eos_logprob=eos_logprob, include_eos=True
    )
    expected = 1.0 - math.exp(sum(tok_logprobs) + eos_logprob)
    assert 0.0 <= regret <= 1.0
    assert math.isclose(regret, expected, rel_tol=1e-6)


def test_f10_sgld_uses_nbeta_directly_without_double_scaling(
    pkg_importer: Any,
) -> None:
    """F10 (spec_llc_and_repo §2.2): LLC = n_beta * (mean_loss - init_loss) directly."""
    llc_mod = pkg_importer("llc")
    val = llc_mod.compute_llc_from_losses(
        init_loss=0.5, sampled_losses=[0.6, 0.7], n_beta=30.0
    )
    assert math.isclose(val, 4.5, rel_tol=1e-6)


def test_f10_llc_results_conform_to_schema_and_chain_count(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F10 (PROJECT.md § Interface Contracts): All llc_results records pass schema validation."""
    prereg, _ = _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "llc_results"))
    for row in rows:
        schema_validators.llc_record(row)
        expected_chains = prereg["sgld_calibration"][row["objective"]]["num_chains"]
        assert len(row["per_chain_llc"]) == expected_chains


def test_f10_detects_llc_change_points_via_preregistered_rule(
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F10 (spec_proposal §4): Independently detects LLC change_detected via locked rule."""
    llc_mod = pkg_importer("llc")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators)
    prereg = read_json(paths["preregistration"])
    rows = read_records(paths["llc_results"])
    for row in rows:
        row["change_detected"] = False
    updated = llc_mod.detect_llc_change_points(rows, prereg["change_point_rule"]["llc"])
    assert len(updated) == len(rows)

    l0_h0_step8 = [r for r in updated if r["component_id"] == "L0.H0" and r["step"] == 8]
    l1_mlp_step12 = [r for r in updated if r["component_id"] == "L1.MLP" and r["step"] == 12]
    pre_step4 = [r for r in updated if r["step"] == 4]

    assert l0_h0_step8 and all(r["change_detected"] is True for r in l0_h0_step8)
    assert l1_mlp_step12 and all(r["change_detected"] is True for r in l1_mlp_step12)
    assert pre_step4 and all(r["change_detected"] is False for r in pre_step4)


# ---------------------------------------------------------------------------
# Feature F11: Component-refined & Data-refined LLC
# ---------------------------------------------------------------------------


def test_f11_supports_whole_model_llc_refinement(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F11 (spec_llc_and_repo §3): Emits whole-model LLC refinement records."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "llc_results"))
    assert any(r["refinement"] == "whole" for r in rows)


def test_f11_supports_wrllc_component_refinement(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F11 (spec_llc_and_repo §3): Emits wrLLC records with non-empty component_id."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "llc_results"))
    wr = [r for r in rows if r["refinement"] == "wrLLC"]
    assert len(wr) > 0 and all(bool(r["component_id"]) for r in wr)


def test_f11_supports_drllc_across_all_data_slices(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F11 (spec_llc_and_repo §3): Emits drLLC records across train, related, carry, no_carry."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "llc_results"))
    dr_slices = {r["data_slice"] for r in rows if r["refinement"] == "drLLC"}
    assert {"train", "related", "carry", "no_carry"}.issubset(dr_slices)


def test_f11_supports_wdrllc_joint_component_and_data_refinement(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    e2e_workspace: dict[str, Path],
) -> None:
    """F11 (spec_llc_and_repo §3): Emits wdrLLC records combining component_id and data_slice."""
    _run_pilot_and_training(cli_runner, smoke_configs, pkg_importer, e2e_workspace)
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    rows = read_records(_find_records_file(e2e_workspace["outputs"], "llc_results"))
    wdr = [r for r in rows if r["refinement"] == "wdrLLC"]
    assert len(wdr) > 0
    assert all(bool(r["component_id"]) and bool(r["data_slice"]) for r in wdr)


def test_f11_uses_separate_calibrated_hyperparams_for_regret_and_nll(
    configs_dir: Path,
) -> None:
    """F11 (spec_llc_and_repo §5.1): Config defines separate calibrated nll vs regret SGLD settings."""
    cfg = read_yaml(configs_dir / "llc_sgld.yaml")
    sgld = cfg["sgld"]
    assert "nll" in sgld and "regret" in sgld
    assert sgld["nll"] != sgld["regret"]


# ---------------------------------------------------------------------------
# Feature F12: SGLD calibration & stability diagnostics
# ---------------------------------------------------------------------------


def test_f12_executes_nbeta0_sanity_check(pkg_importer: Any) -> None:
    """F12 (spec_llc_and_repo §5.2): n_beta=0 check passes when active trace separates."""
    llc_mod = pkg_importer("llc")
    diag = llc_mod.run_llc_diagnostics(
        per_chain_llc=[2.1, 2.0, 2.2, 2.1],
        loss_traces=[[0.8, 0.52, 0.50, 0.51, 0.50] for _ in range(4)],
        nbeta0_mean_loss=0.95,
        active_mean_loss=0.50,
        gamma_sweep_llcs={10.0: [1.0, 2.0], 50.0: [1.1, 2.1], 200.0: [1.2, 2.2]},
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["nbeta0_passed"] is True


def test_f12_evaluates_loss_trace_stationarity(pkg_importer: Any) -> None:
    """F12 (spec_llc_and_repo §5.2): Stationary post-burn-in loss traces pass check."""
    llc_mod = pkg_importer("llc")
    diag = llc_mod.run_llc_diagnostics(
        per_chain_llc=[2.1, 2.0, 2.2, 2.1],
        loss_traces=[[0.9, 0.50, 0.51, 0.49, 0.50, 0.50] for _ in range(4)],
        nbeta0_mean_loss=0.95,
        active_mean_loss=0.50,
        gamma_sweep_llcs={10.0: [1.0, 2.0], 50.0: [1.1, 2.1], 200.0: [1.2, 2.2]},
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["stationarity_passed"] is True


def test_f12_executes_gamma_sweep_consistency_check(pkg_importer: Any) -> None:
    """F12 (spec_llc_and_repo §5.2): Monotonic/consistent checkpoint order across gamma passes."""
    llc_mod = pkg_importer("llc")
    diag = llc_mod.run_llc_diagnostics(
        per_chain_llc=[2.1, 2.0, 2.2, 2.1],
        loss_traces=[[0.9, 0.50, 0.51, 0.49, 0.50] for _ in range(4)],
        nbeta0_mean_loss=0.95,
        active_mean_loss=0.50,
        gamma_sweep_llcs={10.0: [1.0, 2.0, 3.0], 50.0: [1.1, 2.2, 3.1], 200.0: [1.2, 2.4, 3.3]},
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["gamma_sweep_consistent"] is True


def test_f12_computes_multichain_dispersion_vs_checkpoint_delta(
    pkg_importer: Any,
) -> None:
    """F12 (spec_proposal §3.2): Multi-chain CV stays below max_chain_cv when chains agree."""
    llc_mod = pkg_importer("llc")
    diag = llc_mod.run_llc_diagnostics(
        per_chain_llc=[2.0, 2.1, 1.95, 2.05],
        loss_traces=[[0.9, 0.50, 0.50, 0.50, 0.50] for _ in range(4)],
        nbeta0_mean_loss=0.95,
        active_mean_loss=0.50,
        gamma_sweep_llcs={10.0: [1.0, 2.0], 50.0: [1.1, 2.1]},
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["chain_cv"] < 0.1


def test_f12_sets_conclusive_true_only_when_all_diagnostics_pass(
    pkg_importer: Any,
) -> None:
    """F12 (spec_proposal §3.2): conclusive=True iff all stability diagnostics pass."""
    llc_mod = pkg_importer("llc")
    diag = llc_mod.run_llc_diagnostics(
        per_chain_llc=[2.0, 2.05, 1.98, 2.02],
        loss_traces=[[0.9, 0.50, 0.51, 0.49, 0.50] for _ in range(4)],
        nbeta0_mean_loss=0.95,
        active_mean_loss=0.50,
        gamma_sweep_llcs={10.0: [1.0, 2.0], 50.0: [1.1, 2.1], 200.0: [1.2, 2.2]},
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["nbeta0_passed"] is True
    assert diag["stationarity_passed"] is True
    assert diag["gamma_sweep_consistent"] is True
    assert diag["conclusive"] is True


# ---------------------------------------------------------------------------
# Feature F13: H2 primary alignment evaluation & baselines
# ---------------------------------------------------------------------------


def test_f13_h2_computes_full_contingency_metrics(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F13 (spec_proposal §4): Computes matched, missed causal, unmatched LLC, disagreements."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators)
    h2 = eval_mod.evaluate_h2_alignment(
        causal_records=read_records(paths["causal_results"]),
        llc_records=read_records(paths["llc_results"]),
        preregistration=read_json(paths["preregistration"]),
        manifest_entries=read_json(paths["manifest"])["entries"],
    )
    for key in (
        "matched_transitions",
        "missed_causal_changes",
        "unmatched_llc_signals",
        "method_disagreements",
    ):
        assert key in h2 and isinstance(h2[key], int) and h2[key] >= 0
    assert h2["matched_transitions"] > 0


def test_f13_h2_evaluates_reward_baseline(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F13 (spec_proposal §4): Evaluates reward-based baseline comparison."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators)
    h2 = eval_mod.evaluate_h2_alignment(
        causal_records=read_records(paths["causal_results"]),
        llc_records=read_records(paths["llc_results"]),
        preregistration=read_json(paths["preregistration"]),
        manifest_entries=read_json(paths["manifest"])["entries"],
    )
    baselines = h2["baselines"]
    assert "reward" in baselines
    assert "matched_transitions" in baselines["reward"]


def test_f13_h2_evaluates_evenly_spaced_baseline(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F13 (spec_proposal §4): Evaluates evenly_spaced inspection baseline."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators)
    h2 = eval_mod.evaluate_h2_alignment(
        causal_records=read_records(paths["causal_results"]),
        llc_records=read_records(paths["llc_results"]),
        preregistration=read_json(paths["preregistration"]),
        manifest_entries=read_json(paths["manifest"])["entries"],
    )
    baselines = h2["baselines"]
    assert "evenly_spaced" in baselines
    assert "matched_transitions" in baselines["evenly_spaced"]


def test_f13_h2_evaluates_shifted_timeline_null_baseline(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F13 (spec_proposal §4): Evaluates shifted_timeline null baseline beyond shared trends."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators)
    h2 = eval_mod.evaluate_h2_alignment(
        causal_records=read_records(paths["causal_results"]),
        llc_records=read_records(paths["llc_results"]),
        preregistration=read_json(paths["preregistration"]),
        manifest_entries=read_json(paths["manifest"])["entries"],
    )
    shifted = h2["baselines"]["shifted_timeline"]
    assert "null_mean_matches" in shifted
    assert "p_value" in shifted


def test_f13_h2_excludes_inconclusive_llc_from_valid_matches(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F13 (spec_proposal §3.2): Inconclusive LLC estimates are excluded from valid matches."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(
        e2e_workspace, schema_validators, include_inconclusive=True
    )
    llc_rows = read_records(paths["llc_results"])
    for r in llc_rows:
        if r["component_id"] == "L0.H0" and r["step"] == 8:
            r["conclusive"] = False
            r["nbeta0_passed"] = False
    h2 = eval_mod.evaluate_h2_alignment(
        causal_records=read_records(paths["causal_results"]),
        llc_records=llc_rows,
        preregistration=read_json(paths["preregistration"]),
        manifest_entries=read_json(paths["manifest"])["entries"],
    )
    assert h2["inconclusive_llc_count"] > 0
    assert h2["missed_causal_changes"] > 0


# ---------------------------------------------------------------------------
# Feature F14: H1 mechanistic classification
# ---------------------------------------------------------------------------


def test_f14_h1_classifies_strengthening_with_contrast_and_path_support(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F14 (spec_proposal §4): Classifies strengthening using path_patch & contrast evidence."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators)
    h1 = eval_mod.classify_h1_mechanisms(read_records(paths["causal_results"]))
    assert len(h1["strengthening"]) >= 1
    assert any(item["component_id"] == "L0.H0" for item in h1["strengthening"])


def test_f14_h1_classifies_recruitment_with_established_related_role(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F14 (spec_proposal §4): Classifies recruitment when component has prior related-task role."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators)
    h1 = eval_mod.classify_h1_mechanisms(read_records(paths["causal_results"]))
    assert len(h1["recruitment"]) >= 1
    assert any(item["component_id"] == "L1.MLP" for item in h1["recruitment"])


def test_f14_h1_reports_unresolved_separately(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F14 (spec_proposal §4): Reports unresolved transitions separately from binary buckets."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(
        e2e_workspace, schema_validators, include_disagreement=True
    )
    h1 = eval_mod.classify_h1_mechanisms(read_records(paths["causal_results"]))
    assert "unresolved" in h1 and isinstance(h1["unresolved"], list)
    assert any(item["component_id"] == "L0.H1" for item in h1["unresolved"])


def test_f14_h1_never_classifies_ablation_only_as_strengthening(
    pkg_importer: Any,
) -> None:
    """F14 (spec_proposal §4): Larger ablation effect alone MUST NOT classify strengthening."""
    eval_mod = pkg_importer("eval")
    ablation_only = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 4,
            "split": "eval",
            "component_id": "L0.H3",
            "component_type": "head",
            "metric_type": "ablation",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.05,
            "effect_ci_low": 0.03,
            "effect_ci_high": 0.07,
            "is_random_control": False,
            "change_detected": False,
        },
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 8,
            "split": "eval",
            "component_id": "L0.H3",
            "component_type": "head",
            "metric_type": "ablation",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.65,
            "effect_ci_low": 0.60,
            "effect_ci_high": 0.70,
            "is_random_control": False,
            "change_detected": True,
        },
    ]
    h1 = eval_mod.classify_h1_mechanisms(ablation_only)
    assert not any(c["component_id"] == "L0.H3" for c in h1["strengthening"])
    assert any(c["component_id"] == "L0.H3" for c in h1["unresolved"])


def test_f14_h1_undetected_baseline_role_not_concluded_absent(
    pkg_importer: Any,
) -> None:
    """F14 (spec_proposal §4): Undetected baseline role does not conclude absence of prior role."""
    eval_mod = pkg_importer("eval")
    records = [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 4,
            "split": "eval",
            "component_id": "L1.H2",
            "component_type": "head",
            "metric_type": "path_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.0,
            "effect_ci_low": -0.01,
            "effect_ci_high": 0.01,
            "is_random_control": False,
            "change_detected": False,
        },
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": 8,
            "split": "eval",
            "component_id": "L1.H2",
            "component_type": "head",
            "metric_type": "path_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": 0.42,
            "effect_ci_low": 0.38,
            "effect_ci_high": 0.46,
            "is_random_control": False,
            "change_detected": True,
        },
    ]
    h1 = eval_mod.classify_h1_mechanisms(records)
    assert any(c["component_id"] == "L1.H2" for c in h1["unresolved"])
    assert h1.get("assumes_absent_prior_role", False) is False


# ---------------------------------------------------------------------------
# Feature F15: H3 exploratory task-specific LLC test
# ---------------------------------------------------------------------------


def test_f15_h3_compares_task_specific_llc_on_separate_runs(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F15 (spec_proposal §4): H3 compares recruitment vs strengthening on separate runs."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators, h3_distinct=True)
    causal_discovery = [r for r in read_records(paths["causal_results"]) if r["seed"] == 42]
    h1 = eval_mod.classify_h1_mechanisms(causal_discovery)
    h3 = eval_mod.evaluate_h3_exploratory(
        h1_results=h1,
        llc_records=read_records(paths["llc_results"]),
        manifest_entries=read_json(paths["manifest"])["entries"],
        discovery_seeds=[42],
        heldout_seeds=[43, 44],
    )
    assert "regret" in h3["by_objective"] and "nll" in h3["by_objective"]
    assert h3["separate_runs_used"] is True


def test_f15_h3_includes_behavioral_support_metrics(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F15 (spec_proposal §4): Includes accuracy, answer_probabilities, and carry/no-carry."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators)
    causal_discovery = [r for r in read_records(paths["causal_results"]) if r["seed"] == 42]
    h1 = eval_mod.classify_h1_mechanisms(causal_discovery)
    h3 = eval_mod.evaluate_h3_exploratory(
        h1_results=h1,
        llc_records=read_records(paths["llc_results"]),
        manifest_entries=read_json(paths["manifest"])["entries"],
        behavioral_metrics={
            "accuracy": 0.72,
            "answer_probabilities": 0.65,
            "carry_accuracy": 0.60,
            "no_carry_accuracy": 0.84,
        },
        discovery_seeds=[42],
        heldout_seeds=[43, 44],
    )
    beh = h3["behavioral_support"]
    for key in ("accuracy", "answer_probabilities", "carry_accuracy", "no_carry_accuracy"):
        assert key in beh


def test_f15_h3_decoupled_from_h2_assessability(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F15 (spec_proposal §4): H2 remains fully assessable even if H3 shows null difference."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators, h3_distinct=False)
    causal_rows = read_records(paths["causal_results"])
    h2 = eval_mod.evaluate_h2_alignment(
        causal_records=causal_rows,
        llc_records=read_records(paths["llc_results"]),
        preregistration=read_json(paths["preregistration"]),
        manifest_entries=read_json(paths["manifest"])["entries"],
    )
    causal_discovery = [r for r in causal_rows if r["seed"] == 42]
    h1 = eval_mod.classify_h1_mechanisms(causal_discovery)
    h3 = eval_mod.evaluate_h3_exploratory(
        h1_results=h1,
        llc_records=read_records(paths["llc_results"]),
        manifest_entries=read_json(paths["manifest"])["entries"],
        discovery_seeds=[42],
        heldout_seeds=[43, 44],
    )
    assert h2["matched_transitions"] > 0
    assert h2["assessable"] is True
    assert "by_objective" in h3


def test_f15_h3_distinguishes_regret_vs_nll_trajectories(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F15 (spec_proposal §3.2/§4): Keeps regret and nll task-specific LLC trajectories separate."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators, h3_distinct=True)
    causal_discovery = [r for r in read_records(paths["causal_results"]) if r["seed"] == 42]
    h1 = eval_mod.classify_h1_mechanisms(causal_discovery)
    h3 = eval_mod.evaluate_h3_exploratory(
        h1_results=h1,
        llc_records=read_records(paths["llc_results"]),
        manifest_entries=read_json(paths["manifest"])["entries"],
        discovery_seeds=[42],
        heldout_seeds=[43, 44],
    )
    assert set(h3["by_objective"].keys()) == {"regret", "nll"}


def test_f15_h3_emits_structured_statistical_summary(
    pkg_importer: Any, e2e_workspace: dict[str, Path], schema_validators: Any
) -> None:
    """F15 (spec_proposal §4): Emits effect_size, p_value, and sample_sizes in H3 report."""
    eval_mod = pkg_importer("eval")
    paths = _write_planted_pipeline_state(e2e_workspace, schema_validators, h3_distinct=True)
    causal_discovery = [r for r in read_records(paths["causal_results"]) if r["seed"] == 42]
    h1 = eval_mod.classify_h1_mechanisms(causal_discovery)
    h3 = eval_mod.evaluate_h3_exploratory(
        h1_results=h1,
        llc_records=read_records(paths["llc_results"]),
        manifest_entries=read_json(paths["manifest"])["entries"],
        discovery_seeds=[42],
        heldout_seeds=[43, 44],
    )
    reg_stats = h3["by_objective"]["regret"]
    for key in ("effect_size", "p_value", "n_strengthening", "n_recruitment"):
        assert key in reg_stats


# ---------------------------------------------------------------------------
# Feature F16: Reproducible artifact bundle & failure logs
# ---------------------------------------------------------------------------


def test_f16_phase5_writes_results_and_failure_cases_artifacts(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F16 (spec_proposal §5, PROJECT.md F16): Phase 5 writes results/ and failure_cases/."""
    _write_planted_pipeline_state(
        e2e_workspace, schema_validators, include_inconclusive=True, include_disagreement=True
    )
    cli_runner("run_phase5_eval.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    results_files = list(e2e_workspace["results"].iterdir())
    failure_files = list(e2e_workspace["failure_cases"].iterdir())
    assert len(results_files) >= 1
    assert len(failure_files) >= 1


def test_f16_reproduce_all_deterministically_reproduces_metrics(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F16 (ORIGINAL_REQUEST Acceptance): reproduce_all.py reproduces identical Phase 5 metrics."""
    _write_planted_pipeline_state(e2e_workspace, schema_validators)
    cli_runner("run_phase5_eval.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    first = read_json(e2e_workspace["results"] / "phase5_summary.json")

    cli_runner("reproduce_all.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    second = read_json(e2e_workspace["results"] / "phase5_summary.json")
    assert first["h2"] == second["h2"]
    assert first["h1"] == second["h1"]


def test_f16_logs_disagreements_missed_unmatched_and_inconclusive(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F16 (spec_proposal §2.1/§5): failure_cases logs disagreements, missed, unmatched, inconclusive."""
    _write_planted_pipeline_state(
        e2e_workspace, schema_validators, include_inconclusive=True, include_disagreement=True
    )
    cli_runner("run_phase5_eval.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    failure_log = read_json(e2e_workspace["failure_cases"] / "disagreements_and_failures.json")
    for key in (
        "method_disagreements",
        "missed_causal_changes",
        "unmatched_llc_signals",
        "inconclusive_llc",
    ):
        assert key in failure_log


def test_f16_reports_matched_perf_and_matched_compute_separately(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F16 (spec_proposal §3.1): Final Phase 5 results keep matched-perf & matched-compute separate."""
    _write_planted_pipeline_state(e2e_workspace, schema_validators)
    cli_runner("run_phase5_eval.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    summary = read_json(e2e_workspace["results"] / "phase5_summary.json")
    comparisons = summary["rlvr_vs_sft_comparisons"]
    assert "matched_performance" in comparisons
    assert "matched_compute" in comparisons


def test_f16_bundle_documents_seed_preregistration_hash_and_repro_cmd(
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    e2e_workspace: dict[str, Path],
    schema_validators: Any,
) -> None:
    """F16 (spec_proposal §5, TEST_INFRA.md): Provenance logs seed, preregistration_hash, cmd."""
    _write_planted_pipeline_state(e2e_workspace, schema_validators)
    cli_runner("run_phase5_eval.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    summary = read_json(e2e_workspace["results"] / "phase5_summary.json")
    prov = summary["provenance"]
    assert "seed" in prov
    assert "preregistration_hash" in prov and len(prov["preregistration_hash"]) == 64
    assert "reproduction_command" in prov and "reproduce_all.py" in prov["reproduction_command"]
