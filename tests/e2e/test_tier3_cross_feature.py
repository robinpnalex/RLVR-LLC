"""Tier 3 E2E Tests: 18 pairwise cross-feature combinatorial interaction tests.

Covers all 18 feature pairs specified in ``TEST_INFRA.md § Tier 3`` using strictly
opaque-box CLI invocations, ``aaai_rlvr_llc`` public subpackage imports, and
``PROJECT.md § Interface Contracts`` schema validation.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import yaml

from tests.e2e.conftest import read_json, read_records, read_yaml


# ---------------------------------------------------------------------------
# Opaque-Box File & Bundle Inspection Helpers
# ---------------------------------------------------------------------------


def _write_yaml_clone(
    src_yaml: Path, dest_yaml: Path, mutator: Any
) -> Path:
    """Load *src_yaml*, apply *mutator(dict)*, and write to *dest_yaml*."""
    payload = copy.deepcopy(read_yaml(src_yaml))
    mutator(payload)
    dest_yaml.parent.mkdir(parents=True, exist_ok=True)
    dest_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return dest_yaml


def _write_prereg_clone(
    src_prereg: Path,
    dest_prereg: Path,
    mutator: Any,
    schema_validators: Any | None = None,
) -> Path:
    """Load *src_prereg*, apply *mutator(dict)*, validate, and write to *dest_prereg*."""
    payload = copy.deepcopy(read_json(src_prereg))
    mutator(payload)
    if schema_validators is not None:
        schema_validators.assert_preregistration_schema(payload)
    dest_prereg.parent.mkdir(parents=True, exist_ok=True)
    dest_prereg.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest_prereg


def _find_records_file(
    search_dirs: list[Path], stem: str
) -> Path:
    """Locate ``<stem>.jsonl`` or ``<stem>.parquet`` in *search_dirs*."""
    candidates: list[Path] = []
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for ext in (".jsonl", ".parquet"):
            candidate = directory / f"{stem}{ext}"
            if candidate.is_file():
                candidates.append(candidate)
    assert candidates, (
        f"Expected '{stem}.jsonl' or '{stem}.parquet' in one of "
        f"{[str(d) for d in search_dirs]}, found none"
    )
    return candidates[0]


def _load_manifest_entries(manifest_path: Path) -> list[dict[str, Any]]:
    """Load checkpoint manifest JSON (dict with entries/checkpoints or list)."""
    assert manifest_path.is_file(), f"Missing manifest file: {manifest_path}"
    assert manifest_path.stat().st_size > 0, f"Empty manifest file: {manifest_path}"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        for key in ("entries", "checkpoints", "runs", "records"):
            if isinstance(raw.get(key), list):
                entries = raw[key]
                break
        else:
            raise AssertionError(
                f"Manifest dict at {manifest_path} missing entries list: keys={sorted(raw.keys())}"
            )
    else:
        raise AssertionError(
            f"Manifest at {manifest_path} must be list or dict, got {type(raw).__name__}"
        )
    assert entries, f"Manifest at {manifest_path} contained zero entries"
    return entries


def _collect_dataset_records(data_dir: Path) -> list[dict[str, Any]]:
    """Read all dataset split records (.jsonl or .parquet) under *data_dir*."""
    assert data_dir.is_dir(), f"Missing data directory: {data_dir}"
    files = sorted(
        p
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jsonl", ".parquet"}
    )
    assert files, f"No dataset split files (.jsonl/.parquet) found in {data_dir}"
    records: list[dict[str, Any]] = []
    for path in files:
        records.extend(read_records(path))
    assert records, f"Dataset files in {data_dir} yielded zero records"
    return records


def _load_structured_bundle(directory: Path) -> dict[str, Any]:
    """Load all .json and .jsonl files in *directory* keyed by relative path."""
    assert directory.is_dir(), f"Missing directory: {directory}"
    json_files = sorted(directory.rglob("*.json"))
    jsonl_files = sorted(directory.rglob("*.jsonl"))
    assert json_files or jsonl_files, (
        f"Expected at least one .json or .jsonl file in {directory}"
    )
    bundle: dict[str, Any] = {}
    for jf in json_files:
        bundle[str(jf.relative_to(directory))] = read_json(jf)
    for jlf in jsonl_files:
        bundle[str(jlf.relative_to(directory))] = read_records(jlf)
    return bundle


def _collect_keys_and_strings(obj: Any) -> tuple[set[str], list[str]]:
    """Recursively gather all dict keys (lowercased) and string values."""
    keys: set[str] = set()
    strings: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k).lower())
            sub_k, sub_s = _collect_keys_and_strings(v)
            keys.update(sub_k)
            strings.extend(sub_s)
    elif isinstance(obj, list):
        for item in obj:
            sub_k, sub_s = _collect_keys_and_strings(item)
            keys.update(sub_k)
            strings.extend(sub_s)
    elif isinstance(obj, str):
        strings.append(obj.lower())
    return keys, strings


def _find_value_for_aliases(obj: Any, aliases: tuple[str, ...]) -> list[Any]:
    """Recursively find all values whose dict key matches any alias."""
    alias_set = {a.lower() for a in aliases}
    found: list[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in alias_set:
                found.append(v)
            found.extend(_find_value_for_aliases(v, aliases))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_find_value_for_aliases(item, aliases))
    return found


def _without_baselines(obj: Any) -> Any:
    """Return a copy of *obj* excluding baseline comparison subtrees."""
    baseline_keys = {
        "baselines",
        "baseline_comparisons",
        "null_baselines",
        "reward",
        "evenly_spaced",
        "shifted_timeline",
    }
    if isinstance(obj, dict):
        return {
            k: _without_baselines(v)
            for k, v in obj.items()
            if str(k).lower() not in baseline_keys
        }
    if isinstance(obj, list):
        return [_without_baselines(item) for item in obj]
    return obj


def _extract_count_from_value(val: Any) -> int:
    """Extract an integer count from scalar, list, or dict-wrapped metric values."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        assert math.isfinite(float(val)), f"Expected finite numeric count, got {val!r}"
        return int(val)
    if isinstance(val, list):
        return len(val)
    if isinstance(val, dict):
        for key in ("count", "n", "total", "num", "n_matched", "matched_transitions"):
            if (
                key in val
                and isinstance(val[key], (int, float))
                and not isinstance(val[key], bool)
            ):
                return int(val[key])
        for key in ("events", "items", "records", "matched_transitions"):
            if key in val and isinstance(val[key], list):
                return len(val[key])
        raise AssertionError(
            f"Dict-valued metric missing recognized count/events keys: {sorted(val.keys())}"
        )
    raise AssertionError(
        f"Unsupported metric value type {type(val).__name__}: {val!r}"
    )


def _run_phase0_and_training(
    cli_runner: Any,
    smoke_configs: dict[str, Path],
) -> None:
    """Execute Phase 0 pilot followed by branched GRPO and SFT smoke training."""
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_grpo.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_sft.yaml"])])


def _run_phase5(
    cli_runner: Any,
    e2e_workspace: dict[str, Path],
    outputs_dir: Path | None = None,
    results_dir: Path | None = None,
    failure_cases_dir: Path | None = None,
    seed: int = 42,
    preregistration_path: Path | None = None,
) -> None:
    """Execute ``run_phase5_eval.py`` against workspace paths."""
    cli_runner(
        "run_phase5_eval.py",
        [
            "--preregistration",
            str(
                preregistration_path
                if preregistration_path is not None
                else e2e_workspace["preregistration"]
            ),
            "--manifest",
            str(e2e_workspace["checkpoints"] / "manifest.json"),
            "--outputs-dir",
            str(outputs_dir if outputs_dir is not None else e2e_workspace["outputs"]),
            "--results-dir",
            str(results_dir if results_dir is not None else e2e_workspace["results"]),
            "--failure-cases-dir",
            str(
                failure_cases_dir
                if failure_cases_dir is not None
                else e2e_workspace["failure_cases"]
            ),
            "--seed",
            str(seed),
        ],
    )


# ---------------------------------------------------------------------------
# Tier 3: 18 Pairwise Cross-Feature Combinatorial Tests
# ---------------------------------------------------------------------------


def test_f1_x_f6_remote_manifest_and_vram_guard_during_branched_training(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    schema_validators: Any,
    scripts_dir: Path,
) -> None:
    """F1 x F6: Remote /mnt/sdb1 layout + env/VRAM guards with branched training."""
    env_mod = pkg_importer("env")
    assert env_mod is not None

    remote_setup = scripts_dir / "remote_setup.sh"
    assert remote_setup.is_file(), f"Missing {remote_setup}"
    setup_text = remote_setup.read_text(encoding="utf-8")
    for required_token in (
        "/mnt/sdb1/aaai_rlvr_llc",
        "CONDA_ENVS_DIRS",
        "CONDA_PKGS_DIRS",
        "HF_HOME",
        "checkpoints",
    ):
        assert required_token in setup_text, (
            f"remote_setup.sh missing required /mnt/sdb1 layout token '{required_token}'"
        )

    ssh_cfg = Path.home() / ".ssh" / "config"
    ssh_cfg_before = ssh_cfg.read_bytes() if ssh_cfg.is_file() else None

    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_grpo.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_sft.yaml"])])

    manifest_path = e2e_workspace["checkpoints"] / "manifest.json"
    entries = _load_manifest_entries(manifest_path)
    for entry in entries:
        schema_validators.assert_manifest_entry(entry)
        ckpt_path = Path(entry["checkpoint_path"])
        resolved = (
            ckpt_path.resolve()
            if ckpt_path.is_absolute()
            else (e2e_workspace["checkpoints"] / ckpt_path).resolve()
        )
        assert resolved.is_relative_to(e2e_workspace["remote_root"].resolve()), (
            f"Checkpoint leaked outside remote_root (/mnt/sdb1 mock): {resolved}"
        )
        assert resolved.exists(), f"Manifest checkpoint path missing on disk: {resolved}"

    ssh_cfg_after = ssh_cfg.read_bytes() if ssh_cfg.is_file() else None
    assert ssh_cfg_before == ssh_cfg_after, "Local ~/.ssh/config must never be modified"


def test_f2_x_f3_toy_algebraic_and_arithmetic_splits_feed_phase0_pilot(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    pkg_importer: Any,
    schema_validators: Any,
) -> None:
    """F2 x F3: Deterministic toy algebraic & arithmetic splits feed Phase 0 pilot."""
    data_mod = pkg_importer("data")
    assert hasattr(data_mod, "verify_answer"), (
        "aaai_rlvr_llc.data must expose verify_answer(generated_text, canonical_answer)"
    )

    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])

    records = _collect_dataset_records(e2e_workspace["data"])
    seen_splits: set[str] = set()
    for rec in records:
        schema_validators.assert_dataset_record(rec)
        seen_splits.add(rec["split"])
        canonical = rec["canonical_answer"]
        assert data_mod.verify_answer(canonical, canonical) == 1.0
        assert data_mod.verify_answer(f"{canonical} extra_garbage", canonical) == 0.0

    for expected_split in ("train", "calibration", "discovery", "eval", "related", "contrast"):
        assert expected_split in seen_splits, (
            f"Phase 0 data pipeline did not produce '{expected_split}' split; got {sorted(seen_splits)}"
        )

    assert e2e_workspace["preregistration"].is_file(), (
        "Phase 0 pilot did not emit preregistration.json"
    )
    pilot_artifacts = list(e2e_workspace["outputs"].rglob("*")) + list(
        e2e_workspace["logs"].rglob("*")
    )
    assert any(p.is_file() for p in pilot_artifacts), (
        "Phase 0 pilot produced no checkpoint/stability/cost output files"
    )


def test_f2_x_f5_calibration_split_determines_grpo_viability_and_sft_prep(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
    tmp_path: Path,
) -> None:
    """F2 x F5: Disjoint calibration split determines GRPO mixed-reward viability & SFT prep."""
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])

    strict_grpo_cfg = _write_yaml_clone(
        smoke_configs["pretrained_grpo.yaml"],
        tmp_path / "strict_calibration_grpo.yaml",
        lambda cfg: cfg["calibration"].__setitem__("min_mixed_reward_fraction", 0.99),
    )
    cli_runner("run_training.py", ["--config", str(strict_grpo_cfg)])

    records = _collect_dataset_records(e2e_workspace["data"])
    cal_ids = {r["id"] for r in records if r["split"] == "calibration"}
    train_ids = {r["id"] for r in records if r["split"] == "train"}
    eval_ids = {r["id"] for r in records if r["split"] == "eval"}
    assert cal_ids, "Expected non-empty calibration split"
    assert cal_ids.isdisjoint(train_ids), "calibration split must be disjoint from train"
    assert cal_ids.isdisjoint(eval_ids), "calibration split must be disjoint from eval"

    entries = _load_manifest_entries(e2e_workspace["checkpoints"] / "manifest.json")
    for entry in entries:
        schema_validators.assert_manifest_entry(entry)
    conditions = {entry["condition"] for entry in entries}
    assert "prepared" in conditions, (
        f"High mixed-reward threshold should trigger brief SFT prep producing 'prepared' checkpoint; got {conditions}"
    )
    assert "rlvr" in conditions, f"Expected 'rlvr' branched checkpoints; got {conditions}"


def test_f3_x_f4_phase0_stability_locks_preregistration_rules_and_window(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
) -> None:
    """F3 x F4: Phase 0 pilot calibration locks preregistration.json rules, window, & budgets."""
    pilot_cfg = read_yaml(smoke_configs["phase0_pilot.yaml"])
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])

    prereg = read_json(e2e_workspace["preregistration"])
    schema_validators.assert_preregistration_schema(prereg)

    assert prereg["matching_window_checkpoints"] == pilot_cfg["preregistration"]["matching_window_checkpoints"]
    assert prereg["budgets"]["num_runs_per_condition"] >= 3
    assert prereg["budgets"]["max_candidate_components"] == pilot_cfg["preregistration"]["max_candidate_components"]
    assert prereg["change_point_rule"]["llc"]["method"] == pilot_cfg["preregistration"]["change_point_rule"]["llc"]["method"]
    assert prereg["change_point_rule"]["causal"]["method"] == pilot_cfg["preregistration"]["change_point_rule"]["causal"]["method"]
    assert prereg["sgld_calibration"]["nll"]["n_beta"] > 0
    assert prereg["sgld_calibration"]["regret"]["n_beta"] > 0


def test_f4_x_f8_locked_causal_changepoint_rule_applied_to_exact_patching(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
    tmp_path: Path,
) -> None:
    """F4 x F8: Locked preregistration change_point_rule['causal'] drives exact patching change_detected."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])

    causal_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "causal_results",
    )
    causal_records = read_records(causal_file)
    for rec in causal_records:
        schema_validators.assert_causal_record(rec)

    exact_records = [
        r for r in causal_records if r["metric_type"] in {"act_patch", "path_patch", "ablation"}
    ]
    assert exact_records, "Expected exact intervention records (act_patch/path_patch/ablation)"

    # Counterfactual 1 (strict): unreachable causal threshold & min_delta suppresses all flags
    # (Contract: run_causal.py writes causal_results to paths.outputs_dir)
    strict_prereg_path = _write_prereg_clone(
        e2e_workspace["preregistration"],
        tmp_path / "strict_prereg_causal.json",
        lambda prereg: prereg["change_point_rule"]["causal"].update(
            {
                "threshold": 1.0e9,
                "min_delta": 1.0e9,
                "persistence_steps": 9999,
            }
        ),
        schema_validators=schema_validators,
    )

    strict_outputs = tmp_path / "strict_causal_outputs"
    strict_outputs.mkdir(parents=True, exist_ok=True)
    strict_causal_cfg = _write_yaml_clone(
        smoke_configs["causal_patching.yaml"],
        tmp_path / "strict_causal.yaml",
        lambda cfg: cfg["paths"].update(
            {
                "preregistration_path": str(strict_prereg_path),
                "outputs_dir": str(strict_outputs),
            }
        ),
    )
    cli_runner("run_causal.py", ["--config", str(strict_causal_cfg)])

    strict_file = _find_records_file([strict_outputs], "causal_results")
    strict_records = read_records(strict_file)
    for rec in strict_records:
        schema_validators.assert_causal_record(rec)
    assert not any(r["change_detected"] for r in strict_records), (
        "Locked preregistration change_point_rule['causal'] with unreachable threshold "
        "must suppress all causal change_detected flags"
    )

    # Counterfactual 2 (permissive): threshold=0.0, min_delta=0.0, persistence_steps=1 must
    # detect >= 1 change on non-zero-delta trajectories (defeats hardcoded-False facades)
    perm_prereg_path = _write_prereg_clone(
        e2e_workspace["preregistration"],
        tmp_path / "perm_prereg_causal.json",
        lambda prereg: prereg["change_point_rule"]["causal"].update(
            {
                "threshold": 0.0,
                "min_delta": 0.0,
                "persistence_steps": 1,
            }
        ),
        schema_validators=schema_validators,
    )
    perm_outputs = tmp_path / "perm_causal_outputs"
    perm_outputs.mkdir(parents=True, exist_ok=True)
    perm_causal_cfg = _write_yaml_clone(
        smoke_configs["causal_patching.yaml"],
        tmp_path / "perm_causal.yaml",
        lambda cfg: cfg["paths"].update(
            {
                "preregistration_path": str(perm_prereg_path),
                "outputs_dir": str(perm_outputs),
            }
        ),
    )
    cli_runner("run_causal.py", ["--config", str(perm_causal_cfg)])

    perm_file = _find_records_file([perm_outputs], "causal_results")
    perm_records = read_records(perm_file)
    for rec in perm_records:
        schema_validators.assert_causal_record(rec)
    by_series: dict[tuple[str, str, str, str], list[float]] = {}
    for rec in perm_records:
        key = (rec["run_id"], rec["split"], rec["component_id"], rec["metric_type"])
        by_series.setdefault(key, []).append(float(rec["effect_mean"]))
    assert any(
        len(vals) >= 2 and (max(vals) - min(vals)) > 0.0
        for vals in by_series.values()
    ), "Expected at least one causal trajectory with non-zero delta across checkpoints"
    assert any(r["change_detected"] for r in perm_records), (
        "Permissive preregistration change_point_rule['causal'] (threshold=0, min_delta=0, "
        "persistence_steps=1) must detect >= 1 causal change on non-zero-delta trajectories"
    )


def test_f4_x_f10_locked_llc_changepoint_rule_applied_to_regret_and_nll(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
    tmp_path: Path,
) -> None:
    """F4 x F10: Locked preregistration change_point_rule['llc'] governs R(theta) & NLL change_detected."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])

    llc_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "llc_results",
    )
    llc_records = read_records(llc_file)
    for rec in llc_records:
        schema_validators.assert_llc_record(rec)
    objectives = {r["objective"] for r in llc_records}
    assert objectives == {"regret", "nll"}, f"Expected both regret and nll, got {objectives}"

    # Counterfactual 1 (strict): unreachable LLC threshold in preregistration suppresses flags
    # (Contract: run_llc.py writes llc_results to paths.outputs_dir)
    strict_prereg_path = _write_prereg_clone(
        e2e_workspace["preregistration"],
        tmp_path / "strict_prereg_llc.json",
        lambda prereg: prereg["change_point_rule"]["llc"].update(
            {
                "threshold": 1.0e9,
                "min_delta": 1.0e9,
                "persistence_steps": 9999,
            }
        ),
        schema_validators=schema_validators,
    )

    strict_outputs = tmp_path / "strict_llc_outputs"
    strict_outputs.mkdir(parents=True, exist_ok=True)
    strict_llc_cfg = _write_yaml_clone(
        smoke_configs["llc_sgld.yaml"],
        tmp_path / "strict_llc.yaml",
        lambda cfg: cfg["paths"].update(
            {
                "preregistration_path": str(strict_prereg_path),
                "outputs_dir": str(strict_outputs),
            }
        ),
    )
    cli_runner("run_llc.py", ["--config", str(strict_llc_cfg)])

    strict_file = _find_records_file([strict_outputs], "llc_results")
    strict_records = read_records(strict_file)
    for rec in strict_records:
        schema_validators.assert_llc_record(rec)
    assert not any(r["change_detected"] for r in strict_records), (
        "Locked preregistration change_point_rule['llc'] with unreachable threshold "
        "must suppress all LLC change_detected flags"
    )

    # Counterfactual 2 (permissive): threshold=0.0, min_delta=0.0, persistence_steps=1 must
    # detect >= 1 change on non-zero-delta LLC trajectories
    perm_prereg_path = _write_prereg_clone(
        e2e_workspace["preregistration"],
        tmp_path / "perm_prereg_llc.json",
        lambda prereg: prereg["change_point_rule"]["llc"].update(
            {
                "threshold": 0.0,
                "min_delta": 0.0,
                "persistence_steps": 1,
            }
        ),
        schema_validators=schema_validators,
    )
    perm_outputs = tmp_path / "perm_llc_outputs"
    perm_outputs.mkdir(parents=True, exist_ok=True)
    perm_llc_cfg = _write_yaml_clone(
        smoke_configs["llc_sgld.yaml"],
        tmp_path / "perm_llc.yaml",
        lambda cfg: cfg["paths"].update(
            {
                "preregistration_path": str(perm_prereg_path),
                "outputs_dir": str(perm_outputs),
            }
        ),
    )
    cli_runner("run_llc.py", ["--config", str(perm_llc_cfg)])

    perm_file = _find_records_file([perm_outputs], "llc_results")
    perm_records = read_records(perm_file)
    for rec in perm_records:
        schema_validators.assert_llc_record(rec)
    by_series: dict[tuple[str, str, str, str, str], list[float]] = {}
    for rec in perm_records:
        key = (
            rec["run_id"],
            rec["objective"],
            rec["refinement"],
            str(rec["component_id"]),
            rec["data_slice"],
        )
        by_series.setdefault(key, []).append(float(rec["llc_mean"]))
    assert any(
        len(vals) >= 2 and (max(vals) - min(vals)) > 0.0
        for vals in by_series.values()
    ), "Expected at least one LLC trajectory with non-zero delta across checkpoints"
    assert any(r["change_detected"] for r in perm_records), (
        "Permissive preregistration change_point_rule['llc'] (threshold=0, min_delta=0, "
        "persistence_steps=1) must detect >= 1 LLC change on non-zero-delta trajectories"
    )


def test_f5_x_f6_prepared_checkpoint_branched_identically_into_grpo_and_sft(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
) -> None:
    """F5 x F6: Shared prepared checkpoint branches identically into >=3 seeds GRPO & SFT."""
    _run_phase0_and_training(cli_runner, smoke_configs)

    entries = _load_manifest_entries(e2e_workspace["checkpoints"] / "manifest.json")
    for entry in entries:
        schema_validators.assert_manifest_entry(entry)

    prepared = [e for e in entries if e["condition"] == "prepared"]
    rlvr = [e for e in entries if e["condition"] == "rlvr"]
    sft = [e for e in entries if e["condition"] == "sft"]

    assert prepared, "Expected at least one 'prepared' checkpoint in manifest"
    assert len({e["seed"] for e in rlvr}) >= 3, "Expected >= 3 RLVR seeds"
    assert len({e["seed"] for e in sft}) >= 3, "Expected >= 3 SFT seeds"

    # If a single prepared checkpoint exists, both branches descend from it;
    # if step=0 entries exist per branch, their eval metrics must match prepared.
    prepared_acc = prepared[0]["eval_acc"]
    prepared_reward = prepared[0]["eval_reward"]
    assert len({e["checkpoint_path"] for e in prepared}) == 1, (
        f"RLVR and SFT must share one identical prepared checkpoint, found {prepared}"
    )
    for branch_entries in (rlvr, sft):
        step0 = [e for e in branch_entries if e["step"] == 0]
        for entry in step0:
            assert math.isclose(entry["eval_acc"], prepared_acc, rel_tol=1e-6, abs_tol=1e-6)
            assert math.isclose(entry["eval_reward"], prepared_reward, rel_tol=1e-6, abs_tol=1e-6)


def test_f6_x_f7_branched_checkpoints_screened_by_eap_across_regular_and_supplemental(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
) -> None:
    """F6 x F7: Branched RLVR/SFT checkpoints (regular + supplemental) screened by EAP."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])

    manifest_entries = _load_manifest_entries(e2e_workspace["checkpoints"] / "manifest.json")
    supplemental = [e for e in manifest_entries if e["is_supplemental_near_change"]]
    regular = [e for e in manifest_entries if not e["is_supplemental_near_change"]]
    assert regular, "Expected regular-cadence checkpoints in manifest"
    assert supplemental, "Expected supplemental dense near-change checkpoints in manifest"

    prereg = read_json(e2e_workspace["preregistration"])
    max_candidates = prereg["budgets"]["max_candidate_components"]

    causal_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "causal_results",
    )
    causal_records = read_records(causal_file)
    for rec in causal_records:
        schema_validators.assert_causal_record(rec)

    eap_records = [r for r in causal_records if r["metric_type"] == "eap"]
    assert eap_records, "Expected EAP screening records"
    assert {"head", "mlp"}.issubset({r["component_type"] for r in eap_records}), (
        "EAP screening must cover both attention heads and MLPs"
    )
    assert {"rlvr", "sft"}.issubset({r["condition"] for r in eap_records}), (
        "EAP screening must cover both rlvr and sft branches"
    )
    supplemental_steps = {(e["run_id"], e["step"]) for e in supplemental}
    screened_steps = {(r["run_id"], r["step"]) for r in eap_records}
    assert supplemental_steps & screened_steps, (
        "EAP screening must include supplemental near-change checkpoints"
    )

    # Exact candidate budget check per (run_id, step)
    non_ctrl_exact = [
        r
        for r in causal_records
        if r["metric_type"] != "eap" and not r["is_random_control"]
    ]
    by_ckpt: dict[tuple[str, int], set[str]] = {}
    for r in non_ctrl_exact:
        by_ckpt.setdefault((r["run_id"], r["step"]), set()).add(r["component_id"])
    for key, comps in by_ckpt.items():
        assert len(comps) <= max_candidates, (
            f"Checkpoint {key} exceeded preregistered max_candidate_components={max_candidates}: {comps}"
        )


def test_f7_x_f8_eap_candidates_filtered_into_exact_patching_and_ablations(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
) -> None:
    """F7 x F8: EAP candidates are filtered into exact act_patch, path_patch, & ablation."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])

    causal_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "causal_results",
    )
    causal_records = read_records(causal_file)
    for rec in causal_records:
        schema_validators.assert_causal_record(rec)

    eap_components = {
        r["component_id"]
        for r in causal_records
        if r["metric_type"] == "eap" and not r["is_random_control"]
    }
    exact_records = [
        r
        for r in causal_records
        if r["metric_type"] in {"act_patch", "path_patch", "ablation"}
        and not r["is_random_control"]
    ]
    assert eap_components, "Expected screened EAP candidate components"
    assert exact_records, "Expected exact intervention records"
    assert {"act_patch", "path_patch", "ablation"}.issubset(
        {r["metric_type"] for r in exact_records}
    )
    exact_components = {r["component_id"] for r in exact_records}
    assert exact_components.issubset(eap_components), (
        f"Exact intervention components {exact_components} must come from EAP candidates {eap_components}"
    )


def test_f8_x_f9_exact_patching_validated_under_reliability_controls(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
) -> None:
    """F8 x F9: Exact patching validated under disjoint splits, alt replacements, & random controls."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])

    data_records = _collect_dataset_records(e2e_workspace["data"])
    discovery_ids = {r["id"] for r in data_records if r["split"] == "discovery"}
    eval_ids = {r["id"] for r in data_records if r["split"] == "eval"}
    assert discovery_ids and eval_ids
    assert discovery_ids.isdisjoint(eval_ids), (
        "Zhang & Nanda control requires disjoint discovery and eval problem splits"
    )

    causal_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "causal_results",
    )
    causal_records = read_records(causal_file)
    for rec in causal_records:
        schema_validators.assert_causal_record(rec)

    eap_splits = {r["split"] for r in causal_records if r["metric_type"] == "eap"}
    exact_records = [
        r for r in causal_records if r["metric_type"] in {"act_patch", "path_patch", "ablation"}
    ]
    assert "discovery" in eap_splits, f"EAP screening must use discovery split; got {eap_splits}"
    assert "eval" in {r["split"] for r in exact_records}, "Exact patching must run on eval split"
    assert "discovery" not in {r["split"] for r in exact_records}, (
        "Exact patching must NOT evaluate on discovery split"
    )

    replacement_types = {r["replacement_type"] for r in exact_records}
    assert len(replacement_types) >= 2, (
        f"Reliability controls require >= 2 replacement_types, got {replacement_types}"
    )
    random_ctrls = [r for r in exact_records if r["is_random_control"]]
    candidates = [r for r in exact_records if not r["is_random_control"]]
    assert random_ctrls, "Expected random-component control records (is_random_control=True)"
    assert candidates, "Expected candidate-component records (is_random_control=False)"


def test_f8_x_f14_interventions_contrasts_and_related_roles_drive_h1_classification(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
) -> None:
    """F8 x F14: Path/component interventions + contrasts + related roles -> H1 classification."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    _run_phase5(cli_runner, e2e_workspace)

    causal_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "causal_results",
    )
    causal_records = read_records(causal_file)
    for rec in causal_records:
        schema_validators.assert_causal_record(rec)
    causal_splits = {r["split"] for r in causal_records}
    assert {"eval", "contrast", "related"}.issubset(causal_splits), (
        f"H1 classification requires eval, contrast, and related splits in causal_results; got {causal_splits}"
    )

    results_bundle = _load_structured_bundle(e2e_workspace["results"])
    keys, strings = _collect_keys_and_strings(results_bundle)
    for category in ("strengthening", "recruitment", "unresolved"):
        assert category in keys or any(category in s for s in strings), (
            f"Phase 5 H1 results must explicitly report '{category}' bucket"
        )
    # Check that unresolved cases are stored/reported separately rather than collapsed
    unresolved_vals = _find_value_for_aliases(
        results_bundle, ("unresolved", "unresolved_cases", "unresolved_count")
    )
    assert unresolved_vals, "Phase 5 H1 results must expose dedicated unresolved field"


def test_f10_x_f11_regret_vs_nll_compared_under_wrllc_drllc_wdrllc(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
) -> None:
    """F10 x F11: R(theta) vs NLL compared across whole, wrLLC, drLLC, and wdrLLC."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])

    llc_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "llc_results",
    )
    llc_records = read_records(llc_file)
    for rec in llc_records:
        schema_validators.assert_llc_record(rec)

    pairs_seen = {(r["objective"], r["refinement"]) for r in llc_records}
    for obj in ("regret", "nll"):
        for ref in ("whole", "wrLLC", "drLLC", "wdrLLC"):
            assert (obj, ref) in pairs_seen, (
                f"Missing ({obj}, {ref}) combination in llc_results; saw {sorted(pairs_seen)}"
            )

    regret_whole = [
        r["llc_mean"]
        for r in llc_records
        if r["objective"] == "regret" and r["refinement"] == "whole"
    ]
    nll_whole = [
        r["llc_mean"]
        for r in llc_records
        if r["objective"] == "nll" and r["refinement"] == "whole"
    ]
    assert regret_whole and nll_whole
    assert not all(
        math.isclose(rw, nw, rel_tol=1e-9, abs_tol=1e-9)
        for rw, nw in zip(regret_whole, nll_whole)
    ), "R(theta) and NLL LLC trajectories must not be identically stubbed"


def test_f10_x_f12_regret_vanishing_gradient_flagged_by_nbeta0_and_chain_cv(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
    tmp_path: Path,
) -> None:
    """F10 x F12: R(theta) vanishing-gradient regime flagged by nbeta0/CV -> conclusive=False."""
    _run_phase0_and_training(cli_runner, smoke_configs)

    trap_prereg_path = _write_prereg_clone(
        e2e_workspace["preregistration"],
        tmp_path / "trap_prereg.json",
        lambda prereg: (
            prereg["sgld_calibration"]["regret"].__setitem__("n_beta", 1.0e-7),
            prereg["sgld_calibration"].__setitem__("nbeta0_separation_threshold", 0.5),
            prereg["sgld_calibration"].__setitem__("max_chain_cv", 1.0e-4),
        ),
        schema_validators=schema_validators,
    )

    trap_outputs = tmp_path / "trap_llc_outputs"
    trap_outputs.mkdir(parents=True, exist_ok=True)
    trap_cfg = _write_yaml_clone(
        smoke_configs["llc_sgld.yaml"],
        tmp_path / "trap_llc.yaml",
        lambda cfg: (
            cfg["paths"].__setitem__("preregistration_path", str(trap_prereg_path)),
            cfg["paths"].__setitem__("outputs_dir", str(trap_outputs)),
            cfg["sgld"]["regret"].__setitem__("n_beta", 1.0e-7),
            cfg["sgld"].__setitem__("nbeta0_separation_threshold", 0.5),
            cfg["sgld"].__setitem__("max_chain_cv", 1.0e-4),
        ),
    )
    cli_runner("run_llc.py", ["--config", str(trap_cfg)])

    llc_file = _find_records_file([trap_outputs], "llc_results")
    llc_records = read_records(llc_file)
    for rec in llc_records:
        schema_validators.assert_llc_record(rec)

    regret_recs = [r for r in llc_records if r["objective"] == "regret"]
    assert regret_recs, "Expected regret LLC records"
    flagged = [r for r in regret_recs if not r["conclusive"]]
    assert flagged, (
        "Vanishing-gradient regret regime (tiny n_beta + strict separation/CV) "
        "must flag conclusive=False"
    )
    assert any(not r["nbeta0_passed"] for r in flagged), (
        "Expected nbeta0_passed=False in vanishing-gradient regret regime"
    )


def test_f11_x_f15_task_specific_drllc_wdrllc_across_slices_feeds_h3(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
) -> None:
    """F11 x F15: Task-specific drLLC/wdrLLC across train/related/carry/no_carry feeds H3."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    _run_phase5(cli_runner, e2e_workspace)

    llc_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "llc_results",
    )
    llc_records = read_records(llc_file)
    for rec in llc_records:
        schema_validators.assert_llc_record(rec)

    data_slices = {
        r["data_slice"]
        for r in llc_records
        if r["refinement"] in {"drLLC", "wdrLLC"}
    }
    assert {"train", "related", "carry", "no_carry"}.issubset(data_slices), (
        f"Expected train/related/carry/no_carry slices for drLLC/wdrLLC; got {data_slices}"
    )

    results_bundle = _load_structured_bundle(e2e_workspace["results"])
    keys, strings = _collect_keys_and_strings(results_bundle)
    assert "h3" in keys or any("h3" in s for s in strings), "Phase 5 results missing H3 summary"
    for term in ("regret", "nll", "carry", "no_carry"):
        assert term in keys or any(term in s for s in strings), (
            f"H3 results must include '{term}' breakdown"
        )


def test_f12_x_f13_inconclusive_llc_excluded_or_flagged_in_h2_contingency(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
    tmp_path: Path,
) -> None:
    """F12 x F13: Inconclusive LLC estimates (conclusive=False) excluded from valid H2 matches."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])

    unstable_prereg_path = _write_prereg_clone(
        e2e_workspace["preregistration"],
        tmp_path / "unstable_prereg.json",
        lambda prereg: (
            prereg["sgld_calibration"]["regret"].__setitem__("n_beta", 1.0e-8),
            prereg["sgld_calibration"]["nll"].__setitem__("n_beta", 1.0e-8),
            prereg["sgld_calibration"].__setitem__("nbeta0_separation_threshold", 10.0),
            prereg["sgld_calibration"].__setitem__("max_chain_cv", 1.0e-5),
        ),
        schema_validators=schema_validators,
    )

    unstable_outputs = tmp_path / "unstable_outputs"
    unstable_outputs.mkdir(parents=True, exist_ok=True)
    # Reuse causal_results into unstable_outputs, run unstable LLC into unstable_outputs
    causal_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "causal_results",
    )
    (unstable_outputs / causal_file.name).write_bytes(causal_file.read_bytes())

    unstable_llc_cfg = _write_yaml_clone(
        smoke_configs["llc_sgld.yaml"],
        tmp_path / "unstable_llc.yaml",
        lambda cfg: (
            cfg["paths"].__setitem__("preregistration_path", str(unstable_prereg_path)),
            cfg["paths"].__setitem__("outputs_dir", str(unstable_outputs)),
            cfg["sgld"]["regret"].__setitem__("n_beta", 1.0e-8),
            cfg["sgld"]["nll"].__setitem__("n_beta", 1.0e-8),
            cfg["sgld"].__setitem__("nbeta0_separation_threshold", 10.0),
            cfg["sgld"].__setitem__("max_chain_cv", 1.0e-5),
        ),
    )
    cli_runner("run_llc.py", ["--config", str(unstable_llc_cfg)])

    llc_file = _find_records_file([unstable_outputs], "llc_results")
    llc_records = read_records(llc_file)
    for rec in llc_records:
        schema_validators.assert_llc_record(rec)
    assert all(not r["conclusive"] for r in llc_records), (
        "All records under extreme nbeta0/CV failure must have conclusive=False"
    )

    unstable_results = tmp_path / "unstable_results"
    unstable_failures = tmp_path / "unstable_failures"
    unstable_results.mkdir(parents=True, exist_ok=True)
    unstable_failures.mkdir(parents=True, exist_ok=True)
    _run_phase5(
        cli_runner,
        e2e_workspace,
        outputs_dir=unstable_outputs,
        results_dir=unstable_results,
        failure_cases_dir=unstable_failures,
        preregistration_path=unstable_prereg_path,
    )

    bundle = _load_structured_bundle(unstable_results)
    h2_primary = _without_baselines(bundle)
    matched_vals = _find_value_for_aliases(
        h2_primary, ("matched_transitions", "n_matched")
    )
    assert matched_vals, "Primary H2 results must report matched_transitions"
    for val in matched_vals:
        count = _extract_count_from_value(val)
        assert count == 0, (
            f"Inconclusive LLC estimates must not produce valid matched_transitions, got {val!r}"
        )

    inconclusive_vals = _find_value_for_aliases(
        h2_primary,
        ("inconclusive_count", "inconclusive_estimates", "excluded_inconclusive", "inconclusive"),
    )
    assert inconclusive_vals, "H2 results must explicitly report inconclusive/excluded counts"


def test_f13_x_f15_h2_remains_valid_and_complete_when_h3_yields_null(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    tmp_path: Path,
) -> None:
    """F13 x F15: H2 alignment remains complete & assessable even when H3 yields null separation."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])

    # Create a counterfactual outputs dir where causal_results has no contrast/related roles,
    # forcing H1 into unresolved-only so H3 has null recruitment-vs-strengthening strata.
    null_outputs = tmp_path / "null_h3_outputs"
    null_outputs.mkdir(parents=True, exist_ok=True)
    causal_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "causal_results",
    )
    llc_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "llc_results",
    )
    (null_outputs / llc_file.name).write_bytes(llc_file.read_bytes())

    filtered_causal = [
        r for r in read_records(causal_file) if r["split"] == "eval"
    ]
    assert filtered_causal, "Expected eval records in causal_results"
    (null_outputs / "causal_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in filtered_causal) + "\n",
        encoding="utf-8",
    )

    null_results = tmp_path / "null_h3_results"
    null_failures = tmp_path / "null_h3_failures"
    null_results.mkdir(parents=True, exist_ok=True)
    null_failures.mkdir(parents=True, exist_ok=True)
    _run_phase5(
        cli_runner,
        e2e_workspace,
        outputs_dir=null_outputs,
        results_dir=null_results,
        failure_cases_dir=null_failures,
    )

    bundle = _load_structured_bundle(null_results)
    keys, strings = _collect_keys_and_strings(bundle)
    for h2_field in (
        "matched_transitions",
        "missed_causal_changes",
        "unmatched_llc_signals",
        "method_disagreements",
    ):
        assert h2_field in keys or any(h2_field in s for s in strings), (
            f"H2 must still report '{h2_field}' when H3 yields null"
        )
    for baseline in ("reward", "evenly_spaced", "shifted_timeline"):
        assert baseline in keys or any(baseline in s for s in strings), (
            f"H2 must still evaluate '{baseline}' baseline when H3 yields null"
        )


def test_f6_x_f16_matched_performance_vs_matched_compute_preserved_in_bundle(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
) -> None:
    """F6 x F16: Matched-performance vs matched-compute RLVR/SFT comparisons preserved separately."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    _run_phase5(cli_runner, e2e_workspace)

    results_bundle = _load_structured_bundle(e2e_workspace["results"])
    matched_perf = _find_value_for_aliases(
        results_bundle, ("matched_performance", "similar_performance")
    )
    matched_comp = _find_value_for_aliases(
        results_bundle, ("matched_compute", "similar_compute", "computational_budgets")
    )
    assert matched_perf, "Final results bundle must report matched_performance separately"
    assert matched_comp, "Final results bundle must report matched_compute separately"
    assert any(bool(item) for item in matched_perf), (
        "matched_performance section must be non-empty"
    )
    assert any(bool(item) for item in matched_comp), (
        "matched_compute section must be non-empty"
    )


def test_f13_x_f16_method_disagreements_and_unmatched_serialized_to_failure_cases(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
) -> None:
    """F13 x F16: Method disagreements & missed/unmatched transitions serialized to failure_cases/."""
    _run_phase0_and_training(cli_runner, smoke_configs)
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    _run_phase5(cli_runner, e2e_workspace)

    failure_bundle = _load_structured_bundle(e2e_workspace["failure_cases"])
    keys, strings = _collect_keys_and_strings(failure_bundle)
    expected_categories = (
        "disagreement",
        "missed_causal",
        "unmatched_llc",
        "inconclusive",
    )
    assert any(
        any(cat in k for k in keys) or any(cat in s for s in strings)
        for cat in expected_categories
    ), (
        f"failure_cases/ bundle must explicitly document disagreements/missed/unmatched/inconclusive; "
        f"found keys={sorted(keys)}"
    )
