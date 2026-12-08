"""Tier 4 E2E Tests: 8 full end-to-end real-world application workflow tests.

Exercises the complete CLI pipeline scripts (``run_phase0_pilot.py``,
``run_training.py``, ``run_causal.py``, ``run_llc.py``, ``run_phase5_eval.py``,
``reproduce_all.py``) and repository YAML configurations against ``PROJECT.md``
and ``TEST_INFRA.md § Tier 4``.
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
# Opaque-Box Workflow Helpers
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


def _find_records_file(search_dirs: list[Path], stem: str) -> Path:
    """Locate ``<stem>.jsonl`` or ``<stem>.parquet`` in *search_dirs*."""
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for ext in (".jsonl", ".parquet"):
            candidate = directory / f"{stem}{ext}"
            if candidate.is_file():
                return candidate
    raise AssertionError(
        f"Expected '{stem}.jsonl' or '{stem}.parquet' in {[str(d) for d in search_dirs]}"
    )


def _load_manifest_entries(manifest_path: Path) -> list[dict[str, Any]]:
    """Load checkpoint manifest JSON entries."""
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
                f"Manifest dict missing entries list: keys={sorted(raw.keys())}"
            )
    else:
        raise AssertionError(f"Unexpected manifest type: {type(raw).__name__}")
    assert entries, f"Manifest {manifest_path} is empty"
    return entries


def _load_structured_bundle(directory: Path) -> dict[str, Any]:
    """Load all .json and .jsonl artifacts in *directory*."""
    assert directory.is_dir(), f"Missing artifact directory: {directory}"
    json_files = sorted(directory.rglob("*.json"))
    jsonl_files = sorted(directory.rglob("*.jsonl"))
    assert json_files or jsonl_files, (
        f"Expected structured .json/.jsonl artifacts in {directory}"
    )
    bundle: dict[str, Any] = {}
    for jf in json_files:
        bundle[str(jf.relative_to(directory))] = read_json(jf)
    for jlf in jsonl_files:
        bundle[str(jlf.relative_to(directory))] = read_records(jlf)
    return bundle


def _collect_keys_and_strings(obj: Any) -> tuple[set[str], list[str]]:
    """Recursively gather lowercased dict keys and string values."""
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
    """Recursively collect values matching any lowercased key alias."""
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


def _extract_numeric_from_value(val: Any) -> float | None:
    """Extract a finite float from scalar, list-length, or dict-wrapped count/score."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        assert math.isfinite(float(val)), f"Expected finite numeric value, got {val!r}"
        return float(val)
    if isinstance(val, list):
        return float(len(val))
    if isinstance(val, dict):
        return float(_extract_count_from_value(val))
    return None


def _compute_contingency_f1(
    matched: float, missed: float | None, unmatched: float | None
) -> float:
    """Compute alignment F1 from contingency counts (defaults missing missed/unmatched to 0)."""
    m_miss = 0.0 if missed is None else max(0.0, missed)
    m_unm = 0.0 if unmatched is None else max(0.0, unmatched)
    denom = 2.0 * matched + m_miss + m_unm
    if denom <= 0.0:
        return 0.0
    return (2.0 * matched) / denom


def _strip_nondeterministic_fields(obj: Any) -> Any:
    """Strip known non-deterministic timing/path metadata for reproduction comparison."""
    ignore_keys = {
        "timestamp",
        "generated_at",
        "generated_at_utc",
        "created_at",
        "created_at_utc",
        "elapsed_seconds",
        "runtime_seconds",
        "duration_seconds",
        "outputs_dir",
        "results_dir",
        "failure_cases_dir",
    }
    if isinstance(obj, dict):
        return {
            k: _strip_nondeterministic_fields(v)
            for k, v in obj.items()
            if str(k).lower() not in ignore_keys
        }
    if isinstance(obj, list):
        return [_strip_nondeterministic_fields(item) for item in obj]
    if isinstance(obj, float):
        return round(obj, 10)
    return obj


def _run_phase5(
    cli_runner: Any,
    e2e_workspace: dict[str, Path],
    outputs_dir: Path | None = None,
    results_dir: Path | None = None,
    failure_cases_dir: Path | None = None,
    seed: int = 42,
    preregistration_path: Path | None = None,
    manifest_path: Path | None = None,
) -> None:
    """Invoke ``run_phase5_eval.py`` with explicit workspace arguments."""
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
            str(
                manifest_path
                if manifest_path is not None
                else e2e_workspace["checkpoints"] / "manifest.json"
            ),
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
# Tier 4: 8 Full End-to-End Real-World Workflows
# ---------------------------------------------------------------------------


def test_workflow1_phase0_pilot_to_preregistration_lock(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    configs_dir: Path,
    cli_runner: Any,
    schema_validators: Any,
) -> None:
    """Workflow 1: Repo phase0 config validation + run_phase0_pilot.py -> locked preregistration.json."""
    repo_phase0 = read_yaml(configs_dir / "phase0_pilot.yaml")
    assert "task" in repo_phase0 and "sgld" in repo_phase0

    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])

    prereg = read_json(e2e_workspace["preregistration"])
    schema_validators.assert_preregistration_schema(prereg)

    data_files = sorted(e2e_workspace["data"].rglob("*.jsonl")) + sorted(
        e2e_workspace["data"].rglob("*.parquet")
    )
    assert data_files, "Phase 0 pilot must emit dataset splits into data_dir"
    for df in data_files:
        for rec in read_records(df):
            schema_validators.assert_dataset_record(rec)

    pilot_files = [p for p in e2e_workspace["outputs"].rglob("*") if p.is_file()] + [
        p for p in e2e_workspace["logs"].rglob("*") if p.is_file()
    ]
    assert pilot_files, "Phase 0 pilot must emit stability/reproducibility/cost artifacts"


def test_workflow2_full_pretrained_smoke_pipeline_end_to_end(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    configs_dir: Path,
    cli_runner: Any,
    schema_validators: Any,
) -> None:
    """Workflow 2: Full pipeline from Phase 0 -> Branched GRPO/SFT -> Causal -> LLC -> Phase 5."""
    for cfg_name in (
        "phase0_pilot.yaml",
        "pretrained_grpo.yaml",
        "pretrained_sft.yaml",
        "causal_patching.yaml",
        "llc_sgld.yaml",
    ):
        cfg = read_yaml(configs_dir / cfg_name)
        assert cfg, f"Repository config {configs_dir / cfg_name} must be non-empty"

    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_grpo.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_sft.yaml"])])
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    _run_phase5(cli_runner, e2e_workspace)

    prereg = read_json(e2e_workspace["preregistration"])
    schema_validators.assert_preregistration_schema(prereg)

    manifest = _load_manifest_entries(e2e_workspace["checkpoints"] / "manifest.json")
    for entry in manifest:
        schema_validators.assert_manifest_entry(entry)
    assert {"prepared", "rlvr", "sft"}.issubset({e["condition"] for e in manifest})

    causal_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "causal_results",
    )
    for rec in read_records(causal_file):
        schema_validators.assert_causal_record(rec)

    llc_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "llc_results",
    )
    for rec in read_records(llc_file):
        schema_validators.assert_llc_record(rec)

    results_bundle = _load_structured_bundle(e2e_workspace["results"])
    failure_bundle = _load_structured_bundle(e2e_workspace["failure_cases"])
    assert results_bundle and failure_bundle


def test_workflow3_grpo_zero_reward_calibration_triggers_sft_prep_and_branching(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
    tmp_path: Path,
) -> None:
    """Workflow 3: Insufficient mixed-reward calibration -> automatic brief SFT prep -> identical branching."""
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])

    strict_grpo_cfg = _write_yaml_clone(
        smoke_configs["pretrained_grpo.yaml"],
        tmp_path / "zero_reward_cal_grpo.yaml",
        lambda cfg: (
            cfg["calibration"].__setitem__("min_mixed_reward_fraction", 0.99),
            cfg["calibration"].__setitem__("brief_sft_prep_steps", 4),
        ),
    )
    cli_runner("run_training.py", ["--config", str(strict_grpo_cfg)])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_sft.yaml"])])

    entries = _load_manifest_entries(e2e_workspace["checkpoints"] / "manifest.json")
    for entry in entries:
        schema_validators.assert_manifest_entry(entry)

    prepared = [e for e in entries if e["condition"] == "prepared"]
    rlvr = [e for e in entries if e["condition"] == "rlvr"]
    sft = [e for e in entries if e["condition"] == "sft"]

    assert prepared, "Calibration failure must trigger brief SFT prep creating 'prepared' checkpoint"
    assert len({e["checkpoint_path"] for e in prepared}) == 1
    assert len({e["seed"] for e in rlvr}) >= 3
    assert len({e["seed"] for e in sft}) >= 3

    cal_logs = [
        p
        for p in list(e2e_workspace["logs"].rglob("*")) + list(e2e_workspace["outputs"].rglob("*"))
        if p.is_file() and p.suffix.lower() in {".json", ".jsonl"}
    ]
    assert cal_logs, "Expected calibration/training log files documenting SFT prep decision"


def test_workflow4_regret_vs_nll_divergence_and_unstable_chain_handling(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
    tmp_path: Path,
) -> None:
    """Workflow 4: R(theta) vs NLL divergence & unstable-chain conclusive=False -> failure logs."""
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_grpo.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_sft.yaml"])])
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])

    divergent_prereg_path = _write_prereg_clone(
        e2e_workspace["preregistration"],
        tmp_path / "divergent_prereg.json",
        lambda prereg: (
            prereg["sgld_calibration"]["regret"].__setitem__("n_beta", 1.0e-7),
            prereg["sgld_calibration"].__setitem__("nbeta0_separation_threshold", 0.5),
            prereg["sgld_calibration"].__setitem__("max_chain_cv", 1.0e-4),
        ),
        schema_validators=schema_validators,
    )

    divergent_llc_cfg = _write_yaml_clone(
        smoke_configs["llc_sgld.yaml"],
        tmp_path / "divergent_llc.yaml",
        lambda cfg: (
            cfg["paths"].__setitem__("preregistration_path", str(divergent_prereg_path)),
            cfg["sgld"]["regret"].__setitem__("n_beta", 1.0e-7),
            cfg["sgld"].__setitem__("nbeta0_separation_threshold", 0.5),
            cfg["sgld"].__setitem__("max_chain_cv", 1.0e-4),
        ),
    )
    cli_runner("run_llc.py", ["--config", str(divergent_llc_cfg)])
    _run_phase5(
        cli_runner,
        e2e_workspace,
        preregistration_path=divergent_prereg_path,
    )

    llc_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "llc_results",
    )
    llc_records = read_records(llc_file)
    for rec in llc_records:
        schema_validators.assert_llc_record(rec)

    assert {"regret", "nll"}.issubset({r["objective"] for r in llc_records})
    regret_inconclusive = [
        r for r in llc_records if r["objective"] == "regret" and not r["conclusive"]
    ]
    assert regret_inconclusive, (
        "Expected unstable/vanishing-gradient regret settings to yield conclusive=False"
    )

    failure_bundle = _load_structured_bundle(e2e_workspace["failure_cases"])
    keys, strings = _collect_keys_and_strings(failure_bundle)
    assert any("inconclusive" in k for k in keys) or any(
        "inconclusive" in s for s in strings
    ), "Inconclusive LLC estimates must propagate into artifacts/failure_cases/"


def test_workflow5_h1_mechanistic_disambiguation_all_three_buckets(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
) -> None:
    """Workflow 5: Causal + contrasts + related-task roles -> H1 strengthening/recruitment/unresolved."""
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_grpo.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_sft.yaml"])])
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
    assert {"eval", "contrast", "related"}.issubset({r["split"] for r in causal_records})
    assert {"act_patch", "path_patch", "ablation"}.issubset(
        {r["metric_type"] for r in causal_records}
    )

    results_bundle = _load_structured_bundle(e2e_workspace["results"])
    keys, strings = _collect_keys_and_strings(results_bundle)
    for bucket in ("strengthening", "recruitment", "unresolved"):
        assert bucket in keys or any(bucket in s for s in strings), (
            f"H1 evaluation must report '{bucket}' separately"
        )
    unresolved_fields = _find_value_for_aliases(
        results_bundle, ("unresolved", "unresolved_cases", "unresolved_count")
    )
    assert unresolved_fields, "H1 output must expose unresolved cases separately"


def test_workflow6_h2_alignment_vs_all_three_null_baselines_and_weak_agreement(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
    tmp_path: Path,
) -> None:
    """Workflow 6: H2 alignment beats reward/evenly_spaced/shifted_timeline + weak-agreement check."""
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_grpo.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_sft.yaml"])])
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    _run_phase5(cli_runner, e2e_workspace)

    results_bundle = _load_structured_bundle(e2e_workspace["results"])
    keys, strings = _collect_keys_and_strings(results_bundle)
    for metric in (
        "matched_transitions",
        "missed_causal_changes",
        "unmatched_llc_signals",
        "method_disagreements",
    ):
        assert metric in keys or any(metric in s for s in strings), (
            f"H2 evaluation missing contingency metric '{metric}'"
        )
    for baseline in ("reward", "evenly_spaced", "shifted_timeline"):
        assert baseline in keys or any(baseline in s for s in strings), (
            f"H2 evaluation missing baseline '{baseline}'"
        )

    causal_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "causal_results",
    )
    llc_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "llc_results",
    )
    base_causal_recs = read_records(causal_file)
    base_llc_recs = read_records(llc_file)

    # ------------------------------------------------------------------
    # Sub-test A: Planted aligned transitions -> H2 beats all 3 baselines
    # ------------------------------------------------------------------
    manifest_path = e2e_workspace["checkpoints"] / "manifest.json"
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    planted_manifest_obj = copy.deepcopy(raw_manifest)
    if isinstance(planted_manifest_obj, list):
        manifest_list = planted_manifest_obj
    else:
        for mkey in ("entries", "checkpoints", "runs", "records"):
            if isinstance(planted_manifest_obj.get(mkey), list):
                manifest_list = planted_manifest_obj[mkey]
                break
        else:
            raise AssertionError(
                f"Unexpected manifest structure: keys={sorted(planted_manifest_obj.keys())}"
            )

    supplemental_steps_by_run: dict[str, set[int]] = {}
    for entry in manifest_list:
        if entry.get("is_supplemental_near_change"):
            supplemental_steps_by_run.setdefault(entry["run_id"], set()).add(
                int(entry["step"])
            )
        # Flatten reward & acc so reward baseline sees zero transition signal
        entry["eval_reward"] = 0.5
        entry["eval_acc"] = 0.5
        schema_validators.assert_manifest_entry(entry)

    planted_manifest_path = tmp_path / "planted_manifest.json"
    planted_manifest_path.write_text(
        json.dumps(planted_manifest_obj, indent=2), encoding="utf-8"
    )

    planted_prereg_path = _write_prereg_clone(
        e2e_workspace["preregistration"],
        tmp_path / "planted_prereg.json",
        lambda prereg: prereg.__setitem__("matching_window_checkpoints", 0),
        schema_validators=schema_validators,
    )

    exact_eval_causal = [
        r
        for r in base_causal_recs
        if r["metric_type"] in {"act_patch", "path_patch", "ablation"}
        and not r["is_random_control"]
        and r["split"] == "eval"
    ]
    assert exact_eval_causal, "Expected exact non-control eval records in causal_results"
    refined_llc = [
        r
        for r in base_llc_recs
        if r["refinement"] in {"wrLLC", "wdrLLC"} and r["component_id"] is not None
    ]
    assert refined_llc, "Expected component-refined wrLLC/wdrLLC records in llc_results"

    causal_pairs = {(r["run_id"], r["component_id"]) for r in exact_eval_causal}
    llc_pairs = {(r["run_id"], r["component_id"]) for r in refined_llc}
    shared_pairs = sorted(causal_pairs & llc_pairs)
    assert shared_pairs, (
        "Expected shared (run_id, component_id) between exact eval causal and wrLLC/wdrLLC"
    )

    # Pick one target component and plant synchronized transitions across runs where present
    target_comp = shared_pairs[0][1]
    planted_targets: dict[str, int] = {}
    for run_id, comp_id in shared_pairs:
        if comp_id != target_comp or run_id in planted_targets:
            continue
        c_steps = {
            int(r["step"])
            for r in exact_eval_causal
            if r["run_id"] == run_id and r["component_id"] == comp_id
        }
        l_steps = {
            int(r["step"])
            for r in refined_llc
            if r["run_id"] == run_id and r["component_id"] == comp_id
        }
        common_steps = sorted(c_steps & l_steps)
        if len(common_steps) < 2:
            continue
        interior_supp = sorted(
            (supplemental_steps_by_run.get(run_id, set()) & set(common_steps))
            - {common_steps[0]}
        )
        planted_targets[run_id] = interior_supp[0] if interior_supp else common_steps[1]

    assert planted_targets, (
        "Expected >= 1 run with >= 2 shared steps for planted transition alignment test"
    )

    planted_causal_recs = copy.deepcopy(base_causal_recs)
    for rec in planted_causal_recs:
        t_step = planted_targets.get(rec["run_id"])
        is_target_exact = (
            t_step is not None
            and rec["component_id"] == target_comp
            and rec["metric_type"] in {"act_patch", "path_patch", "ablation"}
            and not rec["is_random_control"]
            and rec["split"] == "eval"
        )
        if is_target_exact and int(rec["step"]) >= t_step:
            rec["effect_mean"] = 0.8
            rec["effect_ci_low"] = 0.75
            rec["effect_ci_high"] = 0.85
            rec["change_detected"] = int(rec["step"]) == t_step
        else:
            rec["effect_mean"] = 0.0
            rec["effect_ci_low"] = -0.01
            rec["effect_ci_high"] = 0.01
            rec["change_detected"] = False
        schema_validators.assert_causal_record(rec)

    target_slice = (
        "train"
        if any(r["data_slice"] == "train" for r in refined_llc)
        else refined_llc[0]["data_slice"]
    )
    planted_llc_recs = copy.deepcopy(base_llc_recs)
    for rec in planted_llc_recs:
        rec["nbeta0_passed"] = True
        rec["stationarity_passed"] = True
        rec["gamma_sweep_consistent"] = True
        rec["conclusive"] = True
        t_step = planted_targets.get(rec["run_id"])
        is_target_wr = (
            t_step is not None
            and rec["component_id"] == target_comp
            and rec["refinement"] in {"wrLLC", "wdrLLC"}
            and rec["data_slice"] == target_slice
        )
        if is_target_wr and int(rec["step"]) >= t_step:
            rec["llc_mean"] = 5.0
            rec["llc_std"] = 0.01
            rec["per_chain_llc"] = [4.99, 5.0, 5.01, 5.0][: len(rec["per_chain_llc"])]
            rec["change_detected"] = int(rec["step"]) == t_step
        else:
            rec["llc_mean"] = 1.0
            rec["llc_std"] = 0.01
            rec["per_chain_llc"] = [0.99, 1.0, 1.01, 1.0][: len(rec["per_chain_llc"])]
            rec["change_detected"] = False
        schema_validators.assert_llc_record(rec)

    assert any(r["change_detected"] for r in planted_causal_recs), (
        "Planted causal dataset must contain >= 1 change_detected=True transition"
    )
    assert any(r["change_detected"] for r in planted_llc_recs), (
        "Planted LLC dataset must contain >= 1 change_detected=True transition"
    )

    planted_outputs = tmp_path / "planted_outputs"
    planted_results = tmp_path / "planted_results"
    planted_failures = tmp_path / "planted_failures"
    planted_outputs.mkdir(parents=True, exist_ok=True)
    planted_results.mkdir(parents=True, exist_ok=True)
    planted_failures.mkdir(parents=True, exist_ok=True)
    (planted_outputs / "causal_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in planted_causal_recs) + "\n", encoding="utf-8"
    )
    (planted_outputs / "llc_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in planted_llc_recs) + "\n", encoding="utf-8"
    )

    _run_phase5(
        cli_runner,
        e2e_workspace,
        outputs_dir=planted_outputs,
        results_dir=planted_results,
        failure_cases_dir=planted_failures,
        preregistration_path=planted_prereg_path,
        manifest_path=planted_manifest_path,
    )

    planted_bundle = _load_structured_bundle(planted_results)
    h2_primary = _without_baselines(planted_bundle)
    h2_matched_vals = _find_value_for_aliases(
        h2_primary, ("matched_transitions", "n_matched")
    )
    assert h2_matched_vals, "Planted H2 results must report matched_transitions"
    h2_matched = max(_extract_count_from_value(v) for v in h2_matched_vals)
    assert h2_matched >= 1, (
        f"Planted aligned causal/LLC transitions must yield >= 1 matched_transitions, got {h2_matched_vals}"
    )

    h2_missed_vals = _find_value_for_aliases(
        h2_primary, ("missed_causal_changes", "missed_causal", "missed_causal_count")
    )
    h2_unmatched_vals = _find_value_for_aliases(
        h2_primary, ("unmatched_llc_signals", "unmatched_llc", "unmatched_count")
    )
    h2_missed = (
        float(_extract_count_from_value(h2_missed_vals[0])) if h2_missed_vals else 0.0
    )
    h2_unmatched = (
        float(_extract_count_from_value(h2_unmatched_vals[0]))
        if h2_unmatched_vals
        else 0.0
    )
    h2_f1 = _compute_contingency_f1(float(h2_matched), h2_missed, h2_unmatched)
    h2_score_vals = [
        _extract_numeric_from_value(v)
        for v in _find_value_for_aliases(
            h2_primary, ("f1", "f1_score", "alignment_score", "jaccard", "score")
        )
    ]
    h2_score_nums = [s for s in h2_score_vals if s is not None]
    h2_best_score = max(h2_score_nums) if h2_score_nums else h2_f1

    for baseline_name in ("reward", "evenly_spaced", "shifted_timeline"):
        b_objs = [
            b
            for b in _find_value_for_aliases(planted_bundle, (baseline_name,))
            if isinstance(b, dict)
        ]
        assert b_objs, f"Missing dict summary for baseline '{baseline_name}' in planted H2 results"
        b_dict = b_objs[0]

        b_matched_vals = _find_value_for_aliases(
            b_dict,
            (
                "matched_transitions",
                "matches",
                "n_matched",
                "mean_matched_transitions",
                "null_mean_matches",
            ),
        )
        b_matched = (
            _extract_numeric_from_value(b_matched_vals[0]) if b_matched_vals else None
        )
        b_missed_vals = _find_value_for_aliases(
            b_dict, ("missed_causal_changes", "missed_causal", "missed")
        )
        b_unmatched_vals = _find_value_for_aliases(
            b_dict, ("unmatched_llc_signals", "unmatched_llc", "unmatched", "false_positives")
        )
        b_missed = _extract_numeric_from_value(b_missed_vals[0]) if b_missed_vals else None
        b_unmatched = (
            _extract_numeric_from_value(b_unmatched_vals[0]) if b_unmatched_vals else None
        )
        b_score_vals = [
            _extract_numeric_from_value(v)
            for v in _find_value_for_aliases(
                b_dict,
                ("f1", "f1_score", "alignment_score", "jaccard", "precision", "score"),
            )
        ]
        b_score_nums = [s for s in b_score_vals if s is not None]

        beats_on_matches = b_matched is not None and float(h2_matched) > b_matched
        beats_on_f1 = (
            b_matched is not None
            and (b_missed is not None or b_unmatched is not None)
            and h2_f1 > _compute_contingency_f1(b_matched, b_missed, b_unmatched)
        )
        beats_on_score = bool(b_score_nums) and h2_best_score > max(b_score_nums)
        assert beats_on_matches or beats_on_f1 or beats_on_score, (
            f"Planted H2 alignment (matched={h2_matched}, f1={h2_f1:.3f}, score={h2_best_score:.3f}) "
            f"must strictly outperform baseline '{baseline_name}': {b_dict}"
        )

    # ------------------------------------------------------------------
    # Sub-test B: Weak-agreement regime -> 0 matches & >= 1 missed causal
    # ------------------------------------------------------------------
    weak_outputs = tmp_path / "weak_outputs"
    weak_outputs.mkdir(parents=True, exist_ok=True)
    causal_recs = copy.deepcopy(base_causal_recs)
    llc_recs = copy.deepcopy(base_llc_recs)

    target_indices = [
        i
        for i, r in enumerate(causal_recs)
        if r["metric_type"] in {"act_patch", "path_patch", "ablation"}
        and not r["is_random_control"]
        and r["split"] == "eval"
    ]
    assert target_indices, (
        "Expected at least one exact non-control eval record in causal_results"
    )
    target_idx = target_indices[0]
    for i, rec in enumerate(causal_recs):
        rec["change_detected"] = (i == target_idx)
    for rec in llc_recs:
        rec["change_detected"] = False

    (weak_outputs / "causal_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in causal_recs) + "\n", encoding="utf-8"
    )
    (weak_outputs / "llc_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in llc_recs) + "\n", encoding="utf-8"
    )

    weak_results = tmp_path / "weak_results"
    weak_failures = tmp_path / "weak_failures"
    weak_results.mkdir(parents=True, exist_ok=True)
    weak_failures.mkdir(parents=True, exist_ok=True)
    _run_phase5(
        cli_runner,
        e2e_workspace,
        outputs_dir=weak_outputs,
        results_dir=weak_results,
        failure_cases_dir=weak_failures,
    )

    weak_bundle = _load_structured_bundle(weak_results)
    weak_h2 = _without_baselines(weak_bundle)
    matched = _find_value_for_aliases(weak_h2, ("matched_transitions", "n_matched"))
    missed = _find_value_for_aliases(
        weak_h2, ("missed_causal_changes", "missed_causal", "missed_causal_count")
    )
    assert matched and missed, (
        "Weak-agreement H2 results must report matched_transitions and missed_causal_changes"
    )
    for m_val in matched:
        assert _extract_count_from_value(m_val) == 0, (
            f"Weak-agreement regime with zero LLC changes must report 0 matches, got {m_val!r}"
        )
    assert any(_extract_count_from_value(mc_val) >= 1 for mc_val in missed), (
        f"Weak-agreement regime with exact eval causal change must report >= 1 missed causal change, got {missed!r}"
    )
    assert _load_structured_bundle(weak_failures), (
        "Weak-agreement regime must serialize missed/disagreement failure cases"
    )


def test_workflow7_phase0_resource_fallback_end_to_end(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    schema_validators: Any,
    tmp_path: Path,
) -> None:
    """Workflow 7: Phase 0 fallback_mode=True runs controlled toy transformer through Phases 3-5."""
    fallback_pilot_cfg = _write_yaml_clone(
        smoke_configs["phase0_pilot.yaml"],
        tmp_path / "fallback_pilot.yaml",
        lambda cfg: cfg["training"].__setitem__("fallback_mode", True),
    )

    # Execute Phase 0 fallback WITHOUT calling run_training.py (no pretrained tier)
    cli_runner("run_phase0_pilot.py", ["--config", str(fallback_pilot_cfg)])
    prereg = read_json(e2e_workspace["preregistration"])
    schema_validators.assert_preregistration_schema(prereg)

    manifest = _load_manifest_entries(e2e_workspace["checkpoints"] / "manifest.json")
    for entry in manifest:
        schema_validators.assert_manifest_entry(entry)

    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    _run_phase5(cli_runner, e2e_workspace)

    causal_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "causal_results",
    )
    for rec in read_records(causal_file):
        schema_validators.assert_causal_record(rec)

    llc_file = _find_records_file(
        [e2e_workspace["outputs"], e2e_workspace["results"], e2e_workspace["artifacts"]],
        "llc_results",
    )
    for rec in read_records(llc_file):
        schema_validators.assert_llc_record(rec)

    results_bundle = _load_structured_bundle(e2e_workspace["results"])
    keys, strings = _collect_keys_and_strings(results_bundle)
    assert "h2" in keys or any("h2" in s for s in strings)


def test_workflow8_fixed_seed_deterministic_reproduction(
    e2e_workspace: dict[str, Path],
    smoke_configs: dict[str, Path],
    cli_runner: Any,
    tmp_path: Path,
) -> None:
    """Workflow 8: reproduce_all.py deterministically reproduces Phase 5 metrics from saved checkpoints."""
    cli_runner("run_phase0_pilot.py", ["--config", str(smoke_configs["phase0_pilot.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_grpo.yaml"])])
    cli_runner("run_training.py", ["--config", str(smoke_configs["pretrained_sft.yaml"])])
    cli_runner("run_causal.py", ["--config", str(smoke_configs["causal_patching.yaml"])])
    cli_runner("run_llc.py", ["--config", str(smoke_configs["llc_sgld.yaml"])])
    _run_phase5(cli_runner, e2e_workspace, seed=42)

    orig_results = _load_structured_bundle(e2e_workspace["results"])

    repro_outputs = tmp_path / "repro_outputs"
    repro_results = tmp_path / "repro_results"
    repro_failures = tmp_path / "repro_failures"
    repro_outputs.mkdir(parents=True, exist_ok=True)
    repro_results.mkdir(parents=True, exist_ok=True)
    repro_failures.mkdir(parents=True, exist_ok=True)

    repro_causal_cfg = _write_yaml_clone(
        smoke_configs["causal_patching.yaml"],
        tmp_path / "repro_causal.yaml",
        lambda cfg: cfg["paths"].update(
            {
                "outputs_dir": str(repro_outputs),
                "results_dir": str(repro_results),
                "failure_cases_dir": str(repro_failures),
            }
        ),
    )
    repro_llc_cfg = _write_yaml_clone(
        smoke_configs["llc_sgld.yaml"],
        tmp_path / "repro_llc.yaml",
        lambda cfg: cfg["paths"].update(
            {
                "outputs_dir": str(repro_outputs),
                "results_dir": str(repro_results),
                "failure_cases_dir": str(repro_failures),
            }
        ),
    )

    cli_runner(
        "reproduce_all.py",
        [
            "--preregistration",
            str(e2e_workspace["preregistration"]),
            "--manifest",
            str(e2e_workspace["checkpoints"] / "manifest.json"),
            "--causal-config",
            str(repro_causal_cfg),
            "--llc-config",
            str(repro_llc_cfg),
            "--outputs-dir",
            str(repro_outputs),
            "--results-dir",
            str(repro_results),
            "--failure-cases-dir",
            str(repro_failures),
            "--seed",
            "42",
        ],
    )

    repro_bundle = _load_structured_bundle(repro_results)
    assert set(orig_results.keys()) == set(repro_bundle.keys()), (
        f"Reproduction artifact file set mismatch: {sorted(orig_results.keys())} vs {sorted(repro_bundle.keys())}"
    )
    assert _strip_nondeterministic_fields(orig_results) == _strip_nondeterministic_fields(
        repro_bundle
    ), "reproduce_all.py with fixed seed=42 must reproduce Phase 5 metrics identically"
    assert _load_structured_bundle(repro_failures), (
        "reproduce_all.py must also reproduce failure_cases/ bundle"
    )
