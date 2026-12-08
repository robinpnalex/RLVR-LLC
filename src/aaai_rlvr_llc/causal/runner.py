"""End-to-end causal circuit analysis pipeline runner."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

from aaai_rlvr_llc.causal.changepoints import detect_causal_change_points
from aaai_rlvr_llc.causal.controls import (
    ALLOWED_CONDITIONS,
    EXACT_METRIC_TYPES,
    assert_disjoint_discovery_eval,
    evaluate_reliability_controls,
    validate_causal_results,
)
from aaai_rlvr_llc.causal.patching import load_model_for_causal, run_exact_interventions
from aaai_rlvr_llc.causal.screening import run_eap_screening, select_top_k_candidates
from aaai_rlvr_llc.env.guards import (
    assert_supported_gpu,
    recommend_device,
    select_torch_dtype,
)


def load_causal_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate basic YAML structure for ``causal_patching.yaml``."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Causal config file not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Causal config must be a YAML mapping, got {type(payload).__name__}.")
    return dict(payload)


def _load_and_validate_preregistration(prereg_path: str | Path) -> tuple[dict[str, Any], str]:
    path = Path(prereg_path)
    if not path.is_file():
        raise FileNotFoundError(f"Locked preregistration file missing: {path}")
    raw_bytes = path.read_bytes()
    payload = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Preregistration JSON must be an object: {path}")

    required = {
        "locked_at_utc",
        "change_point_rule",
        "matching_window_checkpoints",
        "sgld_calibration",
        "budgets",
    }
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise ValueError(f"Preregistration missing required keys: {missing}.")

    cp = payload["change_point_rule"]
    if not isinstance(cp, Mapping) or "causal" not in cp or not isinstance(cp["causal"], Mapping):
        raise ValueError("Preregistration missing change_point_rule['causal'] mapping.")

    budgets = payload["budgets"]
    if not isinstance(budgets, Mapping) or "max_candidate_components" not in budgets:
        raise ValueError("Preregistration missing budgets['max_candidate_components'].")
    max_cand = budgets["max_candidate_components"]
    if isinstance(max_cand, bool) or not isinstance(max_cand, int) or max_cand <= 0:
        raise ValueError(
            f"Preregistration budgets.max_candidate_components must be int > 0, got {max_cand!r}."
        )

    # Optional cross-check with M2 pilot validator if available
    try:
        from aaai_rlvr_llc.pilot import validate_preregistration

        validate_preregistration(dict(payload))
    except ImportError:
        pass

    computed_hash = hashlib.sha256(raw_bytes).hexdigest()
    prereg_hash = str(payload.get("preregistration_hash") or computed_hash)
    return dict(payload), prereg_hash


def _load_manifest_entries(manifest_path: str | Path) -> list[dict[str, Any]]:
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint manifest missing: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, Mapping):
        entries = None
        for key in ("entries", "checkpoints", "runs", "records"):
            val = raw.get(key)
            if isinstance(val, list):
                entries = val
                break
        if entries is None:
            raise ValueError(
                f"Manifest {path} missing checkpoint list under entries/checkpoints/runs/records."
            )
    else:
        raise ValueError(f"Unsupported manifest structure in {path}: {type(raw).__name__}.")

    if not entries:
        raise ValueError(f"Checkpoint manifest is empty: {path}")

    validated: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Manifest entry {idx} must be a mapping.")
        for req in ("run_id", "condition", "seed", "step", "checkpoint_path"):
            if req not in entry:
                raise ValueError(f"Manifest entry {idx} missing {req!r}.")
        cond = entry["condition"]
        if cond not in ALLOWED_CONDITIONS:
            raise ValueError(f"Manifest entry {idx} invalid condition={cond!r}.")
        ckpt_p = Path(str(entry["checkpoint_path"]))
        if not ckpt_p.exists():
            raise FileNotFoundError(
                f"Manifest entry {idx} checkpoint_path does not exist: {ckpt_p}"
            )
        validated.append(dict(entry))

    cond_rank = {"original": 0, "prepared": 1, "rlvr": 2, "sft": 3}
    validated.sort(
        key=lambda e: (
            cond_rank.get(str(e["condition"]), 99),
            str(e["run_id"]),
            int(e["step"]),
            int(e["seed"]),
        )
    )
    return validated


def _load_split_records(data_dir: Path, split_name: str) -> list[dict[str, Any]]:
    jsonl_path = data_dir / f"{split_name}.jsonl"
    parquet_path = data_dir / f"{split_name}.parquet"

    rows: list[dict[str, Any]] = []
    if jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    rec = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {jsonl_path}:{line_no}: {exc}") from exc
                if not isinstance(rec, Mapping):
                    raise ValueError(f"Expected JSON object in {jsonl_path}:{line_no}.")
                rows.append(dict(rec))
    elif parquet_path.is_file():
        df = pd.read_parquet(parquet_path)
        rows = [dict(r) for r in df.to_dict(orient="records")]
    else:
        raise FileNotFoundError(
            f"Missing dataset split {split_name!r}: neither {jsonl_path} nor {parquet_path} exists."
        )

    if not rows:
        raise ValueError(f"Dataset split {split_name!r} is empty.")

    required_fields = ("id", "prompt", "canonical_answer")
    for idx, rec in enumerate(rows):
        for field in required_fields:
            val = rec.get(field)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"Split {split_name!r} record {idx} missing non-empty {field!r}."
                )
        if split_name == "contrast":
            for c_field in ("contrast_pair_id", "corrupted_prompt", "corrupted_answer"):
                c_val = rec.get(c_field)
                if not isinstance(c_val, str) or not c_val.strip():
                    raise ValueError(
                        f"Contrast split record {idx} missing non-empty {c_field!r}."
                    )
            if rec["corrupted_prompt"] == rec["prompt"]:
                raise ValueError(
                    f"Contrast split record {idx} corrupted_prompt matches prompt."
                )
            if rec["corrupted_answer"] == rec["canonical_answer"]:
                raise ValueError(
                    f"Contrast split record {idx} corrupted_answer matches canonical_answer."
                )

    return rows


def _assert_problem_keys_disjoint(
    discovery_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
) -> None:
    def _pkey(rec: Mapping[str, Any]) -> tuple[Any, ...] | None:
        if all(k in rec and rec[k] is not None for k in ("base", "operand_a", "operand_b", "task_family")):
            return (
                int(rec["base"]),
                int(rec["operand_a"]),
                int(rec["operand_b"]),
                str(rec["task_family"]),
            )
        return None

    disc_keys = {k for k in (_pkey(r) for r in discovery_rows) if k is not None}
    eval_keys = {k for k in (_pkey(r) for r in eval_rows) if k is not None}
    overlap = disc_keys & eval_keys
    if overlap:
        raise ValueError(
            f"Discovery/eval problem-key overlap detected ({len(overlap)} shared problems)."
        )


def _resolve_device_and_dtype(cfg: Mapping[str, Any]) -> tuple[str, torch.dtype]:
    req_dev = str(cfg.get("device", "auto")).strip()
    if req_dev.lower() == "auto":
        device = recommend_device(prefer_bf16=True)
    elif req_dev.lower().startswith("cuda"):
        assert_supported_gpu(allow_cpu=False)
        device = req_dev
    else:
        assert_supported_gpu(allow_cpu=True)
        device = req_dev

    is_cuda = device.startswith("cuda")
    dtype = select_torch_dtype(
        cfg.get("dtype", "auto"),
        cuda_available=is_cuda,
    )
    return device, dtype


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_causal_pipeline(
    config: Mapping[str, Any],
    *,
    seed_override: int | None = None,
    outputs_dir_override: str | Path | None = None,
    preregistration_override: str | Path | None = None,
    manifest_override: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the full M4 causal circuit analysis pipeline and write artifacts."""
    cfg = dict(config)
    paths = dict(cfg.get("paths") or {})
    if outputs_dir_override is not None:
        paths["outputs_dir"] = str(outputs_dir_override)
    if preregistration_override is not None:
        paths["preregistration_path"] = str(preregistration_override)
    if manifest_override is not None:
        paths["manifest_path"] = str(manifest_override)

    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    _seed_everything(seed)

    # 1. Validate preregistration & budgets
    if "preregistration_path" not in paths:
        raise ValueError("paths.preregistration_path is required.")
    prereg, prereg_hash = _load_and_validate_preregistration(paths["preregistration_path"])

    screening_cfg = cfg.get("screening") or {}
    if screening_cfg.get("method") != "eap":
        raise ValueError(
            f"screening.method must be 'eap', got {screening_cfg.get('method')!r}."
        )
    cfg_max_cand = screening_cfg.get("max_candidate_components", 0)
    if isinstance(cfg_max_cand, bool) or not isinstance(cfg_max_cand, int) or cfg_max_cand <= 0:
        raise ValueError(
            f"screening.max_candidate_components must be int > 0, got {cfg_max_cand!r}."
        )
    prereg_max_cand = int(prereg["budgets"]["max_candidate_components"])
    max_candidates = min(int(cfg_max_cand), prereg_max_cand)

    component_types = [str(c) for c in screening_cfg.get("component_types", ["head", "mlp"])]
    if not component_types or not set(component_types).issubset({"head", "mlp"}):
        raise ValueError(f"Invalid screening.component_types={component_types!r}.")

    interv_cfg = cfg.get("interventions") or {}
    num_random_controls = interv_cfg.get("num_random_controls", 0)
    if (
        isinstance(num_random_controls, bool)
        or not isinstance(num_random_controls, int)
        or num_random_controls <= 0
    ):
        raise ValueError(
            f"interventions.num_random_controls must be int > 0, got {num_random_controls!r}."
        )

    raw_repl = interv_cfg.get("replacement_types") or []
    replacement_types = list(dict.fromkeys(str(x).strip() for x in raw_repl if str(x).strip()))
    if len(replacement_types) < 2:
        raise ValueError(
            f"interventions.replacement_types requires >= 2 distinct types, got {replacement_types!r}."
        )

    metric_types = [str(m) for m in interv_cfg.get("metric_types", list(EXACT_METRIC_TYPES))]
    if not metric_types or not set(metric_types).issubset(set(EXACT_METRIC_TYPES)):
        raise ValueError(f"Invalid interventions.metric_types={metric_types!r}.")

    bootstrap_samples = int(interv_cfg.get("bootstrap_samples", 200))
    if bootstrap_samples < 1:
        raise ValueError(f"bootstrap_samples must be >= 1, got {bootstrap_samples}.")

    screening_batch_size = int(screening_cfg.get("batch_size", 16))
    interv_batch_size = int(interv_cfg.get("batch_size", 16))

    # 2. Validate device, dtype, manifest, and dataset splits
    device, dtype = _resolve_device_and_dtype(cfg)

    manifest_path = paths.get("manifest_path") or str(Path(paths["checkpoints_dir"]) / "manifest.json")
    manifest_entries = _load_manifest_entries(manifest_path)

    data_dir = Path(paths["data_dir"])
    discovery_split_name = str(screening_cfg.get("split", "discovery"))
    eval_split_name = str(interv_cfg.get("eval_split", "eval"))
    contrast_split_name = str(interv_cfg.get("contrast_split", "contrast"))
    related_split_name = str(interv_cfg.get("related_split", "related"))

    if discovery_split_name in {eval_split_name, contrast_split_name, related_split_name}:
        raise ValueError(
            f"Discovery split {discovery_split_name!r} cannot be used for exact interventions."
        )

    discovery_rows = _load_split_records(data_dir, discovery_split_name)
    eval_rows = _load_split_records(data_dir, eval_split_name)
    contrast_rows = _load_split_records(data_dir, contrast_split_name)
    related_rows = _load_split_records(data_dir, related_split_name)

    max_screen_ex = screening_cfg.get("max_examples")
    if isinstance(max_screen_ex, int) and max_screen_ex > 0:
        discovery_rows = discovery_rows[:max_screen_ex]
    max_interv_ex = interv_cfg.get("max_examples")
    if isinstance(max_interv_ex, int) and max_interv_ex > 0:
        eval_rows = eval_rows[:max_interv_ex]
        contrast_rows = contrast_rows[:max_interv_ex]
        related_rows = related_rows[:max_interv_ex]

    assert_disjoint_discovery_eval(
        discovery_ids=[r["id"] for r in discovery_rows],
        eval_ids=[r["id"] for r in eval_rows],
        discovery_prompts=[r["prompt"] for r in discovery_rows],
        eval_prompts=[r["prompt"] for r in eval_rows],
    )
    _assert_problem_keys_disjoint(discovery_rows, eval_rows)

    # 3. Stage 1: EAP screening across all checkpoints on discovery split
    model_cfg = cfg.get("model")
    eap_records: list[dict[str, Any]] = []
    digit_scores_by_comp: dict[str, list[float]] = {}
    carry_scores_by_comp: dict[str, list[float]] = {}
    all_model_components: list[str] | None = None
    total_digit_probes = 0
    total_carry_probes = 0

    for entry_idx, entry in enumerate(manifest_entries):
        adapter = load_model_for_causal(
            entry["checkpoint_path"],
            model_cfg=model_cfg,
            device=device,
            dtype=dtype,
        )
        if all_model_components is None:
            all_model_components = list(adapter.all_component_ids)

        recs, probe_summary = run_eap_screening(
            adapter,
            examples=discovery_rows,
            split=discovery_split_name,
            component_types=component_types,
            run_id=str(entry["run_id"]),
            condition=str(entry["condition"]),
            seed=int(entry["seed"]),
            step=int(entry["step"]),
            bootstrap_samples=bootstrap_samples,
            batch_size=screening_batch_size,
            rng_seed=seed + entry_idx * 101,
        )
        eap_records.extend(recs)
        total_digit_probes = max(total_digit_probes, int(probe_summary["digit_count"]))
        total_carry_probes = max(total_carry_probes, int(probe_summary["carry_count"]))

        for cid, val in probe_summary["digit_scores"].items():
            digit_scores_by_comp.setdefault(cid, []).append(float(val))
        for cid, val in probe_summary["carry_scores"].items():
            carry_scores_by_comp.setdefault(cid, []).append(float(val))

        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert all_model_components is not None
    candidate_components = select_top_k_candidates(
        eap_records,
        max_candidate_components=max_candidates,
        digit_scores_by_comp=digit_scores_by_comp,
        carry_scores_by_comp=carry_scores_by_comp,
    )

    # Select random controls strictly outside candidate_components
    unselected_pool = sorted(set(all_model_components) - set(candidate_components))
    ctrl_rng = np.random.Generator(np.random.PCG64(seed + 7919))
    random_controls: list[str] = []
    if unselected_pool:
        pick_count = min(int(num_random_controls), len(unselected_pool))
        chosen_idx = ctrl_rng.choice(len(unselected_pool), size=pick_count, replace=False)
        random_controls.extend(unselected_pool[int(i)] for i in sorted(chosen_idx))
    extra_needed = int(num_random_controls) - len(random_controls)
    for k in range(extra_needed):
        random_controls.append(f"L0.RAND{k}")

    # 4. Stage 2: Exact interventions across eval, contrast, and related splits
    eval_split_pairs = [
        (eval_split_name, eval_rows),
        (contrast_split_name, contrast_rows),
        (related_split_name, related_rows),
    ]
    exact_records: list[dict[str, Any]] = []
    for entry_idx, entry in enumerate(manifest_entries):
        adapter = load_model_for_causal(
            entry["checkpoint_path"],
            model_cfg=model_cfg,
            device=device,
            dtype=dtype,
        )
        for split_offset, (split_name, split_rows) in enumerate(eval_split_pairs):
            recs = run_exact_interventions(
                adapter,
                examples=split_rows,
                split=split_name,
                candidate_components=candidate_components,
                random_control_components=random_controls,
                metric_types=metric_types,
                replacement_types=replacement_types,
                run_id=str(entry["run_id"]),
                condition=str(entry["condition"]),
                seed=int(entry["seed"]),
                step=int(entry["step"]),
                bootstrap_samples=bootstrap_samples,
                batch_size=interv_batch_size,
                rng_seed=seed + entry_idx * 1009 + split_offset * 37,
            )
            exact_records.extend(recs)

        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5. Stage 3: Independent causal change-point detection & Zhang-Nanda validation
    all_records = eap_records + exact_records
    updated_records = detect_causal_change_points(
        all_records, prereg["change_point_rule"]["causal"]
    )
    validate_causal_results(
        updated_records,
        require_exact_patching=True,
        require_random_control=True,
        require_multiple_replacements=True,
    )
    ctrl_report = evaluate_reliability_controls(
        updated_records, disjoint_discovery_eval=True
    )

    digit_top = sorted(
        digit_scores_by_comp.keys(),
        key=lambda c: (-max(abs(v) for v in digit_scores_by_comp[c]), c),
    )[:max_candidates]
    carry_top = sorted(
        carry_scores_by_comp.keys(),
        key=lambda c: (-max(abs(v) for v in carry_scores_by_comp[c]), c),
    )[:max_candidates]

    control_summary = {
        **ctrl_report,
        "screened_operations": ["digit", "carry"],
        "operation_probe_counts": {
            "digit": total_digit_probes,
            "carry": total_carry_probes,
        },
        "digit_top_components": digit_top,
        "carry_top_components": carry_top,
        "selected_candidate_components": candidate_components,
        "random_control_components": random_controls,
        "max_candidate_components_budget": prereg_max_cand,
        "preregistration_hash": prereg_hash,
        "seed": seed,
        "num_checkpoints": len(manifest_entries),
        "num_records": len(updated_records),
    }

    # 6. Stage 4: Write deterministic outputs
    outputs_dir = Path(paths["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    jsonl_out = outputs_dir / "causal_results.jsonl"
    with jsonl_out.open("w", encoding="utf-8") as handle:
        for rec in updated_records:
            handle.write(json.dumps(rec, sort_keys=True, ensure_ascii=False))
            handle.write("\n")

    parquet_out = outputs_dir / "causal_results.parquet"
    pd.DataFrame(updated_records).to_parquet(parquet_out, index=False)

    summary_out = outputs_dir / "causal_control_summary.json"
    summary_out.write_text(
        json.dumps(control_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    return {
        "causal_results_jsonl": str(jsonl_out),
        "causal_results_parquet": str(parquet_out),
        "causal_control_summary_json": str(summary_out),
        "control_summary": control_summary,
        "num_records": len(updated_records),
    }
