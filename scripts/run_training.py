#!/usr/bin/env python3
"""CLI entrypoint for Milestone M3: GRPO calibration, SFT prep, and branched RLVR vs. SFT."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping

import torch
import yaml

from aaai_rlvr_llc.env.guards import (
    ALLOWED_REMOTE_PREFIX,
    assert_not_ssh_config,
    validate_remote_path,
)
from aaai_rlvr_llc.env.paths import resolve_runtime_paths
from aaai_rlvr_llc.training import (
    build_backbone_and_tokenizer,
    compute_canonical_sha256,
    compute_file_sha256,
    compute_training_comparison,
    configure_hf_cache_env,
    evaluate_grpo_calibration,
    evaluate_model_on_split,
    load_manifest,
    load_split_records,
    resolve_device_and_dtype,
    run_branched_condition,
    run_brief_sft_preparation,
    sample_grpo_calibration_groups,
    save_backbone_checkpoint,
    save_manifest_atomic,
    validate_comparison_summary,
    validate_manifest,
    validate_model_tier,
    verify_unique_answer_format,
)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_num(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _validate_preregistration_schema(prereg: Mapping[str, Any]) -> str:
    """Validate ``preregistration.json`` using ``pilot`` if available + strict schema checks."""
    if not isinstance(prereg, Mapping):
        raise ValueError("preregistration.json must be a JSON object.")

    try:
        from aaai_rlvr_llc.pilot import validate_preregistration  # type: ignore[import-not-found]
    except Exception:
        validate_preregistration = None

    if validate_preregistration is not None:
        validate_preregistration(dict(prereg))

    required = {
        "locked_at_utc",
        "change_point_rule",
        "matching_window_checkpoints",
        "sgld_calibration",
        "budgets",
    }
    missing = required - set(prereg.keys())
    if missing:
        raise ValueError(f"preregistration.json missing keys: {sorted(missing)}")

    locked_at = prereg["locked_at_utc"]
    if not isinstance(locked_at, str) or not locked_at.strip():
        raise ValueError("preregistration.locked_at_utc must be non-empty ISO8601 str.")
    datetime.fromisoformat(locked_at.replace("Z", "+00:00"))

    cp_rule = prereg["change_point_rule"]
    if not isinstance(cp_rule, Mapping) or not {"llc", "causal"}.issubset(cp_rule.keys()):
        raise ValueError("preregistration.change_point_rule must contain 'llc' and 'causal'.")
    for branch in ("llc", "causal"):
        rule = cp_rule[branch]
        if not isinstance(rule, Mapping):
            raise ValueError(f"change_point_rule.{branch} must be a mapping.")
        for k in ("method", "statistic", "threshold", "min_delta", "persistence_steps"):
            if k not in rule:
                raise ValueError(f"change_point_rule.{branch} missing {k!r}.")
        if not isinstance(rule["method"], str) or not rule["method"].strip():
            raise ValueError(f"change_point_rule.{branch}.method invalid.")
        if not isinstance(rule["statistic"], str) or not rule["statistic"].strip():
            raise ValueError(f"change_point_rule.{branch}.statistic invalid.")
        if not _is_num(rule["threshold"]):
            raise ValueError(f"change_point_rule.{branch}.threshold invalid.")
        if not _is_num(rule["min_delta"]) or float(rule["min_delta"]) < 0.0:
            raise ValueError(f"change_point_rule.{branch}.min_delta invalid.")
        if not _is_strict_int(rule["persistence_steps"]) or int(rule["persistence_steps"]) < 1:
            raise ValueError(f"change_point_rule.{branch}.persistence_steps invalid.")

    window = prereg["matching_window_checkpoints"]
    if not _is_strict_int(window) or int(window) < 0:
        raise ValueError("preregistration.matching_window_checkpoints must be int >= 0.")

    sgld_cal = prereg["sgld_calibration"]
    if not isinstance(sgld_cal, Mapping):
        raise ValueError("preregistration.sgld_calibration must be a mapping.")
    for req_sgld in ("nll", "regret", "nbeta0_separation_threshold", "max_chain_cv"):
        if req_sgld not in sgld_cal:
            raise ValueError(f"sgld_calibration missing {req_sgld!r}.")
    for obj in ("nll", "regret"):
        sub = sgld_cal[obj]
        if not isinstance(sub, Mapping):
            raise ValueError(f"sgld_calibration.{obj} must be a mapping.")
        for k in ("lr", "n_beta", "gamma", "num_chains", "burnin", "draws"):
            if k not in sub:
                raise ValueError(f"sgld_calibration.{obj} missing {k!r}.")

    budgets = prereg["budgets"]
    if not isinstance(budgets, Mapping):
        raise ValueError("preregistration.budgets must be a mapping.")
    for k in ("num_runs_per_condition", "checkpoint_interval_steps", "max_candidate_components"):
        if k not in budgets or not _is_strict_int(budgets[k]):
            raise ValueError(f"preregistration.budgets.{k} must be an int.")
    if int(budgets["num_runs_per_condition"]) < 3:
        raise ValueError("preregistration.budgets.num_runs_per_condition must be >= 3.")
    if int(budgets["checkpoint_interval_steps"]) < 1:
        raise ValueError("preregistration.budgets.checkpoint_interval_steps must be >= 1.")
    if int(budgets["max_candidate_components"]) < 1:
        raise ValueError("preregistration.budgets.max_candidate_components must be >= 1.")

    core = {k: v for k, v in prereg.items() if k != "preregistration_hash"}
    computed_hash = compute_canonical_sha256(core)
    recorded_hash = prereg.get("preregistration_hash")
    if recorded_hash is not None:
        if not isinstance(recorded_hash, str) or recorded_hash != computed_hash:
            raise ValueError(
                "preregistration.json preregistration_hash mismatch against canonical content."
            )
    return computed_hash


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=False),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _resolve_config_paths(cfg: Mapping[str, Any]) -> dict[str, Path]:
    paths_cfg = cfg.get("paths") or {}
    cfg_remote_raw = paths_cfg.get("remote_root")
    if cfg_remote_raw:
        cfg_remote_resolved = Path(cfg_remote_raw).expanduser().resolve(strict=False)
        assert_not_ssh_config(cfg_remote_resolved)
        is_sdb1_remote = cfg_remote_resolved.is_relative_to(ALLOWED_REMOTE_PREFIX)
        runtime = resolve_runtime_paths(
            remote_root=cfg_remote_resolved if is_sdb1_remote else None,
            artifacts_dir=paths_cfg.get("artifacts_dir"),
            mode="remote" if is_sdb1_remote else "local",
        )
    else:
        runtime = resolve_runtime_paths(
            artifacts_dir=paths_cfg.get("artifacts_dir"),
            mode="auto",
        )

    remote_root = (
        Path(paths_cfg["remote_root"]).expanduser().resolve(strict=False)
        if paths_cfg.get("remote_root")
        else runtime.storage_root
    )
    checkpoints_dir = (
        Path(paths_cfg["checkpoints_dir"]).expanduser().resolve(strict=False)
        if paths_cfg.get("checkpoints_dir")
        else runtime.checkpoints_dir
    )
    manifest_path = (
        Path(paths_cfg["manifest_path"]).expanduser().resolve(strict=False)
        if paths_cfg.get("manifest_path")
        else (checkpoints_dir / "manifest.json")
    )
    logs_dir = (
        Path(paths_cfg["logs_dir"]).expanduser().resolve(strict=False)
        if paths_cfg.get("logs_dir")
        else runtime.logs_dir
    )
    outputs_dir = (
        Path(paths_cfg["outputs_dir"]).expanduser().resolve(strict=False)
        if paths_cfg.get("outputs_dir")
        else runtime.outputs_dir
    )
    hf_cache_dir = (
        Path(paths_cfg["hf_cache_dir"]).expanduser().resolve(strict=False)
        if paths_cfg.get("hf_cache_dir")
        else runtime.hf_home
    )
    data_dir = (
        Path(paths_cfg["data_dir"]).expanduser().resolve(strict=False)
        if paths_cfg.get("data_dir")
        else (runtime.storage_root / "data")
    )
    preregistration_path = (
        Path(paths_cfg["preregistration_path"]).expanduser().resolve(strict=False)
        if paths_cfg.get("preregistration_path")
        else runtime.preregistration_path
    )

    for p in (
        remote_root,
        checkpoints_dir,
        manifest_path,
        logs_dir,
        outputs_dir,
        hf_cache_dir,
        data_dir,
        preregistration_path,
    ):
        assert_not_ssh_config(p)

    if paths_cfg.get("remote_root"):
        validate_remote_path(
            checkpoints_dir, allowed_root=remote_root, name="checkpoints_dir"
        )
        validate_remote_path(
            manifest_path, allowed_root=remote_root, name="manifest_path"
        )

    configure_hf_cache_env(
        hf_cache_dir,
        remote_root=remote_root if paths_cfg.get("remote_root") else None,
    )

    for d in (checkpoints_dir, logs_dir, outputs_dir):
        d.mkdir(parents=True, exist_ok=True)

    return {
        "remote_root": remote_root,
        "checkpoints_dir": checkpoints_dir,
        "manifest_path": manifest_path,
        "logs_dir": logs_dir,
        "outputs_dir": outputs_dir,
        "hf_cache_dir": hf_cache_dir,
        "data_dir": data_dir,
        "preregistration_path": preregistration_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run M3 pretrained calibration, SFT preparation, and branched GRPO/SFT."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to pretrained_grpo.yaml or pretrained_sft.yaml config file.",
    )
    args = parser.parse_args(argv)

    config_path = args.config.expanduser().resolve(strict=False)
    if not config_path.is_file():
        print(f"ERROR: Config file not found: {config_path}", file=sys.stderr)
        return 1

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or not cfg:
        print(f"ERROR: Config must be a non-empty YAML mapping: {config_path}", file=sys.stderr)
        return 1

    try:
        condition = str(cfg.get("condition", "rlvr")).strip().lower()
        if condition not in ("rlvr", "sft"):
            raise ValueError(f"Unsupported training condition {condition!r}; expected 'rlvr' or 'sft'.")

        model_cfg = cfg.get("model")
        if not isinstance(model_cfg, Mapping):
            raise ValueError("Config missing 'model' mapping.")
        validate_model_tier(model_cfg)

        paths = _resolve_config_paths(cfg)
        prereg_path = paths["preregistration_path"]
        if not prereg_path.is_file():
            raise ValueError(f"Locked preregistration.json missing at {prereg_path}")
        prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
        prereg_hash = _validate_preregistration_schema(prereg)

        budgets = prereg["budgets"]
        prereg_min_runs = int(budgets["num_runs_per_condition"])
        checkpoint_interval_steps = int(budgets["checkpoint_interval_steps"])
        max_candidate_components = int(budgets["max_candidate_components"])

        training_cfg = dict(cfg.get("training") or {})
        raw_seeds = cfg.get("seeds")
        if raw_seeds is None:
            raw_seeds = [cfg.get("seed", 42)]
        seeds = [int(s) for s in raw_seeds]
        num_runs = int(training_cfg.get("num_runs_per_condition", len(seeds)))
        if num_runs < 3 or num_runs < prereg_min_runs:
            raise ValueError(
                f"num_runs_per_condition={num_runs} violates >= max(3, {prereg_min_runs})."
            )
        if len(set(seeds[:num_runs])) < num_runs:
            raise ValueError(
                f"At least {num_runs} distinct seeds are required; got {seeds}."
            )
        selected_seeds = seeds[:num_runs]

        data_dir = paths["data_dir"]
        cal_examples = load_split_records(data_dir / "calibration.jsonl")
        train_examples = load_split_records(data_dir / "train.jsonl")
        eval_examples = load_split_records(data_dir / "eval.jsonl")

        device, dtype = resolve_device_and_dtype(
            str(cfg.get("device", "cpu")),
            str(cfg.get("dtype", "float32")),
        )
    except Exception as exc:
        print(f"ERROR: Pre-flight validation failed: {exc}", file=sys.stderr)
        return 1

    manifest_path = paths["manifest_path"]
    checkpoints_dir = paths["checkpoints_dir"]
    outputs_dir = paths["outputs_dir"]
    logs_dir = paths["logs_dir"]
    hf_cache_dir = paths["hf_cache_dir"]

    existing_manifest: dict[str, Any] | None = None
    if manifest_path.is_file():
        try:
            loaded = load_manifest(manifest_path)
            if loaded.get("preregistration_hash") == prereg_hash:
                existing_manifest = loaded
        except Exception:
            existing_manifest = None

    existing_entries: list[dict[str, Any]] = []
    if existing_manifest is not None:
        existing_entries = list(existing_manifest.get("entries", []))

    existing_other_entries = [
        e for e in existing_entries if e.get("condition") not in (condition, "prepared")
    ]
    existing_prepared_entries = [
        e for e in existing_entries if e.get("condition") == "prepared"
    ]

    reuse_existing_prepared = (
        existing_manifest is not None
        and bool(existing_prepared_entries)
        and (condition == "sft" or any(e.get("condition") == "sft" for e in existing_entries))
    )

    prepared_ckpt_path: Path | None = None
    prepared_ckpt_hash: str | None = None
    prepared_entry: dict[str, Any] | None = None

    if reuse_existing_prepared and existing_manifest is not None:
        cand_path = Path(str(existing_manifest.get("prepared_checkpoint_path", "")))
        cand_hash = str(existing_manifest.get("prepared_checkpoint_hash", ""))
        if cand_path.is_file() and compute_file_sha256(cand_path) == cand_hash:
            prepared_ckpt_path = cand_path
            prepared_ckpt_hash = cand_hash
            prepared_entry = dict(existing_prepared_entries[0])

    if prepared_ckpt_path is None or prepared_ckpt_hash is None or prepared_entry is None:
        torch.manual_seed(int(cfg.get("seed", selected_seeds[0])))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(cfg.get("seed", selected_seeds[0])))

        base_model, tokenizer, _ = build_backbone_and_tokenizer(
            model_cfg,
            device=device,
            dtype=dtype,
            hf_cache_dir=hf_cache_dir,
        )

        cal_cfg = dict(cfg.get("calibration") or {})
        min_mixed_frac = float(cal_cfg.get("min_mixed_reward_fraction", 0.1))
        cal_group_size = int(cal_cfg.get("group_size", training_cfg.get("group_size", 4)))
        brief_sft_steps = int(cal_cfg.get("brief_sft_prep_steps", 4))
        cal_max_examples = cal_cfg.get("max_eval_examples", 32)
        max_new_tokens = int(model_cfg.get("max_new_tokens", 12))
        max_seq_len = int(model_cfg.get("max_seq_len", 128))

        unique_format_ok = verify_unique_answer_format(cal_examples)
        if not unique_format_ok:
            print(
                "ERROR: Calibration split failed unique canonical answer format check.",
                file=sys.stderr,
            )
            return 1

        baseline_acc, baseline_reward = evaluate_model_on_split(
            base_model,
            tokenizer,
            cal_examples,
            max_examples=int(cal_max_examples) if cal_max_examples else None,
            max_new_tokens=max_new_tokens,
            max_seq_len=max_seq_len,
        )
        rewards_per_group = sample_grpo_calibration_groups(
            base_model,
            tokenizer,
            cal_examples,
            group_size=cal_group_size,
            max_examples=int(cal_max_examples) if cal_max_examples else None,
            max_new_tokens=max_new_tokens,
            max_seq_len=max_seq_len,
        )
        cal_metrics = evaluate_grpo_calibration(
            rewards_per_group,
            min_mixed_reward_fraction=min_mixed_frac,
        )

        sft_prep_history: list[dict[str, Any]] = []
        steps_executed = 0
        if condition == "rlvr" and cal_metrics["needs_sft_prep"] and brief_sft_steps > 0:
            sft_prep_history = run_brief_sft_preparation(
                base_model,
                tokenizer,
                train_examples,
                steps=brief_sft_steps,
                batch_size=int(cal_cfg.get("batch_size", training_cfg.get("batch_size", 8))),
                micro_batch_size=cal_cfg.get(
                    "micro_batch_size", training_cfg.get("micro_batch_size")
                ),
                lr=float(cal_cfg.get("lr", training_cfg.get("lr", 5e-4))),
                max_seq_len=max_seq_len,
                use_8bit_adam=bool(model_cfg.get("use_8bit_adam", True)),
                seed=int(cfg.get("seed", selected_seeds[0])),
            )
            steps_executed = brief_sft_steps

        prepared_ckpt_path = save_backbone_checkpoint(
            base_model,
            tokenizer,
            checkpoints_dir / "prepared",
            metadata={
                "run_id": "prep_0",
                "condition": "prepared",
                "seed": int(cfg.get("seed", selected_seeds[0])),
                "brief_sft_prep_steps_executed": steps_executed,
            },
        )
        prepared_ckpt_hash = compute_file_sha256(prepared_ckpt_path)

        eval_max = training_cfg.get("eval_max_examples")
        prep_eval_acc, prep_eval_reward = evaluate_model_on_split(
            base_model,
            tokenizer,
            eval_examples,
            max_examples=int(eval_max) if eval_max else None,
            max_new_tokens=max_new_tokens,
            max_seq_len=max_seq_len,
        )
        prepared_entry = {
            "run_id": "prep_0",
            "condition": "prepared",
            "seed": int(cfg.get("seed", selected_seeds[0])),
            "step": 0,
            "tokens_seen": 0,
            "eval_acc": float(prep_eval_acc),
            "eval_reward": float(prep_eval_reward),
            "checkpoint_path": str(prepared_ckpt_path),
            "checkpoint_hash": prepared_ckpt_hash,
            "is_supplemental_near_change": False,
        }

        calibration_summary = {
            "condition": condition,
            "model_name_or_path": str(model_cfg.get("name_or_path", "")),
            "unique_answer_format": bool(unique_format_ok),
            "baseline_acc": float(baseline_acc),
            "baseline_reward": float(baseline_reward),
            "mixed_group_fraction": float(cal_metrics["mixed_group_fraction"]),
            "needs_sft_prep": bool(cal_metrics["needs_sft_prep"]),
            "mean_reward": float(cal_metrics["mean_reward"]),
            "zero_variance": bool(cal_metrics["zero_variance"]),
            "room_for_improvement": float(cal_metrics["room_for_improvement"]),
            "min_mixed_reward_fraction": float(min_mixed_frac),
            "brief_sft_prep_steps_executed": int(steps_executed),
            "checkpoint_interval_steps": int(checkpoint_interval_steps),
            "max_candidate_components": int(max_candidate_components),
            "prepared_checkpoint_path": str(prepared_ckpt_path),
            "prepared_checkpoint_hash": prepared_ckpt_hash,
        }
        _atomic_write_json(outputs_dir / "calibration_summary.json", calibration_summary)
        _atomic_write_json(
            logs_dir / "calibration_log.json",
            {
                "summary": calibration_summary,
                "rewards_per_group": rewards_per_group,
                "sft_prep_history": sft_prep_history,
            },
        )

    new_entries, run_logs = run_branched_condition(
        condition=condition,
        seeds=selected_seeds,
        prepared_checkpoint_path=prepared_ckpt_path,
        train_examples=train_examples,
        eval_examples=eval_examples,
        checkpoints_dir=checkpoints_dir,
        training_cfg=training_cfg,
        model_cfg=model_cfg,
        device=device,
        dtype=dtype,
        checkpoint_interval_steps=checkpoint_interval_steps,
        hf_cache_dir=hf_cache_dir,
    )

    merged_entries = [prepared_entry, *existing_other_entries, *new_entries]
    validate_manifest(merged_entries, min_seeds_per_condition=prereg_min_runs)

    manifest_payload = {
        "prepared_checkpoint_path": str(prepared_ckpt_path),
        "prepared_checkpoint_hash": prepared_ckpt_hash,
        "preregistration_hash": prereg_hash,
        "entries": merged_entries,
    }
    save_manifest_atomic(manifest_path, manifest_payload)

    comparison = compute_training_comparison(merged_entries)
    validate_comparison_summary(comparison)
    _atomic_write_json(outputs_dir / "training_comparison_summary.json", comparison)

    _atomic_write_json(
        logs_dir / f"training_{condition}_log.json",
        {
            "condition": condition,
            "seeds": selected_seeds,
            "prepared_checkpoint_path": str(prepared_ckpt_path),
            "prepared_checkpoint_hash": prepared_ckpt_hash,
            "runs": run_logs,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
