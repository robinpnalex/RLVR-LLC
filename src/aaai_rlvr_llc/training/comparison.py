"""Separate matched-performance and matched-compute comparisons for RLVR vs. SFT."""

from __future__ import annotations

import math
from statistics import mean, pstdev
from typing import Any, Mapping, Sequence

from aaai_rlvr_llc.training.manifest import extract_manifest_entries


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _check_nested_finite(obj: Any, path: str) -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value at {path}: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _check_nested_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, Sequence):
        for idx, v in enumerate(obj):
            _check_nested_finite(v, f"{path}[{idx}]")


def _group_by_condition_and_seed(
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, dict[int, list[dict[str, Any]]]]:
    grouped: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for entry in entries:
        cond = str(entry["condition"])
        if cond not in ("rlvr", "sft"):
            continue
        seed = int(entry["seed"])
        grouped.setdefault(cond, {}).setdefault(seed, []).append(dict(entry))

    for cond_map in grouped.values():
        for seed, run_entries in cond_map.items():
            run_entries.sort(key=lambda e: (int(e["step"]), int(e["tokens_seen"])))
    return grouped


def compute_training_comparison(
    manifest_or_entries: Sequence[Mapping[str, Any]] | Mapping[str, Any],
) -> dict[str, Any]:
    """Compute separate ``matched_performance`` and ``matched_compute`` summaries.

    Per ``research-proposal.pdf`` §3.1, comparisons at similar performance and at
    similar computational budgets are always computed and reported separately.
    """
    entries = extract_manifest_entries(manifest_or_entries)
    grouped = _group_by_condition_and_seed(entries)
    available_conditions = [c for c in ("rlvr", "sft") if c in grouped and grouped[c]]

    if not available_conditions:
        raise ValueError(
            "Cannot compute training comparison without at least one 'rlvr' or 'sft' entry."
        )

    # 1. Matched-Compute Regime (equal tokens_seen budget)
    max_tokens_per_cond = {
        cond: max(
            int(e["tokens_seen"])
            for seed_entries in grouped[cond].values()
            for e in seed_entries
        )
        for cond in available_conditions
    }
    if len(available_conditions) == 2:
        target_tokens_seen = min(
            max_tokens_per_cond["rlvr"], max_tokens_per_cond["sft"]
        )
    else:
        target_tokens_seen = max_tokens_per_cond[available_conditions[0]]

    mc_by_condition: dict[str, Any] = {}
    for cond in available_conditions:
        selected: list[dict[str, Any]] = []
        for seed_entries in grouped[cond].values():
            within_budget = [
                e for e in seed_entries if int(e["tokens_seen"]) <= target_tokens_seen
            ]
            chosen = (
                max(
                    within_budget,
                    key=lambda e: (int(e["tokens_seen"]), int(e["step"])),
                )
                if within_budget
                else seed_entries[0]
            )
            selected.append(chosen)

        accs = [float(e["eval_acc"]) for e in selected]
        rewards = [float(e["eval_reward"]) for e in selected]
        tokens = [float(e["tokens_seen"]) for e in selected]
        steps = [float(e["step"]) for e in selected]
        mc_by_condition[cond] = {
            "num_seeds": len(selected),
            "mean_eval_acc": float(mean(accs)),
            "std_eval_acc": float(pstdev(accs)) if len(accs) > 1 else 0.0,
            "mean_eval_reward": float(mean(rewards)),
            "std_eval_reward": float(pstdev(rewards)) if len(rewards) > 1 else 0.0,
            "mean_tokens_seen": float(mean(tokens)),
            "mean_step": float(mean(steps)),
        }

    matched_compute: dict[str, Any] = {
        "regime": "matched_compute",
        "budget_metric": "tokens_seen",
        "target_tokens_seen": int(target_tokens_seen),
        "conditions": mc_by_condition,
    }
    if "rlvr" in mc_by_condition and "sft" in mc_by_condition:
        matched_compute["acc_delta_rlvr_minus_sft"] = float(
            mc_by_condition["rlvr"]["mean_eval_acc"]
            - mc_by_condition["sft"]["mean_eval_acc"]
        )
        matched_compute["reward_delta_rlvr_minus_sft"] = float(
            mc_by_condition["rlvr"]["mean_eval_reward"]
            - mc_by_condition["sft"]["mean_eval_reward"]
        )

    # 2. Matched-Performance Regime (compute required to reach shared target accuracy)
    peak_mean_acc_per_cond: dict[str, float] = {}
    for cond in available_conditions:
        per_seed_peaks = [
            max(float(e["eval_acc"]) for e in seed_entries)
            for seed_entries in grouped[cond].values()
        ]
        peak_mean_acc_per_cond[cond] = float(mean(per_seed_peaks))

    if len(available_conditions) == 2:
        target_eval_acc = min(
            peak_mean_acc_per_cond["rlvr"], peak_mean_acc_per_cond["sft"]
        )
    else:
        target_eval_acc = peak_mean_acc_per_cond[available_conditions[0]]

    mp_by_condition: dict[str, Any] = {}
    for cond in available_conditions:
        selected_mp: list[dict[str, Any]] = []
        reached_count = 0
        for seed_entries in grouped[cond].values():
            hits = [
                e
                for e in seed_entries
                if float(e["eval_acc"]) >= target_eval_acc - 1e-12
            ]
            if hits:
                chosen = min(hits, key=lambda e: (int(e["step"]), int(e["tokens_seen"])))
                reached_count += 1
            else:
                chosen = max(
                    seed_entries,
                    key=lambda e: (float(e["eval_acc"]), -int(e["step"])),
                )
            selected_mp.append(chosen)

        tokens_mp = [float(e["tokens_seen"]) for e in selected_mp]
        steps_mp = [float(e["step"]) for e in selected_mp]
        accs_mp = [float(e["eval_acc"]) for e in selected_mp]
        rewards_mp = [float(e["eval_reward"]) for e in selected_mp]
        mp_by_condition[cond] = {
            "num_seeds": len(selected_mp),
            "seeds_reached_target": int(reached_count),
            "mean_tokens_to_target": float(mean(tokens_mp)),
            "std_tokens_to_target": (
                float(pstdev(tokens_mp)) if len(tokens_mp) > 1 else 0.0
            ),
            "mean_steps_to_target": float(mean(steps_mp)),
            "mean_achieved_acc": float(mean(accs_mp)),
            "mean_achieved_reward": float(mean(rewards_mp)),
        }

    matched_performance: dict[str, Any] = {
        "regime": "matched_performance",
        "performance_metric": "eval_acc",
        "target_eval_acc": float(target_eval_acc),
        "conditions": mp_by_condition,
    }
    if "rlvr" in mp_by_condition and "sft" in mp_by_condition:
        rlvr_tok = mp_by_condition["rlvr"]["mean_tokens_to_target"]
        sft_tok = mp_by_condition["sft"]["mean_tokens_to_target"]
        matched_performance["tokens_saved_rlvr_vs_sft"] = float(sft_tok - rlvr_tok)
        matched_performance["compute_ratio_rlvr_over_sft"] = (
            float(rlvr_tok / sft_tok) if sft_tok > 0.0 else None
        )

    return {
        "matched_performance": matched_performance,
        "matched_compute": matched_compute,
    }


def validate_comparison_summary(summary: Mapping[str, Any]) -> None:
    """Validate that ``matched_performance`` and ``matched_compute`` are separate and non-conflated."""
    if not isinstance(summary, Mapping):
        raise ValueError(
            f"Comparison summary must be a mapping, got {type(summary).__name__}."
        )
    if "matched_performance" not in summary or "matched_compute" not in summary:
        raise ValueError(
            "Comparison summary must report both 'matched_performance' and 'matched_compute' separately."
        )

    mp = summary["matched_performance"]
    mc = summary["matched_compute"]

    if not isinstance(mp, Mapping) or len(mp) == 0:
        raise ValueError("'matched_performance' must be a non-empty mapping.")
    if not isinstance(mc, Mapping) or len(mc) == 0:
        raise ValueError("'matched_compute' must be a non-empty mapping.")
    if mp is mc or dict(mp) == dict(mc):
        raise ValueError(
            "'matched_performance' and 'matched_compute' cannot reference or duplicate the same object."
        )

    _check_nested_finite(mp, "matched_performance")
    _check_nested_finite(mc, "matched_compute")
