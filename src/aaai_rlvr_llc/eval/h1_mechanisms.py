"""H1: Mechanistic classification of strengthening vs. recruitment vs. unresolved."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def _ci_excludes_zero(rec: Mapping[str, Any], min_effect: float) -> bool:
    low = float(rec.get("effect_ci_low", 0.0))
    high = float(rec.get("effect_ci_high", 0.0))
    mean = float(rec.get("effect_mean", 0.0))
    return abs(mean) >= min_effect and (low > 0.0 or high < 0.0)


def classify_h1_mechanisms(
    causal_records: Sequence[Mapping[str, Any]],
    *,
    baseline_effect_threshold: float = 0.05,
    delta_threshold: float = 0.03,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Classify components into ``strengthening``, ``recruitment``, or ``unresolved``.

    Enforces ``research-proposal.pdf §4`` caveats:
    - Larger ablation effects alone are insufficient (requires ``act_patch`` or ``path_patch``).
    - An undetected baseline role does not establish absence (logged as ``unresolved``).
    """
    # Group non-control records by (run_id, condition, seed, component_id)
    grouped: dict[tuple[str, str, int, str], list[Mapping[str, Any]]] = {}
    for rec in causal_records:
        if bool(rec.get("is_random_control", False)):
            continue
        key = (
            str(rec["run_id"]),
            str(rec["condition"]),
            int(rec["seed"]),
            str(rec["component_id"]),
        )
        grouped.setdefault(key, []).append(rec)

    classifications: list[dict[str, Any]] = []
    unresolved_log: list[dict[str, Any]] = []

    for (run_id, condition, seed, comp_id), recs in sorted(grouped.items()):
        steps = sorted({int(r["step"]) for r in recs})
        if not steps:
            continue
        first_step, last_step = steps[0], steps[-1]

        # Separate exact patching/path patching vs ablation-only
        exact_target_first = [
            r for r in recs
            if int(r["step"]) == first_step
            and str(r.get("split", "")) in {"eval", "contrast"}
            and str(r.get("metric_type", "")) in {"act_patch", "path_patch"}
        ]
        exact_target_last = [
            r for r in recs
            if int(r["step"]) == last_step
            and str(r.get("split", "")) in {"eval", "contrast"}
            and str(r.get("metric_type", "")) in {"act_patch", "path_patch"}
        ]
        exact_related_first = [
            r for r in recs
            if int(r["step"]) == first_step
            and str(r.get("split", "")) == "related"
            and str(r.get("metric_type", "")) in {"act_patch", "path_patch"}
        ]
        ablation_only_last = [
            r for r in recs
            if int(r["step"]) == last_step
            and str(r.get("metric_type", "")) == "ablation"
        ]

        base_target_eff = (
            float(np.mean([abs(float(r["effect_mean"])) for r in exact_target_first]))
            if exact_target_first
            else 0.0
        )
        final_target_eff = (
            float(np.mean([abs(float(r["effect_mean"])) for r in exact_target_last]))
            if exact_target_last
            else 0.0
        )
        base_related_eff = (
            float(np.mean([abs(float(r["effect_mean"])) for r in exact_related_first]))
            if exact_related_first
            else 0.0
        )

        has_exact_target_base = any(
            _ci_excludes_zero(r, baseline_effect_threshold) for r in exact_target_first
        )
        has_exact_target_final = any(
            _ci_excludes_zero(r, baseline_effect_threshold) for r in exact_target_last
        )
        has_exact_related_base = any(
            _ci_excludes_zero(r, baseline_effect_threshold) for r in exact_related_first
        )
        target_delta = final_target_eff - base_target_eff

        if not exact_target_last and ablation_only_last:
            label = "unresolved"
            reason = "ablation_only_insufficient"
        elif has_exact_target_base and target_delta >= delta_threshold and has_exact_target_final:
            label = "strengthening"
            reason = "established_target_role_increased_via_exact_patching"
        elif (
            not has_exact_target_base
            and has_exact_related_base
            and has_exact_target_final
            and target_delta >= delta_threshold
        ):
            label = "recruitment"
            reason = "established_related_task_role_joined_target_pathway"
        else:
            label = "unresolved"
            reason = (
                "undetected_baseline_role_does_not_establish_absence"
                if (not has_exact_target_base and not has_exact_related_base and has_exact_target_final)
                else "no_confirmed_strengthening_or_recruitment_shift"
            )

        row = {
            "run_id": run_id,
            "condition": condition,
            "seed": seed,
            "component_id": comp_id,
            "classification": label,
            "reason": reason,
            "baseline_target_effect": base_target_eff,
            "final_target_effect": final_target_eff,
            "target_effect_delta": target_delta,
            "baseline_related_effect": base_related_eff,
            "first_step": first_step,
            "last_step": last_step,
        }
        classifications.append(row)
        if label == "unresolved":
            unresolved_log.append({"type": "unresolved_h1_mechanism", **row})

    counts = {
        "strengthening": sum(1 for c in classifications if c["classification"] == "strengthening"),
        "recruitment": sum(1 for c in classifications if c["classification"] == "recruitment"),
        "unresolved": sum(1 for c in classifications if c["classification"] == "unresolved"),
    }
    summary = {
        "counts": counts,
        "total_components_evaluated": len(classifications),
        "classifications": classifications,
    }
    return summary, unresolved_log
