"""Zhang & Nanda (2024) causal reliability controls and result schema validators."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

ALLOWED_CONDITIONS: tuple[str, ...] = ("original", "prepared", "rlvr", "sft")
ALLOWED_COMPONENT_TYPES: tuple[str, ...] = ("head", "mlp")
ALLOWED_METRIC_TYPES: tuple[str, ...] = ("eap", "act_patch", "path_patch", "ablation")
EXACT_METRIC_TYPES: tuple[str, ...] = ("act_patch", "path_patch", "ablation")

REQUIRED_CAUSAL_RECORD_KEYS: tuple[str, ...] = (
    "run_id",
    "condition",
    "seed",
    "step",
    "split",
    "component_id",
    "component_type",
    "metric_type",
    "replacement_type",
    "effect_mean",
    "effect_ci_low",
    "effect_ci_high",
    "is_random_control",
    "change_detected",
)


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def assert_disjoint_discovery_eval(
    *,
    discovery_ids: Iterable[str],
    eval_ids: Iterable[str],
    discovery_prompts: Iterable[str] | None = None,
    eval_prompts: Iterable[str] | None = None,
) -> None:
    """Enforce zero sample leakage between ``discovery`` and ``eval`` splits.

    Raises ``ValueError`` if any example ID (or prompt text, when provided)
    appears in both ``discovery`` and ``eval``.
    """
    disc_id_set = {str(x) for x in discovery_ids}
    eval_id_set = {str(x) for x in eval_ids}
    overlap_ids = sorted(disc_id_set & eval_id_set)
    if overlap_ids:
        sample = overlap_ids[:5]
        raise ValueError(
            f"Discovery/eval split leakage detected: {len(overlap_ids)} overlapping ID(s), "
            f"e.g. {sample}."
        )

    if discovery_prompts is not None and eval_prompts is not None:
        disc_prompt_set = {str(p).strip() for p in discovery_prompts if str(p).strip()}
        eval_prompt_set = {str(p).strip() for p in eval_prompts if str(p).strip()}
        overlap_prompts = sorted(disc_prompt_set & eval_prompt_set)
        if overlap_prompts:
            raise ValueError(
                f"Discovery/eval prompt leakage detected: {len(overlap_prompts)} overlapping prompt(s)."
            )


def validate_causal_results(
    records: Sequence[Mapping[str, Any]],
    *,
    require_exact_patching: bool = False,
    require_random_control: bool = False,
    require_multiple_replacements: bool = False,
) -> None:
    """Validate ``causal_results`` records against ``PROJECT.md`` and control requirements."""
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("records must be a non-empty sequence of causal result mappings.")
    if len(records) == 0:
        raise ValueError("causal_results cannot be empty.")

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"Record at index {idx} must be a mapping, got {type(rec).__name__}.")
        missing = [k for k in REQUIRED_CAUSAL_RECORD_KEYS if k not in rec]
        if missing:
            raise ValueError(f"Record {idx} missing required keys: {missing}.")

        if not _is_nonempty_str(rec["run_id"]):
            raise ValueError(f"Record {idx} has invalid run_id={rec['run_id']!r}.")
        if rec["condition"] not in ALLOWED_CONDITIONS:
            raise ValueError(
                f"Record {idx} has invalid condition={rec['condition']!r}; "
                f"expected one of {ALLOWED_CONDITIONS}."
            )
        if not _is_strict_int(rec["seed"]):
            raise ValueError(f"Record {idx} seed must be an int, got {rec['seed']!r}.")
        if not _is_strict_int(rec["step"]) or rec["step"] < 0:
            raise ValueError(f"Record {idx} step must be an int >= 0, got {rec['step']!r}.")
        if not _is_nonempty_str(rec["split"]):
            raise ValueError(f"Record {idx} has invalid split={rec['split']!r}.")
        if not _is_nonempty_str(rec["component_id"]):
            raise ValueError(f"Record {idx} has empty or invalid component_id={rec['component_id']!r}.")
        if rec["component_type"] not in ALLOWED_COMPONENT_TYPES:
            raise ValueError(
                f"Record {idx} has invalid component_type={rec['component_type']!r}; "
                f"expected one of {ALLOWED_COMPONENT_TYPES}."
            )
        if rec["metric_type"] not in ALLOWED_METRIC_TYPES:
            raise ValueError(
                f"Record {idx} has invalid metric_type={rec['metric_type']!r}; "
                f"expected one of {ALLOWED_METRIC_TYPES}."
            )
        if not _is_nonempty_str(rec["replacement_type"]):
            raise ValueError(
                f"Record {idx} has invalid replacement_type={rec['replacement_type']!r}."
            )

        for stat_key in ("effect_mean", "effect_ci_low", "effect_ci_high"):
            if not _is_finite_num(rec[stat_key]):
                raise ValueError(
                    f"Record {idx} {stat_key} must be finite numeric, got {rec[stat_key]!r}."
                )

        mean_val = float(rec["effect_mean"])
        low_val = float(rec["effect_ci_low"])
        high_val = float(rec["effect_ci_high"])
        if not (low_val <= mean_val <= high_val):
            raise ValueError(
                f"Record {idx} CI ordering violated: low={low_val}, mean={mean_val}, high={high_val}."
            )

        if not isinstance(rec["is_random_control"], bool):
            raise ValueError(
                f"Record {idx} is_random_control must be bool, got {rec['is_random_control']!r}."
            )
        if not isinstance(rec["change_detected"], bool):
            raise ValueError(
                f"Record {idx} change_detected must be bool, got {rec['change_detected']!r}."
            )

    if require_exact_patching:
        has_exact = any(r["metric_type"] in EXACT_METRIC_TYPES for r in records)
        if not has_exact:
            raise ValueError(
                "Exact patching records (act_patch, path_patch, ablation) are required; "
                "EAP screening alone cannot substitute for exact interventions."
            )

    if require_random_control:
        has_ctrl = any(r["is_random_control"] is True for r in records)
        if not has_ctrl:
            raise ValueError(
                "At least one random component control record (is_random_control=True) is required."
            )

    if require_multiple_replacements:
        repl_types = {str(r["replacement_type"]) for r in records}
        if len(repl_types) < 2:
            raise ValueError(
                f"Zhang & Nanda reliability controls require >= 2 replacement_types, got {sorted(repl_types)}."
            )


def evaluate_reliability_controls(
    records: Sequence[Mapping[str, Any]],
    *,
    disjoint_discovery_eval: bool | None = None,
) -> dict[str, Any]:
    """Evaluate Zhang & Nanda (2024) reliability controls on causal records.

    Returns a summary dictionary including ``reliability_passed``,
    ``random_control_mean``, ``candidate_mean``, ``candidate_vs_random_delta``,
    ``replacement_types``, and ``disjoint_discovery_eval``.
    """
    validate_causal_results(records)

    exact_records = [r for r in records if r["metric_type"] in EXACT_METRIC_TYPES]
    target = exact_records if exact_records else list(records)

    candidates = [r for r in target if not r["is_random_control"]]
    controls = [r for r in target if r["is_random_control"]]

    candidate_mean = (
        sum(float(r["effect_mean"]) for r in candidates) / len(candidates)
        if candidates
        else 0.0
    )
    candidate_abs_mean = (
        sum(abs(float(r["effect_mean"])) for r in candidates) / len(candidates)
        if candidates
        else 0.0
    )
    random_control_mean = (
        sum(float(r["effect_mean"]) for r in controls) / len(controls)
        if controls
        else 0.0
    )
    random_control_abs_mean = (
        sum(abs(float(r["effect_mean"])) for r in controls) / len(controls)
        if controls
        else 0.0
    )
    candidate_vs_random_delta = candidate_mean - random_control_mean

    all_replacement_types = sorted({str(r["replacement_type"]) for r in records})
    exact_replacement_types = sorted({str(r["replacement_type"]) for r in target})
    no_discovery_in_exact = not any(r["split"] == "discovery" for r in exact_records)
    disjoint_ok = (
        no_discovery_in_exact
        if disjoint_discovery_eval is None
        else (bool(disjoint_discovery_eval) and no_discovery_in_exact)
    )

    has_exact_patching = len(exact_records) > 0
    has_random_control = len(controls) > 0
    has_multiple_replacements = len(all_replacement_types) >= 2
    signal_exceeds_random = (
        len(candidates) > 0
        and len(controls) > 0
        and candidate_vs_random_delta > 0.0
        and candidate_abs_mean > random_control_abs_mean
    )

    reliability_passed = bool(
        has_exact_patching
        and has_random_control
        and has_multiple_replacements
        and disjoint_ok
        and signal_exceeds_random
    )

    return {
        "reliability_passed": reliability_passed,
        "candidate_mean": float(candidate_mean),
        "candidate_abs_mean": float(candidate_abs_mean),
        "random_control_mean": float(random_control_mean),
        "random_control_abs_mean": float(random_control_abs_mean),
        "candidate_vs_random_delta": float(candidate_vs_random_delta),
        "replacement_types": exact_replacement_types,
        "all_replacement_types": all_replacement_types,
        "num_replacement_types": len(all_replacement_types),
        "has_exact_patching": has_exact_patching,
        "has_random_control": has_random_control,
        "has_multiple_replacements": has_multiple_replacements,
        "disjoint_discovery_eval": disjoint_ok,
        "signal_exceeds_random": signal_exceeds_random,
        "num_candidate_records": len(candidates),
        "num_random_control_records": len(controls),
    }
