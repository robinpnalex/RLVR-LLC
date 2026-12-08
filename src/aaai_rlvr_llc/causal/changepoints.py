"""Independent preregistered causal change-point detection."""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence

import numpy as np

ALLOWED_CHANGEPOINT_METHODS: tuple[str, ...] = (
    "zscore_delta",
    "threshold_delta",
    "pelt",
    "binseg",
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_rule(rule: Mapping[str, Any]) -> tuple[str, str, float, float, int]:
    if not isinstance(rule, Mapping):
        raise ValueError(f"Change-point rule must be a mapping, got {type(rule).__name__}.")
    required = {"method", "statistic", "threshold", "min_delta", "persistence_steps"}
    missing = sorted(required - set(rule.keys()))
    if missing:
        raise ValueError(f"Change-point rule missing required keys: {missing}.")

    method = rule["method"]
    if not isinstance(method, str) or method not in ALLOWED_CHANGEPOINT_METHODS:
        raise ValueError(
            f"Unsupported causal change-point method {method!r}; "
            f"expected one of {ALLOWED_CHANGEPOINT_METHODS}."
        )
    statistic = rule["statistic"]
    if not isinstance(statistic, str) or not statistic.strip():
        raise ValueError(f"Invalid change-point statistic {statistic!r}.")
    if not _is_finite_num(rule["threshold"]):
        raise ValueError(f"threshold must be finite numeric, got {rule['threshold']!r}.")
    if not _is_finite_num(rule["min_delta"]) or float(rule["min_delta"]) < 0.0:
        raise ValueError(f"min_delta must be finite >= 0, got {rule['min_delta']!r}.")
    if not _is_strict_int(rule["persistence_steps"]) or int(rule["persistence_steps"]) < 1:
        raise ValueError(
            f"persistence_steps must be an int >= 1, got {rule['persistence_steps']!r}."
        )

    return (
        method,
        statistic,
        float(rule["threshold"]),
        float(rule["min_delta"]),
        int(rule["persistence_steps"]),
    )


def _persists(
    values: Sequence[float],
    idx: int,
    min_delta: float,
    persistence_steps: int,
) -> bool:
    """Return True iff the jump at ``idx`` satisfies ``min_delta`` and persists."""
    n_pts = len(values)
    if idx <= 0 or idx >= n_pts:
        return False
    if idx + persistence_steps - 1 >= n_pts:
        return False
    baseline = values[idx - 1]
    initial_delta = values[idx] - baseline
    if abs(initial_delta) <= 0.0 or abs(initial_delta) < min_delta:
        return False

    # Suppress reversion immediately after a 1-step transient spike when persistence >= 2.
    if persistence_steps >= 2 and idx >= 2 and abs(values[idx] - values[idx - 2]) < min_delta:
        return False

    sign = 1.0 if initial_delta > 0.0 else -1.0
    for offset in range(persistence_steps):
        step_delta = values[idx + offset] - baseline
        if abs(step_delta) <= 0.0 or abs(step_delta) < min_delta:
            return False
        if (step_delta > 0.0 and sign < 0.0) or (step_delta < 0.0 and sign > 0.0):
            return False
    return True


def _detect_series_indices(
    values: Sequence[float],
    *,
    method: str,
    threshold: float,
    min_delta: float,
    persistence_steps: int,
    rule: Mapping[str, Any],
) -> set[int]:
    """Return 0-based indices in a sorted trajectory that trigger a change-point."""
    n_pts = len(values)
    if n_pts < 2 or persistence_steps > n_pts:
        return set()

    arr = np.asarray(values, dtype=np.float64)
    if float(np.ptp(arr)) <= 1e-12:
        return set()

    flagged: set[int] = set()

    if method == "zscore_delta":
        sigma = float(np.std(arr))
        if sigma <= 1e-12:
            return set()
        for idx in range(1, n_pts):
            delta = abs(values[idx] - values[idx - 1])
            if delta <= 0.0 or delta < min_delta:
                continue
            zscore = delta / sigma
            if zscore >= threshold and _persists(values, idx, min_delta, persistence_steps):
                flagged.add(idx)
        return flagged

    if method == "threshold_delta":
        eff_threshold = max(threshold, min_delta)
        for idx in range(1, n_pts):
            delta = abs(values[idx] - values[idx - 1])
            if delta <= 0.0 or delta < eff_threshold:
                continue
            if _persists(values, idx, min_delta, persistence_steps):
                flagged.add(idx)
        return flagged

    # ruptures-based offline detection ("pelt" or "binseg")
    import ruptures

    pen = float(rule.get("penalty", threshold))
    if not math.isfinite(pen) or pen >= 1e6:
        return set()

    signal = arr.reshape(-1, 1)
    try:
        if method == "pelt":
            algo = ruptures.Pelt(model="l2", min_size=1, jump=1).fit(signal)
            raw_bkps = algo.predict(pen=max(pen, 0.0))
        else:  # method == "binseg"
            algo = ruptures.Binseg(model="l2", min_size=1, jump=1).fit(signal)
            n_bkps = rule.get("n_bkps")
            if n_bkps is not None:
                n_bkps_int = int(n_bkps)
                if n_bkps_int <= 0 or n_bkps_int >= n_pts:
                    return set()
                raw_bkps = algo.predict(n_bkps=n_bkps_int)
            else:
                raw_bkps = algo.predict(pen=max(pen, 0.0))
    except Exception:
        return set()

    for bkp in raw_bkps:
        idx = int(bkp)
        if 0 < idx < n_pts and _persists(values, idx, min_delta, persistence_steps):
            flagged.add(idx)
    return flagged


def detect_causal_change_points(
    records: Sequence[Mapping[str, Any]],
    rule: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Detect causal change-points independently per trajectory using ``rule``.

    Does not mutate ``records``. Returns a new list of dicts of the exact same
    length and order with ``change_detected`` set to a Python ``bool``.
    """
    method, statistic, threshold, min_delta, persistence_steps = _validate_rule(rule)

    if len(records) == 0:
        return []

    output: list[dict[str, Any]] = [copy.deepcopy(dict(rec)) for rec in records]
    grouped: dict[tuple[Any, ...], list[tuple[int, int, float]]] = {}

    for orig_idx, rec in enumerate(output):
        if statistic not in rec or not _is_finite_num(rec[statistic]):
            raise ValueError(
                f"Record {orig_idx} missing finite numeric statistic {statistic!r}."
            )
        step_val = rec.get("step")
        if not _is_strict_int(step_val) or step_val < 0:
            raise ValueError(f"Record {orig_idx} has invalid step={step_val!r}.")

        key = (
            str(rec.get("run_id", "")),
            str(rec.get("condition", "")),
            int(rec.get("seed", 0)),
            str(rec.get("split", "")),
            str(rec.get("component_id", "")),
            str(rec.get("metric_type", "")),
            str(rec.get("replacement_type", "")),
            bool(rec.get("is_random_control", False)),
        )
        grouped.setdefault(key, []).append((int(step_val), orig_idx, float(rec[statistic])))

    for items in grouped.values():
        items.sort(key=lambda entry: (entry[0], entry[1]))
        values = [entry[2] for entry in items]
        flagged_positions = _detect_series_indices(
            values,
            method=method,
            threshold=threshold,
            min_delta=min_delta,
            persistence_steps=persistence_steps,
            rule=rule,
        )
        for pos, (_, orig_idx, _) in enumerate(items):
            output[orig_idx]["change_detected"] = bool(pos in flagged_positions)

    return output
