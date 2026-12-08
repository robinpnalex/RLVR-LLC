"""Independent LLC change-point detection under locked preregistration rules."""

from __future__ import annotations

import copy
import math
import statistics
from typing import Any, Mapping, Sequence

import numpy as np


def _validate_rule(rule: Mapping[str, Any]) -> tuple[str, str, float, float, int]:
    if not isinstance(rule, Mapping):
        raise ValueError("change_point_rule['llc'] must be a mapping.")
    required = ("method", "statistic", "threshold", "min_delta", "persistence_steps")
    missing = [k for k in required if k not in rule]
    if missing:
        raise ValueError(f"LLC change-point rule missing keys: {missing}")

    method = str(rule["method"]).strip().lower()
    statistic = str(rule["statistic"]).strip()
    if not method or not statistic:
        raise ValueError("LLC change-point rule method and statistic must be non-empty strings.")

    thr_raw = rule["threshold"]
    md_raw = rule["min_delta"]
    ps_raw = rule["persistence_steps"]
    if isinstance(thr_raw, bool) or not isinstance(thr_raw, (int, float)):
        raise ValueError(f"threshold must be numeric, got {thr_raw!r}.")
    if isinstance(md_raw, bool) or not isinstance(md_raw, (int, float)):
        raise ValueError(f"min_delta must be numeric, got {md_raw!r}.")
    if isinstance(ps_raw, bool) or not isinstance(ps_raw, int):
        raise ValueError(f"persistence_steps must be int, got {ps_raw!r}.")

    threshold = float(thr_raw)
    min_delta = float(md_raw)
    persistence_steps = int(ps_raw)
    if not math.isfinite(threshold) or not math.isfinite(min_delta) or min_delta < 0.0:
        raise ValueError(f"Invalid threshold={threshold!r} or min_delta={min_delta!r}.")
    if persistence_steps < 1:
        raise ValueError(f"persistence_steps must be >= 1, got {persistence_steps!r}.")

    return method, statistic, threshold, min_delta, persistence_steps


def _check_persistence(
    vals: Sequence[float],
    idx: int,
    *,
    min_delta: float,
    persistence_steps: int,
) -> bool:
    n = len(vals)
    if idx <= 0 or idx + persistence_steps - 1 >= n:
        return False
    pre = vals[idx - 1]
    delta = vals[idx] - pre
    if abs(delta) < min_delta:
        return False
    if min_delta == 0.0 and abs(delta) <= 0.0:
        return False
    sign = 1.0 if delta > 0.0 else -1.0
    for k in range(persistence_steps):
        step_shift = sign * (vals[idx + k] - pre)
        if step_shift < min_delta:
            return False
        if min_delta == 0.0 and step_shift <= 0.0:
            return False
    return True


def _detect_zscore_delta(
    vals: Sequence[float],
    *,
    threshold: float,
    min_delta: float,
    persistence_steps: int,
) -> list[bool]:
    n = len(vals)
    flags = [False] * n
    if n < 2 or persistence_steps > (n - 1):
        return flags

    abs_deltas = [0.0] + [abs(vals[t] - vals[t - 1]) for t in range(1, n)]
    for t in range(1, n):
        ad = abs_deltas[t]
        if ad < min_delta or (min_delta == 0.0 and ad <= 0.0):
            continue
        if not _check_persistence(
            vals, t, min_delta=min_delta, persistence_steps=persistence_steps
        ):
            continue

        others = [abs_deltas[j] for j in range(1, n) if j != t]
        if not others:
            # T == 2: single step delta, no reference variance; triggers only if threshold <= 0.0
            z_score = 0.0
        else:
            ref_mean = math.fsum(others) / len(others)
            ref_std = statistics.pstdev(others)  # population std (ddof=0)
            eff_std = max(ref_std, 1e-6 * max(abs(ref_mean), 1.0))
            z_score = (ad - ref_mean) / eff_std

        if z_score >= threshold:
            flags[t] = True

    return flags


def _detect_ruptures(
    vals: Sequence[float],
    *,
    method: str,
    threshold: float,
    min_delta: float,
    persistence_steps: int,
) -> list[bool]:
    n = len(vals)
    flags = [False] * n
    if n < 4:
        return _detect_zscore_delta(
            vals,
            threshold=threshold,
            min_delta=min_delta,
            persistence_steps=persistence_steps,
        )

    import ruptures as rpt

    signal = np.asarray(vals, dtype=np.float64).reshape(-1, 1)
    if method == "binseg":
        algo = rpt.Binseg(model="l2", min_size=1, jump=1).fit(signal)
    else:
        algo = rpt.Pelt(model="l2", min_size=1, jump=1).fit(signal)
    bkps = algo.predict(pen=max(0.0, float(threshold)))
    for b in bkps:
        if 1 <= b < n:
            if _check_persistence(
                vals, b, min_delta=min_delta, persistence_steps=persistence_steps
            ):
                flags[b] = True
    return flags


def _detect_threshold(
    vals: Sequence[float],
    *,
    threshold: float,
    min_delta: float,
    persistence_steps: int,
) -> list[bool]:
    n = len(vals)
    flags = [False] * n
    eff_min = max(threshold, min_delta)
    for t in range(1, n):
        ad = abs(vals[t] - vals[t - 1])
        if ad < eff_min or (eff_min <= 0.0 and ad <= 0.0):
            continue
        if _check_persistence(
            vals, t, min_delta=min_delta, persistence_steps=persistence_steps
        ):
            flags[t] = True
    return flags


def detect_llc_change_points(
    records: Sequence[Mapping[str, Any]],
    rule: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Detect LLC change points per trajectory ``(run_id, objective, refinement, component_id, data_slice)``."""
    method, statistic, threshold, min_delta, persistence_steps = _validate_rule(rule)
    if not records:
        return []

    updated: list[dict[str, Any]] = [copy.deepcopy(dict(rec)) for rec in records]
    groups: dict[tuple[str, str, str, str | None, str], list[int]] = {}

    for idx, rec in enumerate(updated):
        if statistic not in rec:
            raise ValueError(f"Record[{idx}] missing statistic key {statistic!r}.")
        stat_val = rec[statistic]
        if isinstance(stat_val, bool) or not isinstance(stat_val, (int, float)) or not math.isfinite(float(stat_val)):
            raise ValueError(f"Record[{idx}][{statistic!r}] must be finite float, got {stat_val!r}.")

        key = (
            str(rec["run_id"]),
            str(rec["objective"]),
            str(rec["refinement"]),
            None if rec.get("component_id") is None else str(rec["component_id"]),
            str(rec["data_slice"]),
        )
        groups.setdefault(key, []).append(idx)

    for _key, indices in groups.items():
        sorted_idx = sorted(indices, key=lambda i: int(updated[i]["step"]))
        vals = [float(updated[i][statistic]) for i in sorted_idx]

        if method == "zscore_delta":
            flags = _detect_zscore_delta(
                vals,
                threshold=threshold,
                min_delta=min_delta,
                persistence_steps=persistence_steps,
            )
        elif method in ("pelt", "binseg", "ruptures"):
            flags = _detect_ruptures(
                vals,
                method=method,
                threshold=threshold,
                min_delta=min_delta,
                persistence_steps=persistence_steps,
            )
        elif method in ("threshold", "absolute_delta"):
            flags = _detect_threshold(
                vals,
                threshold=threshold,
                min_delta=min_delta,
                persistence_steps=persistence_steps,
            )
        else:
            raise ValueError(
                f"Unsupported LLC change-point method {method!r}; expected 'zscore_delta', 'pelt', 'binseg', or 'threshold'."
            )

        for pos, rec_idx in enumerate(sorted_idx):
            updated[rec_idx]["change_detected"] = bool(flags[pos])

    return updated


__all__ = ["detect_llc_change_points"]
