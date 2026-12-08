"""SGLD calibration & stability diagnostics (n_beta=0, stationarity, gamma-sweep, CV)."""

from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Sequence


def _all_finite_numbers(values: Sequence[Any]) -> bool:
    for val in values:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        if not math.isfinite(float(val)):
            return False
    return True


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Compute 1-based average ranks (tie-aware) for Spearman correlation."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def _spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    x_const = (max(xs) - min(xs)) <= 1e-12
    y_const = (max(ys) - min(ys)) <= 1e-12
    if x_const and y_const:
        return 1.0
    if x_const or y_const:
        return 0.0

    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = math.fsum(rx) / len(rx)
    my = math.fsum(ry) / len(ry)
    num = math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(math.fsum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(math.fsum((b - my) ** 2 for b in ry))
    if den_x <= 1e-15 or den_y <= 1e-15:
        return 0.0
    return float(num / (den_x * den_y))


def _pearson_r2_with_index(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2 or (max(values) - min(values)) <= 1e-12:
        return 0.0
    mx = 0.5 * (n - 1)
    my = math.fsum(values) / n
    sxx = math.fsum((i - mx) ** 2 for i in range(n))
    syy = math.fsum((y - my) ** 2 for y in values)
    if sxx <= 1e-15 or syy <= 1e-15:
        return 0.0
    sxy = math.fsum((i - mx) * (y - my) for i, y in enumerate(values))
    r = sxy / math.sqrt(sxx * syy)
    return float(min(1.0, max(0.0, r * r)))


def _check_trace_stationarity(
    trace: Sequence[float],
    *,
    burnin_steps: int,
    max_drift_z: float,
    max_r2_with_drift: float,
    max_rel_half_shift: float,
) -> bool:
    if burnin_steps < 0 or len(trace) <= burnin_steps:
        return False
    post = [float(x) for x in trace[burnin_steps:]]
    if len(post) < 2:
        return False
    if (max(post) - min(post)) <= 1e-12:
        return True

    half = len(post) // 2
    h1 = post[:half]
    h2 = post[len(post) - half :]
    m1 = math.fsum(h1) / len(h1)
    m2 = math.fsum(h2) / len(h2)
    v1 = statistics.pvariance(h1)
    v2 = statistics.pvariance(h2)
    se = math.sqrt((v1 / len(h1)) + (v2 / len(h2)) + 1e-24)
    z = abs(m2 - m1) / se

    mean_post = math.fsum(post) / len(post)
    rel_shift = abs(m2 - m1) / max(abs(mean_post), 1e-8)
    r2 = _pearson_r2_with_index(post)

    if z > max_drift_z:
        return False
    if r2 > max_r2_with_drift and rel_shift > max_rel_half_shift:
        return False
    return True


def run_llc_diagnostics(
    *,
    per_chain_llc: Sequence[float],
    loss_traces: Sequence[Sequence[float]],
    nbeta0_mean_loss: float,
    active_mean_loss: float,
    gamma_sweep_llcs: Mapping[float, Sequence[float]],
    nbeta0_separation_threshold: float,
    max_chain_cv: float,
    burnin_steps: int,
    min_chains: int = 2,
    stationarity_max_drift_z: float = 2.5,
    stationarity_max_r2_with_drift: float = 0.85,
    stationarity_max_rel_half_shift: float = 0.10,
    gamma_sweep_min_spearman: float = 0.8,
) -> dict[str, Any]:
    """Evaluate SGLD LLC stability and calibration checks; flag inconclusive if any fail."""
    chains_valid = (
        per_chain_llc is not None
        and not isinstance(per_chain_llc, (str, bytes, Mapping))
        and len(per_chain_llc) >= 1
        and _all_finite_numbers(per_chain_llc)
    )
    traces_valid = (
        loss_traces is not None
        and not isinstance(loss_traces, (str, bytes, Mapping))
        and len(loss_traces) >= 1
        and all(
            tr is not None
            and not isinstance(tr, (str, bytes, Mapping))
            and _all_finite_numbers(tr)
            for tr in loss_traces
        )
    )
    scalars_valid = (
        not isinstance(nbeta0_mean_loss, bool)
        and isinstance(nbeta0_mean_loss, (int, float))
        and math.isfinite(float(nbeta0_mean_loss))
        and not isinstance(active_mean_loss, bool)
        and isinstance(active_mean_loss, (int, float))
        and math.isfinite(float(active_mean_loss))
        and not isinstance(nbeta0_separation_threshold, bool)
        and isinstance(nbeta0_separation_threshold, (int, float))
        and math.isfinite(float(nbeta0_separation_threshold))
        and not isinstance(max_chain_cv, bool)
        and isinstance(max_chain_cv, (int, float))
        and math.isfinite(float(max_chain_cv))
        and float(max_chain_cv) > 0.0
    )

    sweep_valid = isinstance(gamma_sweep_llcs, Mapping) and len(gamma_sweep_llcs) >= 2
    sorted_gammas: list[float] = []
    if sweep_valid:
        try:
            sorted_gammas = sorted(float(g) for g in gamma_sweep_llcs.keys())
        except (TypeError, ValueError):
            sweep_valid = False
        if sweep_valid:
            lengths = set()
            for g in gamma_sweep_llcs:
                vals = gamma_sweep_llcs[g]
                if (
                    vals is None
                    or isinstance(vals, (str, bytes, Mapping))
                    or len(vals) == 0
                    or not _all_finite_numbers(vals)
                ):
                    sweep_valid = False
                    break
                lengths.add(len(vals))
            if len(lengths) != 1:
                sweep_valid = False

    finite_passed = bool(chains_valid and traces_valid and scalars_valid and sweep_valid)

    if chains_valid:
        chain_vals = [float(x) for x in per_chain_llc]
        llc_mean = math.fsum(chain_vals) / len(chain_vals)
        llc_std = statistics.pstdev(chain_vals) if len(chain_vals) > 1 else 0.0
        if abs(llc_mean) < 1e-12 and llc_std < 1e-12:
            chain_cv = 0.0
        else:
            chain_cv = float(llc_std / max(abs(llc_mean), 1e-8))
        non_negative_passed = llc_mean > 0.0
        dispersion_passed = (len(chain_vals) >= min_chains) and (chain_cv <= float(max_chain_cv))
    else:
        chain_cv = float("inf")
        non_negative_passed = False
        dispersion_passed = False

    if scalars_valid:
        separation = float(nbeta0_mean_loss) - float(active_mean_loss)
        nbeta0_passed = separation >= float(nbeta0_separation_threshold)
    else:
        separation = float("nan")
        nbeta0_passed = False

    if traces_valid and chains_valid and len(loss_traces) == len(per_chain_llc):
        stationarity_passed = all(
            _check_trace_stationarity(
                [float(x) for x in tr],
                burnin_steps=int(burnin_steps),
                max_drift_z=float(stationarity_max_drift_z),
                max_r2_with_drift=float(stationarity_max_r2_with_drift),
                max_rel_half_shift=float(stationarity_max_rel_half_shift),
            )
            for tr in loss_traces
        )
    else:
        stationarity_passed = False

    if sweep_valid:
        # Rebuild mapping keyed by float(g) cleanly
        by_gamma = {float(k): [float(v) for v in vals] for k, vals in gamma_sweep_llcs.items()}
        # Any negative LLC in gamma sweep invalidates sweep consistency
        if any(v < 0.0 for vals in by_gamma.values() for v in vals):
            gamma_sweep_consistent = False
        else:
            vec_len = len(by_gamma[sorted_gammas[0]])
            if vec_len == 1:
                gamma_sweep_consistent = True
            else:
                gamma_sweep_consistent = all(
                    _spearman_corr(by_gamma[g1], by_gamma[g2]) >= float(gamma_sweep_min_spearman)
                    for g1, g2 in zip(sorted_gammas[:-1], sorted_gammas[1:])
                )
    else:
        gamma_sweep_consistent = False

    conclusive = bool(
        finite_passed
        and non_negative_passed
        and nbeta0_passed
        and stationarity_passed
        and gamma_sweep_consistent
        and dispersion_passed
    )

    return {
        "nbeta0_passed": bool(nbeta0_passed),
        "stationarity_passed": bool(stationarity_passed),
        "gamma_sweep_consistent": bool(gamma_sweep_consistent),
        "dispersion_passed": bool(dispersion_passed),
        "non_negative_passed": bool(non_negative_passed),
        "finite_passed": bool(finite_passed),
        "chain_cv": float(chain_cv),
        "nbeta0_separation": float(separation),
        "conclusive": conclusive,
    }


__all__ = ["run_llc_diagnostics"]
