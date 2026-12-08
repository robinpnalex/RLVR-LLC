"""H2 (Primary): Temporal & component alignment between refined LLC and causal shifts."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def _match_step_sets(
    causal_steps: Sequence[int],
    signal_steps: Sequence[int],
    ordered_steps: Sequence[int],
    window: int,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy bipartite matching of causal vs signal change steps within ``±window`` checkpoint indices."""
    step_to_idx = {int(s): i for i, s in enumerate(ordered_steps)}
    c_sorted = sorted({int(s) for s in causal_steps if int(s) in step_to_idx})
    s_sorted = sorted({int(s) for s in signal_steps if int(s) in step_to_idx})

    used_signals: set[int] = set()
    matches: list[tuple[int, int]] = []
    missed_causal: list[int] = []

    for c_step in c_sorted:
        c_idx = step_to_idx[c_step]
        best_s: int | None = None
        best_dist = window + 1
        for s_step in s_sorted:
            if s_step in used_signals:
                continue
            dist = abs(step_to_idx[s_step] - c_idx)
            if dist <= window and dist < best_dist:
                best_dist = dist
                best_s = s_step
        if best_s is not None:
            used_signals.add(best_s)
            matches.append((c_step, best_s))
        else:
            missed_causal.append(c_step)

    unmatched_signals = [s for s in s_sorted if s not in used_signals]
    return matches, missed_causal, unmatched_signals


def _compute_prf(tp: int, fn: int, fp: int) -> dict[str, float]:
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * prec * rec, prec + rec)
    return {"precision": prec, "recall": rec, "f1": f1}


def _detect_reward_baseline_steps(
    manifest_entries: Sequence[Mapping[str, Any]],
    run_id: str,
    condition: str,
    seed: int,
) -> list[int]:
    """Detect simple reward-jump steps for the reward-based baseline."""
    traj = sorted(
        [
            (int(e["step"]), float(e["eval_reward"]))
            for e in manifest_entries
            if str(e.get("run_id", "")) == run_id
            and str(e.get("condition", "")) == condition
            and int(e.get("seed", 0)) == seed
        ],
        key=lambda x: x[0],
    )
    if len(traj) < 2:
        return []
    vals = np.asarray([v for _, v in traj], dtype=np.float64)
    diffs = np.abs(np.diff(vals))
    sigma = float(np.std(vals))
    thr = max(0.05, 1.5 * sigma) if sigma > 1e-12 else 0.05
    return [traj[i + 1][0] for i, d in enumerate(diffs) if float(d) >= thr]


def evaluate_h2_alignment(
    causal_records: Sequence[Mapping[str, Any]],
    llc_records: Sequence[Mapping[str, Any]],
    manifest_entries: Sequence[Mapping[str, Any]],
    *,
    matching_window_checkpoints: int = 1,
    num_permutations: int = 200,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate H2 alignment between independently detected LLC and causal change-points.

    Returns ``(h2_summary, disagreement_log)``.
    """
    window = max(0, int(matching_window_checkpoints))

    # Index causal change-points per (run_id, condition, seed, component_id)
    # Exclude random controls from primary causal targets
    causal_steps_by_key: dict[tuple[str, str, int, str], set[int]] = {}
    all_steps_by_run: dict[tuple[str, str, int], set[int]] = {}
    for rec in causal_records:
        if bool(rec.get("is_random_control", False)):
            continue
        rkey = (str(rec["run_id"]), str(rec["condition"]), int(rec["seed"]))
        step = int(rec["step"])
        all_steps_by_run.setdefault(rkey, set()).add(step)
        ckey = (*rkey, str(rec["component_id"]))
        causal_steps_by_key.setdefault(ckey, set())
        if bool(rec.get("change_detected", False)):
            causal_steps_by_key[ckey].add(step)

    # Index LLC change-points per (objective, run_id, condition, seed, component_id)
    # Only conclusive LLC records enter primary matching; inconclusive are tracked separately
    llc_steps_by_obj_key: dict[str, dict[tuple[str, str, int, str], set[int]]] = {
        "regret": {},
        "nll": {},
    }
    inconclusive_records: list[dict[str, Any]] = []
    total_llc_records = 0

    for rec in llc_records:
        total_llc_records += 1
        obj = str(rec.get("objective", "nll"))
        if obj not in llc_steps_by_obj_key:
            llc_steps_by_obj_key[obj] = {}
        rkey = (str(rec["run_id"]), str(rec["condition"]), int(rec["seed"]))
        step = int(rec["step"])
        all_steps_by_run.setdefault(rkey, set()).add(step)

        if not bool(rec.get("conclusive", False)):
            inconclusive_records.append(
                {
                    "type": "inconclusive_llc",
                    "run_id": rkey[0],
                    "condition": rkey[1],
                    "seed": rkey[2],
                    "step": step,
                    "objective": obj,
                    "refinement": str(rec.get("refinement", "")),
                    "component_id": rec.get("component_id"),
                    "data_slice": str(rec.get("data_slice", "")),
                    "nbeta0_passed": bool(rec.get("nbeta0_passed", False)),
                    "stationarity_passed": bool(rec.get("stationarity_passed", False)),
                    "gamma_sweep_consistent": bool(rec.get("gamma_sweep_consistent", False)),
                }
            )
            continue

        comp = rec.get("component_id")
        if comp is None:
            continue
        ckey = (*rkey, str(comp))
        llc_steps_by_obj_key[obj].setdefault(ckey, set())
        if bool(rec.get("change_detected", False)):
            llc_steps_by_obj_key[obj][ckey].add(step)

    disagreements: list[dict[str, Any]] = list(inconclusive_records)
    by_objective: dict[str, Any] = {}
    rng = np.random.default_rng(int(seed))

    for obj, obj_map in llc_steps_by_obj_key.items():
        all_keys = sorted(set(causal_steps_by_key.keys()) | set(obj_map.keys()))
        tp_total = 0
        fn_total = 0
        fp_total = 0
        lags: list[int] = []

        # Baselines
        rew_tp = rew_fn = rew_fp = 0
        uni_tp = uni_fn = uni_fp = 0

        key_triples: list[tuple[list[int], list[int], list[int]]] = []

        for key in all_keys:
            rkey = (key[0], key[1], key[2])
            comp_id = key[3]
            ordered = sorted(all_steps_by_run.get(rkey, set()))
            if not ordered:
                continue
            c_steps = sorted(causal_steps_by_key.get(key, set()))
            l_steps = sorted(obj_map.get(key, set()))
            key_triples.append((c_steps, l_steps, ordered))

            matches, missed, unmatched = _match_step_sets(c_steps, l_steps, ordered, window)
            tp_total += len(matches)
            fn_total += len(missed)
            fp_total += len(unmatched)

            step_to_idx = {s: i for i, s in enumerate(ordered)}
            for c_s, l_s in matches:
                lags.append(step_to_idx[l_s] - step_to_idx[c_s])

            for m_step in missed:
                disagreements.append(
                    {
                        "type": "missed_causal_change",
                        "objective": obj,
                        "run_id": key[0],
                        "condition": key[1],
                        "seed": key[2],
                        "component_id": comp_id,
                        "step": m_step,
                    }
                )
            for u_step in unmatched:
                disagreements.append(
                    {
                        "type": "unmatched_llc_signal",
                        "objective": obj,
                        "run_id": key[0],
                        "condition": key[1],
                        "seed": key[2],
                        "component_id": comp_id,
                        "step": u_step,
                    }
                )

            # Reward baseline
            rew_steps = _detect_reward_baseline_steps(manifest_entries, key[0], key[1], key[2])
            r_m, r_fn, r_fp = _match_step_sets(c_steps, rew_steps, ordered, window)
            rew_tp += len(r_m)
            rew_fn += len(r_fn)
            rew_fp += len(r_fp)

            # Evenly-spaced baseline (match same count of inspections evenly across ordered steps)
            k_uni = max(1, len(l_steps)) if l_steps else (1 if len(ordered) >= 2 else 0)
            if k_uni > 0 and len(ordered) >= 2:
                uni_idx = np.linspace(1, len(ordered) - 1, num=min(k_uni, len(ordered) - 1), dtype=int)
                uni_steps = sorted({ordered[int(i)] for i in uni_idx})
            else:
                uni_steps = []
            u_m, u_fn, u_fp = _match_step_sets(c_steps, uni_steps, ordered, window)
            uni_tp += len(u_m)
            uni_fn += len(u_fn)
            uni_fp += len(u_fp)

        obs_prf = _compute_prf(tp_total, fn_total, fp_total)

        # Shifted-timeline permutation null test
        null_f1s: list[float] = []
        for _ in range(max(1, int(num_permutations))):
            p_tp = p_fn = p_fp = 0
            for c_steps, l_steps, ordered in key_triples:
                if len(ordered) >= 2 and l_steps:
                    shift = int(rng.integers(1, len(ordered)))
                    step_to_idx = {s: i for i, s in enumerate(ordered)}
                    shifted_l = [ordered[(step_to_idx[s] + shift) % len(ordered)] for s in l_steps if s in step_to_idx]
                else:
                    shifted_l = l_steps
                m, fn, fp = _match_step_sets(c_steps, shifted_l, ordered, window)
                p_tp += len(m)
                p_fn += len(fn)
                p_fp += len(fp)
            null_f1s.append(_compute_prf(p_tp, p_fn, p_fp)["f1"])

        null_arr = np.asarray(null_f1s, dtype=np.float64)
        null_mean = float(np.mean(null_arr))
        null_std = float(np.std(null_arr))
        p_val = float((np.sum(null_arr >= obs_prf["f1"]) + 1) / (len(null_arr) + 1))

        by_objective[obj] = {
            "matches": tp_total,
            "missed_causal_changes": fn_total,
            "unmatched_llc_signals": fp_total,
            **obs_prf,
            "mean_lag_checkpoints": float(np.mean(lags)) if lags else 0.0,
            "baselines": {
                "reward": {
                    "matches": rew_tp,
                    "missed_causal_changes": rew_fn,
                    "unmatched_signals": rew_fp,
                    **_compute_prf(rew_tp, rew_fn, rew_fp),
                },
                "evenly_spaced": {
                    "matches": uni_tp,
                    "missed_causal_changes": uni_fn,
                    "unmatched_signals": uni_fp,
                    **_compute_prf(uni_tp, uni_fn, uni_fp),
                },
                "shifted_timeline_null": {
                    "null_f1_mean": null_mean,
                    "null_f1_std": null_std,
                    "empirical_p_value": p_val,
                    "num_permutations": int(num_permutations),
                },
            },
        }

    summary = {
        "matching_window_checkpoints": window,
        "total_llc_records": total_llc_records,
        "inconclusive_llc_count": len(inconclusive_records),
        "inconclusive_llc_rate": _safe_div(len(inconclusive_records), total_llc_records),
        "by_objective": by_objective,
    }
    return summary, disagreements
