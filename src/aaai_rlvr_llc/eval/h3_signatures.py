"""H3 (Exploratory): Task-specific LLC patterns across recruitment vs. strengthening."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats


def evaluate_h3_exploratory(
    h1_classifications: Sequence[Mapping[str, Any]],
    llc_records: Sequence[Mapping[str, Any]],
    manifest_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare task-specific refined LLC signatures between recruitment and strengthening.

    Decoupled from H2: returns an explicit ``status: 'insufficient_established_cases'``
    if either group has zero causally established components, without failing Phase 5.
    """
    class_map: dict[tuple[str, str, int, str], str] = {}
    for row in h1_classifications:
        label = str(row.get("classification", "unresolved"))
        if label in {"strengthening", "recruitment"}:
            key = (
                str(row["run_id"]),
                str(row["condition"]),
                int(row["seed"]),
                str(row["component_id"]),
            )
            class_map[key] = label

    # Compute final-minus-initial task-specific LLC delta per (key, objective, data_slice)
    traj_by_key: dict[tuple[str, str, int, str, str, str], list[tuple[int, float]]] = {}
    for rec in llc_records:
        if not bool(rec.get("conclusive", False)):
            continue
        comp = rec.get("component_id")
        if comp is None:
            continue
        ckey = (
            str(rec["run_id"]),
            str(rec["condition"]),
            int(rec["seed"]),
            str(comp),
        )
        if ckey not in class_map:
            continue
        tkey = (*ckey, str(rec.get("objective", "nll")), str(rec.get("data_slice", "train")))
        traj_by_key.setdefault(tkey, []).append((int(rec["step"]), float(rec["llc_mean"])))

    deltas: dict[tuple[str, str, str], list[float]] = {}  # (label, objective, data_slice) -> deltas
    for (run_id, cond, seed, comp, obj, dslice), pts in traj_by_key.items():
        pts.sort(key=lambda x: x[0])
        if len(pts) < 2:
            continue
        delta = pts[-1][1] - pts[0][1]
        label = class_map[(run_id, cond, seed, comp)]
        deltas.setdefault((label, obj, dslice), []).append(float(delta))

    comparisons: dict[str, Any] = {}
    all_pairs = sorted({(obj, ds) for (_, obj, ds) in deltas.keys()})
    for obj, dslice in all_pairs:
        s_vals = deltas.get(("strengthening", obj, dslice), [])
        r_vals = deltas.get(("recruitment", obj, dslice), [])
        entry: dict[str, Any] = {
            "strengthening_n": len(s_vals),
            "recruitment_n": len(r_vals),
            "strengthening_mean_delta": float(np.mean(s_vals)) if s_vals else None,
            "recruitment_mean_delta": float(np.mean(r_vals)) if r_vals else None,
            "mannwhitney_u": None,
            "p_value": None,
        }
        if len(s_vals) >= 1 and len(r_vals) >= 1:
            u_stat, p_val = stats.mannwhitneyu(s_vals, r_vals, alternative="two-sided")
            entry["mannwhitney_u"] = float(u_stat)
            entry["p_value"] = float(p_val)
        comparisons[f"{obj}:{dslice}"] = entry

    # Behavioral support summary from manifest
    behavioral: dict[str, Any] = {}
    for cond in ("original", "prepared", "rlvr", "sft"):
        c_entries = [e for e in manifest_entries if str(e.get("condition", "")) == cond]
        if c_entries:
            behavioral[cond] = {
                "count": len(c_entries),
                "mean_acc": float(np.mean([float(e["eval_acc"]) for e in c_entries])),
                "max_acc": float(np.max([float(e["eval_acc"]) for e in c_entries])),
                "mean_reward": float(np.mean([float(e["eval_reward"]) for e in c_entries])),
            }

    n_str = sum(1 for v in class_map.values() if v == "strengthening")
    n_rec = sum(1 for v in class_map.values() if v == "recruitment")
    status = (
        "evaluated"
        if (n_str >= 1 and n_rec >= 1 and comparisons)
        else "insufficient_established_cases"
    )
    return {
        "status": status,
        "established_strengthening_count": n_str,
        "established_recruitment_count": n_rec,
        "task_specific_llc_comparisons": comparisons,
        "behavioral_support": behavioral,
    }
