"""Phase 5 evaluation runner: H2 alignment, H1 mechanisms, H3 exploratory, and paper artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from aaai_rlvr_llc.eval.h1_mechanisms import classify_h1_mechanisms
from aaai_rlvr_llc.eval.h2_alignment import evaluate_h2_alignment
from aaai_rlvr_llc.eval.h3_signatures import evaluate_h3_exploratory


def _load_records_file(outputs_dir: Path, stem: str) -> list[dict[str, Any]]:
    """Load ``<stem>.parquet`` or ``<stem>.jsonl`` from ``outputs_dir``."""
    pq_path = outputs_dir / f"{stem}.parquet"
    jsonl_path = outputs_dir / f"{stem}.jsonl"

    if pq_path.is_file() and pq_path.stat().st_size > 0:
        df = pd.read_parquet(pq_path)
        recs = df.to_dict(orient="records")
        cleaned: list[dict[str, Any]] = []
        for r in recs:
            row: dict[str, Any] = {}
            for k, v in r.items():
                if hasattr(v, "tolist") and not isinstance(v, (bytes, str)):
                    row[k] = v.tolist()
                elif hasattr(v, "item") and not isinstance(v, (bytes, str)):
                    row[k] = v.item()
                else:
                    row[k] = v
            cleaned.append(row)
        return cleaned

    if jsonl_path.is_file() and jsonl_path.stat().st_size > 0:
        rows: list[dict[str, Any]] = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                rows.append(json.loads(s))
        return rows

    return []


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    size = path.stat().st_size
    if size > 50 * (1 << 20):
        # Fast deterministic fingerprint (size + first 1 MiB + last 1 MiB) for large model shards
        h.update(str(size).encode("utf-8"))
        with path.open("rb") as fh:
            h.update(fh.read(1 << 20))
            fh.seek(max(0, size - (1 << 20)))
            h.update(fh.read(1 << 20))
        return h.hexdigest()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_manifest_checkpoint_hashes(
    manifest_entries: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for entry in manifest_entries:
        ckpt_str = str(entry.get("checkpoint_path", ""))
        if not ckpt_str:
            continue
        p = Path(ckpt_str)
        if p.is_file():
            hashes[ckpt_str] = _hash_file(p)
        elif p.is_dir():
            # Hash sorted file list + sizes for HF dir checkpoints
            parts = sorted(
                f"{sub.relative_to(p)}:{sub.stat().st_size}"
                for sub in p.rglob("*")
                if sub.is_file()
            )
            hashes[ckpt_str] = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    return hashes


def _write_h2_csv(h2_summary: Mapping[str, Any], out_path: Path) -> None:
    fieldnames = [
        "objective",
        "method",
        "matches",
        "missed_causal_changes",
        "unmatched_signals",
        "precision",
        "recall",
        "f1",
        "null_f1_mean",
        "empirical_p_value",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for obj, stats in sorted(h2_summary.get("by_objective", {}).items()):
            null_b = stats["baselines"]["shifted_timeline_null"]
            writer.writerow(
                {
                    "objective": obj,
                    "method": "refined_llc",
                    "matches": stats["matches"],
                    "missed_causal_changes": stats["missed_causal_changes"],
                    "unmatched_signals": stats["unmatched_llc_signals"],
                    "precision": round(stats["precision"], 6),
                    "recall": round(stats["recall"], 6),
                    "f1": round(stats["f1"], 6),
                    "null_f1_mean": round(null_b["null_f1_mean"], 6),
                    "empirical_p_value": round(null_b["empirical_p_value"], 6),
                }
            )
            for bname in ("reward", "evenly_spaced"):
                b = stats["baselines"][bname]
                writer.writerow(
                    {
                        "objective": obj,
                        "method": f"baseline_{bname}",
                        "matches": b["matches"],
                        "missed_causal_changes": b["missed_causal_changes"],
                        "unmatched_signals": b["unmatched_signals"],
                        "precision": round(b["precision"], 6),
                        "recall": round(b["recall"], 6),
                        "f1": round(b["f1"], 6),
                        "null_f1_mean": "",
                        "empirical_p_value": "",
                    }
                )


def _write_h1_csv(h1_summary: Mapping[str, Any], out_path: Path) -> None:
    fieldnames = [
        "run_id",
        "condition",
        "seed",
        "component_id",
        "classification",
        "reason",
        "baseline_target_effect",
        "final_target_effect",
        "target_effect_delta",
        "baseline_related_effect",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in h1_summary.get("classifications", []):
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _render_paper_tables_md(
    h2: Mapping[str, Any],
    h1: Mapping[str, Any],
    h3: Mapping[str, Any],
) -> str:
    lines = [
        "# Phase 5 Evaluation — Paper-Ready Summary Tables",
        "",
        "## Table 1: H2 Primary Alignment (Refined LLC vs. Baselines)",
        "",
        f"Matching window: `±{h2['matching_window_checkpoints']}` checkpoints | "
        f"Inconclusive LLC rate: `{h2['inconclusive_llc_rate']:.3f}` "
        f"({h2['inconclusive_llc_count']}/{h2['total_llc_records']})",
        "",
        "| Objective | Method | Matches | Missed Causal | Unmatched | Precision | Recall | F1 | Null F1 | p-value |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for obj, stats in sorted(h2.get("by_objective", {}).items()):
        null_b = stats["baselines"]["shifted_timeline_null"]
        lines.append(
            f"| {obj} | refined_llc | {stats['matches']} | {stats['missed_causal_changes']} | "
            f"{stats['unmatched_llc_signals']} | {stats['precision']:.3f} | {stats['recall']:.3f} | "
            f"{stats['f1']:.3f} | {null_b['null_f1_mean']:.3f} | {null_b['empirical_p_value']:.4f} |"
        )
        for bname in ("reward", "evenly_spaced"):
            b = stats["baselines"][bname]
            lines.append(
                f"| {obj} | baseline_{bname} | {b['matches']} | {b['missed_causal_changes']} | "
                f"{b['unmatched_signals']} | {b['precision']:.3f} | {b['recall']:.3f} | "
                f"{b['f1']:.3f} | — | — |"
            )

    counts = h1.get("counts", {})
    lines.extend(
        [
            "",
            "## Table 2: H1 Mechanistic Classification",
            "",
            "| Category | Count |",
            "|---|---:|",
            f"| Strengthening | {counts.get('strengthening', 0)} |",
            f"| Recruitment | {counts.get('recruitment', 0)} |",
            f"| Unresolved | {counts.get('unresolved', 0)} |",
            "",
            "## Table 3: H3 Exploratory Task-Specific LLC Patterns",
            "",
            f"Status: `{h3.get('status', 'unknown')}` "
            f"(strengthening={h3.get('established_strengthening_count', 0)}, "
            f"recruitment={h3.get('established_recruitment_count', 0)})",
            "",
        ]
    )
    return "\n".join(lines)


def run_phase5_evaluation(
    *,
    preregistration_path: str | Path,
    manifest_path: str | Path,
    outputs_dir: str | Path,
    results_dir: str | Path,
    failure_cases_dir: str | Path,
    seed: int = 42,
    num_permutations: int = 200,
) -> dict[str, Any]:
    """Execute Phase 5 alignment (H2), mechanistic (H1), and exploratory (H3) evaluation."""
    prereg_p = Path(preregistration_path)
    manifest_p = Path(manifest_path)
    out_p = Path(outputs_dir)
    res_p = Path(results_dir)
    fail_p = Path(failure_cases_dir)

    if not prereg_p.is_file():
        raise FileNotFoundError(f"Missing locked preregistration.json: {prereg_p}")
    prereg = json.loads(prereg_p.read_text(encoding="utf-8"))
    window = int(prereg["matching_window_checkpoints"])

    manifest_entries: list[dict[str, Any]] = []
    if manifest_p.is_file():
        raw_m = json.loads(manifest_p.read_text(encoding="utf-8"))
        manifest_entries = raw_m if isinstance(raw_m, list) else raw_m.get("entries", [])

    causal_records = _load_records_file(out_p, "causal_results")
    llc_records = _load_records_file(out_p, "llc_results")

    h2_summary, h2_disagreements = evaluate_h2_alignment(
        causal_records,
        llc_records,
        manifest_entries,
        matching_window_checkpoints=window,
        num_permutations=num_permutations,
        seed=seed,
    )
    h1_summary, h1_unresolved = classify_h1_mechanisms(causal_records)
    h3_summary = evaluate_h3_exploratory(
        h1_summary["classifications"],
        llc_records,
        manifest_entries,
    )

    res_p.mkdir(parents=True, exist_ok=True)
    fail_p.mkdir(parents=True, exist_ok=True)

    ckpt_hashes = _compute_manifest_checkpoint_hashes(manifest_entries)
    summary_payload: dict[str, Any] = {
        "seed": int(seed),
        "h2_alignment": h2_summary,
        "h1_mechanisms": h1_summary,
        "h3_exploratory": h3_summary,
        "provenance": {
            "preregistration_path": str(prereg_p),
            "manifest_path": str(manifest_p),
            "causal_records_count": len(causal_records),
            "llc_records_count": len(llc_records),
            "checkpoint_hashes": ckpt_hashes,
            "reproduction_command": (
                f"python scripts/reproduce_all.py --preregistration {prereg_p} "
                f"--manifest {manifest_p} --outputs-dir {out_p} "
                f"--results-dir {res_p} --failure-cases-dir {fail_p} --seed {seed}"
            ),
        },
    }

    summary_path = res_p / "phase5_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_h2_csv(h2_summary, res_p / "h2_alignment_table.csv")
    _write_h1_csv(h1_summary, res_p / "h1_mechanisms_table.csv")
    (res_p / "paper_tables.md").write_text(
        _render_paper_tables_md(h2_summary, h1_summary, h3_summary), encoding="utf-8"
    )

    failure_bundle = {
        "seed": int(seed),
        "total_disagreements_and_failures": len(h2_disagreements) + len(h1_unresolved),
        "h2_disagreements": h2_disagreements,
        "h1_unresolved": h1_unresolved,
    }
    failure_path = fail_p / "disagreements_and_failures.json"
    failure_path.write_text(json.dumps(failure_bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "summary_path": str(summary_path),
        "failure_cases_path": str(failure_path),
        "summary": summary_payload,
        "failure_bundle": failure_bundle,
    }
