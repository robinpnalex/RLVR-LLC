#!/usr/bin/env python3
"""Deterministic end-to-end reproduction script against saved checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import yaml

from aaai_rlvr_llc.causal import run_causal_pipeline
from aaai_rlvr_llc.eval import run_phase5_evaluation
from aaai_rlvr_llc.llc import run_llc_pipeline


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    size = path.stat().st_size
    if size > 50 * (1 << 20):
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


def _verify_saved_checkpoints(manifest_path: Path, expected_hashes: dict[str, str] | None = None) -> None:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = raw if isinstance(raw, list) else raw.get("entries", [])
    for entry in entries:
        ckpt = Path(str(entry["checkpoint_path"]))
        if not ckpt.exists():
            raise FileNotFoundError(f"Saved checkpoint missing: {ckpt}")
        if expected_hashes and str(ckpt) in expected_hashes and ckpt.is_file():
            actual = _hash_file(ckpt)
            if actual != expected_hashes[str(ckpt)]:
                raise ValueError(
                    f"Checkpoint hash mismatch for {ckpt}: expected {expected_hashes[str(ckpt)]}, got {actual}"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce causal, LLC, and Phase 5 evaluation deterministically.")
    parser.add_argument("--config", default=None, help="Optional YAML config with paths.* and seed.")
    parser.add_argument("--preregistration", default=None, help="Path to locked preregistration.json.")
    parser.add_argument("--manifest", default=None, help="Path to checkpoints manifest.json.")
    parser.add_argument("--causal-config", default=None, help="Optional causal_patching.yaml to re-run.")
    parser.add_argument("--llc-config", default=None, help="Optional llc_sgld.yaml to re-run.")
    parser.add_argument("--outputs-dir", default=None, help="Directory for causal_results & llc_results.")
    parser.add_argument("--results-dir", default=None, help="Output directory for Phase 5 results.")
    parser.add_argument("--failure-cases-dir", default=None, help="Output directory for failure/disagreement logs.")
    parser.add_argument("--seed", type=int, default=None, help="Fixed reproduction seed.")
    args = parser.parse_args(argv)

    cfg = {}
    if args.config:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    paths = cfg.get("paths", {})

    prereg = args.preregistration or paths.get("preregistration_path")
    manifest = args.manifest or paths.get("manifest_path")
    outputs_dir = args.outputs_dir or paths.get("outputs_dir")
    results_dir = args.results_dir or paths.get("results_dir")
    failure_dir = args.failure_cases_dir or paths.get("failure_cases_dir")
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))

    if not all([prereg, manifest, outputs_dir, results_dir, failure_dir]):
        parser.error("Missing required reproduction paths (via --config or explicit flags).")

    # Verify saved checkpoints & check against any recorded provenance hashes/seed
    expected_hashes = None
    existing_summary = Path(results_dir) / "phase5_summary.json"
    if existing_summary.is_file():
        prev = json.loads(existing_summary.read_text(encoding="utf-8"))
        prev_seed = prev.get("seed")
        if prev_seed is not None and int(prev_seed) != int(seed):
            raise ValueError(f"Reproduction seed mismatch: expected {prev_seed}, got {seed}.")
        expected_hashes = prev.get("provenance", {}).get("checkpoint_hashes")

    _verify_saved_checkpoints(Path(manifest), expected_hashes=expected_hashes)

    if args.causal_config:
        run_causal_pipeline(args.causal_config)
    if args.llc_config:
        run_llc_pipeline(args.llc_config)

    res = run_phase5_evaluation(
        preregistration_path=prereg,
        manifest_path=manifest,
        outputs_dir=outputs_dir,
        results_dir=results_dir,
        failure_cases_dir=failure_dir,
        seed=seed,
    )
    print(
        json.dumps(
            {
                "status": "reproduced",
                "summary_path": res["summary_path"],
                "failure_cases_path": res["failure_cases_path"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
