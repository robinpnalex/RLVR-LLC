#!/usr/bin/env python3
"""CLI entrypoint for Phase 5 alignment (H2), mechanistic (H1), and exploratory (H3) evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import yaml

from aaai_rlvr_llc.eval import run_phase5_evaluation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 5 H2/H1/H3 evaluation.")
    parser.add_argument("--config", default=None, help="Optional YAML config with paths.* and seed.")
    parser.add_argument("--preregistration", default=None, help="Path to locked preregistration.json.")
    parser.add_argument("--manifest", default=None, help="Path to checkpoints manifest.json.")
    parser.add_argument("--outputs-dir", default=None, help="Directory with causal_results & llc_results.")
    parser.add_argument("--results-dir", default=None, help="Output directory for Phase 5 results.")
    parser.add_argument("--failure-cases-dir", default=None, help="Output directory for failure/disagreement logs.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for permutation null tests.")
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
        parser.error(
            "Provide either --config with paths.* or all of --preregistration, --manifest, "
            "--outputs-dir, --results-dir, and --failure-cases-dir."
        )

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
                "status": "ok",
                "summary_path": res["summary_path"],
                "failure_cases_path": res["failure_cases_path"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
