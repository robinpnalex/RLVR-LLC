#!/usr/bin/env python3
"""CLI entrypoint for Milestone M4: Causal Circuit Analysis Suite."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from aaai_rlvr_llc.causal.runner import load_causal_config, run_causal_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run EAP screening, exact patching/ablations, reliability controls, and change-point detection."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to causal_patching.yaml configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic seed override.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=str,
        default=None,
        help="Optional override for paths.outputs_dir.",
    )
    parser.add_argument(
        "--preregistration",
        type=str,
        default=None,
        help="Optional override for paths.preregistration_path.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional override for paths.manifest_path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_causal_config(args.config)
        result = run_causal_pipeline(
            cfg,
            seed_override=args.seed,
            outputs_dir_override=args.outputs_dir,
            preregistration_override=args.preregistration,
            manifest_override=args.manifest,
        )
    except Exception as exc:
        print(f"[run_causal.py] ERROR: {exc}", file=sys.stderr)
        return 1

    summary = result["control_summary"]
    print(
        f"[run_causal.py] Completed {result['num_records']} causal records | "
        f"candidates={summary['selected_candidate_components']} | "
        f"reliability_passed={summary['reliability_passed']} | "
        f"outputs={result['causal_results_jsonl']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
