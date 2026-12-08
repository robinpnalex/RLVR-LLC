#!/usr/bin/env python3
"""CLI entrypoint for Milestone M5: Refined LLC Estimation (R(theta) & NLL, wrLLC/drLLC/wdrLLC)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from aaai_rlvr_llc.llc.runner import run_llc_pipeline


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run localized SGLD refined LLC estimation and change-point detection."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to configs/llc_sgld.yaml",
    )
    parser.add_argument(
        "--preregistration",
        type=Path,
        default=None,
        help="Optional override path to locked preregistration.json",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional override path to checkpoints/manifest.json",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Optional override directory for llc_results.{jsonl,parquet}",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional override directory containing <split>.jsonl files",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override base RNG seed",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        records = run_llc_pipeline(
            args.config,
            preregistration_override=args.preregistration,
            manifest_override=args.manifest,
            outputs_dir_override=args.outputs_dir,
            data_dir_override=args.data_dir,
            seed_override=args.seed,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: run_llc failed: {exc}", file=sys.stderr)
        return 1

    print(f"run_llc completed: wrote {len(records)} LLC records.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
