#!/usr/bin/env python3
"""CLI entrypoint for Phase 0 controlled toy transformer pilot & preregistration lock."""

from __future__ import annotations

import argparse
import json
import sys

from aaai_rlvr_llc.pilot import run_phase0_pilot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 0 controlled toy transformer pilot and lock preregistration.json."
    )
    parser.add_argument("--config", required=True, help="Path to phase0_pilot.yaml")
    parser.add_argument(
        "--force-overwrite",
        action="store_true",
        help="Allow replacing an existing locked preregistration.json.",
    )
    args = parser.parse_args(argv)

    result = run_phase0_pilot(args.config, force_overwrite=args.force_overwrite)
    print(
        json.dumps(
            {
                "status": "ok",
                "preregistration_path": result["preregistration_path"],
                "calibration_path": result["calibration_path"],
                "manifest_path": result["manifest_path"],
                "locked_at_utc": result["preregistration"]["locked_at_utc"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
