#!/usr/bin/env python
"""Command-line entry point for the final three-group k5 Stage 3 batch."""

import argparse
import sys
from pathlib import Path


PREPROCESS_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PREPROCESS_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage3_morphology_grid import run_stage3_morphology_grid  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate the final k5-i1, k5-i2, and k5-i3 YOLO-ready groups from the completed "
            "Stage 2 clean-response images"
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PREPROCESS_DIR / "configs" / "stage3_morphology_grid.yaml",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace existing Stage 3 final images",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        report = run_stage3_morphology_grid(
            args.config.resolve(), overwrite=args.overwrite
        )
    except Exception as exc:
        print(
            "Stage 3 batch failed before completion: {}: {}".format(
                type(exc).__name__, exc
            ),
            file=sys.stderr,
        )
        return 1
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())
