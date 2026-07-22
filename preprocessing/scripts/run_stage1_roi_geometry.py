#!/usr/bin/env python
"""Command-line entry point for full-frame Stage 1 ROI geometry."""

import argparse
import sys
from pathlib import Path


PREPROCESS_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PREPROCESS_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage1_roi_geometry import run_stage1  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Extract full-frame lens ROI geometry")
    parser.add_argument(
        "--config",
        type=Path,
        default=PREPROCESS_DIR / "configs" / "stage1_roi_geometry.yaml",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_stage1(args.config.resolve())


if __name__ == "__main__":
    main()
