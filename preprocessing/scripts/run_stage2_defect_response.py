#!/usr/bin/env python
"""Command-line entry point for full-frame clean Stage 2 responses."""

import argparse
import sys
from pathlib import Path


PREPROCESS_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PREPROCESS_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage2_defect_response import run_stage2  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run full-frame Stage 2 clean bright-residual extraction"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PREPROCESS_DIR / "configs" / "stage2_defect_response.yaml",
    )
    return parser.parse_args()


def main():
    run_stage2(parse_args().config.resolve())


if __name__ == "__main__":
    main()
