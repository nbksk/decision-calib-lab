"""Aggregate saved experiment batches without making API requests."""

import argparse
import sys
from pathlib import Path

from decision_calib_lab.config import METRICS_DIR, RAW_LOGS_DIR
from decision_calib_lab.result import Err
from decision_calib_lab.runners.analysis import compute


def main() -> int:
    """Select an existing run and write a machine-readable summary.

    Use a separate raw root for fixture-based smoke tests.
    Return a failing status if replay or validation fails.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--raw-root", type=Path, default=RAW_LOGS_DIR)
    parser.add_argument("--output", type=Path, default=METRICS_DIR)
    args = parser.parse_args()
    result = compute(args.raw_root, args.output, args.run_id)
    print(result.error if isinstance(result, Err) else result.value)
    return int(isinstance(result, Err))


if __name__ == "__main__":
    sys.exit(main())
