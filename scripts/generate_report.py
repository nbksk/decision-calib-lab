"""Render comparison tables and PNG charts from offline summaries."""

import argparse
import sys
from pathlib import Path

from decision_calib_lab.config import RESULTS_DIR
from decision_calib_lab.result import Err
from decision_calib_lab.visualize.report import publish


def main() -> int:
    """Build the report in the selected results directory.

    The run ID identifies the metric JSON and figure subdirectory.
    Synthetic runs can be labeled explicitly for review.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    result = publish(args.results, args.run_id, args.synthetic)
    print(result.error if isinstance(result, Err) else result.value)
    return int(isinstance(result, Err))


if __name__ == "__main__":
    sys.exit(main())
