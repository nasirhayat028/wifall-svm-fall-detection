"""CLI runner for Phase 7 evaluation of Phase 6 held-out predictions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from model.evaluation import evaluate_baseline_predictions, write_evaluation_report


def run_evaluation(
    predictions_csv: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Load Phase 6 predictions CSV and write JSON/Markdown evaluation reports."""

    if not predictions_csv.is_file():
        raise FileNotFoundError(f"Predictions file not found: {predictions_csv}")
    predictions_df = pd.read_csv(predictions_csv)
    report = evaluate_baseline_predictions(predictions_df)
    return write_evaluation_report(report, output_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Phase 6 held-out LOPO predictions.",
    )
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        default=Path("outputs/baseline/predictions.csv"),
        help="Path to Phase 6 predictions.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/evaluation"),
        help="Directory for evaluation_report.json and evaluation_report.md.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        json_path, md_path = run_evaluation(args.predictions_csv, args.output_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Evaluation complete: {json_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
