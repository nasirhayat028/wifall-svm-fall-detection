"""CLI runner for Phase 8 participant-wise error analysis & feature diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from model.dataset import iter_recordings
from model.error_analysis import run_error_analysis, write_error_analysis_report
from model.features import extract_recording_window_features


def execute_error_analysis(
    predictions_csv: Path,
    dataset_root: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    if not predictions_csv.is_file():
        raise FileNotFoundError(f"Predictions file not found: {predictions_csv}")

    predictions_df = pd.read_csv(predictions_csv)
    recordings = list(iter_recordings(dataset_root, strict=True))
    if not recordings:
        raise ValueError(f"No recordings found under {dataset_root}")

    X, _, records, _ = extract_recording_window_features(
        recordings,
        window_size=50,
        stride=25,
    )
    report = run_error_analysis(predictions_df, X, records)
    return write_error_analysis_report(report, output_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 8 read-only error analysis on Phase 6 predictions.",
    )
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        default=Path("outputs/baseline/predictions.csv"),
        help="Path to Phase 6 predictions.csv.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset/WiFall"),
        help="Path to WiFall dataset root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/error_analysis"),
        help="Directory for error_analysis_report.json and error_analysis_report.md.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        json_path, md_path = execute_error_analysis(
            args.predictions_csv,
            args.dataset_root,
            args.output_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Error analysis complete: {json_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
