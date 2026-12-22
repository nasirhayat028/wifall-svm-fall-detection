"""CLI runner for Phase 9 nested participant-aware LinearSVC tuning."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from model.dataset import iter_recordings
from model.nested_tuning import (
    run_nested_tuning_from_recordings,
    save_nested_tuning_outputs,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 9 nested LOPO + GroupKFold LinearSVC tuning.",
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
        default=Path("outputs/tuned"),
        help="Directory for tuned outputs.",
    )
    parser.add_argument(
        "--baseline-predictions",
        type=Path,
        default=Path("outputs/baseline/predictions.csv"),
        help="Optional Phase 6 predictions.csv for comparison.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        recordings = list(iter_recordings(args.dataset_root, strict=True))
        if not recordings:
            raise ValueError(f"No recordings found under {args.dataset_root}")
        result = run_nested_tuning_from_recordings(recordings)
        summary = save_nested_tuning_outputs(
            result,
            args.output_dir,
            baseline_predictions_csv=args.baseline_predictions,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Nested tuning complete: {summary['fold_count']} folds, "
        f"{summary['prediction_count']} predictions -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
