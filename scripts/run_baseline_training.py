"""Reproducible CLI runner for the Phase 5 LOPO baseline SVM pipeline."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import joblib
import pandas as pd

# Ensure repository root is importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from model.dataset import iter_recordings
from model.svm_training import (
    BaselineTrainingResult,
    run_lopo_svm_baseline_from_recordings,
)


def save_baseline_outputs(
    result: BaselineTrainingResult,
    output_dir: Path,
    *,
    dataset_root: Path,
    recording_count: int,
) -> dict:
    """Serialize predictions, fold model artifacts, and run summary."""

    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = output_dir / "predictions.csv"
    predictions_df = pd.DataFrame([asdict(pred) for pred in result.predictions])
    expected_columns = [
        "fold_id",
        "participant_id",
        "recording_id",
        "activity",
        "unit_start",
        "unit_end",
        "true_label",
        "predicted_label",
        "decision_score",
    ]
    predictions_df = predictions_df[expected_columns]
    predictions_df.to_csv(predictions_path, index=False)

    model_artifacts: list[str] = []
    for fold_model in result.fold_models:
        participants_tag = "_".join(fold_model.test_participants)
        artifact_path = models_dir / f"fold_{fold_model.fold_id:02d}_{participants_tag}.joblib"
        joblib.dump(
            {
                "fold_id": fold_model.fold_id,
                "test_participants": fold_model.test_participants,
                "train_rows": fold_model.train_rows,
                "test_rows": fold_model.test_rows,
                "scaler_pipeline": fold_model.scaler_pipeline,
                "estimator": fold_model.estimator,
            },
            artifact_path,
        )
        model_artifacts.append(str(artifact_path))

    summary = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "recording_count": recording_count,
        "fold_count": len(result.fold_models),
        "prediction_count": len(result.predictions),
        "excluded_recordings": result.excluded_recordings,
        "config": {
            **result.config,
            "window_size": 50,
            "stride": 25,
        },
        "artifacts": {
            "predictions_csv": str(predictions_path),
            "model_artifacts": model_artifacts,
        },
    }
    summary_path = output_dir / "run_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def run_baseline_pipeline(
    dataset_root: Path,
    output_dir: Path,
) -> dict:
    """Load recordings strictly, run LOPO baseline SVM, and save outputs."""

    recordings = list(iter_recordings(dataset_root, strict=True))
    if not recordings:
        raise ValueError(f"No recordings found under {dataset_root}")

    result = run_lopo_svm_baseline_from_recordings(
        recordings,
        window_size=50,
        stride=25,
        C=1.0,
        max_iter=5000,
        random_seed=42,
    )
    return save_baseline_outputs(
        result,
        output_dir,
        dataset_root=dataset_root,
        recording_count=len(recordings),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Phase 5 LOPO baseline SVM training pipeline.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset/WiFall"),
        help="Path to the WiFall dataset root directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/baseline"),
        help="Directory where predictions, models, and summary are written.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = run_baseline_pipeline(args.dataset_root, args.output_dir)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Baseline training complete: {summary['fold_count']} folds, "
        f"{summary['prediction_count']} predictions -> {summary['output_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
