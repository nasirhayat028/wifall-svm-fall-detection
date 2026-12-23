"""Read-only Flask backend for the WiFall Sentinel academic demonstration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS_DIR = REPO_ROOT / "outputs"

ALLOWED_MODELS = {"baseline", "tuned"}
REQUIRED_PREDICTION_COLS = {
    "fold_id",
    "participant_id",
    "recording_id",
    "activity",
    "unit_start",
    "unit_end",
    "true_label",
    "predicted_label",
    "decision_score",
}


class ArtifactNotFoundError(FileNotFoundError):
    """Raised when a required project output artifact is missing."""


class MalformedArtifactError(ValueError):
    """Raised when an existing JSON or CSV artifact cannot be parsed."""


def _load_json_artifact(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ArtifactNotFoundError(f"Required artifact not found: {path.name}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MalformedArtifactError(f"Malformed JSON artifact {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise MalformedArtifactError(f"Expected JSON object in {path.name}")
    return data


def _load_predictions_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise ArtifactNotFoundError(f"Required predictions artifact not found: {path.name}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise MalformedArtifactError(f"Malformed CSV artifact {path.name}: {exc}") from exc
    missing = REQUIRED_PREDICTION_COLS - set(df.columns)
    if missing:
        raise MalformedArtifactError(
            f"Missing columns in {path.name}: {sorted(missing)}"
        )
    if df.empty:
        raise MalformedArtifactError(f"Predictions CSV {path.name} is empty")
    return df


def create_app(outputs_dir: Path | str | None = None) -> Flask:
    base_outputs = Path(outputs_dir) if outputs_dir is not None else DEFAULT_OUTPUTS_DIR
    app = Flask(__name__)

    @app.errorhandler(ArtifactNotFoundError)
    def handle_not_found(exc: ArtifactNotFoundError):
        return jsonify({"error": str(exc)}), 404

    @app.errorhandler(MalformedArtifactError)
    def handle_malformed(_exc: MalformedArtifactError):
        return jsonify({"error": "Malformed project artifact"}), 500

    @app.errorhandler(Exception)
    def handle_unexpected(_exc: Exception):
        return jsonify({"error": "Internal server error"}), 500

    @app.get("/api/health")
    def health():
        return (
            jsonify(
                {
                    "status": "ok",
                    "service": "wifall-sentinel-api",
                    "outputs_present": base_outputs.is_dir(),
                }
            ),
            200,
        )

    @app.get("/api/overview")
    def overview():
        dataset = _load_json_artifact(base_outputs / "dataset" / "dataset_inspection.json")
        baseline_run = _load_json_artifact(base_outputs / "baseline" / "run_summary.json")
        evaluation = _load_json_artifact(base_outputs / "evaluation" / "evaluation_report.json")
        tuning = _load_json_artifact(base_outputs / "tuned" / "tuning_summary.json")

        return (
            jsonify(
                {
                    "dataset": {
                        "total_csv_recordings": dataset.get("total_csv_recordings"),
                        "total_packet_rows": dataset.get("total_packet_rows"),
                        "participant_count": len(dataset.get("participant_ids", [])),
                        "activity_folders": dataset.get("activity_folders", []),
                        "binary_recordings": dataset.get("binary_recordings", {}),
                    },
                    "baseline": {
                        "config": baseline_run.get("config", {}),
                        "fold_count": baseline_run.get("fold_count"),
                        "prediction_count": baseline_run.get("prediction_count"),
                        "recording_count": baseline_run.get("recording_count"),
                        "window_level_pooled": evaluation.get("window_level", {}).get("pooled"),
                        "window_level_participant_macro": evaluation.get("window_level", {}).get(
                            "participant_macro"
                        ),
                    },
                    "tuned": {
                        "config": tuning.get("config", {}),
                        "fold_count": tuning.get("fold_count"),
                        "prediction_count": tuning.get("prediction_count"),
                        "selected_c_distribution": tuning.get("selected_c_distribution", {}),
                        "baseline_comparison": tuning.get("baseline_comparison", {}),
                    },
                }
            ),
            200,
        )

    @app.get("/api/dataset")
    def dataset():
        data = _load_json_artifact(base_outputs / "dataset" / "dataset_inspection.json")
        return (
            jsonify(
                {
                    "total_csv_recordings": data.get("total_csv_recordings"),
                    "total_packet_rows": data.get("total_packet_rows"),
                    "participant_ids": data.get("participant_ids", []),
                    "activity_folders": data.get("activity_folders", []),
                    "recordings_per_participant": data.get("recordings_per_participant", {}),
                    "packets_per_participant": data.get("packets_per_participant", {}),
                    "recordings_per_activity": data.get("recordings_per_activity", {}),
                    "packets_per_activity": data.get("packets_per_activity", {}),
                    "binary_recordings": data.get("binary_recordings", {}),
                    "binary_packets": data.get("binary_packets", {}),
                    "csi": data.get("csi", {}),
                    "limitations": data.get("limitations", []),
                }
            ),
            200,
        )

    @app.get("/api/evaluation")
    def evaluation():
        eval_report = _load_json_artifact(
            base_outputs / "evaluation" / "evaluation_report.json"
        )
        tuning = _load_json_artifact(base_outputs / "tuned" / "tuning_summary.json")
        return (
            jsonify(
                {
                    "baseline": eval_report,
                    "tuned_comparison": tuning.get("baseline_comparison", {}),
                    "tuned_config": tuning.get("config", {}),
                }
            ),
            200,
        )

    @app.get("/api/participants")
    def participants():
        eval_report = _load_json_artifact(
            base_outputs / "evaluation" / "evaluation_report.json"
        )
        error_report = _load_json_artifact(
            base_outputs / "error_analysis" / "error_analysis_report.json"
        )
        tuning = _load_json_artifact(base_outputs / "tuned" / "tuning_summary.json")

        return (
            jsonify(
                {
                    "evaluation_per_participant": eval_report.get("window_level", {}).get(
                        "per_participant", []
                    ),
                    "error_per_participant": error_report.get("prediction_errors", {}).get(
                        "per_participant", []
                    ),
                    "selected_c_distribution": tuning.get("selected_c_distribution", {}),
                    "tuned_folds": [
                        {
                            "fold_id": f.get("fold_id"),
                            "test_participants": f.get("test_participants", []),
                            "selected_c": f.get("selected_c"),
                            "train_rows": f.get("train_rows"),
                            "test_rows": f.get("test_rows"),
                        }
                        for f in tuning.get("folds", [])
                    ],
                    "baseline_vs_tuned_per_participant": tuning.get(
                        "baseline_comparison", {}
                    ).get("per_participant", []),
                }
            ),
            200,
        )

    @app.get("/api/error-analysis")
    def error_analysis():
        report = _load_json_artifact(
            base_outputs / "error_analysis" / "error_analysis_report.json"
        )
        rec_errors = report.get("recording_errors", {})
        incorrect = rec_errors.get("incorrect_recordings", [])
        return (
            jsonify(
                {
                    "window_count": report.get("window_count"),
                    "participant_count": report.get("participant_count"),
                    "prediction_errors": report.get("prediction_errors", {}),
                    "recording_errors_summary": {
                        "total_recordings": rec_errors.get("total_recordings"),
                        "recordings_with_any_error": rec_errors.get("recordings_with_any_error"),
                        "majority_vote_errors": sum(
                            1 for r in incorrect if r.get("majority_vote_error")
                        ),
                        "mean_score_errors": sum(
                            1 for r in incorrect if r.get("mean_score_error")
                        ),
                    },
                    "pooled_feature_diagnostics": report.get("feature_diagnostics", {}).get(
                        "pooled_fall_vs_non_fall", {}
                    ),
                    "decision_score_diagnostics": report.get(
                        "decision_score_diagnostics", {}
                    ),
                }
            ),
            200,
        )

    @app.get("/api/replay/recordings")
    def replay_recordings():
        model = request.args.get("model", "baseline")
        if model not in ALLOWED_MODELS:
            return jsonify({"error": f"Invalid model '{model}'; expected baseline or tuned"}), 400

        df = _load_predictions_csv(base_outputs / model / "predictions.csv")
        grouped = (
            df.groupby(["participant_id", "recording_id", "activity", "true_label"], sort=True)
            .size()
            .reset_index(name="window_count")
        )
        recordings = [
            {
                "participant_id": str(row.participant_id),
                "recording_id": str(row.recording_id),
                "activity": str(row.activity),
                "true_label": int(row.true_label),
                "window_count": int(row.window_count),
            }
            for row in grouped.itertuples(index=False)
        ]
        return jsonify({"model": model, "recordings": recordings}), 200

    @app.get("/api/replay/recording")
    def replay_recording():
        model = request.args.get("model", "baseline")
        participant_id = request.args.get("participant_id", "").strip()
        recording_id = request.args.get("recording_id", "").strip()

        if model not in ALLOWED_MODELS:
            return jsonify({"error": f"Invalid model '{model}'; expected baseline or tuned"}), 400
        if not participant_id or not recording_id:
            return jsonify({"error": "participant_id and recording_id are required"}), 400

        df = _load_predictions_csv(base_outputs / model / "predictions.csv")
        subset = df[
            (df["participant_id"].astype(str) == participant_id)
            & (df["recording_id"].astype(str) == recording_id)
        ].sort_values(["unit_start", "unit_end"])

        if subset.empty:
            return (
                jsonify(
                    {
                        "error": f"Recording not found for participant_id={participant_id}, recording_id={recording_id}"
                    }
                ),
                404,
            )

        windows = [
            {
                "fold_id": int(row.fold_id),
                "unit_start": int(row.unit_start),
                "unit_end": int(row.unit_end),
                "true_label": int(row.true_label),
                "predicted_label": int(row.predicted_label),
                "decision_score": float(row.decision_score),
            }
            for row in subset.itertuples(index=False)
        ]
        first = subset.iloc[0]
        return (
            jsonify(
                {
                    "model": model,
                    "participant_id": participant_id,
                    "recording_id": recording_id,
                    "activity": str(first["activity"]),
                    "true_label": int(first["true_label"]),
                    "window_count": len(windows),
                    "windows": windows,
                }
            ),
            200,
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
