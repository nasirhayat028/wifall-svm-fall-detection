"""Unit and integration tests for the Phase 3 read-only Flask API."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from backend.app import create_app


def _populate_synthetic_outputs(root: Path) -> None:
    (root / "dataset").mkdir(parents=True, exist_ok=True)
    (root / "baseline").mkdir(parents=True, exist_ok=True)
    (root / "evaluation").mkdir(parents=True, exist_ok=True)
    (root / "error_analysis").mkdir(parents=True, exist_ok=True)
    (root / "tuned").mkdir(parents=True, exist_ok=True)

    (root / "dataset" / "dataset_inspection.json").write_text(
        json.dumps(
            {
                "total_csv_recordings": 4,
                "total_packet_rows": 200,
                "participant_ids": ["ID0", "ID1"],
                "activity_folders": ["fall", "walk"],
                "recordings_per_participant": {"ID0": 2, "ID1": 2},
                "packets_per_participant": {"ID0": 100, "ID1": 100},
                "recordings_per_activity": {"fall": 2, "walk": 2},
                "packets_per_activity": {"fall": 100, "walk": 100},
                "binary_recordings": {"fall": 2, "non_fall": 2},
                "binary_packets": {"fall": 100, "non_fall": 100},
                "csi": {"expected_length": 104},
                "limitations": ["Demo limitation"],
            }
        ),
        encoding="utf-8",
    )

    (root / "baseline" / "run_summary.json").write_text(
        json.dumps(
            {
                "config": {"model": "LinearSVC", "C": 1.0},
                "fold_count": 2,
                "prediction_count": 4,
                "recording_count": 4,
            }
        ),
        encoding="utf-8",
    )

    (root / "evaluation" / "evaluation_report.json").write_text(
        json.dumps(
            {
                "window_count": 4,
                "participant_count": 2,
                "window_level": {
                    "pooled": {"balanced_accuracy": 0.75, "accuracy": 0.75},
                    "participant_macro": {"balanced_accuracy": 0.75, "accuracy": 0.75},
                    "per_participant": [
                        {
                            "participant_id": "ID0",
                            "balanced_accuracy": 1.0,
                            "true_positives": 1,
                            "true_negatives": 1,
                            "false_positives": 0,
                            "false_negatives": 0,
                        }
                    ],
                },
                "recording_level": {
                    "majority_vote": {"participant_macro": {"balanced_accuracy": 0.75}},
                    "mean_decision_score": {"participant_macro": {"balanced_accuracy": 0.75}},
                },
            }
        ),
        encoding="utf-8",
    )

    (root / "error_analysis" / "error_analysis_report.json").write_text(
        json.dumps(
            {
                "window_count": 4,
                "participant_count": 2,
                "prediction_errors": {
                    "per_participant": [{"participant_id": "ID0", "fnr": 0.0, "fpr": 0.0}],
                    "per_activity": [{"activity": "fall", "error_rate": 0.0}],
                    "weakest_fall_participants": ["ID1"],
                    "weakest_non_fall_participants": ["ID1"],
                },
                "recording_errors": {
                    "total_recordings": 4,
                    "recordings_with_any_error": 1,
                    "incorrect_recordings": [{"majority_vote_error": True, "mean_score_error": False}],
                },
                "feature_diagnostics": {
                    "pooled_fall_vs_non_fall": {"window_mean": {"cohens_d": 0.5}}
                },
                "decision_score_diagnostics": {"near_threshold": 0.5, "near_threshold_count": 1},
            }
        ),
        encoding="utf-8",
    )

    (root / "tuned" / "tuning_summary.json").write_text(
        json.dumps(
            {
                "config": {"outer_strategy": "lopo"},
                "fold_count": 2,
                "prediction_count": 4,
                "selected_c_distribution": {"0.01": 2},
                "folds": [
                    {
                        "fold_id": 1,
                        "test_participants": ["ID0"],
                        "selected_c": 0.01,
                        "train_rows": 2,
                        "test_rows": 2,
                    }
                ],
                "baseline_comparison": {
                    "summary_metrics": {
                        "window_pooled_balanced_accuracy": {
                            "baseline": 0.75,
                            "tuned": 0.75,
                            "diff": 0.0,
                        }
                    },
                    "per_participant": [
                        {
                            "participant_id": "ID0",
                            "baseline_balanced_accuracy": 1.0,
                            "tuned_balanced_accuracy": 1.0,
                            "diff_balanced_accuracy": 0.0,
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    preds = pd.DataFrame(
        [
            {
                "fold_id": 1,
                "participant_id": "ID0",
                "recording_id": "rec_1",
                "activity": "fall",
                "unit_start": 0,
                "unit_end": 50,
                "true_label": 1,
                "predicted_label": 1,
                "decision_score": 0.85,
            },
            {
                "fold_id": 1,
                "participant_id": "ID0",
                "recording_id": "rec_1",
                "activity": "fall",
                "unit_start": 25,
                "unit_end": 75,
                "true_label": 1,
                "predicted_label": 0,
                "decision_score": -0.15,
            },
        ]
    )
    preds.to_csv(root / "baseline" / "predictions.csv", index=False)
    preds.to_csv(root / "tuned" / "predictions.csv", index=False)


def test_all_endpoints_success_with_synthetic_outputs(tmp_path: Path) -> None:
    _populate_synthetic_outputs(tmp_path)
    client = create_app(outputs_dir=tmp_path).test_client()

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/overview").status_code == 200
    assert client.get("/api/dataset").status_code == 200
    assert client.get("/api/evaluation").status_code == 200
    assert client.get("/api/participants").status_code == 200
    assert client.get("/api/error-analysis").status_code == 200

    rec_list = client.get("/api/replay/recordings?model=baseline")
    assert rec_list.status_code == 200
    assert len(rec_list.get_json()["recordings"]) == 1

    rec = client.get("/api/replay/recording?model=tuned&participant_id=ID0&recording_id=rec_1")
    assert rec.status_code == 200
    data = rec.get_json()
    assert data["window_count"] == 2
    assert [w["unit_start"] for w in data["windows"]] == [0, 25]


def test_missing_malformed_and_invalid_requests(tmp_path: Path) -> None:
    _populate_synthetic_outputs(tmp_path)
    client = create_app(outputs_dir=tmp_path).test_client()

    # Invalid query params -> 400
    assert client.get("/api/replay/recordings?model=invalid").status_code == 400
    assert client.get("/api/replay/recording?model=baseline").status_code == 400

    # Non-existent recording -> 404
    assert (
        client.get("/api/replay/recording?model=baseline&participant_id=ID0&recording_id=missing").status_code
        == 404
    )

    # Missing artifact -> 404
    (tmp_path / "dataset" / "dataset_inspection.json").unlink()
    assert client.get("/api/dataset").status_code == 404

    # Malformed JSON -> 500 without leaking internal tracebacks/paths
    (tmp_path / "evaluation" / "evaluation_report.json").write_text("{bad json", encoding="utf-8")
    malformed_resp = client.get("/api/evaluation")
    assert malformed_resp.status_code == 500
    assert malformed_resp.get_json() == {"error": "Malformed project artifact"}

    # Malformed CSV -> 500 without leaking internal tracebacks/paths
    (tmp_path / "baseline" / "predictions.csv").write_text("col1,col2\n1,2\n", encoding="utf-8")
    csv_resp = client.get("/api/replay/recordings?model=baseline")
    assert csv_resp.status_code == 500
    assert csv_resp.get_json() == {"error": "Malformed project artifact"}


def test_real_outputs_endpoints_match_artifacts() -> None:
    client = create_app().test_client()
    for path in (
        "/api/health",
        "/api/overview",
        "/api/dataset",
        "/api/evaluation",
        "/api/participants",
        "/api/error-analysis",
        "/api/replay/recordings?model=baseline",
        "/api/replay/recordings?model=tuned",
    ):
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} failed: {resp.get_json()}"

    overview = client.get("/api/overview").get_json()
    assert overview["dataset"]["total_csv_recordings"] == 928
    assert overview["baseline"]["prediction_count"] == 7940
