"""Synthetic unit tests for Phase 8 error analysis and feature diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model.error_analysis import (
    align_features_with_predictions,
    analyze_decision_scores,
    analyze_prediction_errors,
    analyze_recording_errors,
    run_error_analysis,
    write_error_analysis_report,
)
from model.features import FeatureRecord


def _synthetic_predictions_and_features() -> tuple[pd.DataFrame, np.ndarray, list[FeatureRecord]]:
    rows = [
        {"fold_id": 1, "participant_id": "ID1", "recording_id": "r1", "activity": "fall", "unit_start": 0, "unit_end": 50, "true_label": 1, "predicted_label": 1, "decision_score": 1.2},
        {"fold_id": 1, "participant_id": "ID1", "recording_id": "r1", "activity": "fall", "unit_start": 25, "unit_end": 75, "true_label": 1, "predicted_label": 0, "decision_score": -0.2},
        {"fold_id": 1, "participant_id": "ID1", "recording_id": "r2", "activity": "walk", "unit_start": 0, "unit_end": 50, "true_label": 0, "predicted_label": 0, "decision_score": -1.5},
        {"fold_id": 2, "participant_id": "ID2", "recording_id": "r3", "activity": "fall", "unit_start": 0, "unit_end": 50, "true_label": 1, "predicted_label": 0, "decision_score": -0.4},
        {"fold_id": 2, "participant_id": "ID2", "recording_id": "r4", "activity": "sit", "unit_start": 0, "unit_end": 50, "true_label": 0, "predicted_label": 1, "decision_score": 0.3},
    ]
    df = pd.DataFrame(rows)
    records = [
        FeatureRecord(r["participant_id"], r["recording_id"], r["activity"], r["true_label"], f"{r['recording_id']}.csv", r["unit_start"], r["unit_end"])
        for r in rows
    ]
    rng = np.random.default_rng(42)
    X = rng.normal(size=(len(rows), 22))
    # Make fall rows slightly higher on feature 0.
    X[df["true_label"].to_numpy() == 1, 0] += 2.0
    return df, X, records


def test_run_error_analysis_and_report_outputs(tmp_path: Path) -> None:
    df, X, records = _synthetic_predictions_and_features()
    report = run_error_analysis(df, X, records, near_threshold=0.5)

    assert report["window_count"] == 5
    assert report["participant_count"] == 2
    assert report["prediction_errors"]["weakest_fall_participants"][0] == "ID2"
    assert report["recording_errors"]["recordings_with_any_error"] == 3
    assert report["decision_score_diagnostics"]["near_threshold_count"] == 3

    json_path, md_path = write_error_analysis_report(report, tmp_path)
    assert json_path.is_file()
    assert md_path.is_file()
    raw = json_path.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert "Infinity" not in raw
    assert json.loads(raw)["window_count"] == 5

    md_text = md_path.read_text(encoding="utf-8")
    assert "## Recording-Level Error Summary" in md_text
    assert "## Pooled Fall vs Non-Fall Feature Diagnostics" in md_text
    assert "## Activity vs Fall Feature Comparisons" in md_text
    assert "## Per-Participant Feature Diagnostic Summary" in md_text
    assert "## Decision-Score Diagnostics" in md_text
    assert "### Decision Scores by Participant and True Class" in md_text


def test_alignment_rejects_missing_or_mismatched_rows() -> None:
    df, X, records = _synthetic_predictions_and_features()

    # Prediction missing its corresponding FeatureRecord (same count, mismatched key).
    missing_key_records = list(records)
    missing_key_records[-1] = FeatureRecord("ID2", "r_other", "sit", 0, "r_other.csv", 0, 50)
    with pytest.raises(ValueError, match="missing from extracted features"):
        align_features_with_predictions(df, X, missing_key_records)

    # Extra FeatureRecord with no prediction.
    with pytest.raises(ValueError, match="Prediction row count"):
        align_features_with_predictions(df.iloc[:-1], X, records)

    # Duplicate FeatureRecord key.
    dup_records = list(records)
    dup_records[1] = dup_records[0]
    with pytest.raises(ValueError, match="Duplicate FeatureRecord key"):
        align_features_with_predictions(df, X, dup_records)

    # Non-finite feature values.
    bad_X = X.copy()
    bad_X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        align_features_with_predictions(df, bad_X, records)

    # Activity mismatch.
    bad_df = df.copy()
    bad_df.loc[0, "activity"] = "walk"
    with pytest.raises(ValueError, match="Activity mismatch"):
        align_features_with_predictions(bad_df, X, records)

    # Label mismatch.
    bad_label_df = df.copy()
    bad_label_df.loc[0, "true_label"] = 0
    with pytest.raises(ValueError, match="Label mismatch"):
        align_features_with_predictions(bad_label_df, X, records)


def test_invalid_predictions_raise_value_error() -> None:
    df, X, records = _synthetic_predictions_and_features()

    bad_score = df.copy()
    bad_score.loc[0, "decision_score"] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        align_features_with_predictions(bad_score, X, records)

    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        align_features_with_predictions(dup_df, X, records)
