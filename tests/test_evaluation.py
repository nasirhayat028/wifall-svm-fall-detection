"""Synthetic unit tests for Phase 7 evaluation and reporting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model.evaluation import (
    calculate_metrics,
    evaluate_baseline_predictions,
    macro_average_metric_rows,
    metric_row_as_dict,
    recording_level_predictions,
    write_evaluation_report,
)
from scripts import run_evaluation as eval_runner


def test_calculate_metrics_and_single_class_roc_auc_nan() -> None:
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 0, 0])
    scores = np.array([2.0, -0.5, -1.0, -2.0])

    row = calculate_metrics(y_true, y_pred, scores, unit="window", scope="pooled")
    assert row.true_positives == 1
    assert row.false_negatives == 1
    assert row.true_negatives == 2
    assert row.false_positives == 0
    assert row.recall == pytest.approx(0.5)
    assert row.specificity == pytest.approx(1.0)
    assert row.roc_auc == pytest.approx(1.0)

    # Single-class y_true must leave roc_auc undefined (NaN -> None in dict), never 0.0.
    single_class = calculate_metrics(
        np.array([0, 0]),
        np.array([0, 0]),
        np.array([-1.0, -2.0]),
        unit="window",
        scope="participant",
        participant_id="ID1",
    )
    assert np.isnan(single_class.roc_auc)
    assert metric_row_as_dict(single_class)["roc_auc"] is None


def test_macro_average_gives_equal_participant_weight() -> None:
    # ID1 has 2 samples (100% acc), ID2 has 100 samples (50% acc).
    r1 = calculate_metrics(
        np.array([1, 0]),
        np.array([1, 0]),
        unit="window",
        scope="participant",
        participant_id="ID1",
    )
    r2 = calculate_metrics(
        np.array([1] * 50 + [0] * 50),
        np.array([1] * 50 + [1] * 50),
        unit="window",
        scope="participant",
        participant_id="ID2",
    )
    macro = macro_average_metric_rows([r1, r2])
    assert macro["participant_count"] == 2
    assert macro["accuracy"] == pytest.approx(0.75)


def test_recording_level_aggregation_and_conflict_guard() -> None:
    df = pd.DataFrame(
        [
            {"participant_id": "ID1", "recording_id": "r1", "true_label": 1, "predicted_label": 1, "decision_score": 1.0},
            {"participant_id": "ID1", "recording_id": "r1", "true_label": 1, "predicted_label": 1, "decision_score": 0.5},
            {"participant_id": "ID1", "recording_id": "r1", "true_label": 1, "predicted_label": 0, "decision_score": -0.1},
            {"participant_id": "ID2", "recording_id": "r2", "true_label": 0, "predicted_label": 0, "decision_score": -1.0},
        ]
    )
    mv = recording_level_predictions(df, method="majority_vote")
    assert len(mv) == 2
    assert mv.loc[mv["recording_id"] == "r1", "predicted_label"].iloc[0] == 1

    mds = recording_level_predictions(df, method="mean_decision_score")
    assert mds.loc[mds["recording_id"] == "r1", "predicted_label"].iloc[0] == 1

    # Conflicting true_label within same recording must raise ValueError.
    bad_df = df.copy()
    bad_df.loc[0, "true_label"] = 0
    with pytest.raises(ValueError, match="conflicting labels"):
        recording_level_predictions(bad_df)


def test_evaluate_baseline_predictions_and_cli_outputs(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {"fold_id": 1, "participant_id": "ID1", "recording_id": "r1", "activity": "fall", "unit_start": 0, "unit_end": 50, "true_label": 1, "predicted_label": 1, "decision_score": 1.2},
            {"fold_id": 1, "participant_id": "ID1", "recording_id": "r2", "activity": "walk", "unit_start": 0, "unit_end": 50, "true_label": 0, "predicted_label": 0, "decision_score": -0.8},
            {"fold_id": 2, "participant_id": "ID2", "recording_id": "r3", "activity": "fall", "unit_start": 0, "unit_end": 50, "true_label": 1, "predicted_label": 0, "decision_score": -0.2},
            {"fold_id": 2, "participant_id": "ID2", "recording_id": "r4", "activity": "walk", "unit_start": 0, "unit_end": 50, "true_label": 0, "predicted_label": 0, "decision_score": -1.5},
        ]
    )
    preds_csv = tmp_path / "predictions.csv"
    df.to_csv(preds_csv, index=False)

    out_dir = tmp_path / "eval_out"
    exit_code = eval_runner.main(
        ["--predictions-csv", str(preds_csv), "--output-dir", str(out_dir)]
    )
    assert exit_code == 0

    json_path = out_dir / "evaluation_report.json"
    md_path = out_dir / "evaluation_report.md"
    assert json_path.is_file()
    assert md_path.is_file()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["window_count"] == 4
    assert report["participant_count"] == 2
    assert "window_level" in report
    assert "majority_vote" in report["recording_level"]
    assert "mean_decision_score" in report["recording_level"]

    # JSON must contain no NaN or Infinity, and Markdown must include per-participant tables.
    raw_json = json_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_json
    assert "Infinity" not in raw_json

    md_text = md_path.read_text(encoding="utf-8")
    assert "### Individual Participant Metrics" in md_text
    assert "| ID1 |" in md_text
    assert "| ID2 |" in md_text


def test_undefined_vs_genuine_zero_metrics() -> None:
    # Undefined precision (tp=0, fp=0), undefined recall (tp=0, fn=0), undefined specificity (tn=0, fp=0).
    all_neg_true_neg_pred = calculate_metrics(np.array([0, 0]), np.array([0, 0]))
    d1 = metric_row_as_dict(all_neg_true_neg_pred)
    assert d1["precision"] is None
    assert d1["recall_sensitivity"] is None
    assert d1["specificity"] == pytest.approx(1.0)

    all_pos_true_pos_pred = calculate_metrics(np.array([1, 1]), np.array([1, 1]))
    d2 = metric_row_as_dict(all_pos_true_pos_pred)
    assert d2["specificity"] is None
    assert d2["precision"] == pytest.approx(1.0)
    assert d2["recall_sensitivity"] == pytest.approx(1.0)

    # Genuine zero precision/recall/specificity when denominator > 0 and numerator == 0.
    all_wrong = calculate_metrics(np.array([1, 0]), np.array([0, 1]))
    d3 = metric_row_as_dict(all_wrong)
    assert d3["precision"] == 0.0
    assert d3["recall_sensitivity"] == 0.0
    assert d3["specificity"] == 0.0


@pytest.mark.parametrize("bad_label", [0.8, 1.7, -1, 2, np.nan, np.inf])
def test_calculate_metrics_rejects_invalid_labels(bad_label: float) -> None:
    with pytest.raises(ValueError):
        calculate_metrics(np.array([bad_label, 1.0]), np.array([0, 1]))
    with pytest.raises(ValueError):
        calculate_metrics(np.array([0, 1]), np.array([bad_label, 1.0]))


def test_calculate_metrics_rejects_bool_and_invalid_scores() -> None:
    with pytest.raises(ValueError, match="numeric binary"):
        calculate_metrics(np.array([False, True]), np.array([0, 1]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        calculate_metrics(np.array([0, 1]), np.array([0, 1]), np.array([np.nan, 1.0]))
    with pytest.raises(ValueError, match="match y_true"):
        calculate_metrics(np.array([0, 1]), np.array([0, 1]), np.array([1.0]))


def test_evaluate_baseline_predictions_rejects_bypass_inputs() -> None:
    base = pd.DataFrame(
        [
            {"participant_id": "ID1", "recording_id": "r1", "true_label": 1, "predicted_label": 1, "decision_score": 1.0},
            {"participant_id": "ID1", "recording_id": "r2", "true_label": 0, "predicted_label": 0, "decision_score": -1.0},
        ]
    )

    frac_df = base.copy()
    frac_df["true_label"] = [0.8, 0.0]
    with pytest.raises(ValueError, match="binary 0/1"):
        evaluate_baseline_predictions(frac_df)

    bool_df = base.copy()
    bool_df["predicted_label"] = [True, False]
    with pytest.raises(ValueError, match="numeric binary"):
        evaluate_baseline_predictions(bool_df)

    nan_score_df = base.copy()
    nan_score_df["decision_score"] = [np.nan, -1.0]
    with pytest.raises(ValueError, match="NaN or infinite"):
        evaluate_baseline_predictions(nan_score_df)

    with pytest.raises(ValueError, match="binary 0/1"):
        recording_level_predictions(frac_df)
