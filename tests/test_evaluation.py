import numpy as np
import pandas as pd
import pytest

from wifall_svm.evaluation import (
    calculate_metrics,
    macro_average_metric_rows,
    recording_level_predictions,
)


def test_binary_metrics_match_confusion_matrix():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0])

    row = calculate_metrics(y_true, y_pred)
    assert row.true_positives == 2
    assert row.false_negatives == 1
    assert row.true_negatives == 2
    assert row.false_positives == 1
    assert row.recall == pytest.approx(2 / 3)
    assert row.specificity == pytest.approx(2 / 3)
    assert row.accuracy == pytest.approx(4 / 6)


def test_macro_average_gives_participants_equal_weight():
    row_a = calculate_metrics(
        np.array([1, 0]),
        np.array([1, 0]),
        scope="participant",
        participant_id="A",
    )
    row_b = calculate_metrics(
        np.array([1, 0]),
        np.array([0, 1]),
        scope="participant",
        participant_id="B",
    )
    macro = macro_average_metric_rows([row_a, row_b])
    assert macro["participant_count"] == 2
    assert macro["accuracy"] == pytest.approx(0.5)
    assert macro["balanced_accuracy"] == pytest.approx(0.5)


def test_recording_majority_vote_is_recording_confined():
    packet = pd.DataFrame(
        {
            "participant_id": ["ID1"] * 4 + ["ID2"] * 3,
            "recording_id": ["r1"] * 4 + ["r2"] * 3,
            "true_label": [1] * 4 + [0] * 3,
            "predicted_label": [1, 1, 0, 1] + [0, 1, 0],
            "decision_score": [0.5, 0.4, -0.1, 0.2] + [-0.4, 0.1, -0.2],
        }
    )
    recording = recording_level_predictions(
        packet,
        method="majority_vote",
    )
    assert len(recording) == 2
    r1 = recording[recording["recording_id"] == "r1"].iloc[0]
    r2 = recording[recording["recording_id"] == "r2"].iloc[0]
    assert r1["predicted_label"] == 1
    assert r2["predicted_label"] == 0


def test_recording_aggregation_rejects_conflicting_labels():
    packet = pd.DataFrame(
        {
            "participant_id": ["ID1", "ID1"],
            "recording_id": ["r1", "r1"],
            "true_label": [0, 1],
            "predicted_label": [0, 1],
            "decision_score": [-1.0, 1.0],
        }
    )
    with pytest.raises(ValueError, match="conflicting labels"):
        recording_level_predictions(packet)
