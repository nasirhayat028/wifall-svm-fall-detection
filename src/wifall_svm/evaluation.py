"""Independent LOPO evaluation helpers for saved SVM artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class MetricRow:
    unit: str
    scope: str
    participant_id: str
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    specificity: float
    f1: float
    roc_auc: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int
    positive_count: int
    negative_count: int


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    decision_score: np.ndarray | None = None,
    *,
    unit: str = "packet",
    scope: str = "pooled",
    participant_id: str = "ALL",
) -> MetricRow:
    """Calculate binary fall-detection metrics with fall = 1."""

    truth = np.asarray(y_true, dtype=int).reshape(-1)
    prediction = np.asarray(y_pred, dtype=int).reshape(-1)
    if truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have identical shapes")
    if truth.size == 0:
        raise ValueError("Metric arrays cannot be empty")
    if set(np.unique(truth)).issubset({0, 1}) is False:
        raise ValueError("y_true must contain only binary 0/1 labels")
    if set(np.unique(prediction)).issubset({0, 1}) is False:
        raise ValueError("y_pred must contain only binary 0/1 labels")

    matrix = confusion_matrix(truth, prediction, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    roc_auc = float("nan")
    if decision_score is not None:
        scores = np.asarray(decision_score, dtype=np.float64).reshape(-1)
        if scores.shape != truth.shape:
            raise ValueError("decision_score must match y_true")
        if len(np.unique(truth)) == 2:
            roc_auc = float(roc_auc_score(truth, scores))

    return MetricRow(
        unit=unit,
        scope=scope,
        participant_id=participant_id,
        accuracy=float(accuracy_score(truth, prediction)),
        balanced_accuracy=float(
            balanced_accuracy_score(truth, prediction)
        ),
        precision=float(
            precision_score(truth, prediction, zero_division=0)
        ),
        recall=float(recall_score(truth, prediction, zero_division=0)),
        specificity=specificity,
        f1=float(f1_score(truth, prediction, zero_division=0)),
        roc_auc=roc_auc,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        true_positives=tp,
        positive_count=int(np.sum(truth == 1)),
        negative_count=int(np.sum(truth == 0)),
    )


def metric_row_as_dict(row: MetricRow) -> dict:
    return {
        "unit": row.unit,
        "scope": row.scope,
        "participant_id": row.participant_id,
        "accuracy": row.accuracy,
        "balanced_accuracy": row.balanced_accuracy,
        "precision": row.precision,
        "recall_sensitivity": row.recall,
        "specificity": row.specificity,
        "f1": row.f1,
        "roc_auc": None if np.isnan(row.roc_auc) else row.roc_auc,
        "true_negatives": row.true_negatives,
        "false_positives": row.false_positives,
        "false_negatives": row.false_negatives,
        "true_positives": row.true_positives,
        "positive_count": row.positive_count,
        "negative_count": row.negative_count,
    }


def macro_average_metric_rows(
    rows: Iterable[MetricRow],
) -> dict:
    """Macro-average participant metrics, giving each participant equal weight."""

    participant_rows = [row for row in rows if row.scope == "participant"]
    if not participant_rows:
        raise ValueError("No participant metric rows supplied")

    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
    )
    output = {"scope": "participant_macro", "participant_count": len(participant_rows)}
    for name in metric_names:
        values = [getattr(row, name) for row in participant_rows]
        output[name if name != "recall" else "recall_sensitivity"] = float(
            np.mean(values)
        )

    auc_values = [
        row.roc_auc
        for row in participant_rows
        if not np.isnan(row.roc_auc)
    ]
    output["roc_auc"] = (
        float(np.mean(auc_values)) if auc_values else None
    )
    output["false_negatives"] = sum(row.false_negatives for row in participant_rows)
    output["false_positives"] = sum(row.false_positives for row in participant_rows)
    output["true_negatives"] = sum(row.true_negatives for row in participant_rows)
    output["true_positives"] = sum(row.true_positives for row in participant_rows)
    return output


def recording_level_predictions(
    packet_predictions: pd.DataFrame,
    *,
    method: str = "majority_vote",
) -> pd.DataFrame:
    """Aggregate packet predictions and scores within source recordings."""

    required = {
        "participant_id",
        "recording_id",
        "true_label",
        "predicted_label",
        "decision_score",
    }
    missing = required - set(packet_predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")

    rows = []
    for (participant_id, recording_id), group in packet_predictions.groupby(
        ["participant_id", "recording_id"],
        sort=True,
    ):
        labels = set(group["true_label"].astype(int).tolist())
        if len(labels) != 1:
            raise ValueError(
                f"Recording {recording_id} contains conflicting labels"
            )
        true_label = int(group["true_label"].iloc[0])
        if method == "majority_vote":
            packet_predictions_votes = group["predicted_label"].astype(int)
            predicted_label = int(
                np.bincount(
                    packet_predictions_votes,
                    minlength=2,
                ).argmax()
            )
        elif method == "mean_decision_score":
            predicted_label = int(
                float(group["decision_score"].mean()) >= 0.0
            )
        else:
            raise ValueError(f"Unknown recording aggregation method: {method}")

        rows.append(
            {
                "participant_id": participant_id,
                "recording_id": recording_id,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "decision_score": float(group["decision_score"].mean()),
                "packet_count": len(group),
            }
        )
    return pd.DataFrame(rows)
