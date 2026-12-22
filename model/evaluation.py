"""Independent LOPO evaluation helpers for saved SVM artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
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


def _validate_binary_labels(values: object, name: str) -> np.ndarray:
    """Validate 1D-compatible numeric, finite, non-boolean binary (0/1) labels."""

    arr = np.asarray(values)
    if arr.size == 0:
        raise ValueError("Metric arrays cannot be empty")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must contain numeric binary 0/1 labels")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain only binary 0/1 labels")
    return arr.astype(int).reshape(-1)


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

    truth = _validate_binary_labels(y_true, "y_true")
    prediction = _validate_binary_labels(y_pred, "y_pred")
    if truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have identical shapes")

    matrix = confusion_matrix(truth, prediction, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")

    roc_auc = float("nan")
    if decision_score is not None:
        raw_scores = np.asarray(decision_score)
        if raw_scores.dtype == np.bool_ or not np.issubdtype(raw_scores.dtype, np.number):
            raise ValueError("decision_score must contain numeric values")
        scores = raw_scores.astype(np.float64).reshape(-1)
        if scores.shape != truth.shape:
            raise ValueError("decision_score must match y_true")
        if not np.isfinite(scores).all():
            raise ValueError("decision_score contains NaN or infinite values")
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
        precision=float(precision),
        recall=float(recall),
        specificity=float(specificity),
        f1=float(f1),
        roc_auc=roc_auc,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        true_positives=tp,
        positive_count=int(np.sum(truth == 1)),
        negative_count=int(np.sum(truth == 0)),
    )


def _none_if_nan(value: float) -> float | None:
    return None if np.isnan(value) else float(value)


def metric_row_as_dict(row: MetricRow) -> dict:
    return {
        "unit": row.unit,
        "scope": row.scope,
        "participant_id": row.participant_id,
        "accuracy": _none_if_nan(row.accuracy),
        "balanced_accuracy": _none_if_nan(row.balanced_accuracy),
        "precision": _none_if_nan(row.precision),
        "recall_sensitivity": _none_if_nan(row.recall),
        "specificity": _none_if_nan(row.specificity),
        "f1": _none_if_nan(row.f1),
        "roc_auc": _none_if_nan(row.roc_auc),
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
        "roc_auc",
    )
    output: dict[str, object] = {
        "scope": "participant_macro",
        "participant_count": len(participant_rows),
    }
    for name in metric_names:
        values = [
            getattr(row, name)
            for row in participant_rows
            if not np.isnan(getattr(row, name))
        ]
        key = name if name != "recall" else "recall_sensitivity"
        output[key] = float(np.mean(values)) if values else None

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

    raw_true = _validate_binary_labels(packet_predictions["true_label"], "true_label")
    raw_pred = _validate_binary_labels(packet_predictions["predicted_label"], "predicted_label")
    raw_scores = np.asarray(packet_predictions["decision_score"])
    if raw_scores.dtype == np.bool_ or not np.issubdtype(raw_scores.dtype, np.number):
        raise ValueError("decision_score must contain numeric values")
    if not np.isfinite(raw_scores).all():
        raise ValueError("decision_score contains NaN or infinite values")

    validated_df = packet_predictions.copy()
    validated_df["true_label"] = raw_true
    validated_df["predicted_label"] = raw_pred
    validated_df["decision_score"] = raw_scores.astype(np.float64)

    rows = []
    for (participant_id, recording_id), group in validated_df.groupby(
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


def _evaluate_level(
    df: pd.DataFrame,
    *,
    unit: str,
) -> dict:
    """Compute pooled, per-participant, and participant-macro metrics."""

    pooled = calculate_metrics(
        df["true_label"].to_numpy(),
        df["predicted_label"].to_numpy(),
        df["decision_score"].to_numpy(),
        unit=unit,
        scope="pooled",
        participant_id="ALL",
    )

    participant_rows: list[MetricRow] = []
    for participant_id, group in df.groupby("participant_id", sort=True):
        participant_rows.append(
            calculate_metrics(
                group["true_label"].to_numpy(),
                group["predicted_label"].to_numpy(),
                group["decision_score"].to_numpy(),
                unit=unit,
                scope="participant",
                participant_id=str(participant_id),
            )
        )

    macro = macro_average_metric_rows(participant_rows)
    return {
        "pooled": metric_row_as_dict(pooled),
        "participant_macro": macro,
        "per_participant": [metric_row_as_dict(row) for row in participant_rows],
    }


def evaluate_baseline_predictions(predictions_df: pd.DataFrame) -> dict:
    """Evaluate Phase 6 held-out predictions at window and recording levels."""

    required = {
        "participant_id",
        "recording_id",
        "true_label",
        "predicted_label",
        "decision_score",
    }
    missing = required - set(predictions_df.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if predictions_df.empty:
        raise ValueError("Predictions DataFrame cannot be empty")

    window_eval = _evaluate_level(predictions_df, unit="window")

    recording_eval = {}
    for method in ("majority_vote", "mean_decision_score"):
        rec_df = recording_level_predictions(predictions_df, method=method)
        recording_eval[method] = _evaluate_level(
            rec_df,
            unit=f"recording_{method}",
        )

    return {
        "window_count": int(len(predictions_df)),
        "participant_count": int(predictions_df["participant_id"].nunique()),
        "window_level": window_eval,
        "recording_level": recording_eval,
    }


def write_evaluation_report(
    report: dict,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write machine-readable JSON and Markdown evaluation reports."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "evaluation_report.json"
    md_path = destination / "evaluation_report.md"

    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    def _fmt(val: object) -> str:
        if val is None:
            return "N/A"
        if isinstance(val, float):
            return f"{val:.4f}"
        return str(val)

    def _summary_lines(title: str, block: dict) -> list[str]:
        pooled = block["pooled"]
        macro = block["participant_macro"]
        lines = [
            f"## {title}",
            "",
            "| Scope | Accuracy | Balanced Acc | Precision | Recall | Specificity | F1 | ROC-AUC | TN | FP | FN | TP |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            (
                f"| Pooled | {_fmt(pooled['accuracy'])} | {_fmt(pooled['balanced_accuracy'])} | "
                f"{_fmt(pooled['precision'])} | {_fmt(pooled['recall_sensitivity'])} | "
                f"{_fmt(pooled['specificity'])} | {_fmt(pooled['f1'])} | {_fmt(pooled['roc_auc'])} | "
                f"{pooled['true_negatives']} | {pooled['false_positives']} | "
                f"{pooled['false_negatives']} | {pooled['true_positives']} |"
            ),
            (
                f"| Participant Macro | {_fmt(macro['accuracy'])} | {_fmt(macro['balanced_accuracy'])} | "
                f"{_fmt(macro['precision'])} | {_fmt(macro['recall_sensitivity'])} | "
                f"{_fmt(macro['specificity'])} | {_fmt(macro['f1'])} | {_fmt(macro['roc_auc'])} | "
                f"{macro['true_negatives']} | {macro['false_positives']} | "
                f"{macro['false_negatives']} | {macro['true_positives']} |"
            ),
            "",
            "### Individual Participant Metrics",
            "",
            "| Participant | Accuracy | Balanced Acc | Precision | Recall | Specificity | F1 | ROC-AUC | TN | FP | FN | TP |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for p_row in block["per_participant"]:
            lines.append(
                f"| {p_row['participant_id']} | {_fmt(p_row['accuracy'])} | "
                f"{_fmt(p_row['balanced_accuracy'])} | {_fmt(p_row['precision'])} | "
                f"{_fmt(p_row['recall_sensitivity'])} | {_fmt(p_row['specificity'])} | "
                f"{_fmt(p_row['f1'])} | {_fmt(p_row['roc_auc'])} | "
                f"{p_row['true_negatives']} | {p_row['false_positives']} | "
                f"{p_row['false_negatives']} | {p_row['true_positives']} |"
            )
        lines.append("")
        return lines

    md_lines = [
        "# WiFall LOPO Baseline Evaluation Report",
        "",
        f"- Total windows evaluated: {report['window_count']}",
        f"- Participants evaluated: {report['participant_count']}",
        "",
    ]
    md_lines.extend(_summary_lines("Window-Level Evaluation", report["window_level"]))
    md_lines.extend(
        _summary_lines(
            "Recording-Level Evaluation (Majority Vote)",
            report["recording_level"]["majority_vote"],
        )
    )
    md_lines.extend(
        _summary_lines(
            "Recording-Level Evaluation (Mean Decision Score)",
            report["recording_level"]["mean_decision_score"],
        )
    )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, md_path
