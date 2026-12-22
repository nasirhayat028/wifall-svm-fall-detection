"""Read-only participant-wise error analysis and feature diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .evaluation import recording_level_predictions
from .features import FeatureRecord, WINDOW_FEATURE_NAMES


REQUIRED_PREDICTION_COLUMNS = {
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


def _safe_float(value: float) -> float | None:
    if value is None or np.isnan(value) or np.isinf(value):
        return None
    return float(value)


def _cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float | None:
    if group_a.size == 0 or group_b.size == 0:
        return None
    mean_diff = float(np.mean(group_a) - np.mean(group_b))
    var_a = float(np.var(group_a, ddof=1)) if group_a.size > 1 else 0.0
    var_b = float(np.var(group_b, ddof=1)) if group_b.size > 1 else 0.0
    if group_a.size + group_b.size <= 2:
        return None
    pooled_var = (
        ((group_a.size - 1) * var_a + (group_b.size - 1) * var_b)
        / (group_a.size + group_b.size - 2)
    )
    if pooled_var <= np.finfo(np.float64).eps:
        return None
    return _safe_float(mean_diff / np.sqrt(pooled_var))


def validate_predictions_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate Phase 6 predictions DataFrame schema, values, and uniqueness."""

    missing = REQUIRED_PREDICTION_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Predictions DataFrame cannot be empty")

    for col in ("true_label", "predicted_label"):
        arr = df[col].to_numpy()
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"{col} must be numeric binary (0 or 1)")
        if not np.isfinite(arr).all() or not np.all((arr == 0) | (arr == 1)):
            raise ValueError(f"{col} must contain only binary 0/1 values")

    scores = df["decision_score"].to_numpy()
    if scores.dtype == np.bool_ or not np.issubdtype(scores.dtype, np.number):
        raise ValueError("decision_score must be numeric")
    if not np.isfinite(scores).all():
        raise ValueError("decision_score contains NaN or infinite values")

    key_cols = ["participant_id", "recording_id", "unit_start", "unit_end"]
    if df.duplicated(subset=key_cols).any():
        raise ValueError("Predictions contain duplicate (participant_id, recording_id, unit_start, unit_end) rows")

    return df.copy()


def align_features_with_predictions(
    predictions_df: pd.DataFrame,
    X: np.ndarray,
    records: Sequence[FeatureRecord],
) -> pd.DataFrame:
    """Align extracted 22-column window features with saved predictions."""

    validated = validate_predictions_dataframe(predictions_df)
    features = np.asarray(X, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != len(WINDOW_FEATURE_NAMES):
        raise ValueError(f"X must have shape (N, {len(WINDOW_FEATURE_NAMES)})")
    if not np.isfinite(features).all():
        raise ValueError("X contains NaN or infinite values")
    if len(records) != features.shape[0]:
        raise ValueError("records length must match X row count")
    if len(validated) != len(records):
        raise ValueError(
            f"Prediction row count ({len(validated)}) != FeatureRecord count ({len(records)})"
        )

    record_map: dict[tuple[str, str, int, int], tuple[int, FeatureRecord]] = {}
    for idx, rec in enumerate(records):
        key = (str(rec.participant_id), str(rec.recording_id), int(rec.unit_start), int(rec.unit_end))
        if key in record_map:
            raise ValueError(f"Duplicate FeatureRecord key: {key}")
        record_map[key] = (idx, rec)

    aligned_rows: list[np.ndarray] = []
    for row in validated.itertuples(index=False):
        key = (str(row.participant_id), str(row.recording_id), int(row.unit_start), int(row.unit_end))
        if key not in record_map:
            raise ValueError(f"Prediction row missing from extracted features: {key}")
        idx, rec = record_map[key]
        if str(rec.activity) != str(row.activity):
            raise ValueError(f"Activity mismatch for {key}: {rec.activity} != {row.activity}")
        if int(rec.binary_label) != int(row.true_label):
            raise ValueError(f"Label mismatch for {key}: {rec.binary_label} != {row.true_label}")
        aligned_rows.append(features[idx])

    feature_df = pd.DataFrame(np.vstack(aligned_rows), columns=list(WINDOW_FEATURE_NAMES))
    return pd.concat([validated.reset_index(drop=True), feature_df], axis=1)


def analyze_prediction_errors(predictions_df: pd.DataFrame) -> dict:
    """Compute per-participant and per-activity window error breakdowns."""

    per_participant: list[dict] = []
    for pid, group in predictions_df.groupby("participant_id", sort=True):
        y_true = group["true_label"].to_numpy(dtype=int)
        y_pred = group["predicted_label"].to_numpy(dtype=int)
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        fnr = _safe_float(fn / (fn + tp)) if (fn + tp) > 0 else None
        fpr = _safe_float(fp / (fp + tn)) if (fp + tn) > 0 else None
        per_participant.append(
            {
                "participant_id": str(pid),
                "window_count": int(len(group)),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "fnr": fnr,
                "fpr": fpr,
            }
        )

    weakest_fall = sorted(
        [p for p in per_participant if p["fnr"] is not None],
        key=lambda p: (-float(p["fnr"]), p["participant_id"]),
    )
    weakest_non_fall = sorted(
        [p for p in per_participant if p["fpr"] is not None],
        key=lambda p: (-float(p["fpr"]), p["participant_id"]),
    )

    per_activity: list[dict] = []
    for act, group in predictions_df.groupby("activity", sort=True):
        y_true = group["true_label"].to_numpy(dtype=int)
        y_pred = group["predicted_label"].to_numpy(dtype=int)
        errors = int(np.sum(y_true != y_pred))
        per_activity.append(
            {
                "activity": str(act),
                "window_count": int(len(group)),
                "error_count": errors,
                "error_rate": _safe_float(errors / len(group)),
                "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
                "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
            }
        )

    return {
        "per_participant": per_participant,
        "weakest_fall_participants": [p["participant_id"] for p in weakest_fall[:3]],
        "weakest_non_fall_participants": [p["participant_id"] for p in weakest_non_fall[:3]],
        "per_activity": per_activity,
    }


def analyze_recording_errors(predictions_df: pd.DataFrame) -> dict:
    """Aggregate window errors by (participant_id, recording_id)."""

    mv_df = recording_level_predictions(predictions_df, method="majority_vote")
    mds_df = recording_level_predictions(predictions_df, method="mean_decision_score")

    merged = mv_df.merge(
        mds_df[["participant_id", "recording_id", "predicted_label"]],
        on=["participant_id", "recording_id"],
        suffixes=("_mv", "_mds"),
    )

    window_errors = (
        predictions_df.assign(is_error=(predictions_df["true_label"] != predictions_df["predicted_label"]).astype(int))
        .groupby(["participant_id", "recording_id"], sort=True)["is_error"]
        .sum()
        .reset_index(name="incorrect_window_count")
    )
    merged = merged.merge(window_errors, on=["participant_id", "recording_id"])

    incorrect_recordings: list[dict] = []
    for row in merged.itertuples(index=False):
        mv_err = int(row.predicted_label_mv) != int(row.true_label)
        mds_err = int(row.predicted_label_mds) != int(row.true_label)
        if mv_err or mds_err or int(row.incorrect_window_count) > 0:
            incorrect_recordings.append(
                {
                    "participant_id": str(row.participant_id),
                    "recording_id": str(row.recording_id),
                    "true_label": int(row.true_label),
                    "window_count": int(row.packet_count),
                    "incorrect_window_count": int(row.incorrect_window_count),
                    "majority_vote_pred": int(row.predicted_label_mv),
                    "mean_score_pred": int(row.predicted_label_mds),
                    "mean_decision_score": _safe_float(float(row.decision_score)),
                    "majority_vote_error": mv_err,
                    "mean_score_error": mds_err,
                }
            )

    return {
        "total_recordings": int(len(merged)),
        "recordings_with_any_error": len(incorrect_recordings),
        "incorrect_recordings": incorrect_recordings,
    }


def _feature_comparison(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for feat in WINDOW_FEATURE_NAMES:
        a = df_a[feat].to_numpy(dtype=np.float64)
        b = df_b[feat].to_numpy(dtype=np.float64)
        result[feat] = {
            "a_mean": _safe_float(float(np.mean(a))) if a.size else None,
            "a_std": _safe_float(float(np.std(a))) if a.size else None,
            "b_mean": _safe_float(float(np.mean(b))) if b.size else None,
            "b_std": _safe_float(float(np.std(b))) if b.size else None,
            "cohens_d": _cohens_d(a, b),
        }
    return result


def analyze_feature_diagnostics(aligned_df: pd.DataFrame) -> dict:
    """Compare 22 window features between fall/non-fall, participants, and activities."""

    fall_df = aligned_df[aligned_df["true_label"] == 1]
    non_fall_df = aligned_df[aligned_df["true_label"] == 0]
    pooled_fall_vs_non_fall = _feature_comparison(fall_df, non_fall_df)

    per_participant: dict[str, dict] = {}
    for pid, group in aligned_df.groupby("participant_id", sort=True):
        p_fall = group[group["true_label"] == 1]
        p_non_fall = group[group["true_label"] == 0]
        per_participant[str(pid)] = _feature_comparison(p_fall, p_non_fall)

    activity_vs_fall: dict[str, dict] = {}
    for act in ("Jump", "sit", "stand", "walk"):
        act_df = aligned_df[aligned_df["activity"].str.lower() == act.lower()]
        if not act_df.empty and not fall_df.empty:
            activity_vs_fall[act] = _feature_comparison(fall_df, act_df)

    return {
        "pooled_fall_vs_non_fall": pooled_fall_vs_non_fall,
        "per_participant_fall_vs_non_fall": per_participant,
        "activity_vs_fall": activity_vs_fall,
    }


def _score_summary(scores: np.ndarray) -> dict:
    if scores.size == 0:
        return {"count": 0, "mean": None, "std": None, "median": None, "min": None, "max": None}
    return {
        "count": int(scores.size),
        "mean": _safe_float(float(np.mean(scores))),
        "std": _safe_float(float(np.std(scores))),
        "median": _safe_float(float(np.median(scores))),
        "min": _safe_float(float(np.min(scores))),
        "max": _safe_float(float(np.max(scores))),
    }


def analyze_decision_scores(
    predictions_df: pd.DataFrame,
    *,
    near_threshold: float = 0.5,
) -> dict:
    """Analyze decision-score distributions for correct/incorrect and near-zero windows."""

    correct_mask = predictions_df["true_label"] == predictions_df["predicted_label"]
    scores = predictions_df["decision_score"].to_numpy(dtype=np.float64)
    near_zero_mask = np.abs(scores) <= near_threshold

    by_participant_and_class: list[dict] = []
    for (pid, label), group in predictions_df.groupby(["participant_id", "true_label"], sort=True):
        by_participant_and_class.append(
            {
                "participant_id": str(pid),
                "true_label": int(label),
                **_score_summary(group["decision_score"].to_numpy(dtype=np.float64)),
            }
        )

    return {
        "near_threshold": float(near_threshold),
        "near_threshold_count": int(np.sum(near_zero_mask)),
        "near_threshold_fraction": _safe_float(float(np.mean(near_zero_mask))),
        "correct_windows": _score_summary(scores[correct_mask.to_numpy()]),
        "incorrect_windows": _score_summary(scores[~correct_mask.to_numpy()]),
        "by_participant_and_class": by_participant_and_class,
    }


def run_error_analysis(
    predictions_df: pd.DataFrame,
    X: np.ndarray,
    records: Sequence[FeatureRecord],
    *,
    near_threshold: float = 0.5,
) -> dict:
    """Run complete read-only Phase 8 error and feature diagnostics."""

    aligned_df = align_features_with_predictions(predictions_df, X, records)
    return {
        "window_count": int(len(aligned_df)),
        "participant_count": int(aligned_df["participant_id"].nunique()),
        "prediction_errors": analyze_prediction_errors(aligned_df),
        "recording_errors": analyze_recording_errors(aligned_df),
        "feature_diagnostics": analyze_feature_diagnostics(aligned_df),
        "decision_score_diagnostics": analyze_decision_scores(
            aligned_df,
            near_threshold=near_threshold,
        ),
    }


def write_error_analysis_report(
    report: dict,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write error_analysis_report.json and error_analysis_report.md."""

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    json_path = dest / "error_analysis_report.json"
    md_path = dest / "error_analysis_report.md"

    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    def _fmt(v: object) -> str:
        if v is None:
            return "N/A"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    pe = report["prediction_errors"]
    re = report["recording_errors"]
    ds = report["decision_score_diagnostics"]

    lines = [
        "# WiFall LOPO Baseline Error Analysis Report",
        "",
        f"- Total windows analyzed: {report['window_count']}",
        f"- Participants analyzed: {report['participant_count']}",
        f"- Weakest fall-detection participants (highest FNR): {', '.join(pe['weakest_fall_participants']) or 'None'}",
        f"- Weakest non-fall participants (highest FPR): {', '.join(pe['weakest_non_fall_participants']) or 'None'}",
        f"- Recordings with any error: {re['recordings_with_any_error']} / {re['total_recordings']}",
        f"- Near-threshold windows (|score| <= {ds['near_threshold']}): {ds['near_threshold_count']} ({_fmt(ds['near_threshold_fraction'])})",
        "",
        "## Per-Participant Window Errors",
        "",
        "| Participant | Windows | TP | TN | FP | FN | FNR | FPR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in pe["per_participant"]:
        lines.append(
            f"| {row['participant_id']} | {row['window_count']} | {row['tp']} | {row['tn']} | "
            f"{row['fp']} | {row['fn']} | {_fmt(row['fnr'])} | {_fmt(row['fpr'])} |"
        )

    lines.extend(
        [
            "",
            "## Per-Activity Window Errors",
            "",
            "| Activity | Windows | Errors | Error Rate | FP | FN |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in pe["per_activity"]:
        lines.append(
            f"| {row['activity']} | {row['window_count']} | {row['error_count']} | "
            f"{_fmt(row['error_rate'])} | {row['fp']} | {row['fn']} |"
        )

    lines.extend(
        [
            "",
            "## Recording-Level Error Summary",
            "",
            f"- Total recordings: {re['total_recordings']}",
            f"- Recordings with any window/recording error: {re['recordings_with_any_error']}",
            f"- Majority-vote recording errors: {sum(1 for r in re['incorrect_recordings'] if r['majority_vote_error'])}",
            f"- Mean-decision-score recording errors: {sum(1 for r in re['incorrect_recordings'] if r['mean_score_error'])}",
            "",
            "## Pooled Fall vs Non-Fall Feature Diagnostics",
            "",
            "| Feature | Fall Mean | Fall Std | Non-Fall Mean | Non-Fall Std | Cohen's d |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    fd = report["feature_diagnostics"]
    for feat, stats in fd["pooled_fall_vs_non_fall"].items():
        lines.append(
            f"| {feat} | {_fmt(stats['a_mean'])} | {_fmt(stats['a_std'])} | "
            f"{_fmt(stats['b_mean'])} | {_fmt(stats['b_std'])} | {_fmt(stats['cohens_d'])} |"
        )

    lines.extend(
        [
            "",
            "## Activity vs Fall Feature Comparisons (Top 5 by |Cohen's d|)",
            "",
            "| Activity | Feature | Fall Mean | Activity Mean | Cohen's d |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for act, feat_map in fd["activity_vs_fall"].items():
        ranked = sorted(
            feat_map.items(),
            key=lambda kv: abs(kv[1]["cohens_d"]) if kv[1]["cohens_d"] is not None else -1.0,
            reverse=True,
        )[:5]
        for feat, stats in ranked:
            lines.append(
                f"| {act} | {feat} | {_fmt(stats['a_mean'])} | {_fmt(stats['b_mean'])} | {_fmt(stats['cohens_d'])} |"
            )

    lines.extend(
        [
            "",
            "## Per-Participant Feature Diagnostic Summary (Top Feature by |Cohen's d|)",
            "",
            "| Participant | Top Feature | Fall Mean | Non-Fall Mean | Cohen's d |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for pid, feat_map in fd["per_participant_fall_vs_non_fall"].items():
        top_feat, top_stats = max(
            feat_map.items(),
            key=lambda kv: abs(kv[1]["cohens_d"]) if kv[1]["cohens_d"] is not None else -1.0,
        )
        lines.append(
            f"| {pid} | {top_feat} | {_fmt(top_stats['a_mean'])} | {_fmt(top_stats['b_mean'])} | {_fmt(top_stats['cohens_d'])} |"
        )

    lines.extend(
        [
            "",
            "## Decision-Score Diagnostics",
            "",
            "| Subset | Count | Mean | Std | Median | Min | Max |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, key in (("Correct Windows", "correct_windows"), ("Incorrect Windows", "incorrect_windows")):
        s = ds[key]
        lines.append(
            f"| {label} | {s['count']} | {_fmt(s['mean'])} | {_fmt(s['std'])} | "
            f"{_fmt(s['median'])} | {_fmt(s['min'])} | {_fmt(s['max'])} |"
        )

    lines.extend(
        [
            "",
            "### Decision Scores by Participant and True Class",
            "",
            "| Participant | True Label | Count | Mean | Std | Median |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in ds["by_participant_and_class"]:
        lines.append(
            f"| {row['participant_id']} | {row['true_label']} | {row['count']} | "
            f"{_fmt(row['mean'])} | {_fmt(row['std'])} | {_fmt(row['median'])} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
