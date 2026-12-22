"""Leakage-safe nested participant-aware LinearSVC tuning (Phase 9)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .dataset import Recording
from .error_analysis import validate_predictions_dataframe
from .evaluation import evaluate_baseline_predictions
from .features import (
    FeatureRecord,
    extract_recording_window_features,
    fit_scaler,
    transform_features,
)
from .splits import build_participant_splits
from .svm_training import BaselinePrediction


DEFAULT_C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class NestedFoldTuningResult:
    """Nested tuning result and fitted outer-fold model for one LOPO fold."""

    fold_id: int
    test_participants: tuple[str, ...]
    selected_c: float
    candidate_scores: dict[str, float]
    train_participants: tuple[str, ...]
    inner_splits: int
    inner_folds: list[dict]
    train_rows: int
    test_rows: int
    scaler_pipeline: Pipeline
    estimator: LinearSVC


@dataclass(frozen=True)
class NestedTuningResult:
    """Complete output of nested participant-aware LinearSVC tuning."""

    predictions: list[BaselinePrediction]
    fold_results: list[NestedFoldTuningResult]
    excluded_recordings: list[str]
    config: dict


def _validate_inputs(
    X: np.ndarray,
    y: np.ndarray,
    records: Sequence[FeatureRecord],
    c_values: Sequence[float],
    inner_splits: int,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    if not c_values:
        raise ValueError("c_values cannot be empty")
    validated_c: list[float] = []
    for c in c_values:
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not np.isfinite(c) or c <= 0:
            raise ValueError("All c_values must be finite positive numbers")
        validated_c.append(float(c))

    if isinstance(inner_splits, bool) or not isinstance(inner_splits, int) or inner_splits < 2:
        raise ValueError("inner_splits must be an integer >= 2")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")

    features = np.asarray(X, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("X must be a non-empty 2D feature matrix")
    if not np.isfinite(features).all():
        raise ValueError("X contains NaN or infinite values")

    raw_labels = np.asarray(y)
    if raw_labels.ndim != 1 or raw_labels.shape[0] != features.shape[0]:
        raise ValueError("y must be 1D and match X row count")
    if raw_labels.dtype == np.bool_ or not np.issubdtype(raw_labels.dtype, np.number):
        raise ValueError("y must contain numeric binary labels (0 or 1)")
    if not np.isfinite(raw_labels).all() or not np.all((raw_labels == 0) | (raw_labels == 1)):
        raise ValueError("y must contain only binary labels (0 or 1)")
    if len(records) != features.shape[0]:
        raise ValueError("records length must match X row count")
    if not np.array_equal(raw_labels, np.array([r.binary_label for r in records])):
        raise ValueError("y must match records[i].binary_label for every row")

    return features, raw_labels.astype(np.int64), tuple(validated_c)


def _score_candidate_c_inner(
    X_outer_train: np.ndarray,
    y_outer_train: np.ndarray,
    outer_train_participants: np.ndarray,
    *,
    c_value: float,
    inner_splits: int,
    max_iter: int,
    random_seed: int,
    outer_test_participants: tuple[str, ...] = (),
) -> tuple[float, list[dict]]:
    """Evaluate one candidate C using inner GroupKFold and participant-macro balanced accuracy."""

    unique_participants = len(set(outer_train_participants.tolist()))
    if unique_participants < 2:
        raise ValueError("Inner tuning requires at least 2 outer-training participants")

    actual_splits = min(inner_splits, unique_participants)
    gkf = GroupKFold(n_splits=actual_splits)
    positions = np.arange(X_outer_train.shape[0])

    participant_scores: list[float] = []
    inner_folds_info: list[dict] = []
    outer_test_set = set(outer_test_participants)

    for inner_fold_idx, (inner_train_idx, inner_val_idx) in enumerate(
        gkf.split(positions, y_outer_train, groups=outer_train_participants),
        start=1,
    ):
        X_in_tr = X_outer_train[inner_train_idx]
        y_in_tr = y_outer_train[inner_train_idx]
        X_in_val = X_outer_train[inner_val_idx]
        y_in_val = y_outer_train[inner_val_idx]
        tr_pids = sorted(set(outer_train_participants[inner_train_idx].tolist()))
        val_pids = outer_train_participants[inner_val_idx]
        val_pids_unique = sorted(set(val_pids.tolist()))

        if outer_test_set & (set(tr_pids) | set(val_pids_unique)):
            raise RuntimeError("Outer held-out participant leaked into inner split")

        if len(np.unique(y_in_tr)) < 2:
            raise ValueError("Inner training fold must contain both binary classes")

        scaler = fit_scaler(X_in_tr)
        X_in_tr_scaled = scaler.transform(X_in_tr)
        X_in_val_scaled = transform_features(scaler, X_in_val)

        clf = LinearSVC(
            C=c_value,
            class_weight="balanced",
            dual="auto",
            max_iter=max_iter,
            random_state=random_seed,
        )
        clf.fit(X_in_tr_scaled, y_in_tr)
        val_preds = clf.predict(X_in_val_scaled)

        for pid in val_pids_unique:
            mask = val_pids == pid
            if len(np.unique(y_in_val[mask])) < 2:
                raise ValueError(
                    f"Inner validation participant {pid} must contain both classes (0 and 1)"
                )
            score = float(balanced_accuracy_score(y_in_val[mask], val_preds[mask]))
            participant_scores.append(score)

        inner_folds_info.append(
            {
                "inner_fold": inner_fold_idx,
                "train_participants": tr_pids,
                "val_participants": val_pids_unique,
            }
        )

    return float(np.mean(participant_scores)), inner_folds_info


def tune_lopo_svm_nested(
    X: np.ndarray,
    y: np.ndarray,
    records: Sequence[FeatureRecord],
    *,
    c_values: Sequence[float] = DEFAULT_C_GRID,
    inner_splits: int = 5,
    max_iter: int = 5000,
    random_seed: int = 42,
    excluded_recordings: Sequence[str] = (),
) -> NestedTuningResult:
    """Run leakage-safe nested LOPO + inner GroupKFold LinearSVC tuning."""

    features, labels, c_grid = _validate_inputs(
        X, y, records, c_values, inner_splits, max_iter
    )
    splits = build_participant_splits(records, strategy="lopo")

    predictions: list[BaselinePrediction] = []
    fold_results: list[NestedFoldTuningResult] = []

    for split in splits:
        if not split.train_has_both_classes:
            raise ValueError(
                f"Outer LOPO fold {split.fold_id} training set must contain both classes"
            )

        X_outer_train = features[split.train_indices]
        y_outer_train = labels[split.train_indices]
        outer_train_pids = np.array(
            [records[int(i)].participant_id for i in split.train_indices]
        )
        X_outer_test = features[split.test_indices]

        candidate_scores: dict[str, float] = {}
        best_c = c_grid[0]
        best_score = -np.inf
        inner_folds_info: list[dict] = []

        # Tie-breaking: strictly greater (>) keeps the earliest/smallest C in c_grid.
        for c_val in c_grid:
            score, inner_folds_info = _score_candidate_c_inner(
                X_outer_train,
                y_outer_train,
                outer_train_pids,
                c_value=c_val,
                inner_splits=inner_splits,
                max_iter=max_iter,
                random_seed=random_seed,
                outer_test_participants=split.test_participants,
            )
            candidate_scores[str(c_val)] = score
            if score > best_score:
                best_score = score
                best_c = c_val

        outer_scaler = fit_scaler(X_outer_train)
        X_outer_train_scaled = outer_scaler.transform(X_outer_train)
        X_outer_test_scaled = transform_features(outer_scaler, X_outer_test)

        outer_clf = LinearSVC(
            C=best_c,
            class_weight="balanced",
            dual="auto",
            max_iter=max_iter,
            random_state=random_seed,
        )
        outer_clf.fit(X_outer_train_scaled, y_outer_train)

        test_preds = outer_clf.predict(X_outer_test_scaled)
        test_scores = outer_clf.decision_function(X_outer_test_scaled)

        for idx, pred, score in zip(split.test_indices, test_preds, test_scores):
            rec = records[int(idx)]
            predictions.append(
                BaselinePrediction(
                    fold_id=split.fold_id,
                    participant_id=rec.participant_id,
                    recording_id=rec.recording_id,
                    activity=rec.activity,
                    true_label=int(labels[int(idx)]),
                    predicted_label=int(pred),
                    decision_score=float(score),
                    unit_start=rec.unit_start,
                    unit_end=rec.unit_end,
                )
            )

        actual_inner = min(inner_splits, len(set(outer_train_pids.tolist())))
        fold_results.append(
            NestedFoldTuningResult(
                fold_id=split.fold_id,
                test_participants=split.test_participants,
                selected_c=best_c,
                candidate_scores=candidate_scores,
                train_participants=tuple(sorted(set(outer_train_pids.tolist()))),
                inner_splits=actual_inner,
                inner_folds=inner_folds_info,
                train_rows=int(split.train_indices.size),
                test_rows=int(split.test_indices.size),
                scaler_pipeline=outer_scaler,
                estimator=outer_clf,
            )
        )

    return NestedTuningResult(
        predictions=predictions,
        fold_results=fold_results,
        excluded_recordings=list(excluded_recordings),
        config={
            "outer_strategy": "lopo",
            "inner_strategy": "group_kfold",
            "inner_splits": inner_splits,
            "tuning_objective": "participant_macro_balanced_accuracy",
            "tie_breaking": "smallest_C_first",
            "c_values": list(c_grid),
            "model": "LinearSVC",
            "class_weight": "balanced",
            "dual": "auto",
            "max_iter": max_iter,
            "random_seed": random_seed,
            "scaler": "StandardScaler",
        },
    )


def run_nested_tuning_from_recordings(
    recordings: Iterable[Recording],
    *,
    window_size: int = 50,
    stride: int = 25,
    c_values: Sequence[float] = DEFAULT_C_GRID,
    inner_splits: int = 5,
    max_iter: int = 5000,
    random_seed: int = 42,
) -> NestedTuningResult:
    """Extract window features from recordings and run nested LOPO tuning."""

    X, y, records, excluded = extract_recording_window_features(
        list(recordings),
        window_size=window_size,
        stride=stride,
    )
    return tune_lopo_svm_nested(
        X,
        y,
        records,
        c_values=c_values,
        inner_splits=inner_splits,
        max_iter=max_iter,
        random_seed=random_seed,
        excluded_recordings=excluded,
    )


def compare_baseline_and_tuned(
    baseline_df: pd.DataFrame,
    tuned_df: pd.DataFrame,
) -> dict:
    """Compare Phase 6 baseline and Phase 9 tuned predictions."""

    base_valid = validate_predictions_dataframe(baseline_df)
    tuned_valid = validate_predictions_dataframe(tuned_df)

    key_cols = ["participant_id", "recording_id", "unit_start", "unit_end"]
    base_sorted = base_valid.sort_values(key_cols).reset_index(drop=True)
    tuned_sorted = tuned_valid.sort_values(key_cols).reset_index(drop=True)

    if len(base_sorted) != len(tuned_sorted):
        raise ValueError(
            f"Baseline ({len(base_sorted)}) and tuned ({len(tuned_sorted)}) row counts do not match"
        )
    for col in (*key_cols, "fold_id", "activity", "true_label"):
        if not base_sorted[col].equals(tuned_sorted[col]):
            raise ValueError(f"Baseline and tuned predictions mismatch on column '{col}'")

    base_eval = evaluate_baseline_predictions(base_sorted)
    tuned_eval = evaluate_baseline_predictions(tuned_sorted)

    def _diff(tuned_val: float | None, base_val: float | None) -> float | None:
        if tuned_val is None or base_val is None:
            return None
        return float(tuned_val - base_val)

    summary_metrics = {
        "window_pooled_balanced_accuracy": {
            "baseline": base_eval["window_level"]["pooled"]["balanced_accuracy"],
            "tuned": tuned_eval["window_level"]["pooled"]["balanced_accuracy"],
            "diff": _diff(
                tuned_eval["window_level"]["pooled"]["balanced_accuracy"],
                base_eval["window_level"]["pooled"]["balanced_accuracy"],
            ),
        },
        "window_participant_macro_balanced_accuracy": {
            "baseline": base_eval["window_level"]["participant_macro"]["balanced_accuracy"],
            "tuned": tuned_eval["window_level"]["participant_macro"]["balanced_accuracy"],
            "diff": _diff(
                tuned_eval["window_level"]["participant_macro"]["balanced_accuracy"],
                base_eval["window_level"]["participant_macro"]["balanced_accuracy"],
            ),
        },
        "recording_majority_vote_participant_macro_balanced_accuracy": {
            "baseline": base_eval["recording_level"]["majority_vote"]["participant_macro"]["balanced_accuracy"],
            "tuned": tuned_eval["recording_level"]["majority_vote"]["participant_macro"]["balanced_accuracy"],
            "diff": _diff(
                tuned_eval["recording_level"]["majority_vote"]["participant_macro"]["balanced_accuracy"],
                base_eval["recording_level"]["majority_vote"]["participant_macro"]["balanced_accuracy"],
            ),
        },
        "recording_mean_score_participant_macro_balanced_accuracy": {
            "baseline": base_eval["recording_level"]["mean_decision_score"]["participant_macro"]["balanced_accuracy"],
            "tuned": tuned_eval["recording_level"]["mean_decision_score"]["participant_macro"]["balanced_accuracy"],
            "diff": _diff(
                tuned_eval["recording_level"]["mean_decision_score"]["participant_macro"]["balanced_accuracy"],
                base_eval["recording_level"]["mean_decision_score"]["participant_macro"]["balanced_accuracy"],
            ),
        },
    }

    base_by_pid = {r["participant_id"]: r for r in base_eval["window_level"]["per_participant"]}
    tuned_by_pid = {r["participant_id"]: r for r in tuned_eval["window_level"]["per_participant"]}
    per_participant = []
    for pid in sorted(set(base_by_pid) | set(tuned_by_pid)):
        b_row = base_by_pid.get(pid, {})
        t_row = tuned_by_pid.get(pid, {})
        per_participant.append(
            {
                "participant_id": pid,
                "baseline_balanced_accuracy": b_row.get("balanced_accuracy"),
                "tuned_balanced_accuracy": t_row.get("balanced_accuracy"),
                "diff_balanced_accuracy": _diff(
                    t_row.get("balanced_accuracy"),
                    b_row.get("balanced_accuracy"),
                ),
            }
        )

    return {
        "summary_metrics": summary_metrics,
        "per_participant": per_participant,
    }


def save_nested_tuning_outputs(
    result: NestedTuningResult,
    output_dir: str | Path,
    *,
    baseline_predictions_csv: Path | None = None,
) -> dict:
    """Save predictions.csv, fold models, tuning_summary.json, and tuning_report.md."""

    repo_root = Path(__file__).resolve().parents[1]
    dest = Path(output_dir).resolve()
    for protected_rel in ("outputs/baseline", "outputs/evaluation"):
        protected = (repo_root / protected_rel).resolve()
        if dest == protected or protected in dest.parents:
            raise ValueError(f"Refusing to write tuned outputs into protected directory: {output_dir}")

    dest.mkdir(parents=True, exist_ok=True)
    models_dir = dest / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    predictions_df = pd.DataFrame([asdict(p) for p in result.predictions])[
        [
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
    ]
    predictions_path = dest / "predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    model_artifacts: list[str] = []
    c_distribution: dict[str, int] = {}
    folds_summary: list[dict] = []
    for fold in result.fold_results:
        tag = "_".join(fold.test_participants)
        artifact_path = models_dir / f"fold_{fold.fold_id:02d}_{tag}.joblib"
        joblib.dump(
            {
                "fold_id": fold.fold_id,
                "test_participants": fold.test_participants,
                "selected_c": fold.selected_c,
                "scaler_pipeline": fold.scaler_pipeline,
                "estimator": fold.estimator,
            },
            artifact_path,
        )
        model_artifacts.append(str(artifact_path))
        c_key = str(fold.selected_c)
        c_distribution[c_key] = c_distribution.get(c_key, 0) + 1
        folds_summary.append(
            {
                "fold_id": fold.fold_id,
                "test_participants": list(fold.test_participants),
                "train_participants": list(fold.train_participants),
                "inner_splits": fold.inner_splits,
                "inner_folds": fold.inner_folds,
                "train_rows": fold.train_rows,
                "test_rows": fold.test_rows,
                "selected_c": fold.selected_c,
                "candidate_scores": fold.candidate_scores,
            }
        )

    comparison = None
    if baseline_predictions_csv is not None and baseline_predictions_csv.is_file():
        baseline_df = pd.read_csv(baseline_predictions_csv)
        comparison = compare_baseline_and_tuned(baseline_df, predictions_df)

    summary = {
        "fold_count": len(result.fold_results),
        "prediction_count": len(result.predictions),
        "excluded_recordings": result.excluded_recordings,
        "selected_c_distribution": dict(sorted(c_distribution.items())),
        "config": result.config,
        "folds": folds_summary,
        "baseline_comparison": comparison,
        "artifacts": {
            "predictions_csv": str(predictions_path),
            "model_artifacts": model_artifacts,
        },
    }
    summary_path = dest / "tuning_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    md_lines = [
        "# WiFall Nested LOPO LinearSVC Tuning Report",
        "",
        f"- Outer folds: {summary['fold_count']}",
        f"- Total predictions: {summary['prediction_count']}",
        f"- Selected C distribution: {summary['selected_c_distribution']}",
        "",
        "## Per-Fold Selected C",
        "",
        "| Fold | Held-Out Participant | Selected C | Train Rows | Test Rows |",
        "|---:|---|---:|---:|---:|",
    ]
    for f in folds_summary:
        md_lines.append(
            f"| {f['fold_id']} | {', '.join(f['test_participants'])} | {f['selected_c']} | {f['train_rows']} | {f['test_rows']} |"
        )

    md_lines.extend(
        [
            "",
            "## Candidate C Inner Participant-Macro Scores",
            "",
            "| Fold | Held-Out | C | Inner Participant-Macro Balanced Acc |",
            "|---:|---|---:|---:|",
        ]
    )
    for f in folds_summary:
        for c_str, c_score in f["candidate_scores"].items():
            md_lines.append(
                f"| {f['fold_id']} | {', '.join(f['test_participants'])} | {c_str} | {c_score:.4f} |"
            )

    if comparison is not None:
        md_lines.extend(
            [
                "",
                "## Baseline vs Tuned Comparison",
                "",
                "| Metric | Baseline | Tuned | Diff |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, vals in comparison["summary_metrics"].items():
            b = f"{vals['baseline']:.4f}" if vals["baseline"] is not None else "N/A"
            t = f"{vals['tuned']:.4f}" if vals["tuned"] is not None else "N/A"
            d = f"{vals['diff']:+.4f}" if vals["diff"] is not None else "N/A"
            md_lines.append(f"| {name} | {b} | {t} | {d} |")

        md_lines.extend(
            [
                "",
                "### Per-Participant Baseline vs Tuned Balanced Accuracy",
                "",
                "| Participant | Baseline | Tuned | Diff |",
                "|---|---:|---:|---:|",
            ]
        )
        for p in comparison["per_participant"]:
            b = f"{p['baseline_balanced_accuracy']:.4f}" if p["baseline_balanced_accuracy"] is not None else "N/A"
            t = f"{p['tuned_balanced_accuracy']:.4f}" if p["tuned_balanced_accuracy"] is not None else "N/A"
            d = f"{p['diff_balanced_accuracy']:+.4f}" if p["diff_balanced_accuracy"] is not None else "N/A"
            md_lines.append(f"| {p['participant_id']} | {b} | {t} | {d} |")

    report_path = dest / "tuning_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary
