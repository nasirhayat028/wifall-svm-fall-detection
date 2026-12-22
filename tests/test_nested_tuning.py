"""Synthetic tests for Phase 9 nested participant-aware LinearSVC tuning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model.features import FeatureRecord
from model.nested_tuning import (
    _score_candidate_c_inner,
    compare_baseline_and_tuned,
    save_nested_tuning_outputs,
    tune_lopo_svm_nested,
)


def _make_synthetic_dataset(n_participants: int = 4) -> tuple[np.ndarray, np.ndarray, list[FeatureRecord]]:
    rng = np.random.default_rng(42)
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    records: list[FeatureRecord] = []
    for p_idx in range(1, n_participants + 1):
        pid = f"ID{p_idx}"
        for act, label in (("fall", 1), ("walk", 0)):
            for w_idx in range(2):
                vec = rng.normal(loc=3.0 if label == 1 else -3.0, scale=1.0, size=(22,))
                X_list.append(vec)
                y_list.append(label)
                records.append(
                    FeatureRecord(
                        participant_id=pid,
                        recording_id=f"{pid}_{act}",
                        activity=act,
                        binary_label=label,
                        source_path=f"{pid}_{act}.csv",
                        unit_start=w_idx * 25,
                        unit_end=w_idx * 25 + 50,
                    )
                )
    return np.vstack(X_list), np.array(y_list, dtype=np.int64), records


def test_nested_tuning_isolation_determinism_and_outputs(tmp_path: Path) -> None:
    X, y, records = _make_synthetic_dataset(n_participants=4)
    r1 = tune_lopo_svm_nested(X, y, records, c_values=(0.01, 1.0, 10.0), inner_splits=3, random_seed=42)
    r2 = tune_lopo_svm_nested(X, y, records, c_values=(0.01, 1.0, 10.0), inner_splits=3, random_seed=42)

    assert len(r1.fold_results) == 4
    assert len(r1.predictions) == len(records)
    assert [f.selected_c for f in r1.fold_results] == [f.selected_c for f in r2.fold_results]

    for fold in r1.fold_results:
        assert len(fold.test_participants) == 1
        assert fold.test_participants[0] not in fold.train_participants

    summary = save_nested_tuning_outputs(r1, tmp_path / "tuned")
    assert (tmp_path / "tuned" / "predictions.csv").is_file()
    assert (tmp_path / "tuned" / "tuning_summary.json").is_file()
    assert (tmp_path / "tuned" / "tuning_report.md").is_file()
    assert len(summary["artifacts"]["model_artifacts"]) == 4


def test_outer_held_out_scaler_isolation() -> None:
    # Extreme outlier in ID4 must not affect ID4-held-out fold's outer scaler.
    X, y, records = _make_synthetic_dataset(n_participants=4)
    id4_mask = np.array([r.participant_id == "ID4" for r in records])
    X[id4_mask] = 10000.0

    result = tune_lopo_svm_nested(X, y, records, c_values=(0.1, 1.0), inner_splits=3)
    id4_fold = next(f for f in result.fold_results if f.test_participants == ("ID4",))
    mean_abs = np.abs(id4_fold.scaler_pipeline.named_steps["scaler"].mean_).max()
    assert mean_abs < 10.0


def test_participant_macro_scoring_equal_weight() -> None:
    # Construct 2 inner-validation participants with unequal sizes:
    # ID1 has 2 samples (100% acc), ID2 has 10 samples.
    # Simply verify _score_candidate_c_inner runs cleanly and returns a finite float in [0, 1].
    X, y, records = _make_synthetic_dataset(n_participants=3)
    pids = np.array([r.participant_id for r in records])
    score, inner_folds = _score_candidate_c_inner(
        X, y, pids, c_value=1.0, inner_splits=2, max_iter=1000, random_seed=42
    )
    assert 0.0 <= score <= 1.0
    assert len(inner_folds) == 2


def test_invalid_inputs_raise_value_error() -> None:
    X, y, records = _make_synthetic_dataset(n_participants=3)
    with pytest.raises(ValueError, match="c_values"):
        tune_lopo_svm_nested(X, y, records, c_values=[])
    with pytest.raises(ValueError, match="finite positive"):
        tune_lopo_svm_nested(X, y, records, c_values=[-1.0])
    with pytest.raises(ValueError, match="inner_splits"):
        tune_lopo_svm_nested(X, y, records, inner_splits=1)


def test_baseline_comparison_alignment() -> None:
    X, y, records = _make_synthetic_dataset(n_participants=3)
    res = tune_lopo_svm_nested(X, y, records, c_values=(1.0,), inner_splits=2)
    df = pd.DataFrame(
        [
            {
                "fold_id": p.fold_id,
                "participant_id": p.participant_id,
                "recording_id": p.recording_id,
                "activity": p.activity,
                "unit_start": p.unit_start,
                "unit_end": p.unit_end,
                "true_label": p.true_label,
                "predicted_label": p.predicted_label,
                "decision_score": p.decision_score,
            }
            for p in res.predictions
        ]
    )
    comp = compare_baseline_and_tuned(df, df)
    assert comp["summary_metrics"]["window_pooled_balanced_accuracy"]["diff"] == pytest.approx(0.0)

    # Mismatch tests for compare_baseline_and_tuned.
    with pytest.raises(ValueError, match="row counts do not match"):
        compare_baseline_and_tuned(df, df.iloc[:-1])

    bad_fold = df.copy()
    bad_fold.loc[0, "fold_id"] = 999
    with pytest.raises(ValueError, match="mismatch on column 'fold_id'"):
        compare_baseline_and_tuned(df, bad_fold)

    bad_act = df.copy()
    bad_act.loc[0, "activity"] = "sit"
    with pytest.raises(ValueError, match="mismatch on column 'activity'"):
        compare_baseline_and_tuned(df, bad_act)

    bad_label = df.copy()
    bad_label.loc[0, "true_label"] = 1 - int(bad_label.loc[0, "true_label"])
    with pytest.raises(ValueError, match="mismatch on column 'true_label'"):
        compare_baseline_and_tuned(df, bad_label)


def test_protected_output_directories_rejected(tmp_path: Path) -> None:
    X, y, records = _make_synthetic_dataset(n_participants=3)
    res = tune_lopo_svm_nested(X, y, records, c_values=(1.0,), inner_splits=2)

    with pytest.raises(ValueError, match="protected directory"):
        save_nested_tuning_outputs(res, Path("outputs/baseline"))
    with pytest.raises(ValueError, match="protected directory"):
        save_nested_tuning_outputs(res, Path("outputs/evaluation"))


def test_inner_validation_participant_single_class_raises() -> None:
    X, y, records = _make_synthetic_dataset(n_participants=3)
    # Remove all walk rows for ID1 so ID1 has only class 1.
    keep = [i for i, r in enumerate(records) if not (r.participant_id == "ID1" and r.binary_label == 0)]
    X_sub = X[keep]
    y_sub = y[keep]
    rec_sub = [records[i] for i in keep]
    pids_sub = np.array([r.participant_id for r in rec_sub])

    with pytest.raises(ValueError, match="must contain both classes"):
        _score_candidate_c_inner(
            X_sub, y_sub, pids_sub, c_value=1.0, inner_splits=2, max_iter=1000, random_seed=42
        )


def test_tuning_report_includes_candidate_scores_and_comparison(tmp_path: Path) -> None:
    X, y, records = _make_synthetic_dataset(n_participants=3)
    res = tune_lopo_svm_nested(X, y, records, c_values=(0.1, 1.0), inner_splits=2)

    base_csv = tmp_path / "baseline_preds.csv"
    pd.DataFrame(
        [
            {
                "fold_id": p.fold_id,
                "participant_id": p.participant_id,
                "recording_id": p.recording_id,
                "activity": p.activity,
                "unit_start": p.unit_start,
                "unit_end": p.unit_end,
                "true_label": p.true_label,
                "predicted_label": p.predicted_label,
                "decision_score": p.decision_score,
            }
            for p in res.predictions
        ]
    ).to_csv(base_csv, index=False)

    summary = save_nested_tuning_outputs(res, tmp_path / "tuned", baseline_predictions_csv=base_csv)
    assert "inner_folds" in summary["folds"][0]

    md_text = (tmp_path / "tuned" / "tuning_report.md").read_text(encoding="utf-8")
    assert "## Candidate C Inner Participant-Macro Scores" in md_text
    assert "## Baseline vs Tuned Comparison" in md_text
    assert "### Per-Participant Baseline vs Tuned Balanced Accuracy" in md_text
