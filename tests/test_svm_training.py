"""Focused synthetic tests for Phase 5 leakage-safe LOPO SVM baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model.dataset import Recording
from model.features import FeatureRecord
from model.svm_training import (
    BaselineTrainingResult,
    run_lopo_svm_baseline_from_recordings,
    train_lopo_svm_baseline,
)


def _make_synthetic_recordings() -> list[Recording]:
    rng = np.random.default_rng(42)
    recordings: list[Recording] = []
    for pid, scale in (("ID1", 1.0), ("ID2", 1.5), ("ID3", 2.0)):
        # Fall recording: higher amplitude + variation.
        fall_csi = rng.normal(loc=10.0 * scale, scale=2.0, size=(75, 104))
        recordings.append(
            Recording(
                participant_id=pid,
                activity="fall",
                recording_id=f"{pid}_fall",
                source_path=Path(f"dataset/WiFall/{pid}/fall/{pid}_fall.csv"),
                packets=pd.DataFrame(),
                csi=fall_csi,
            )
        )
        # Walk recording: lower amplitude.
        walk_csi = rng.normal(loc=1.0 * scale, scale=0.5, size=(75, 104))
        recordings.append(
            Recording(
                participant_id=pid,
                activity="walk",
                recording_id=f"{pid}_walk",
                source_path=Path(f"dataset/WiFall/{pid}/walk/{pid}_walk.csv"),
                packets=pd.DataFrame(),
                csi=walk_csi,
            )
        )
    return recordings


def test_lopo_baseline_trains_one_model_per_fold_and_preserves_metadata() -> None:
    recordings = _make_synthetic_recordings()
    result = run_lopo_svm_baseline_from_recordings(
        recordings,
        window_size=50,
        stride=25,
        random_seed=42,
    )

    assert isinstance(result, BaselineTrainingResult)
    # 3 participants -> 3 LOPO folds; each 75-packet recording -> 2 windows -> 12 total windows.
    assert len(result.fold_models) == 3
    assert len(result.predictions) == 12
    assert result.excluded_recordings == []
    assert result.config["class_weight"] == "balanced"
    assert result.config["strategy"] == "lopo"

    for fold_model in result.fold_models:
        assert fold_model.train_rows == 8
        assert fold_model.test_rows == 4
        assert len(fold_model.test_participants) == 1

    # Every prediction preserves participant_id, recording_id, and valid labels/scores.
    pred_keys = {(p.participant_id, p.recording_id, p.unit_start, p.unit_end) for p in result.predictions}
    assert len(pred_keys) == 12
    for pred in result.predictions:
        assert pred.predicted_label in (0, 1)
        assert isinstance(pred.decision_score, float)


def test_scaler_fitted_exclusively_on_training_fold() -> None:
    # Construct 3 participants where ID3 has extreme outlier values.
    # If scaler were fit on all data, ID1/ID2 fold scalers would see ID3's mean/std.
    # In fold where ID3 is held out, ID3 must NOT affect the fitted scaler.
    from model.features import FeatureRecord

    X = np.vstack(
        [
            np.array([[0.0] * 22, [2.0] * 22]),          # ID1: mean=1.0
            np.array([[0.0] * 22, [2.0] * 22]),          # ID2: mean=1.0
            np.array([[1000.0] * 22, [2000.0] * 22]),    # ID3: extreme held-out
        ]
    )
    y = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    records = [
        FeatureRecord("ID1", "r1", "walk", 0, "p1.csv", 0, 50),
        FeatureRecord("ID1", "r2", "fall", 1, "p2.csv", 0, 50),
        FeatureRecord("ID2", "r3", "walk", 0, "p3.csv", 0, 50),
        FeatureRecord("ID2", "r4", "fall", 1, "p4.csv", 0, 50),
        FeatureRecord("ID3", "r5", "walk", 0, "p5.csv", 0, 50),
        FeatureRecord("ID3", "r6", "fall", 1, "p6.csv", 0, 50),
    ]

    result = train_lopo_svm_baseline(X, y, records, random_seed=42)
    id3_fold = next(m for m in result.fold_models if m.test_participants == ("ID3",))
    fitted_scaler = id3_fold.scaler_pipeline.named_steps["scaler"]

    # Scaler mean for ID3-held-out fold must equal mean of ID1+ID2 (= 1.0), not global mean.
    assert np.allclose(fitted_scaler.mean_, 1.0)


def test_lopo_baseline_is_deterministic() -> None:
    recordings = _make_synthetic_recordings()
    r1 = run_lopo_svm_baseline_from_recordings(recordings, random_seed=42)
    r2 = run_lopo_svm_baseline_from_recordings(recordings, random_seed=42)

    assert [p.predicted_label for p in r1.predictions] == [p.predicted_label for p in r2.predictions]
    assert np.allclose(
        [p.decision_score for p in r1.predictions],
        [p.decision_score for p in r2.predictions],
    )


def _simple_valid_inputs() -> tuple[np.ndarray, np.ndarray, list[FeatureRecord]]:
    X = np.array(
        [
            [0.0] * 22,
            [2.0] * 22,
            [0.5] * 22,
            [2.5] * 22,
        ],
        dtype=np.float64,
    )
    y = np.array([0, 1, 0, 1], dtype=np.int64)
    records = [
        FeatureRecord("ID1", "r1", "walk", 0, "p1.csv", 0, 50),
        FeatureRecord("ID1", "r2", "fall", 1, "p2.csv", 0, 50),
        FeatureRecord("ID2", "r3", "walk", 0, "p3.csv", 0, 50),
        FeatureRecord("ID2", "r4", "fall", 1, "p4.csv", 0, 50),
    ]
    return X, y, records


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_X_raises_value_error(bad_value: float) -> None:
    X, y, records = _simple_valid_inputs()
    X[0, 0] = bad_value
    with pytest.raises(ValueError, match="NaN or infinite"):
        train_lopo_svm_baseline(X, y, records)


def test_mismatched_y_and_records_raises_value_error() -> None:
    X, y, records = _simple_valid_inputs()
    y_bad = y.copy()
    y_bad[0] = 1
    with pytest.raises(ValueError, match="y must match records"):
        train_lopo_svm_baseline(X, y_bad, records)


@pytest.mark.parametrize("bad_c", [0, -1.0, np.nan, np.inf, True, "1.0"])
def test_invalid_c_raises_value_error(bad_c: object) -> None:
    X, y, records = _simple_valid_inputs()
    with pytest.raises(ValueError, match="C must be a finite positive number"):
        train_lopo_svm_baseline(X, y, records, C=bad_c)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_max_iter", [0, -10, 1.5, False, "5000"])
def test_invalid_max_iter_raises_value_error(bad_max_iter: object) -> None:
    X, y, records = _simple_valid_inputs()
    with pytest.raises(ValueError, match="max_iter must be a positive integer"):
        train_lopo_svm_baseline(X, y, records, max_iter=bad_max_iter)  # type: ignore[arg-type]


def test_single_class_training_fold_raises_value_error() -> None:
    X = np.array([[0.0] * 22, [1.0] * 22, [2.0] * 22], dtype=np.float64)
    y = np.array([0, 0, 1], dtype=np.int64)
    records = [
        FeatureRecord("ID1", "r1", "walk", 0, "p1.csv", 0, 50),
        FeatureRecord("ID2", "r2", "walk", 0, "p2.csv", 0, 50),
        FeatureRecord("ID3", "r3", "fall", 1, "p3.csv", 0, 50),
    ]
    with pytest.raises(ValueError, match="training set must contain both classes"):
        train_lopo_svm_baseline(X, y, records)


@pytest.mark.parametrize("bad_label", [0.8, 1.7, -1, 2, np.nan, np.inf])
def test_invalid_or_fractional_y_raises_value_error(bad_label: float) -> None:
    X, y, records = _simple_valid_inputs()
    y_bad = y.astype(np.float64)
    y_bad[0] = bad_label
    with pytest.raises(ValueError):
        train_lopo_svm_baseline(X, y_bad, records)


def test_non_numeric_or_bool_y_raises_value_error() -> None:
    X, _, records = _simple_valid_inputs()
    with pytest.raises(ValueError, match="numeric binary labels"):
        train_lopo_svm_baseline(X, np.array([False, True, False, True]), records)
    with pytest.raises(ValueError, match="numeric binary labels"):
        train_lopo_svm_baseline(X, np.array(["0", "1", "0", "1"]), records)
