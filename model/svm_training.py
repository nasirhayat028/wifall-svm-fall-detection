"""Participant-aware SVM training and parameter-selection utilities."""

from __future__ import annotations

import ast
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .dataset import Recording
from .features import (
    FeatureRecord,
    extract_packet_statistics_batch,
    extract_recording_window_features,
    fit_scaler,
    transform_features,
)
from .splits import RecordingIndex, build_participant_splits, build_recording_index


@dataclass(frozen=True)
class SvmFoldResult:
    outer_fold: int
    test_participant: str
    model_name: str
    representation: str
    best_params: dict
    inner_cv_score: float
    outer_train_rows: int
    tuning_rows: int
    training_seconds: float
    artifact_path: str


def load_packet_matrices(
    index: Iterable[RecordingIndex],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load raw and statistical packet matrices for all recording index rows."""

    raw_packets = []
    labels = []
    participants = []
    recording_ids = []
    recording_packet_counts = []

    for recording in index:
        frame = pd.read_csv(recording.source_path)
        vectors = []
        for value in frame["data"]:
            vector = np.asarray(ast.literal_eval(value), dtype=np.float32)
            if vector.shape != (104,):
                raise ValueError(
                    f"Unexpected CSI width in {recording.source_path}: {vector.shape}"
                )
            if not np.isfinite(vector).all():
                raise ValueError(
                    f"Non-finite CSI in {recording.source_path}"
                )
            vectors.append(vector)

        recording_raw = np.vstack(vectors).astype(np.float32, copy=False)
        packet_count = recording_raw.shape[0]
        raw_packets.append(recording_raw)
        recording_packet_counts.append(packet_count)
        labels.append(
            np.full(packet_count, recording.binary_label, dtype=np.int8)
        )
        participants.append(
            np.full(packet_count, recording.participant_id, dtype=object)
        )
        recording_ids.append(
            np.full(packet_count, recording.recording_id, dtype=object)
        )

    raw = np.vstack(raw_packets)
    statistical = extract_packet_statistics_batch(raw.astype(np.float64)).astype(
        np.float32,
        copy=False,
    )
    return (
        raw,
        statistical,
        np.concatenate(labels),
        np.concatenate(participants),
        np.concatenate(recording_ids),
    )


def build_lopo_splits(
    index: list[RecordingIndex],
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Build outer LOPO splits from recording indices."""

    participants = np.array([row.participant_id for row in index], dtype=object)
    positions = np.arange(len(index))
    lopo = LeaveOneGroupOut()
    result = []
    for train_positions, test_positions in lopo.split(
        positions,
        np.array([row.binary_label for row in index]),
        groups=participants,
    ):
        test_participant = sorted(
            {
                index[int(position)].participant_id
                for position in test_positions
            }
        )
        if len(test_participant) != 1:
            raise RuntimeError("LOPO split must contain exactly one participant")
        result.append(
            (
                np.asarray(train_positions, dtype=int),
                np.asarray(test_positions, dtype=int),
                test_participant[0],
            )
        )
    return result


def sample_packet_indices_for_inner_tuning(
    recording_index: list[RecordingIndex],
    outer_train_recording_positions: np.ndarray,
    *,
    packets_per_recording: int,
    participant_packet_limit: int,
    random_seed: int,
) -> np.ndarray:
    """Deterministically sample tuning packets while retaining participant groups.

    This is only a tuning subset. Outer models are fitted on all packet rows
    from the outer training participants.
    """

    rng = np.random.default_rng(random_seed)
    selected_recording_starts: dict[str, int] = {}
    packet_offset = 0
    packet_indices = []

    # Packet row offsets are built against the complete recording index.
    complete_index, _ = build_recording_index(Path(recording_index[0].source_path).parents[3])
    for recording in complete_index:
        selected_recording_starts[recording.recording_id] = packet_offset
        packet_offset += recording.packet_count

    # Rebuild packet offsets directly in the provided recording order.
    offset_by_recording = {}
    current_offset = 0
    for recording in recording_index:
        offset_by_recording[recording.recording_id] = current_offset
        current_offset += recording.packet_count

    participant_indices: dict[str, list[np.ndarray]] = {}
    for position in outer_train_recording_positions:
        recording = recording_index[int(position)]
        start = offset_by_recording[recording.recording_id]
        count = recording.packet_count
        if count <= packets_per_recording:
            local = np.arange(count)
        else:
            local = np.linspace(
                0,
                count - 1,
                num=packets_per_recording,
                dtype=int,
            )
        participant_indices.setdefault(recording.participant_id, []).append(
            start + local
        )

    sampled = []
    for participant_id, groups in sorted(participant_indices.items()):
        participant_packet_indices = np.concatenate(groups)
        if participant_packet_indices.size > participant_packet_limit:
            chosen = rng.choice(
                participant_packet_indices.size,
                size=participant_packet_limit,
                replace=False,
            )
            participant_packet_indices = participant_packet_indices[chosen]
        sampled.append(participant_packet_indices)

    if sampled:
        packet_indices = np.concatenate(sampled)
    return np.asarray(packet_indices, dtype=int)


def make_linear_pipeline() -> Pipeline:
    """Create a leakage-safe linear SVM pipeline."""

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                LinearSVC(
                    class_weight="balanced",
                    dual="auto",
                    max_iter=5000,
                    random_state=42,
                ),
            ),
        ]
    )


def make_approximate_rbf_pipeline(
    nystroem_components: int,
    gamma: str | float,
) -> Pipeline:
    """Create a Nyström-approximated RBF + LinearSVC pipeline."""

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "nystroem",
                Nystroem(
                    kernel="rbf",
                    gamma=gamma,
                    n_components=nystroem_components,
                    random_state=42,
                ),
            ),
            (
                "estimator",
                LinearSVC(
                    class_weight="balanced",
                    dual="auto",
                    max_iter=5000,
                    random_state=42,
                ),
            ),
        ]
    )


def tune_and_fit_pipeline(
    training_features: np.ndarray,
    training_labels: np.ndarray,
    training_groups: np.ndarray,
    pipeline: Pipeline,
    parameter_grid: dict,
    inner_splits: int,
) -> tuple[Pipeline, dict, float]:
    """Tune with participant-aware inner GroupKFold and fit on full outer training."""

    participant_count = len(set(training_groups.tolist()))
    if participant_count < 2:
        raise RuntimeError("Inner tuning requires at least two training participants")
    actual_splits = min(inner_splits, participant_count)
    inner = GroupKFold(n_splits=actual_splits)
    cv_splits = list(
        inner.split(
            training_features,
            training_labels,
            groups=training_groups,
        )
    )

    search = GridSearchCV(
        pipeline,
        param_grid=parameter_grid,
        scoring="balanced_accuracy",
        cv=cv_splits,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(training_features, training_labels)
    best_params = {
        str(key): (None if value is None else value)
        for key, value in search.best_params_.items()
    }
    return search.best_estimator_, best_params, float(search.best_score_)


@dataclass(frozen=True)
class BaselinePrediction:
    """One held-out window prediction with preserved participant and recording identity."""

    fold_id: int
    participant_id: str
    recording_id: str
    activity: str
    true_label: int
    predicted_label: int
    decision_score: float
    unit_start: int
    unit_end: int


@dataclass(frozen=True)
class BaselineFoldModel:
    """Trained scaler and LinearSVC estimator for one outer LOPO fold."""

    fold_id: int
    test_participants: tuple[str, ...]
    train_rows: int
    test_rows: int
    scaler_pipeline: Pipeline
    estimator: LinearSVC


@dataclass(frozen=True)
class BaselineTrainingResult:
    """Complete output of the leakage-safe LOPO baseline SVM training workflow."""

    predictions: list[BaselinePrediction]
    fold_models: list[BaselineFoldModel]
    excluded_recordings: list[str]
    config: dict


def train_lopo_svm_baseline(
    X: np.ndarray,
    y: np.ndarray,
    records: list[FeatureRecord] | tuple[FeatureRecord, ...],
    *,
    C: float = 1.0,
    max_iter: int = 5000,
    random_seed: int = 42,
    excluded_recordings: list[str] | tuple[str, ...] = (),
) -> BaselineTrainingResult:
    """Train a separate LinearSVC(class_weight='balanced') per LOPO fold.

    StandardScaler is fit exclusively on each outer training fold and applied
    to the corresponding held-out fold via ``fit_scaler`` and ``transform_features``.
    """

    if isinstance(C, bool) or not isinstance(C, (int, float)) or not np.isfinite(C) or C <= 0:
        raise ValueError("C must be a finite positive number")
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
    if not np.isfinite(raw_labels).all():
        raise ValueError("y contains NaN or infinite values")
    if not np.all((raw_labels == 0) | (raw_labels == 1)):
        raise ValueError("y must contain only binary labels (0 or 1)")
    if len(records) != features.shape[0]:
        raise ValueError("records length must match X row count")
    if not np.array_equal(raw_labels, np.array([r.binary_label for r in records])):
        raise ValueError("y must match records[i].binary_label for every row")
    labels = raw_labels.astype(np.int64)

    splits = build_participant_splits(records, strategy="lopo")
    predictions: list[BaselinePrediction] = []
    fold_models: list[BaselineFoldModel] = []

    for split in splits:
        if not split.train_has_both_classes:
            raise ValueError(
                f"LOPO fold {split.fold_id} training set must contain both classes (0 and 1)"
            )
        X_train = features[split.train_indices]
        y_train = labels[split.train_indices]
        X_test = features[split.test_indices]

        scaler = fit_scaler(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = transform_features(scaler, X_test)

        estimator = LinearSVC(
            C=C,
            class_weight="balanced",
            dual="auto",
            max_iter=max_iter,
            random_state=random_seed,
        )
        estimator.fit(X_train_scaled, y_train)

        preds = estimator.predict(X_test_scaled)
        scores = estimator.decision_function(X_test_scaled)

        for idx, pred, score in zip(split.test_indices, preds, scores):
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

        fold_models.append(
            BaselineFoldModel(
                fold_id=split.fold_id,
                test_participants=split.test_participants,
                train_rows=int(split.train_indices.size),
                test_rows=int(split.test_indices.size),
                scaler_pipeline=scaler,
                estimator=estimator,
            )
        )

    return BaselineTrainingResult(
        predictions=predictions,
        fold_models=fold_models,
        excluded_recordings=list(excluded_recordings),
        config={
            "strategy": "lopo",
            "model": "LinearSVC",
            "C": C,
            "class_weight": "balanced",
            "dual": "auto",
            "max_iter": max_iter,
            "random_seed": random_seed,
            "scaler": "StandardScaler",
        },
    )


def run_lopo_svm_baseline_from_recordings(
    recordings: Iterable[Recording],
    *,
    window_size: int = 50,
    stride: int = 25,
    C: float = 1.0,
    max_iter: int = 5000,
    random_seed: int = 42,
) -> BaselineTrainingResult:
    """Extract window features from recordings and run LOPO baseline SVM training."""

    recording_list = list(recordings)
    X, y, records, excluded = extract_recording_window_features(
        recording_list,
        window_size=window_size,
        stride=stride,
    )
    return train_lopo_svm_baseline(
        X,
        y,
        records,
        C=C,
        max_iter=max_iter,
        random_seed=random_seed,
        excluded_recordings=excluded,
    )
