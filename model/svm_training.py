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

from .features import (
    extract_packet_statistics_batch,
)
from .splits import RecordingIndex, build_recording_index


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
