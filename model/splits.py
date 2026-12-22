"""Binary label preparation and participant-aware split design."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from sklearn.model_selection import (
    GroupKFold,
    LeaveOneGroupOut,
    StratifiedGroupKFold,
)

from .features import FeatureRecord


ACTIVITY_LABELS = ("Jump", "sit", "stand", "walk", "fall")


@dataclass(frozen=True)
class RecordingIndex:
    participant_id: str
    recording_id: str
    activity: str
    binary_label: int
    packet_count: int
    source_path: str


def binary_label(activity: str) -> int:
    """Convert a folder/activity label to binary fall/non-fall."""

    if activity.lower() == "fall":
        return 1
    if activity.lower() in {"jump", "sit", "stand", "walk"}:
        return 0
    raise ValueError(f"Unknown activity label: {activity}")


def build_recording_index(dataset_root: str | Path) -> tuple[list[RecordingIndex], list[str]]:
    """Read only recording metadata and packet counts; no CSI transformation."""

    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    index: list[RecordingIndex] = []
    mismatches: list[str] = []

    for path in sorted(root.rglob("*.csv")):
        relative = path.relative_to(root)
        if len(relative.parts) < 3:
            raise ValueError(f"Unexpected dataset path: {path}")

        participant_id = relative.parts[0]
        activity = relative.parts[1]
        label = binary_label(activity)
        packet_count = 0

        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "taget" not in reader.fieldnames:
                mismatches.append(f"{path}:missing_taget_column")
                continue

            for row in reader:
                packet_count += 1
                internal = (row.get("taget") or "").strip().lower()
                if internal != activity.lower():
                    mismatches.append(
                        f"{path}:folder={activity}:taget={row.get('taget')}"
                    )

        if packet_count == 0:
            mismatches.append(f"{path}:no_packets")
            continue

        index.append(
            RecordingIndex(
                participant_id=participant_id,
                recording_id=path.stem,
                activity=activity,
                binary_label=label,
                packet_count=packet_count,
                source_path=str(path),
            )
        )

    return index, sorted(set(mismatches))


def participant_activity_table(
    index: Iterable[RecordingIndex],
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Build participant-by-activity and participant-by-binary tables."""

    activity_table: dict[str, dict[str, int]] = {}
    binary_table: dict[str, dict[str, int]] = {}
    for row in index:
        activity_counts = activity_table.setdefault(row.participant_id, {})
        activity_counts[row.activity] = activity_counts.get(row.activity, 0) + 1

        binary_counts = binary_table.setdefault(row.participant_id, {})
        binary_name = "fall" if row.binary_label == 1 else "non_fall"
        binary_counts[binary_name] = binary_counts.get(binary_name, 0) + 1

    for participant_id in activity_table:
        activity_table[participant_id] = {
            activity: activity_table[participant_id].get(activity, 0)
            for activity in ACTIVITY_LABELS
        }
    for participant_id in binary_table:
        binary_table[participant_id] = {
            name: binary_table[participant_id].get(name, 0)
            for name in ("fall", "non_fall")
        }
    return dict(sorted(activity_table.items())), dict(sorted(binary_table.items()))


def _counts(rows: Iterable[RecordingIndex]) -> tuple[int, int, int]:
    recording_rows = list(rows)
    fall_recordings = sum(row.binary_label == 1 for row in recording_rows)
    non_fall_recordings = sum(row.binary_label == 0 for row in recording_rows)
    packet_count = sum(row.packet_count for row in recording_rows)
    return fall_recordings, non_fall_recordings, packet_count


def _fold_report(
    name: str,
    index: list[RecordingIndex],
    test_indices: list[np.ndarray],
) -> list[dict]:
    """Summarize recording-level folds and perform leakage checks."""

    report = []
    all_indices = set(range(len(index)))
    seen_test_recordings: set[tuple[str, str]] = set()

    for fold_number, test_array in enumerate(test_indices, start=1):
        test_array = np.asarray(test_array, dtype=int)
        train_indices = np.asarray(sorted(all_indices - set(test_array.tolist())), dtype=int)

        train_rows = [index[int(position)] for position in train_indices]
        test_rows = [index[int(position)] for position in test_array]
        test_participants = sorted({row.participant_id for row in test_rows})

        train_fall, train_non_fall, train_packets = _counts(train_rows)
        test_fall, test_non_fall, test_packets = _counts(test_rows)

        train_recording_ids = {(row.participant_id, row.recording_id) for row in train_rows}
        test_recording_ids = {(row.participant_id, row.recording_id) for row in test_rows}
        train_participants = {row.participant_id for row in train_rows}
        test_participant_set = set(test_participants)

        recording_overlap = sorted(train_recording_ids & test_recording_ids)
        participant_overlap = sorted(train_participants & test_participant_set)
        duplicate_test_recordings = sorted(
            seen_test_recordings & test_recording_ids
        )
        seen_test_recordings.update(test_recording_ids)

        if recording_overlap or participant_overlap or duplicate_test_recordings:
            raise RuntimeError(
                f"{name} fold {fold_number} failed leakage checks"
            )

        report.append(
            {
                "fold": fold_number,
                "test_participants": test_participants,
                "train_recordings": len(train_rows),
                "test_recordings": len(test_rows),
                "train_fall_recordings": train_fall,
                "train_non_fall_recordings": train_non_fall,
                "test_fall_recordings": test_fall,
                "test_non_fall_recordings": test_non_fall,
                "train_packet_rows": train_packets,
                "test_packet_rows": test_packets,
                "train_has_both_classes": train_fall > 0 and train_non_fall > 0,
                "test_has_both_classes": test_fall > 0 and test_non_fall > 0,
                "recording_overlap": recording_overlap,
                "participant_overlap": participant_overlap,
                "duplicate_test_recordings": duplicate_test_recordings,
            }
        )

    return report


def compare_validation_strategies(
    index: list[RecordingIndex],
    random_seed: int = 42,
) -> dict:
    """Compare LOPO, shuffled GroupKFold, and shuffled StratifiedGroupKFold."""

    participants = np.array([row.participant_id for row in index])
    labels = np.array([row.binary_label for row in index])
    positions = np.arange(len(index))
    participant_count = len(set(participants.tolist()))
    group_fold_count = min(5, participant_count)

    lopo = LeaveOneGroupOut()
    lopo_splits = list(lopo.split(positions, labels, groups=participants))

    group_kfold = GroupKFold(n_splits=group_fold_count)
    group_splits = list(
        group_kfold.split(positions, labels, groups=participants)
    )

    stratified_group = StratifiedGroupKFold(
        n_splits=group_fold_count,
        shuffle=True,
        random_state=random_seed,
    )
    stratified_splits = list(
        stratified_group.split(positions, labels, groups=participants)
    )

    return {
        "LOPO": _fold_report("LOPO", index, [test for _, test in lopo_splits]),
        "GroupKFold": _fold_report(
            "GroupKFold",
            index,
            [test for _, test in group_splits],
        ),
        "StratifiedGroupKFold": _fold_report(
            "StratifiedGroupKFold",
            index,
            [test for _, test in stratified_splits],
        ),
    }


def validate_recording_label(index_row: RecordingIndex) -> bool:
    """Validate that a recording index row has a supported binary label."""

    if index_row.binary_label not in (0, 1):
        return False
    return binary_label(index_row.activity) == index_row.binary_label


@dataclass(frozen=True)
class ParticipantSplit:
    """One participant-aware train/test split aligned to FeatureRecord rows."""

    fold_id: int
    strategy: str
    test_participants: tuple[str, ...]
    train_indices: np.ndarray
    test_indices: np.ndarray
    train_fall_count: int
    train_non_fall_count: int
    test_fall_count: int
    test_non_fall_count: int
    train_has_both_classes: bool
    test_has_both_classes: bool


def build_participant_splits(
    records: Sequence[FeatureRecord],
    *,
    strategy: str = "lopo",
    n_splits: int = 5,
    random_seed: int = 42,
) -> list[ParticipantSplit]:
    """Build deterministic participant-aware splits aligned to FeatureRecord rows."""

    if not records:
        raise ValueError("records cannot be empty")

    supported_strategies = {"lopo", "group_kfold", "stratified_group_kfold"}
    if strategy not in supported_strategies:
        raise ValueError(
            f"Unsupported strategy {strategy!r}; expected one of {sorted(supported_strategies)}"
        )

    participants = np.array([row.participant_id for row in records])
    labels = np.array([row.binary_label for row in records], dtype=np.int64)
    positions = np.arange(len(records))
    participant_count = len(set(participants.tolist()))

    if strategy == "lopo":
        if participant_count < 2:
            raise ValueError("lopo requires at least 2 participants")
        splitter = LeaveOneGroupOut()
    else:
        if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
            raise ValueError("n_splits must be an integer >= 2")
        if n_splits > participant_count:
            raise ValueError(
                f"n_splits ({n_splits}) cannot exceed participant count ({participant_count})"
            )
        if strategy == "group_kfold":
            splitter = GroupKFold(n_splits=n_splits)
        else:
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_seed,
            )

    splits: list[ParticipantSplit] = []
    for fold_id, (train_idx, test_idx) in enumerate(
        splitter.split(positions, labels, groups=participants),
        start=1,
    ):
        train_indices = np.asarray(train_idx, dtype=np.int64)
        test_indices = np.asarray(test_idx, dtype=np.int64)

        train_participants = {records[int(i)].participant_id for i in train_indices}
        test_participant_set = {records[int(i)].participant_id for i in test_indices}
        if train_participants & test_participant_set:
            raise RuntimeError(
                f"{strategy} fold {fold_id} has participant overlap"
            )

        train_recordings = {
            (records[int(i)].participant_id, records[int(i)].recording_id)
            for i in train_indices
        }
        test_recordings = {
            (records[int(i)].participant_id, records[int(i)].recording_id)
            for i in test_indices
        }
        if train_recordings & test_recordings:
            raise RuntimeError(
                f"{strategy} fold {fold_id} has recording overlap"
            )

        train_fall = int(np.sum(labels[train_indices] == 1))
        train_non_fall = int(np.sum(labels[train_indices] == 0))
        test_fall = int(np.sum(labels[test_indices] == 1))
        test_non_fall = int(np.sum(labels[test_indices] == 0))

        splits.append(
            ParticipantSplit(
                fold_id=fold_id,
                strategy=strategy,
                test_participants=tuple(sorted(test_participant_set)),
                train_indices=train_indices,
                test_indices=test_indices,
                train_fall_count=train_fall,
                train_non_fall_count=train_non_fall,
                test_fall_count=test_fall,
                test_non_fall_count=test_non_fall,
                train_has_both_classes=train_fall > 0 and train_non_fall > 0,
                test_has_both_classes=test_fall > 0 and test_non_fall > 0,
            )
        )

    return splits
