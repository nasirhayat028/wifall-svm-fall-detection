"""Focused tests for Phase 4 participant-aware feature splitting."""

from __future__ import annotations

import numpy as np
import pytest

from model.features import FeatureRecord
from model.splits import (
    ParticipantSplit,
    RecordingIndex,
    _fold_report,
    build_participant_splits,
    compare_validation_strategies,
)


def _make_records(
    participants: tuple[str, ...] = ("ID1", "ID2", "ID3", "ID4", "ID5"),
    *,
    reuse_recording_id: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[FeatureRecord]]:
    records: list[FeatureRecord] = []
    for p_idx, pid in enumerate(participants):
        for act, label in (("fall", 1), ("walk", 0)):
            rec_id = f"{act}_shared" if reuse_recording_id else f"{pid}_{act}"
            for w_idx in range(2):
                records.append(
                    FeatureRecord(
                        participant_id=pid,
                        recording_id=rec_id,
                        activity=act,
                        binary_label=label,
                        source_path=f"dataset/WiFall/{pid}/{act}/{rec_id}.csv",
                        unit_start=w_idx * 25,
                        unit_end=w_idx * 25 + 50,
                    )
                )
    X = np.arange(len(records) * 22, dtype=np.float64).reshape(len(records), 22)
    y = np.array([r.binary_label for r in records], dtype=np.int64)
    return X, y, records


@pytest.mark.parametrize(
    "strategy,expected_folds",
    [
        ("lopo", 5),
        ("group_kfold", 3),
        ("stratified_group_kfold", 3),
    ],
)
def test_all_strategies_isolate_participants_and_recordings(
    strategy: str,
    expected_folds: int,
) -> None:
    X, y, records = _make_records()
    splits = build_participant_splits(
        records,
        strategy=strategy,
        n_splits=3,
        random_seed=42,
    )

    assert len(splits) == expected_folds
    covered_test_indices: list[int] = []

    for fold_num, split in enumerate(splits, start=1):
        assert isinstance(split, ParticipantSplit)
        assert split.fold_id == fold_num
        assert split.strategy == strategy

        train_pids = {records[int(i)].participant_id for i in split.train_indices}
        test_pids = {records[int(i)].participant_id for i in split.test_indices}
        assert not (train_pids & test_pids)
        assert tuple(sorted(test_pids)) == split.test_participants

        train_recs = {
            (records[int(i)].participant_id, records[int(i)].recording_id)
            for i in split.train_indices
        }
        test_recs = {
            (records[int(i)].participant_id, records[int(i)].recording_id)
            for i in split.test_indices
        }
        assert not (train_recs & test_recs)

        # Verify index alignment with X and y.
        assert np.array_equal(y[split.test_indices], np.array([records[int(i)].binary_label for i in split.test_indices]))
        assert split.test_fall_count == int(np.sum(y[split.test_indices] == 1))
        assert split.test_non_fall_count == int(np.sum(y[split.test_indices] == 0))
        assert split.train_fall_count == int(np.sum(y[split.train_indices] == 1))
        assert split.train_non_fall_count == int(np.sum(y[split.train_indices] == 0))
        assert X[split.train_indices].shape[0] == len(split.train_indices)

        covered_test_indices.extend(split.test_indices.tolist())

    assert sorted(covered_test_indices) == list(range(len(records)))


def test_reused_recording_ids_across_participants_allowed() -> None:
    _, _, records = _make_records(reuse_recording_id=True)
    splits = build_participant_splits(records, strategy="lopo")
    assert len(splits) == 5


def test_determinism_for_stratified_group_kfold() -> None:
    _, _, records = _make_records()
    s1 = build_participant_splits(records, strategy="stratified_group_kfold", n_splits=3, random_seed=123)
    s2 = build_participant_splits(records, strategy="stratified_group_kfold", n_splits=3, random_seed=123)

    for a, b in zip(s1, s2):
        assert a.test_participants == b.test_participants
        assert np.array_equal(a.train_indices, b.train_indices)
        assert np.array_equal(a.test_indices, b.test_indices)


def test_single_class_fold_not_discarded() -> None:
    # ID1 has only non-fall; ID2 has both fall and non-fall.
    records = [
        FeatureRecord("ID1", "r1", "walk", 0, "p1.csv", 0, 50),
        FeatureRecord("ID2", "r2", "fall", 1, "p2.csv", 0, 50),
        FeatureRecord("ID2", "r3", "walk", 0, "p3.csv", 0, 50),
    ]
    splits = build_participant_splits(records, strategy="lopo")
    assert len(splits) == 2

    id1_fold = next(s for s in splits if s.test_participants == ("ID1",))
    assert id1_fold.test_fall_count == 0
    assert id1_fold.test_non_fall_count == 1
    assert id1_fold.test_has_both_classes is False
    assert id1_fold.train_has_both_classes is True


def test_invalid_configurations_raise_value_error() -> None:
    _, _, records = _make_records(participants=("ID1", "ID2"))

    with pytest.raises(ValueError, match="records cannot be empty"):
        build_participant_splits([])

    with pytest.raises(ValueError, match="Unsupported strategy"):
        build_participant_splits(records, strategy="random_kfold")

    with pytest.raises(ValueError, match="n_splits must be an integer >= 2"):
        build_participant_splits(records, strategy="group_kfold", n_splits=1)

    with pytest.raises(ValueError, match="n_splits must be an integer >= 2"):
        build_participant_splits(records, strategy="group_kfold", n_splits=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="cannot exceed participant count"):
        build_participant_splits(records, strategy="stratified_group_kfold", n_splits=5)

    single_participant = [r for r in records if r.participant_id == "ID1"]
    with pytest.raises(ValueError, match="lopo requires at least 2 participants"):
        build_participant_splits(single_participant, strategy="lopo")


def test_legacy_fold_report_allows_reused_recording_ids_across_participants() -> None:
    index = [
        RecordingIndex("ID1", "shared_rec", "fall", 1, 50, "p1_fall.csv"),
        RecordingIndex("ID1", "shared_walk", "walk", 0, 50, "p1_walk.csv"),
        RecordingIndex("ID2", "shared_rec", "fall", 1, 50, "p2_fall.csv"),
        RecordingIndex("ID2", "shared_walk", "walk", 0, 50, "p2_walk.csv"),
    ]
    report = compare_validation_strategies(index, random_seed=42)
    assert len(report["LOPO"]) == 2

    # Genuine participant/recording leakage must still be rejected.
    with pytest.raises(RuntimeError, match="failed leakage checks"):
        _fold_report("leaky", index, [np.array([0]), np.array([2])])
