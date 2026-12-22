import numpy as np

from wifall_svm.svm_training import (
    build_lopo_splits,
    make_approximate_rbf_pipeline,
    make_linear_pipeline,
)
from wifall_svm.splits import RecordingIndex


def test_linear_pipeline_contains_scaler_and_linearsvc():
    pipeline = make_linear_pipeline()
    assert list(pipeline.named_steps) == ["scaler", "estimator"]


def test_approximate_rbf_pipeline_contains_nystroem():
    pipeline = make_approximate_rbf_pipeline(
        nystroem_components=50,
        gamma=0.1,
    )
    assert list(pipeline.named_steps) == ["scaler", "nystroem", "estimator"]


def test_lopo_builds_one_test_participant_per_fold():
    index = [
        RecordingIndex("ID0", f"r{i}", "fall", 1, 10, f"/ID0/r{i}.csv")
        if i % 2 == 0
        else RecordingIndex("ID0", f"r{i}", "walk", 0, 10, f"/ID0/r{i}.csv")
        for i in range(4)
    ]
    index.extend(
        [
            RecordingIndex("ID1", f"s{i}", "fall", 1, 10, f"/ID1/s{i}.csv")
            if i % 2 == 0
            else RecordingIndex("ID1", f"s{i}", "walk", 0, 10, f"/ID1/s{i}.csv")
            for i in range(4)
        ]
    )

    splits = build_lopo_splits(index)
    assert len(splits) == 2
    test_participants = {test for _, _, test in splits}
    assert test_participants == {"ID0", "ID1"}

    for train_positions, test_positions, _ in splits:
        train_recordings = {
            index[int(position)].recording_id
            for position in train_positions
        }
        test_recordings = {
            index[int(position)].recording_id
            for position in test_positions
        }
        assert train_recordings.isdisjoint(test_recordings)
