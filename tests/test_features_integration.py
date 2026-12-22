"""Focused tests for Phase 3 window-feature integration."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

from model.dataset import Recording
from model.features import (
    WINDOW_FEATURE_NAMES,
    extract_recording_window_features,
    extract_window_features,
)
from model.preprocessing import create_sliding_windows


def _make_recording(
    participant_id: str,
    activity: str,
    recording_id: str,
    n_packets: int,
    fill_value: float = 1.0,
) -> Recording:
    csi = np.full((n_packets, 104), fill_value, dtype=np.float64)
    # Add slight variation so std/skewness/kurtosis are non-trivial.
    csi[:, 0] += np.arange(n_packets, dtype=np.float64) * 0.1
    return Recording(
        participant_id=participant_id,
        activity=activity,
        recording_id=recording_id,
        source_path=Path(f"dataset/WiFall/{participant_id}/{activity}/{recording_id}.csv"),
        packets=pd.DataFrame(),
        csi=csi,
    )


def test_extract_window_features_dimensions_and_alignment() -> None:
    rec = _make_recording("ID1", "fall", "rec_01", n_packets=75, fill_value=2.0)
    windows = create_sliding_windows(
        rec.csi,
        participant_id=rec.participant_id,
        recording_id=rec.recording_id,
        activity=rec.activity,
        source_path=rec.source_path,
        window_size=50,
        stride=25,
    )
    assert len(windows) == 2

    X, y, records = extract_window_features(windows)
    assert X.shape == (2, len(WINDOW_FEATURE_NAMES))
    assert X.shape[1] == 22
    assert y.shape == (2,)
    assert np.array_equal(y, np.array([1, 1]))
    assert len(records) == 2

    assert records[0].participant_id == "ID1"
    assert records[0].recording_id == "rec_01"
    assert records[0].activity == "fall"
    assert records[0].binary_label == 1
    assert records[0].source_path == str(rec.source_path)
    assert records[0].unit_start == 0
    assert records[0].unit_end == 50

    assert records[1].participant_id == "ID1"
    assert records[1].recording_id == "rec_01"
    assert records[1].activity == "fall"
    assert records[1].binary_label == 1
    assert records[1].source_path == str(rec.source_path)
    assert records[1].unit_start == 25
    assert records[1].unit_end == 75


def test_extract_recording_window_features_boundary_isolation() -> None:
    rec_fall = _make_recording("ID1", "fall", "r1", n_packets=60, fill_value=1.0)
    rec_walk = _make_recording("ID2", "walk", "r2", n_packets=60, fill_value=5.0)

    X, y, records, excluded = extract_recording_window_features(
        [rec_fall, rec_walk],
        window_size=50,
        stride=25,
    )

    # Each 60-packet recording yields only 1 window [0:50]; no window crosses r1->r2.
    assert X.shape == (2, 22)
    assert np.array_equal(y, np.array([1, 0]))
    assert excluded == []
    assert [r.recording_id for r in records] == ["r1", "r2"]
    assert [r.participant_id for r in records] == ["ID1", "ID2"]
    assert [r.activity for r in records] == ["fall", "walk"]
    assert [r.binary_label for r in records] == [1, 0]
    assert [r.source_path for r in records] == [str(rec_fall.source_path), str(rec_walk.source_path)]
    assert [(r.unit_start, r.unit_end) for r in records] == [(0, 50), (0, 50)]


def test_extract_recording_window_features_short_recording_observable() -> None:
    rec_ok = _make_recording("ID1", "sit", "ok_rec", n_packets=50, fill_value=1.0)
    rec_short = _make_recording("ID1", "jump", "short_rec", n_packets=30, fill_value=2.0)

    with pytest.warns(UserWarning, match="Excluding short recording ID1/jump/short_rec"):
        X, y, records, excluded = extract_recording_window_features(
            [rec_ok, rec_short],
            window_size=50,
            stride=25,
        )

    assert X.shape == (1, 22)
    assert np.array_equal(y, np.array([0]))
    assert [r.recording_id for r in records] == ["ok_rec"]
    assert excluded == ["ID1/jump/short_rec"]


def test_empty_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="Window sequence cannot be empty"):
        extract_window_features([])

    with pytest.raises(ValueError, match="Recordings sequence cannot be empty"):
        extract_recording_window_features([])

    rec_short = _make_recording("ID1", "walk", "too_short", n_packets=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="No windows could be extracted"):
            extract_recording_window_features([rec_short], window_size=50, stride=25)


@pytest.mark.parametrize("bad_window_size", [0, -5, 1.5, True])
def test_invalid_window_size_raises_value_error(bad_window_size: object) -> None:
    rec = _make_recording("ID1", "fall", "r1", n_packets=60)
    with pytest.raises(ValueError, match="window_size must be a positive integer"):
        extract_recording_window_features([rec], window_size=bad_window_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_stride", [0, -1, 2.5, False])
def test_invalid_stride_raises_value_error(bad_stride: object) -> None:
    rec = _make_recording("ID1", "fall", "r1", n_packets=60)
    with pytest.raises(ValueError, match="stride must be a positive integer"):
        extract_recording_window_features([rec], stride=bad_stride)  # type: ignore[arg-type]
