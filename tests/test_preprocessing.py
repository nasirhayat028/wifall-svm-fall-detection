from pathlib import Path

import ast

import numpy as np
import pandas as pd
import pytest

from wifall_svm.preprocessing import (
    create_sliding_windows,
    load_raw_packet_matrix,
    validate_packet_matrix,
)


def test_validate_packet_matrix_accepts_raw_finite_104_values():
    csi = np.arange(208, dtype=np.float64).reshape(2, 104)
    validate_packet_matrix(csi)


def test_validate_packet_matrix_rejects_invalid_shapes_and_values():
    with pytest.raises(ValueError, match="two-dimensional"):
        validate_packet_matrix(np.arange(104, dtype=np.float64))

    with pytest.raises(ValueError, match="expected 104"):
        validate_packet_matrix(np.zeros((2, 103), dtype=np.float64))

    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_packet_matrix(np.full((2, 104), np.inf))


def test_windows_preserve_identity_and_never_exceed_recording(tmp_path):
    csi = np.arange(104 * 120, dtype=np.float64).reshape(120, 104)
    windows = create_sliding_windows(
        csi,
        participant_id="ID1",
        recording_id="fall_recording",
        activity="fall",
        source_path=tmp_path / "fall_recording.csv",
        window_size=50,
        stride=25,
    )

    assert len(windows) == 3
    assert [window.start_packet for window in windows] == [0, 25, 50]
    assert [window.end_packet for window in windows] == [50, 75, 100]
    assert all(window.csi.shape == (50, 104) for window in windows)
    assert all(window.participant_id == "ID1" for window in windows)
    assert all(window.recording_id == "fall_recording" for window in windows)
    assert all(window.binary_label == 1 for window in windows)
    assert all(window.end_packet <= csi.shape[0] for window in windows)


def test_window_parameters_and_activity_are_validated():
    csi = np.ones((100, 104), dtype=np.float64)
    with pytest.raises(ValueError, match="window_size"):
        create_sliding_windows(
            csi, "ID1", "recording", "fall", "source.csv", window_size=0
        )
    with pytest.raises(ValueError, match="stride"):
        create_sliding_windows(
            csi, "ID1", "recording", "fall", "source.csv", stride=0
        )
    with pytest.raises(ValueError, match="Unknown activity"):
        create_sliding_windows(
            csi, "ID1", "recording", "run", "source.csv"
        )


def test_load_raw_packet_matrix_parses_without_transforming(tmp_path):
    source = tmp_path / "recording.csv"
    vector = [float(index) for index in range(104)]
    pd.DataFrame(
        {
            "data": [repr(vector), repr([value * 2 for value in vector])],
        }
    ).to_csv(source, index=False)

    csi = load_raw_packet_matrix(source)
    assert csi.shape == (2, 104)
    assert csi[0, 0] == 0
    assert csi[1, 1] == 2
