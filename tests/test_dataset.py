from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wifall_svm.dataset import (
    discover_recordings,
    inspect_dataset,
    load_recording,
    parse_csi_vector,
)


def write_recording(path: Path, *, target: str = "fall", vector=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if vector is None:
        vector = [1, 2] * 52
    pd.DataFrame(
        {
            "type": ["CSI_DATA", "CSI_DATA"],
            "seq": [1, 2],
            "timestamp": ["2026-01-01 00:00:00.000", "2026-01-01 00:00:01.000"],
            "taget": [target, target],
            "rssi": [-40, -41],
            "data": [repr(vector), repr(vector)],
        }
    ).to_csv(path, index=False)


def test_discover_and_load_recording_preserves_identity(tmp_path):
    source = tmp_path / "WiFall" / "ID1" / "fall" / "recording.csv"
    write_recording(source)

    paths = discover_recordings(tmp_path / "WiFall")
    assert paths == [source]

    recording = load_recording(source)
    assert recording.participant_id == "ID1"
    assert recording.activity == "fall"
    assert recording.recording_id == "recording"
    assert recording.source_path == source
    assert recording.packets.shape[0] == 2
    assert recording.csi.shape == (2, 104)


def test_parse_csi_vector_rejects_malformed_and_nonnumeric_values():
    vector, error = parse_csi_vector("[1, 2, 3]")
    assert np.array_equal(vector, np.array([1.0, 2.0, 3.0]))
    assert error is None

    vector, error = parse_csi_vector("not-a-list")
    assert vector is None
    assert error == "malformed"

    vector, error = parse_csi_vector("[1, 'bad']")
    assert vector is None
    assert error == "non_numeric"

    vector, error = parse_csi_vector("[1, inf]")
    assert vector is not None
    assert error == "infinite"


def test_load_recording_rejects_wrong_vector_length(tmp_path):
    source = tmp_path / "WiFall" / "ID1" / "sit" / "short.csv"
    write_recording(source, target="sit", vector=[1, 2, 3])

    with pytest.raises(ValueError, match="Invalid CSI"):
        load_recording(source)


def test_inspection_reports_mismatches_and_binary_counts(tmp_path):
    root = tmp_path / "WiFall"
    write_recording(root / "ID1" / "fall" / "fall_1.csv", target="fall")
    write_recording(root / "ID1" / "walk" / "walk_1.csv", target="sit")

    report = inspect_dataset(root).data
    assert report["total_csv_recordings"] == 2
    assert report["total_packet_rows"] == 4
    assert report["recordings_per_activity"]["fall"] == 1
    assert report["recordings_per_activity"]["walk"] == 1
    assert report["binary_recordings"] == {"fall": 1, "non_fall": 1}
    assert report["folder_label_mismatch_count"] == 1
    assert report["folder_label_mismatches"][0]["folder_activity"] == "walk"
    assert report["csi"]["all_vectors_expected_length"] is True
