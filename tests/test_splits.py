from pathlib import Path

import pytest

from wifall_svm.splits import (
    binary_label,
    build_recording_index,
    compare_validation_strategies,
    participant_activity_table,
)


def write_recording(
    path: Path,
    activity: str,
    packet_count: int = 3,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["taget\n"]
    lines.extend(f"{activity}\n" for _ in range(packet_count))
    path.write_text("".join(lines), encoding="utf-8")


def test_binary_label_mapping():
    assert binary_label("fall") == 1
    for activity in ("Jump", "sit", "stand", "walk"):
        assert binary_label(activity) == 0
    with pytest.raises(ValueError):
        binary_label("run")


def test_build_index_and_participant_tables(tmp_path):
    root = tmp_path / "WiFall"
    write_recording(root / "ID1" / "fall" / "fall_1.csv", "fall", 4)
    write_recording(root / "ID1" / "walk" / "walk_1.csv", "walk", 5)

    index, mismatches = build_recording_index(root)

    assert len(index) == 2
    assert not mismatches
    assert sum(row.binary_label == 1 for row in index) == 1
    assert sum(row.binary_label == 0 for row in index) == 1

    activity_table, binary_table = participant_activity_table(index)
    assert activity_table["ID1"]["fall"] == 1
    assert activity_table["ID1"]["walk"] == 1
    assert binary_table["ID1"] == {"fall": 1, "non_fall": 1}


def test_label_mismatch_is_reported(tmp_path):
    root = tmp_path / "WiFall"
    write_recording(root / "ID1" / "fall" / "bad.csv", "walk", 2)

    index, mismatches = build_recording_index(root)
    assert len(index) == 1
    assert mismatches
    assert any("folder=fall:taget=walk" in item for item in mismatches)


def test_all_strategies_have_no_participant_or_recording_overlap(tmp_path):
    root = tmp_path / "WiFall"
    for participant_number in range(1, 4):
        participant = f"ID{participant_number}"
        write_recording(
            root / participant / "fall" / f"fall_{participant_number}.csv",
            "fall",
        )
        write_recording(
            root / participant / "sit" / f"sit_{participant_number}.csv",
            "sit",
        )

    index, mismatches = build_recording_index(root)
    assert not mismatches
    strategies = compare_validation_strategies(index, random_seed=42)

    assert len(strategies["LOPO"]) == 3
    assert len(strategies["GroupKFold"]) == 3
    assert len(strategies["StratifiedGroupKFold"]) == 3
    for folds in strategies.values():
        for fold in folds:
            assert fold["recording_overlap"] == []
            assert fold["participant_overlap"] == []
            assert fold["duplicate_test_recordings"] == []
