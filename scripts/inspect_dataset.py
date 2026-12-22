#!/usr/bin/env python3
"""Generate the reproducible Phase 2 WiFall dataset inspection report."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from wifall_svm.dataset import inspect_dataset, write_inspection_report


def main() -> int:
    dataset_root = ROOT / "WiFall"
    output_dir = ROOT / "outputs"
    report = inspect_dataset(dataset_root)
    json_path, markdown_path = write_inspection_report(report, output_dir)

    data = report.data
    print("dataset_root:", dataset_root)
    print("total_csv_recordings:", data["total_csv_recordings"])
    print("total_packet_rows:", data["total_packet_rows"])
    print("recordings_per_participant:", data["recordings_per_participant"])
    print("packets_per_participant:", data["packets_per_participant"])
    print("recordings_per_activity:", data["recordings_per_activity"])
    print("packets_per_activity:", data["packets_per_activity"])
    print("csi_length_counts:", data["csi"]["vector_length_counts"])
    print("invalid_csi_rows:", data["csi"]["invalid_row_count"])
    print("missing_malformed_nonnumeric_infinite:", data["csi"]["missing_malformed_nonnumeric_infinite_counts"])
    print("folder_label_mismatch_count:", data["folder_label_mismatch_count"])
    print("binary_recordings:", data["binary_recordings"])
    print("binary_packets:", data["binary_packets"])
    print("json_report:", json_path)
    print("markdown_report:", markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
