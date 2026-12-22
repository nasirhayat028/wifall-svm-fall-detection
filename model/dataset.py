"""Read-only loading and inspection utilities for the WiFall dataset."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterator

import numpy as np
import pandas as pd


EXPECTED_CSI_LENGTH = 104


@dataclass
class Recording:
    """One complete CSV recording and its retained identity."""

    participant_id: str
    activity: str
    recording_id: str
    source_path: Path
    packets: pd.DataFrame
    csi: np.ndarray


@dataclass
class InspectionReport:
    """Aggregated, serializable dataset inspection results."""

    data: dict


def discover_recordings(dataset_root: str | Path) -> list[Path]:
    """Discover CSV files below dataset_root without modifying the dataset."""

    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    return sorted(path for path in root.rglob("*.csv") if path.is_file())


def parse_csi_vector(value: object) -> tuple[np.ndarray | None, str | None]:
    """Parse one CSI field as a numeric vector.

    Returns a vector and an error category. No preprocessing or interpretation
    (I/Q, amplitude, phase) is performed.
    """

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None, "missing"
    if not isinstance(value, str):
        return None, "non_string"

    text = value.strip()
    if not text:
        return None, "missing"

    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        try:
            normalized = re.sub(
                r"(?<![\w])(?:inf|infinity|nan)(?![\w])",
                "1e309",
                text,
                flags=re.IGNORECASE,
            )
            parsed = ast.literal_eval(normalized)
        except (SyntaxError, ValueError):
            return None, "malformed"

    if not isinstance(parsed, (list, tuple)):
        return None, "malformed"
    if not parsed:
        return None, "missing"

    try:
        vector = np.asarray(parsed, dtype=np.float64)
    except (TypeError, ValueError):
        return None, "non_numeric"

    if not np.isfinite(vector).all():
        return vector, "infinite"
    return vector, None


def load_recording(source_path: str | Path) -> Recording:
    """Load one recording and retain participant, activity, and file identity."""

    path = Path(source_path)
    if len(path.parents) < 2:
        raise ValueError(f"Cannot infer participant/activity from {path}")
    participant_id = path.parent.parent.name
    activity = path.parent.name

    packets = pd.read_csv(path)
    if "taget" not in packets.columns:
        raise ValueError(f"Missing required 'taget' column in {path}")
    if "data" not in packets.columns:
        raise ValueError(f"Missing required 'data' column in {path}")

    vectors: list[np.ndarray] = []
    errors: list[str] = []
    for value in packets["data"]:
        vector, error = parse_csi_vector(value)
        if error is not None:
            errors.append(error)
        else:
            if len(vector) != EXPECTED_CSI_LENGTH:
                errors.append(f"length_{len(vector)}")
            vectors.append(vector)

    if errors:
        raise ValueError(
            f"Invalid CSI in {path}: {len(errors)} row(s) contain "
            f"{sorted(set(errors))}"
        )

    csi = np.vstack(vectors)
    if csi.shape[1] != EXPECTED_CSI_LENGTH:
        raise ValueError(
            f"Unexpected CSI width {csi.shape[1]} in {path}; "
            f"expected {EXPECTED_CSI_LENGTH}"
        )

    return Recording(
        participant_id=participant_id,
        activity=activity,
        recording_id=path.stem,
        source_path=path,
        packets=packets,
        csi=csi,
    )


def iter_recordings(
    dataset_root: str | Path, *, strict: bool = True
) -> Iterator[Recording]:
    """Yield recordings read-only; strict mode rejects malformed CSI data."""

    root = Path(dataset_root)
    for path in discover_recordings(root):
        try:
            yield load_recording(path)
        except ValueError:
            if strict:
                raise


def inspect_dataset(dataset_root: str | Path) -> InspectionReport:
    """Inspect the complete dataset and return a report without training."""

    root = Path(dataset_root)
    paths = discover_recordings(root)

    participant_recordings: dict[str, int] = {}
    participant_packets: dict[str, int] = {}
    activity_recordings: dict[str, int] = {}
    activity_packets: dict[str, int] = {}
    binary_recordings = {"fall": 0, "non_fall": 0}
    binary_packets = {"fall": 0, "non_fall": 0}
    label_mismatches: list[dict[str, object]] = []

    missing_by_column: dict[str, int] = {}
    inferred_dtypes: dict[str, dict[str, int]] = {}
    csi_length_counts: dict[str, int] = {}
    error_counts = {
        "missing": 0,
        "malformed": 0,
        "non_numeric": 0,
        "non_string": 0,
        "infinite": 0,
    }
    type_values: dict[str, int] = {}
    folder_names: set[str] = set()
    participant_names: set[str] = set()
    recording_ids: set[str] = set()
    duplicate_recording_ids: list[str] = []
    total_packets = 0
    first_schema: dict[str, str] | None = None

    for path in paths:
        relative = path.relative_to(root)
        participant_id = relative.parts[0]
        activity = relative.parts[1]
        folder_names.add(activity)
        participant_names.add(participant_id)
        participant_recordings[participant_id] = (
            participant_recordings.get(participant_id, 0) + 1
        )
        activity_recordings[activity] = activity_recordings.get(activity, 0) + 1

        if path.stem in recording_ids:
            duplicate_recording_ids.append(path.stem)
        recording_ids.add(path.stem)

        packets = pd.read_csv(path)
        packet_count = len(packets)
        total_packets += packet_count
        participant_packets[participant_id] = (
            participant_packets.get(participant_id, 0) + packet_count
        )
        activity_packets[activity] = activity_packets.get(activity, 0) + packet_count

        if first_schema is None:
            first_schema = {column: str(dtype) for column, dtype in packets.dtypes.items()}
        for column in packets.columns:
            dtype_name = str(packets[column].dtype)
            dtype_counts = inferred_dtypes.setdefault(column, {})
            dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + 1
        for column in packets.columns:
            missing_by_column[column] = missing_by_column.get(column, 0) + int(
                packets[column].isna().sum()
            )

        if "type" in packets.columns:
            for value in packets["type"].dropna().astype(str):
                type_values[value] = type_values.get(value, 0) + 1

        if "taget" in packets.columns:
            mismatched_labels = packets["taget"].fillna("<missing>").astype(str)
            mismatch_count = int((mismatched_labels != activity).sum())
            if mismatch_count:
                mismatch_values = sorted(
                    mismatched_labels[mismatched_labels != activity].unique().tolist()
                )
                label_mismatches.append(
                    {
                        "source_file": str(path),
                        "folder_activity": activity,
                        "internal_labels": mismatch_values,
                        "mismatched_packet_count": mismatch_count,
                    }
                )

        if "data" in packets.columns:
            for value in packets["data"]:
                vector, error = parse_csi_vector(value)
                if error is not None:
                    error_counts[error] = error_counts.get(error, 0) + 1
                    if vector is not None:
                        csi_length_counts[str(len(vector))] = (
                            csi_length_counts.get(str(len(vector)), 0) + 1
                        )
                else:
                    length_key = str(len(vector))
                    csi_length_counts[length_key] = (
                        csi_length_counts.get(length_key, 0) + 1
                    )

        if activity == "fall":
            binary_recordings["fall"] += 1
            binary_packets["fall"] += packet_count
        else:
            binary_recordings["non_fall"] += 1
            binary_packets["non_fall"] += packet_count

    if "taget" not in missing_by_column:
        missing_by_column["taget"] = -1
    if "data" not in missing_by_column:
        missing_by_column["data"] = -1

    has_expected_length_only = (
        set(csi_length_counts) == {str(EXPECTED_CSI_LENGTH)}
    )
    invalid_csi_rows = sum(error_counts.values())

    report_data = {
        "dataset_root": str(root),
        "total_csv_recordings": len(paths),
        "total_packet_rows": total_packets,
        "participant_ids": sorted(participant_names),
        "activity_folders": sorted(folder_names),
        "recordings_per_participant": dict(sorted(participant_recordings.items())),
        "packets_per_participant": dict(sorted(participant_packets.items())),
        "recordings_per_activity": dict(sorted(activity_recordings.items())),
        "packets_per_activity": dict(sorted(activity_packets.items())),
        "binary_recordings": binary_recordings,
        "binary_packets": binary_packets,
        "schema": {
            "columns": first_schema or {},
            "dtype_observed_across_recordings": dict(sorted(inferred_dtypes.items())),
        },
        "taget_column_present": "taget" in missing_by_column
        and missing_by_column["taget"] != -1,
        "folder_label_mismatches": label_mismatches,
        "folder_label_mismatch_count": len(label_mismatches),
        "missing_values_per_column": {
            key: value for key, value in missing_by_column.items() if value >= 0
        },
        "csi": {
            "expected_length": EXPECTED_CSI_LENGTH,
            "vector_length_counts": dict(sorted(csi_length_counts.items())),
            "rows_with_expected_length": csi_length_counts.get(
                str(EXPECTED_CSI_LENGTH), 0
            ),
            "invalid_row_count": invalid_csi_rows,
            "missing_malformed_nonnumeric_infinite_counts": error_counts,
            "all_vectors_expected_length": has_expected_length_only
            and invalid_csi_rows == 0,
            "representation_uncertainty": (
                "The 104 values are stored together in the CSV data field, but no "
                "CSI representation documentation or I/Q metadata is present in "
                "the supplied brief or CSV. Do not interpret the values as I/Q, "
                "amplitude, or phase until evidence is available."
            ),
        },
        "type_column_values": dict(sorted(type_values.items())),
        "duplicate_recording_ids": sorted(set(duplicate_recording_ids)),
        "metadata_retained": [
            "participant_id",
            "recording_id",
            "activity",
            "source_path",
        ],
        "limitations": [
            "Packet-level rows from the same recording must not be split independently.",
            "Participant ID2 may dominate participant-aware or row-level analysis.",
            "Raw packet values are not preprocessed or windowed in Phase 2.",
        ],
    }
    return InspectionReport(data=report_data)


def write_inspection_report(
    report: InspectionReport, output_dir: str | Path
) -> tuple[Path, Path]:
    """Write machine-readable JSON and readable Markdown reports."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "dataset_inspection.json"
    markdown_path = destination / "dataset_inspection.md"

    import json

    json_path.write_text(
        json.dumps(report.data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    data = report.data
    csi = data["csi"]
    lines = [
        "# WiFall Dataset Inspection Report",
        "",
        "## Scope",
        "",
        "Phase 2 performs read-only dataset loading and inspection. It does not preprocess CSI, create windows, extract features, scale values, split data, or train models.",
        "",
        "## Overall counts",
        "",
        f"- CSV recordings: {data['total_csv_recordings']}",
        f"- Packet rows: {data['total_packet_rows']}",
        f"- Participants: {', '.join(data['participant_ids'])}",
        f"- Activity folders: {', '.join(data['activity_folders'])}",
        "",
        "## Recordings and packets per participant",
        "",
        "| Participant | Recordings | Packet rows |",
        "|---|---:|---:|",
    ]
    for participant in sorted(data["recordings_per_participant"]):
        lines.append(
            f"| {participant} | "
            f"{data['recordings_per_participant'][participant]} | "
            f"{data['packets_per_participant'].get(participant, 0)} |"
        )

    lines.extend(
        [
            "",
            "## Recordings and packets per activity",
            "",
            "| Activity | Recordings | Packet rows |",
            "|---|---:|---:|",
        ]
    )
    for activity in sorted(data["recordings_per_activity"]):
        lines.append(
            f"| {activity} | "
            f"{data['recordings_per_activity'][activity]} | "
            f"{data['packets_per_activity'].get(activity, 0)} |"
        )

    lines.extend(
        [
            "",
            "## Binary counts",
            "",
            f"- Fall recordings: {data['binary_recordings']['fall']}",
            f"- Non-fall recordings: {data['binary_recordings']['non_fall']}",
            f"- Fall packet rows: {data['binary_packets']['fall']}",
            f"- Non-fall packet rows: {data['binary_packets']['non_fall']}",
            "",
            "## CSV schema",
            "",
            "| Column | Inferred type in first recording |",
            "|---|---|",
        ]
    )
    for column, dtype in sorted(data["schema"]["columns"].items()):
        lines.append(f"| {column} | {dtype} |")

    lines.extend(
        [
            "",
            "## Label and CSI validation",
            "",
            f"- `taget` column present: {data['taget_column_present']}",
            f"- Folder/internal-label mismatches: {data['folder_label_mismatch_count']}",
            f"- CSI rows with exactly {csi['expected_length']} values: "
            f"{csi['rows_with_expected_length']}",
            f"- Invalid CSI rows: {csi['invalid_row_count']}",
            f"- CSI length counts: {csi['vector_length_counts']}",
            f"- All CSI vectors have the expected length: "
            f"{csi['all_vectors_expected_length']}",
            f"- Missing/malformed/non-numeric/infinite counts: "
            f"{csi['missing_malformed_nonnumeric_infinite_counts']}",
            f"- `type` values: {data['type_column_values']}",
            f"- Duplicate recording IDs: {data['duplicate_recording_ids']}",
            "",
            "## Missing values",
            "",
        ]
    )
    for column, count in sorted(data["missing_values_per_column"].items()):
        lines.append(f"- `{column}`: {count}")

    lines.extend(
        [
            "",
            "## CSI representation uncertainty",
            "",
            csi["representation_uncertainty"],
            "",
            "## Imbalance observations",
            "",
        ]
    )
    participant_counts = data["recordings_per_participant"]
    if participant_counts:
        max_participant = max(participant_counts, key=participant_counts.get)
        min_participant = min(participant_counts, key=participant_counts.get)
        lines.append(
            f"- Highest recording count: {max_participant} "
            f"({participant_counts[max_participant]} recordings)."
        )
        lines.append(
            f"- Lowest recording count: {min_participant} "
            f"({participant_counts[min_participant]} recordings)."
        )
    lines.append(
        "- Fall and non-fall recording counts should be verified against the table above "
        "before considering balancing."
    )

    lines.extend(
        [
            "",
            "## Folder-label mismatches",
            "",
        ]
    )
    if data["folder_label_mismatches"]:
        for mismatch in data["folder_label_mismatches"]:
            lines.append(
                f"- `{mismatch['source_file']}`: folder "
                f"`{mismatch['folder_activity']}`, internal "
                f"{mismatch['internal_labels']}, "
                f"{mismatch['mismatched_packet_count']} mismatched packet(s)"
            )
    else:
        lines.append("- None.")

    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path
