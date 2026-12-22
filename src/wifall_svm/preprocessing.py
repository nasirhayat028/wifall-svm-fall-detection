"""Read-only CSI validation and recording-boundary-safe window prototypes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import ast
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CsiWindow:
    """Raw CSI window with participant and recording identity preserved."""

    participant_id: str
    recording_id: str
    activity: str
    binary_label: int
    source_path: str
    start_packet: int
    end_packet: int
    csi: np.ndarray


def validate_packet_matrix(csi: np.ndarray, expected_width: int = 104) -> None:
    """Validate shape and finite numeric CSI without transforming it."""

    if csi.ndim != 2:
        raise ValueError("CSI packet matrix must be two-dimensional")
    if csi.shape[1] != expected_width:
        raise ValueError(
            f"CSI width is {csi.shape[1]}, expected {expected_width}"
        )
    if csi.shape[0] == 0:
        raise ValueError("CSI packet matrix is empty")
    if not np.issubdtype(csi.dtype, np.number):
        raise ValueError("CSI packet matrix must be numeric")
    if not np.isfinite(csi).all():
        raise ValueError("CSI packet matrix contains NaN or infinite values")


def create_sliding_windows(
    csi: np.ndarray,
    participant_id: str,
    recording_id: str,
    activity: str,
    source_path: str | Path,
    *,
    window_size: int = 50,
    stride: int = 25,
) -> list[CsiWindow]:
    """Create windows entirely inside one recording.

    This prototype does not normalize, filter, derive I/Q, amplitude, or phase.
    Partial windows at the recording tail are dropped by default.
    """

    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    validate_packet_matrix(csi)

    binary_label = 1 if activity.lower() == "fall" else 0
    if activity.lower() not in {"fall", "jump", "sit", "stand", "walk"}:
        raise ValueError(f"Unknown activity label: {activity}")

    windows: list[CsiWindow] = []
    for start in range(0, csi.shape[0] - window_size + 1, stride):
        end = start + window_size
        windows.append(
            CsiWindow(
                participant_id=participant_id,
                recording_id=recording_id,
                activity=activity,
                binary_label=binary_label,
                source_path=str(source_path),
                start_packet=start,
                end_packet=end,
                csi=csi[start:end].copy(),
            )
        )
    return windows


def load_raw_packet_matrix(source_path: str | Path) -> np.ndarray:
    """Load only finite 104-value CSI matrices, without preprocessing."""

    path = Path(source_path)
    frame = pd.read_csv(path)
    vectors = []
    for value in frame["data"]:
        try:
            vector = np.asarray(ast.literal_eval(value), dtype=np.float64)
        except (SyntaxError, ValueError, TypeError) as exc:
            raise ValueError(f"Malformed CSI in {path}") from exc
        if vector.shape != (104,):
            raise ValueError(f"Unexpected CSI width in {path}: {vector.shape}")
        vectors.append(vector)

    matrix = np.vstack(vectors)
    validate_packet_matrix(matrix)
    return matrix


def iter_recording_packets(dataset_root: str | Path) -> Iterator[tuple[dict, np.ndarray]]:
    """Yield recording metadata and raw packets for diagnostics only."""

    root = Path(dataset_root)
    for path in sorted(root.rglob("*.csv")):
        relative = path.relative_to(root)
        frame = pd.read_csv(path)
        metadata = {
            "participant_id": relative.parts[0],
            "activity": relative.parts[1],
            "recording_id": path.stem,
            "source_path": str(path),
            "packet_count": len(frame),
        }
        yield metadata, load_raw_packet_matrix(path)
