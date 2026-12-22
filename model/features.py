"""Packet and window feature representations for WiFall CSI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
import warnings

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import Recording
from .preprocessing import CsiWindow, create_sliding_windows


@dataclass(frozen=True)
class FeatureRecord:
    """One feature row and the recording identity used to generate it."""

    participant_id: str
    recording_id: str
    activity: str
    binary_label: int
    source_path: str
    unit_start: int
    unit_end: int


STAT_FEATURE_NAMES = (
    "csi_mean",
    "csi_std",
    "csi_var",
    "csi_min",
    "csi_max",
    "csi_range",
    "csi_rms",
    "csi_energy",
    "csi_p05",
    "csi_p25",
    "csi_p50",
    "csi_p75",
    "csi_p95",
    "csi_abs_mean",
    "csi_skewness",
    "csi_excess_kurtosis",
)

RAW_FEATURE_NAMES = tuple(f"csi_{index:03d}" for index in range(104))

WINDOW_FEATURE_NAMES = (
    "window_mean",
    "window_std",
    "window_var",
    "window_min",
    "window_max",
    "window_range",
    "window_rms",
    "window_energy",
    "window_p05",
    "window_p25",
    "window_p50",
    "window_p75",
    "window_p95",
    "window_abs_mean",
    "window_skewness",
    "window_excess_kurtosis",
    "packet_mean_mean",
    "packet_mean_std",
    "packet_mean_min",
    "packet_mean_max",
    "packet_mean_range",
    "packet_mean_abs_step",
)


def _safe_moments(values: np.ndarray) -> tuple[float, float]:
    """Return population skewness and excess kurtosis without SciPy."""

    flat = np.asarray(values, dtype=np.float64).ravel()
    if flat.size == 0:
        return 0.0, 0.0

    centered = flat - float(np.mean(flat))
    variance = float(np.mean(centered * centered))
    if variance <= np.finfo(np.float64).eps:
        return 0.0, 0.0

    skewness = float(np.mean(centered ** 3) / (variance ** 1.5))
    excess_kurtosis = float(
        np.mean(centered ** 4) / (variance ** 2) - 3.0
    )
    if not np.isfinite(skewness):
        skewness = 0.0
    if not np.isfinite(excess_kurtosis):
        excess_kurtosis = 0.0
    return skewness, excess_kurtosis


def extract_packet_statistics(csi_packet: np.ndarray) -> np.ndarray:
    """Extract one 16-feature statistical row from one raw 104-value packet."""

    vector = np.asarray(csi_packet, dtype=np.float64).ravel()
    if vector.size != 104:
        raise ValueError(
            f"Packet has {vector.size} CSI values; expected 104"
        )
    if not np.isfinite(vector).all():
        raise ValueError("Packet CSI contains NaN or infinite values")

    mean = float(np.mean(vector))
    std = float(np.std(vector))
    variance = float(np.var(vector))
    minimum = float(np.min(vector))
    maximum = float(np.max(vector))
    rms = float(np.sqrt(np.mean(vector * vector)))
    energy = float(np.sum(vector * vector))
    percentiles = np.percentile(
        vector,
        [5, 25, 50, 75, 95],
    )
    skewness, kurtosis = _safe_moments(vector)

    features = np.asarray(
        [
            mean,
            std,
            variance,
            minimum,
            maximum,
            maximum - minimum,
            rms,
            energy,
            percentiles[0],
            percentiles[1],
            percentiles[2],
            percentiles[3],
            percentiles[4],
            float(np.mean(np.abs(vector))),
            skewness,
            kurtosis,
        ],
        dtype=np.float64,
    )
    if not np.isfinite(features).all():
        raise ValueError("Extracted packet features contain NaN or infinite values")
    return features


def extract_packet_statistics_batch(csi_packets: np.ndarray) -> np.ndarray:
    """Extract packet statistics for a matrix while preserving row order."""

    packets = np.asarray(csi_packets, dtype=np.float64)
    if packets.ndim != 2 or packets.shape[1] != 104:
        raise ValueError("CSI batch must have shape (samples, 104)")
    if not np.isfinite(packets).all():
        raise ValueError("CSI batch contains NaN or infinite values")

    return np.vstack(
        [extract_packet_statistics(packet) for packet in packets]
    )


def extract_window_statistics(csi_window: np.ndarray) -> np.ndarray:
    """Extract one 22-feature descriptive row from a 50x104-style window."""

    window = np.asarray(csi_window, dtype=np.float64)
    if window.ndim != 2 or window.shape[1] != 104:
        raise ValueError("CSI window must have shape (packets, 104)")
    if window.shape[0] == 0:
        raise ValueError("CSI window cannot be empty")
    if not np.isfinite(window).all():
        raise ValueError("Window CSI contains NaN or infinite values")

    flat = window.ravel()
    mean = float(np.mean(flat))
    std = float(np.std(flat))
    variance = float(np.var(flat))
    minimum = float(np.min(flat))
    maximum = float(np.max(flat))
    rms = float(np.sqrt(np.mean(flat * flat)))
    energy = float(np.sum(flat * flat))
    percentiles = np.percentile(flat, [5, 25, 50, 75, 95])
    skewness, kurtosis = _safe_moments(flat)

    packet_means = np.mean(window, axis=1)
    packet_mean_min = float(np.min(packet_means))
    packet_mean_max = float(np.max(packet_means))
    packet_mean_range = packet_mean_max - packet_mean_min
    packet_mean_steps = np.abs(np.diff(packet_means))
    packet_mean_step = (
        float(np.mean(packet_mean_steps))
        if packet_mean_steps.size
        else 0.0
    )

    features = np.asarray(
        [
            mean,
            std,
            variance,
            minimum,
            maximum,
            maximum - minimum,
            rms,
            energy,
            percentiles[0],
            percentiles[1],
            percentiles[2],
            percentiles[3],
            percentiles[4],
            float(np.mean(np.abs(flat))),
            skewness,
            kurtosis,
            float(np.mean(packet_means)),
            float(np.std(packet_means)),
            packet_mean_min,
            packet_mean_max,
            packet_mean_range,
            packet_mean_step,
        ],
        dtype=np.float64,
    )
    if not np.isfinite(features).all():
        raise ValueError("Extracted window features contain NaN or infinite values")
    return features


def validate_feature_matrix(
    features: np.ndarray,
    feature_names: Iterable[str],
) -> dict:
    """Check dimensions, finite values, constant columns, and duplicate names."""

    matrix = np.asarray(features)
    names = list(feature_names)
    if matrix.ndim != 2:
        raise ValueError("Feature matrix must be two-dimensional")
    if matrix.shape[1] != len(names):
        raise ValueError(
            f"Feature matrix width {matrix.shape[1]} != name count {len(names)}"
        )
    if matrix.shape[0] == 0:
        raise ValueError("Feature matrix cannot be empty")

    finite = np.isfinite(matrix).all()
    nan_count = int(np.isnan(matrix).sum())
    infinite_count = int(np.isinf(matrix).sum())
    constant_mask = np.ptp(matrix, axis=0) == 0
    duplicate_names = sorted(
        name for name in set(names) if names.count(name) > 1
    )

    return {
        "shape": list(matrix.shape),
        "name_count": len(names),
        "finite": bool(finite),
        "nan_count": nan_count,
        "infinite_count": infinite_count,
        "constant_feature_count": int(np.sum(constant_mask)),
        "constant_feature_names": [
            name for name, constant in zip(names, constant_mask) if constant
        ],
        "duplicate_feature_count": len(duplicate_names),
        "duplicate_feature_names": duplicate_names,
    }


def build_scaler_pipeline() -> Pipeline:
    """Build a scaling-only pipeline for explicit training-only fitting."""

    return Pipeline([("scaler", StandardScaler())])


def fit_scaler(
    training_features: np.ndarray,
    *,
    pipeline: Pipeline | None = None,
) -> Pipeline:
    """Fit StandardScaler on training features only."""

    training = np.asarray(training_features, dtype=np.float64)
    if training.ndim != 2:
        raise ValueError("Training features must be two-dimensional")
    if training.shape[0] == 0:
        raise ValueError("Training feature matrix cannot be empty")
    if not np.isfinite(training).all():
        raise ValueError("Training features contain NaN or infinite values")

    fitted = pipeline or build_scaler_pipeline()
    fitted.fit(training)
    return fitted


def transform_features(
    scaler_pipeline: Pipeline,
    heldout_features: np.ndarray,
) -> np.ndarray:
    """Transform held-out features using an already-fitted training scaler."""

    heldout = np.asarray(heldout_features, dtype=np.float64)
    if heldout.ndim != 2:
        raise ValueError("Held-out features must be two-dimensional")
    if not np.isfinite(heldout).all():
        raise ValueError("Held-out features contain NaN or infinite values")
    return scaler_pipeline.transform(heldout)


def extract_window_features(
    windows: Sequence[CsiWindow],
) -> tuple[np.ndarray, np.ndarray, list[FeatureRecord]]:
    """Extract 22-column window features, binary labels, and aligned metadata."""

    if not windows:
        raise ValueError("Window sequence cannot be empty")

    rows: list[np.ndarray] = []
    labels: list[int] = []
    records: list[FeatureRecord] = []

    for window in windows:
        rows.append(extract_window_statistics(window.csi))
        labels.append(window.binary_label)
        records.append(
            FeatureRecord(
                participant_id=window.participant_id,
                recording_id=window.recording_id,
                activity=window.activity,
                binary_label=window.binary_label,
                source_path=window.source_path,
                unit_start=window.start_packet,
                unit_end=window.end_packet,
            )
        )

    X = np.vstack(rows)
    y = np.asarray(labels, dtype=np.int64)
    validate_feature_matrix(X, WINDOW_FEATURE_NAMES)
    return X, y, records


def extract_recording_window_features(
    recordings: Sequence[Recording],
    *,
    window_size: int = 50,
    stride: int = 25,
) -> tuple[np.ndarray, np.ndarray, list[FeatureRecord], list[str]]:
    """Window each Recording independently and extract aligned window features.

    Recordings shorter than ``window_size`` are excluded, recorded in
    ``excluded_recordings``, and reported via a warning. Raises ``ValueError``
    if ``window_size`` or ``stride`` is not a positive integer, if
    ``recordings`` is empty, or if all recordings are shorter than
    ``window_size`` (so no windows can be extracted).
    """

    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size <= 0:
        raise ValueError("window_size must be a positive integer")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
        raise ValueError("stride must be a positive integer")
    if not recordings:
        raise ValueError("Recordings sequence cannot be empty")

    all_windows: list[CsiWindow] = []
    excluded_recordings: list[str] = []

    for rec in recordings:
        if rec.csi.shape[0] < window_size:
            excluded_id = f"{rec.participant_id}/{rec.activity}/{rec.recording_id}"
            excluded_recordings.append(excluded_id)
            warnings.warn(
                f"Excluding short recording {excluded_id}: "
                f"{rec.csi.shape[0]} packets < window_size {window_size}",
                UserWarning,
                stacklevel=2,
            )
            continue

        windows = create_sliding_windows(
            rec.csi,
            participant_id=rec.participant_id,
            recording_id=rec.recording_id,
            activity=rec.activity,
            source_path=rec.source_path,
            window_size=window_size,
            stride=stride,
        )
        all_windows.extend(windows)

    if not all_windows:
        raise ValueError(
            f"No windows could be extracted: all {len(excluded_recordings)} "
            f"recording(s) are shorter than window_size={window_size}"
        )

    X, y, records = extract_window_features(all_windows)
    return X, y, records, excluded_recordings
