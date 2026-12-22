#!/usr/bin/env python3
"""Generate Phase 5 feature representation and scaling diagnostics."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wifall_svm.preprocessing import (
    create_sliding_windows,
    iter_recording_packets,
)
from wifall_svm.features import (
    RAW_FEATURE_NAMES,
    STAT_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    extract_packet_statistics,
    extract_window_statistics,
    validate_feature_matrix,
)


def main() -> int:
    packet_stats = []
    packet_records = []
    window_stats = []
    window_records = []
    packet_count = 0
    recording_count = 0

    for metadata, csi in iter_recording_packets(ROOT / "WiFall"):
        recording_count += 1
        packet_count += csi.shape[0]
        for packet_index in range(csi.shape[0]):
            packet_stats.append(extract_packet_statistics(csi[packet_index]))
            packet_records.append(
                {
                    "participant_id": metadata["participant_id"],
                    "recording_id": metadata["recording_id"],
                    "activity": metadata["activity"],
                    "packet_index": packet_index,
                    "source_path": metadata["source_path"],
                }
            )

        windows = create_sliding_windows(
            csi,
            metadata["participant_id"],
            metadata["recording_id"],
            metadata["activity"],
            metadata["source_path"],
            window_size=50,
            stride=25,
        )
        for window in windows:
            window_stats.append(extract_window_statistics(window.csi))
            window_records.append(
                {
                    "participant_id": window.participant_id,
                    "recording_id": window.recording_id,
                    "activity": window.activity,
                    "start_packet": window.start_packet,
                    "end_packet": window.end_packet,
                    "source_path": window.source_path,
                }
            )

    packet_matrix = np.vstack(packet_stats)
    window_matrix = np.vstack(window_stats)
    packet_quality = validate_feature_matrix(packet_matrix, STAT_FEATURE_NAMES)
    window_quality = validate_feature_matrix(window_matrix, WINDOW_FEATURE_NAMES)

    raw_quality = {
        "shape_per_packet": [1, len(RAW_FEATURE_NAMES)],
        "total_feature_rows": packet_count,
        "total_feature_values": packet_count * len(RAW_FEATURE_NAMES),
        "feature_names": len(RAW_FEATURE_NAMES),
        "preserves_original_values": True,
        "finite": "Not materialized in full; each source packet was validated in the loader",
    }

    report = {
        "scope": "Feature extraction and leakage-safe scaling design; no SVM or evaluation",
        "representations": {
            "raw_flattened": {
                "dimensions": f"{len(RAW_FEATURE_NAMES)} values per packet",
                "records": packet_count,
                "information": "Preserves the complete 104-value vector for each packet",
                "cost": "232,941 x 104 = 24,225,864 numeric values; high-dimensional but not extremely large",
                "suitability": "A direct SVM input candidate; no physical interpretation is assumed",
            },
            "packet_statistics": {
                "dimensions": f"{len(STAT_FEATURE_NAMES)} values per packet",
                "records": packet_count,
                "information": "Distribution summaries of one packet across 104 positions",
                "cost": "232,941 x 16 = 3,727,056 numeric values",
                "suitability": "Compact baseline candidate; loses subcarrier-position information",
            },
            "window_statistics": {
                "dimensions": f"{len(WINDOW_FEATURE_NAMES)} values per 50-packet window",
                "records": len(window_records),
                "information": "Window distribution plus packet-to-packet mean behavior",
                "cost": (
                    f"{len(window_records)} x {len(WINDOW_FEATURE_NAMES)} = "
                    f"{len(window_records) * len(WINDOW_FEATURE_NAMES)} numeric values"
                ),
                "suitability": "Supplementary temporal-context candidate; drops partial tails",
            },
        },
        "temporal_features": {
            "timestamps": "Median gap 12 ms, but timing is irregular; no time-based feature was derived",
            "sequence": "Seq increments are generally +1, but the sequence is not an activity-duration feature",
            "window_packet_steps": "Window summary includes packet-to-packet mean differences, but no timestamp interpolation",
            "caution": "Do not convert timestamp gaps directly into event duration without uniform-clock evidence",
        },
        "packet_quality": packet_quality,
        "window_quality": window_quality,
        "raw_quality": raw_quality,
        "scaling": {
            "method": "scikit-learn Pipeline([('scaler', StandardScaler())])",
            "fit_scope": "Training partition only",
            "heldout_scope": "Transform using the fitted training scaler",
            "participant_recording_policy": "Participant and recording IDs are separate metadata and never scaled",
            "test_status": "Automated synthetic test verifies held-out value differences do not alter training means",
        },
        "recommendation": (
            "Phase 6 should compare the raw 104-value packet representation and the "
            "16-statistical-feature packet representation using identical LOPO folds. "
            "Window-level statistics should remain a supplementary comparison because "
            "they change the sample unit and discard tail packets."
        ),
    }

    output = ROOT / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "feature_analysis.json"
    markdown_path = output / "feature_analysis.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Phase 5: Feature Extraction and Feature Scaling",
        "",
        "## Scope",
        "",
        "Statistical and raw feature representations plus leakage-safe scaling helpers. No SVM training, tuning, feature selection, or model evaluation.",
        "",
        "## Representation comparison",
        "",
        "| Representation | Dimensions | Records | Information | Risk/cost |",
        "|---|---:|---:|---|---|",
        f"| Raw flattened packet | 104 | {packet_count} | Preserves each packet vector | 24,225,864 values; high-dimensional |",
        f"| Packet statistical | {len(STAT_FEATURE_NAMES)} | {packet_count} | Distribution summaries | Loses subcarrier position; 3,727,056 values |",
        f"| 50-packet window statistical | {len(WINDOW_FEATURE_NAMES)} | {len(window_records)} | Window distribution and packet mean trajectory | Tail packets dropped; {len(window_records) * len(WINDOW_FEATURE_NAMES)} values |",
        "",
        "## Packet statistical features",
        "",
        ", ".join(STAT_FEATURE_NAMES),
        "",
        "Skewness and excess kurtosis use numerically stable population moments.",
        "",
        "## Raw CSI representation",
        "",
        "- 104 values per packet are preserved without I/Q, amplitude, or phase conversion.",
        "- Feature names are positional (`csi_000`–`csi_103`) only.",
        "- No claim of physical meaning is made.",
        "",
        "## Window statistical features",
        "",
        ", ".join(WINDOW_FEATURE_NAMES),
        "",
        "## Temporal features",
        "",
        "- Timestamps were not converted into duration features because gaps are irregular.",
        "- Sequence number is not used as a clock.",
        "- Window packet-step summaries describe packet mean changes only.",
        "- Windowing remains separate from timestamp-derived interpretation.",
        "",
        "## Feature quality",
        "",
        f"- Packet feature shape: {packet_quality['shape']}",
        f"- Packet finite: {packet_quality['finite']}; NaNs: {packet_quality['nan_count']}; infinities: {packet_quality['infinite_count']}",
        f"- Packet constant features: {packet_quality['constant_feature_count']}",
        f"- Packet duplicate feature names: {packet_quality['duplicate_feature_count']}",
        f"- Window feature shape: {window_quality['shape']}",
        f"- Window finite: {window_quality['finite']}; NaNs: {window_quality['nan_count']}; infinities: {window_quality['infinite_count']}",
        f"- Window constant features: {window_quality['constant_feature_count']}",
        f"- Window duplicate feature names: {window_quality['duplicate_feature_count']}",
        "",
        "## Leakage-safe scaling",
        "",
        "- A scaler pipeline is provided only as a fit/transform utility.",
        "- `fit_scaler(training_features)` fits StandardScaler using training samples only.",
        "- `transform_features(fitted_pipeline, heldout_features)` never refits.",
        "- Participant and recording identities are retained outside feature matrices.",
        "- Synthetic tests verify that held-out values do not affect fitted means.",
        "",
        "## Recommendation for Phase 6",
        "",
        report["recommendation"],
    ]
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("recordings:", recording_count)
    print("packet_feature_records:", packet_count)
    print("packet_feature_dimensions:", len(STAT_FEATURE_NAMES))
    print("window_feature_records:", len(window_records))
    print("window_feature_dimensions:", len(WINDOW_FEATURE_NAMES))
    print("packet_quality:", packet_quality)
    print("window_quality:", window_quality)
    print("json_report:", json_path)
    print("markdown_report:", markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
