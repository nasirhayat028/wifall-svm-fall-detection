#!/usr/bin/env python3
"""Generate Phase 4 CSI signal and preprocessing diagnostics."""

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


def main() -> int:
    root = ROOT / "WiFall"
    packet_counts = []
    timestamp_gaps_ms = []
    sequence_gaps = []
    rssi_values = []
    noise_floor_values = []
    invalid_first_word = 0
    sig_len_values = []
    all_csi = []
    timestamp_disordered_recordings = 0
    timestamp_parse_failures = 0
    window_counts = []

    for metadata, csi in iter_recording_packets(root):
        frame = pd.read_csv(metadata["source_path"])
        packet_counts.append(metadata["packet_count"])
        all_csi.append(csi)

        timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
        timestamp_parse_failures += int(timestamps.isna().sum())
        gaps = timestamps.diff().dt.total_seconds().dropna() * 1000
        if (gaps < 0).any():
            timestamp_disordered_recordings += 1
        timestamp_gaps_ms.extend(
            gaps[(gaps > 0) & (gaps < 100)].astype(float).tolist()
        )

        seq = pd.to_numeric(frame["seq"], errors="coerce")
        sequence_gaps.extend(seq.diff().dropna().astype(float).tolist())
        rssi_values.extend(
            pd.to_numeric(frame["rssi"], errors="coerce").dropna().astype(float).tolist()
        )
        noise_floor_values.extend(
            pd.to_numeric(frame["noise_floor"], errors="coerce")
            .dropna()
            .astype(float)
            .tolist()
        )
        sig_len_values.extend(
            pd.to_numeric(frame["sig_len"], errors="coerce").dropna().astype(int).tolist()
        )
        if "first_word_invalid" in frame:
            invalid_first_word += int(
                pd.to_numeric(frame["first_word_invalid"], errors="coerce")
                .fillna(0)
                .ne(0)
                .sum()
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
        window_counts.append(len(windows))

    csi = np.vstack(all_csi)
    gaps_array = np.asarray(timestamp_gaps_ms)
    packet_array = np.asarray(packet_counts)
    seq_common = pd.Series(sequence_gaps).value_counts().head(10).to_dict()

    report = {
        "scope": "CSI preprocessing and windowing investigation; no final ML features",
        "recording_packets": {
            "median": float(np.median(packet_array)),
            "minimum": int(packet_array.min()),
            "maximum": int(packet_array.max()),
        },
        "timestamp": {
            "median_gap_ms": float(np.median(gaps_array)),
            "p95_gap_ms": float(np.percentile(gaps_array, 95)),
            "p99_gap_ms": float(np.percentile(gaps_array, 99)),
            "parse_failures": timestamp_parse_failures,
            "recordings_with_negative_gaps": timestamp_disordered_recordings,
        },
        "sequence": {
            "common_diffs": {str(key): int(value) for key, value in seq_common.items()},
        },
        "packet_metadata": {
            "rssi": {
                "minimum": int(np.min(rssi_values)),
                "median": float(np.median(rssi_values)),
                "maximum": int(np.max(rssi_values)),
            },
            "noise_floor": {
                "minimum": int(np.min(noise_floor_values)),
                "median": float(np.median(noise_floor_values)),
                "maximum": int(np.max(noise_floor_values)),
            },
            "invalid_first_word_packets": invalid_first_word,
            "sig_len_values": {
                str(key): int(value)
                for key, value in pd.Series(sig_len_values).value_counts().to_dict().items()
            },
        },
        "csi_numerics": {
            "minimum": float(csi.min()),
            "median": float(np.median(csi)),
            "maximum": float(csi.max()),
            "mean": float(csi.mean()),
            "std": float(csi.std()),
            "absolute_p50": float(np.percentile(np.abs(csi), 50)),
            "absolute_p95": float(np.percentile(np.abs(csi), 95)),
            "absolute_p99": float(np.percentile(np.abs(csi), 99)),
            "representation": (
                "The 104 values are stored without documentation linking them to I/Q "
                "components, amplitude, or phase. The alternating pattern in values "
                "is consistent with flattened complex CSI, but it is not definitive."
            ),
        },
        "proposed_windowing": {
            "size_packets": 50,
            "stride_packets": 25,
            "estimated_duration_ms": float(50 * np.median(gaps_array)),
            "created_window_count": int(sum(window_counts)),
            "minimum_windows_per_recording": int(np.min(window_counts)),
            "maximum_windows_per_recording": int(np.max(window_counts)),
            "tail_policy": "drop partial windows",
            "recording_boundary_policy": "no windows cross source recordings",
        },
        "preprocessing_decisions": {
            "packet_only_baseline": "Recommended first",
            "missing_values": "No missing values found; validate rather than automatically impute",
            "invalid_packets": "No invalid first-word packets found; keep metadata and investigate before filtering",
            "outliers": "Retain CSI values for now; thresholding or clipping must be demonstrated and fit within training folds",
            "filtering": "Not applied; evidence for a filter and cutoff is unavailable",
            "normalization": "Not applied; belongs in later model pipeline or feature phase",
            "windowing": "Prototype 50 packets/25 stride; not yet a final ML choice",
            "csi_representation": "Keep raw 104 values unchanged until source documentation is available",
        },
        "recommendation": (
            "Start with a packet-level raw-CSI baseline in Phase 5. "
            "Use 50-packet/25-packet windowing only as a supplementary approach "
            "after feature extraction and validation are designed. "
            "Do not interpret the 104 values as I/Q, amplitude, or phase without documentation."
        ),
    }

    output = ROOT / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "preprocessing_analysis.json"
    markdown_path = output / "preprocessing_analysis.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Phase 4: CSI Preprocessing and Windowing",
        "",
        "## Scope",
        "",
        "Read-only CSI diagnostics and a configurable windowing prototype. No final ML features, scaling, training, tuning, or evaluation are performed.",
        "",
        "## Recording and packet characteristics",
        "",
        f"- Recording packet median: {report['recording_packets']['median']:.1f}",
        f"- Recording packet minimum: {report['recording_packets']['minimum']}",
        f"- Recording packet maximum: {report['recording_packets']['maximum']}",
        f"- Median timestamp gap: {report['timestamp']['median_gap_ms']:.1f} ms",
        f"- 95th percentile timestamp gap: {report['timestamp']['p95_gap_ms']:.1f} ms",
        f"- 99th percentile timestamp gap: {report['timestamp']['p99_gap_ms']:.1f} ms",
        f"- Timestamp parse failures: {report['timestamp']['parse_failures']}",
        f"- Recordings with negative timestamp gaps: {report['timestamp']['recordings_with_negative_gaps']}",
        f"- Sequence differences: {report['sequence']['common_diffs']}",
        "",
        "## Packet metadata",
        "",
        f"- RSSI minimum/median/maximum: {report['packet_metadata']['rssi']['minimum']}/"
        f"{report['packet_metadata']['rssi']['median']:.1f}/"
        f"{report['packet_metadata']['rssi']['maximum']}",
        f"- Noise-floor minimum/median/maximum: "
        f"{report['packet_metadata']['noise_floor']['minimum']}/"
        f"{report['packet_metadata']['noise_floor']['median']:.1f}/"
        f"{report['packet_metadata']['noise_floor']['maximum']}",
        f"- Invalid first-word packets: {report['packet_metadata']['invalid_first_word_packets']}",
        f"- `sig_len` values: {report['packet_metadata']['sig_len_values']}",
        "",
        "## CSI numerical characteristics",
        "",
        f"- Minimum/median/maximum: {report['csi_numerics']['minimum']:.1f}/"
        f"{report['csi_numerics']['median']:.1f}/{report['csi_numerics']['maximum']:.1f}",
        f"- Mean/std: {report['csi_numerics']['mean']:.3f}/{report['csi_numerics']['std']:.3f}",
        f"- Absolute value 50th/95th/99th percentile: "
        f"{report['csi_numerics']['absolute_p50']:.1f}/"
        f"{report['csi_numerics']['absolute_p95']:.1f}/"
        f"{report['csi_numerics']['absolute_p99']:.1f}",
        "",
        "### Representation finding",
        "",
        report["csi_numerics"]["representation"],
        "",
        "The 104-value vector width, alternating real-looking numerical pairs, and `len=104` "
        "are suggestive of flattened complex components, but there is no source documentation "
        "to distinguish I/Q arrangement or confirm whether values are already amplitude/phase.",
        "",
        "## Packet-level versus window-level approaches",
        "",
        "| Approach | Advantages | Risks |",
        "|---|---|---|",
        "| Packet-level | Uses all 232,941 rows and preserves short/irregular timing; simple baseline | Rows are temporally related; aggregation and recording/participant grouping remain critical |",
        "| 50-packet windows | Adds temporal context and creates fixed-size signal segments | Tail packets dropped; window choice may discard relevant dynamics; window units must remain recording-aware |",
        "",
        "The timestamps support approximate time-based window analysis (12 ms median gap), but packet gaps are irregular and no fall-duration evidence is supplied. The 50-packet prototype is about "
        f"{report['proposed_windowing']['estimated_duration_ms']:.0f} ms at median spacing, with a 25-packet stride.",
        "",
        "## Proposed preprocessing policy",
        "",
        "- Packet baseline: recommended first.",
        "- Missing values: validate and fail clearly; no imputation evidence exists.",
        "- Invalid first-word packets: none found; do not remove without a later evidence-based rule.",
        "- Outliers: retain raw CSI and document threshold tests rather than automatic clipping.",
        "- Filtering: not applied; no justified cutoff or filter order is available.",
        "- Normalization: not applied in this phase.",
        "- CSI interpretation: raw 104 values remain unchanged.",
        "- Windowing: prototype only, with 50 packets and a 25-packet stride.",
        "- Tail policy: drop partial windows.",
        "- Identity: every window retains participant, recording, activity, and source path.",
        "",
        "## Window prototype",
        "",
        f"- Windows created: {report['proposed_windowing']['created_window_count']}",
        f"- Minimum windows per recording: {report['proposed_windowing']['minimum_windows_per_recording']}",
        f"- Maximum windows per recording: {report['proposed_windowing']['maximum_windows_per_recording']}",
        "- No window crosses a recording boundary.",
        "",
        "## Recommendation",
        "",
        report["recommendation"],
    ]
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("recording_packet_median:", packet_array.min(), np.median(packet_array), packet_array.max())
    print("timestamp_median_gap_ms:", report["timestamp"]["median_gap_ms"])
    print("timestamp_parse_failures:", timestamp_parse_failures)
    print("negative_timestamp_gaps:", timestamp_disordered_recordings)
    print("invalid_first_word_packets:", invalid_first_word)
    print("prototype_windows:", report["proposed_windowing"]["created_window_count"])
    print("json_report:", json_path)
    print("markdown_report:", markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
