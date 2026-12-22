#!/usr/bin/env python3
"""Phase 8 statistical and participant error analysis from Phase 7 predictions."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MODELS = (
    "linear_raw",
    "linear_statistical",
    "approx_rbf_statistical",
)


def find_activity(recording_id: str, participant_id: str) -> str:
    base = ROOT / "WiFall" / participant_id
    for activity_dir in ("Jump", "fall", "sit", "stand", "walk"):
        candidate = base / activity_dir / f"{recording_id}.csv"
        if candidate.is_file():
            return activity_dir
    return "unknown"


def participant_error_table(packet: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for participant_id, participant_frame in packet.groupby("participant_id"):
        false_negatives = int(
            ((participant_frame["true_label"] == 1)
             & (participant_frame["predicted_label"] == 0)).sum()
        )
        false_positives = int(
            ((participant_frame["true_label"] == 0)
             & (participant_frame["predicted_label"] == 1)).sum()
        )
        rows.append(
            {
                "participant_id": participant_id,
                "false_negatives": false_negatives,
                "false_positives": false_positives,
                "total_errors": false_negatives + false_positives,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["total_errors", "participant_id"],
        ascending=[False, True],
    )


def recording_error_table(recording: pd.DataFrame) -> pd.DataFrame:
    rows = []
    recording = recording.copy()
    recording["activity"] = [
        find_activity(recording_id, participant_id)
        for participant_id, recording_id in zip(
            recording["participant_id"],
            recording["recording_id"],
        )
    ]
    recording["error_type"] = np.select(
        [
            (recording["true_label"] == 1)
            & (recording["predicted_label"] == 0),
            (recording["true_label"] == 0)
            & (recording["predicted_label"] == 1),
        ],
        ["false_negative", "false_positive"],
        default="correct",
    )
    for participant_id, frame in recording.groupby("participant_id"):
        rows.append(
            {
                "participant_id": participant_id,
                "false_negative_recordings": int(
                    (frame["error_type"] == "false_negative").sum()
                ),
                "false_positive_recordings": int(
                    (frame["error_type"] == "false_positive").sum()
                ),
                "correct_recordings": int(
                    (frame["error_type"] == "correct").sum()
                ),
                "total_errors": int(
                    frame["error_type"].isin(
                        ["false_negative", "false_positive"]
                    ).sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["total_errors", "participant_id"],
        ascending=[False, True],
    )


def main() -> int:
    output_dir = ROOT / "outputs" / "phase8"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = ROOT / "outputs" / "phase7" / "predictions"

    analysis = {
        "scope": "Phase 8 analysis derived only from existing Phase 7 predictions",
        "models": {},
        "majority_voting_comparison": {},
    }

    for model_name in MODELS:
        packet = pd.read_csv(
            predictions_dir / f"{model_name}_packet_predictions.csv"
        )
        recording = pd.read_csv(
            predictions_dir / f"{model_name}_recording_predictions.csv"
        )

        packet_errors = participant_error_table(packet)
        recording_errors = recording_error_table(recording)

        packet_errors.to_csv(
            output_dir / f"{model_name}_packet_errors_by_participant.csv",
            index=False,
        )
        recording_errors.to_csv(
            output_dir / f"{model_name}_recording_errors_by_participant.csv",
            index=False,
        )

        fn_packets = packet[
            (packet["true_label"] == 1)
            & (packet["predicted_label"] == 0)
        ]
        fp_packets = packet[
            (packet["true_label"] == 0)
            & (packet["predicted_label"] == 1)
        ]
        recording = recording.copy()
        recording["activity"] = [
            find_activity(recording_id, participant_id)
            for participant_id, recording_id in zip(
                recording["participant_id"],
                recording["recording_id"],
            )
        ]

        fn_recordings = recording[
            (recording["true_label"] == 1)
            & (recording["predicted_label"] == 0)
        ]
        fp_recordings = recording[
            (recording["true_label"] == 0)
            & (recording["predicted_label"] == 1)
        ]

        activity_fp = (
            fp_recordings.groupby("activity")
            .size()
            .sort_values(ascending=False)
            .to_dict()
        )
        activity_fn = (
            fn_recordings.groupby("activity")
            .size()
            .sort_values(ascending=False)
            .to_dict()
        )

        participant_packet_errors = packet_errors.to_dict(orient="records")
        participant_recording_errors = recording_errors.to_dict(orient="records")
        top_packet_error_participant = participant_packet_errors[0]["participant_id"]
        top_recording_error_participant = participant_recording_errors[0]["participant_id"]

        analysis["models"][model_name] = {
            "packet_false_negatives": int(len(fn_packets)),
            "packet_false_positives": int(len(fp_packets)),
            "recording_false_negatives": int(len(fn_recordings)),
            "recording_false_positives": int(len(fp_recordings)),
            "top_packet_error_participant": top_packet_error_participant,
            "top_recording_error_participant": top_recording_error_participant,
            "packet_errors_by_participant": participant_packet_errors,
            "recording_errors_by_participant": participant_recording_errors,
            "recording_false_negative_activities": activity_fn,
            "recording_false_positive_activities": activity_fp,
        }

        fn_recordings.to_csv(
            output_dir / f"{model_name}_false_negative_recordings.csv",
            index=False,
        )
        fp_recordings.to_csv(
            output_dir / f"{model_name}_false_positive_recordings.csv",
            index=False,
        )

    packet_improvements = {}
    for model_name in MODELS:
        packet = pd.read_csv(
            predictions_dir / f"{model_name}_packet_predictions.csv"
        )
        recording = pd.read_csv(
            predictions_dir / f"{model_name}_recording_predictions.csv"
        )
        packet_correct = (
            packet["true_label"] == packet["predicted_label"]
        ).sum()
        recording_correct = (
            recording["true_label"] == recording["predicted_label"]
        ).sum()
        packet_accuracy = float(packet_correct / len(packet))
        recording_accuracy = float(recording_correct / len(recording))
        packet_improvements[model_name] = {
            "packet_accuracy": packet_accuracy,
            "recording_accuracy": recording_accuracy,
            "accuracy_change_from_majority_vote": (
                recording_accuracy - packet_accuracy
            ),
        }
    analysis["majority_voting_comparison"] = packet_improvements

    json_path = output_dir / "visualization_analysis.json"
    markdown_path = output_dir / "visualization_analysis.md"
    json_path.write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Phase 8: Visualization and Error Analysis",
        "",
        "## Scope",
        "",
        "No models or Phase 7 predictions were retrained, retuned, or threshold-adjusted.",
        "",
        "## Aggregate error summary",
        "",
        "| Model | Packet FN | Packet FP | Recording FN | Recording FP |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_name in MODELS:
        row = analysis["models"][model_name]
        lines.append(
            f"| {model_name} | {row['packet_false_negatives']} | "
            f"{row['packet_false_positives']} | "
            f"{row['recording_false_negatives']} | "
            f"{row['recording_false_positives']} |"
        )

    lines.extend(
        [
            "",
            "## Participant errors",
            "",
        ]
    )
    for model_name in MODELS:
        row = analysis["models"][model_name]
        lines.extend(
            [
                f"### {model_name}",
                "",
                f"- Top packet-error participant: {row['top_packet_error_participant']}",
                f"- Top recording-error participant: {row['top_recording_error_participant']}",
                f"- Recording false-negative activities: {row['recording_false_negative_activities']}",
                f"- Recording false-positive activities: {row['recording_false_positive_activities']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Majority-voting comparison",
            "",
            "| Model | Packet accuracy | Recording accuracy | Change |",
            "|---|---:|---:|---:|",
        ]
    )
    for model_name, row in packet_improvements.items():
        lines.append(
            f"| {model_name} | {row['packet_accuracy']:.6f} | "
            f"{row['recording_accuracy']:.6f} | "
            f"{row['accuracy_change_from_majority_vote']:+.6f} |"
        )

    lines.extend(
        [
            "",
            "## Scientific interpretation",
            "",
            "- The raw LinearSVC remains near chance packet-level performance; this is consistent with 104 raw values offering weakly separable or participant-sensitive linear structure, but the data alone does not establish a causal reason.",
            "- Statistical features show a modest packet-level improvement and much larger recording-level majority-vote improvement; distribution summaries may reduce within-recording noise.",
            "- The approximate RBF has the strongest reported recording accuracy and recall in these existing predictions, but it remains a 100-component approximation and not an exact RBF SVC.",
            "- Packet and recording metrics differ substantially because one recording can contribute many correlated packets.",
            "- Macro and pooled metrics differ because ID2 contributes disproportionately many packets and recordings.",
            "- Recording majority voting was not trained or tuned; its improvement should not be interpreted as an optimized event detector.",
            "- False-negative and false-positive lists should be interpreted with the participant-held-out protocol; some participants show extreme class-direction bias.",
            "",
            "## Limitations",
            "",
            "- Recording activity is inferred only from existing folder structure.",
            "- Participant-level recording tables may be sparse for participants with 32 recordings.",
            "- The data does not contain enough evidence to claim why a feature representation is physically or causally better.",
            "- Curves use raw LinearSVC decision scores as ranking scores, not calibrated probabilities.",
            "- No bootstrap or confidence intervals are reported because packet rows are correlated within recordings.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("model_error_summaries:", {
        name: {
            "packet_fn": analysis["models"][name]["packet_false_negatives"],
            "packet_fp": analysis["models"][name]["packet_false_positives"],
            "recording_fn": analysis["models"][name]["recording_false_negatives"],
            "recording_fp": analysis["models"][name]["recording_false_positives"],
        }
        for name in MODELS
    })
    print("json_report:", json_path)
    print("markdown_report:", markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
