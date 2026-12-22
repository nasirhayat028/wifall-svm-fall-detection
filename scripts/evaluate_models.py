#!/usr/bin/env python3
"""Phase 7 independent LOPO evaluation of saved Phase 6 models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wifall_svm.evaluation import (
    calculate_metrics,
    macro_average_metric_rows,
    metric_row_as_dict,
    recording_level_predictions,
)
from wifall_svm.splits import build_recording_index
from wifall_svm.svm_training import build_lopo_splits, load_packet_matrices


MODEL_NAMES = (
    "linear_raw",
    "linear_statistical",
    "approx_rbf_statistical",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=ROOT / "outputs" / "phase6" / "full" / "models",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "phase7",
    )
    return parser.parse_args()


def confusion_figure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    display = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["Non-fall", "Fall"],
        cmap="Blues",
        normalize=None,
        colorbar=True,
    )
    display.ax_.set_title(title)
    display.figure_.tight_layout()
    display.figure_.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(display.figure_)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()

    index, mismatches = build_recording_index(ROOT / "WiFall")
    if mismatches:
        raise RuntimeError(f"Dataset label mismatches: {mismatches[:10]}")

    raw, statistical, labels, participants, recording_ids = load_packet_matrices(index)
    lopo = build_lopo_splits(index)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = output_dir / "predictions"
    figures_dir = output_dir / "figures"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_results = {}
    for model_name in MODEL_NAMES:
        packet_frames = []

        for outer_fold, (train_positions, test_positions, test_participant) in enumerate(
            lopo,
            start=1,
        ):
            train_recording_ids = {
                index[int(position)].recording_id
                for position in train_positions
            }
            test_recording_ids = {
                index[int(position)].recording_id
                for position in test_positions
            }
            if train_recording_ids & test_recording_ids:
                raise RuntimeError(
                    f"{model_name}: recording overlap in outer fold"
                )

            artifact_path = (
                args.artifact_dir
                / f"outer_{outer_fold:02d}_{test_participant}_{model_name}.joblib"
            )
            if not artifact_path.is_file():
                raise FileNotFoundError(
                    f"Missing saved Phase 6 artifact: {artifact_path}"
                )

            artifact = joblib.load(artifact_path)
            pipeline = artifact["pipeline"]
            if artifact["test_participant"] != test_participant:
                raise RuntimeError(
                    f"{artifact_path} test participant metadata mismatch"
                )
            if artifact["representation"] == "raw_csi":
                test_features = raw[np.isin(recording_ids, list(test_recording_ids))]
            elif artifact["representation"] == "statistical_csi":
                test_features = statistical[
                    np.isin(recording_ids, list(test_recording_ids))
                ]
            else:
                raise RuntimeError(
                    f"Unknown representation: {artifact['representation']}"
                )

            test_mask = np.isin(recording_ids, list(test_recording_ids))
            test_labels = labels[test_mask]
            test_participants = participants[test_mask]
            test_recording_ids_per_packet = recording_ids[test_mask]
            test_predictions = pipeline.predict(test_features).astype(int)
            test_scores = pipeline.decision_function(test_features).astype(float)

            # The artifact pipeline must not be refit or used to transform outside LOPO.
            frame = pd.DataFrame(
                {
                    "participant_id": test_participants,
                    "recording_id": test_recording_ids_per_packet,
                    "outer_fold": outer_fold,
                    "true_label": test_labels,
                    "predicted_label": test_predictions,
                    "decision_score": test_scores,
                }
            )
            packet_frames.append(frame)

        packet_predictions = pd.concat(packet_frames, ignore_index=True)
        if set(packet_predictions["participant_id"]) != set(
            participant_id for participant_id in sorted(set(participants))
        ):
            raise RuntimeError(
                f"{model_name}: held-out participant coverage is incomplete"
            )

        # No evaluation-time labels or predictions influence pipeline fitting.
        packet_predictions_path = (
            predictions_dir / f"{model_name}_packet_predictions.csv"
        )
        packet_predictions.to_csv(packet_predictions_path, index=False)

        participant_rows = []
        participant_data = []
        for participant_id in sorted(packet_predictions["participant_id"].unique()):
            subset = packet_predictions[
                packet_predictions["participant_id"] == participant_id
            ]
            row = calculate_metrics(
                subset["true_label"].to_numpy(),
                subset["predicted_label"].to_numpy(),
                subset["decision_score"].to_numpy(),
                unit="packet",
                scope="participant",
                participant_id=str(participant_id),
            )
            participant_rows.append(row)
            participant_data.append(subset)

        pooled_row = calculate_metrics(
            packet_predictions["true_label"].to_numpy(),
            packet_predictions["predicted_label"].to_numpy(),
            packet_predictions["decision_score"].to_numpy(),
            unit="packet",
            scope="pooled",
        )
        macro_row = macro_average_metric_rows(participant_rows)

        recording_predictions = recording_level_predictions(
            packet_predictions,
            method="majority_vote",
        )
        recording_predictions_path = (
            predictions_dir / f"{model_name}_recording_predictions.csv"
        )
        recording_predictions.to_csv(recording_predictions_path, index=False)

        recording_participant_rows = []
        for participant_id in sorted(
            recording_predictions["participant_id"].unique()
        ):
            subset = recording_predictions[
                recording_predictions["participant_id"] == participant_id
            ]
            recording_participant_rows.append(
                calculate_metrics(
                    subset["true_label"].to_numpy(),
                    subset["predicted_label"].to_numpy(),
                    subset["decision_score"].to_numpy(),
                    unit="recording",
                    scope="participant",
                    participant_id=str(participant_id),
                )
            )
        recording_pooled_row = calculate_metrics(
            recording_predictions["true_label"].to_numpy(),
            recording_predictions["predicted_label"].to_numpy(),
            recording_predictions["decision_score"].to_numpy(),
            unit="recording",
            scope="pooled",
        )
        recording_macro_row = macro_average_metric_rows(
            recording_participant_rows
        )

        packet_confusion_path = (
            figures_dir / f"{model_name}_packet_confusion.png"
        )
        recording_confusion_path = (
            figures_dir / f"{model_name}_recording_confusion.png"
        )
        confusion_figure(
            packet_predictions["true_label"].to_numpy(),
            packet_predictions["predicted_label"].to_numpy(),
            f"{model_name} - pooled packet confusion",
            packet_confusion_path,
        )
        confusion_figure(
            recording_predictions["true_label"].to_numpy(),
            recording_predictions["predicted_label"].to_numpy(),
            f"{model_name} - recording majority-vote confusion",
            recording_confusion_path,
        )

        model_results[model_name] = {
            "packet": {
                "pooled": metric_row_as_dict(pooled_row),
                "participant_macro": macro_row,
                "participants": [
                    metric_row_as_dict(row) for row in participant_rows
                ],
            },
            "recording_majority_vote": {
                "pooled": metric_row_as_dict(recording_pooled_row),
                "participant_macro": recording_macro_row,
                "participants": [
                    metric_row_as_dict(row)
                    for row in recording_participant_rows
                ],
            },
            "prediction_file": str(packet_predictions_path),
            "recording_prediction_file": str(recording_predictions_path),
            "packet_confusion_figure": str(packet_confusion_path),
            "recording_confusion_figure": str(recording_confusion_path),
        }

        print(
            f"{model_name}: packet pooled balanced_accuracy="
            f"{pooled_row.balanced_accuracy:.6f}, "
            f"recall={pooled_row.recall:.6f}, "
            f"false_negatives={pooled_row.false_negatives}; "
            f"recording pooled balanced_accuracy="
            f"{recording_pooled_row.balanced_accuracy:.6f}"
        )

    elapsed = time.perf_counter() - started
    report = {
        "phase": "Phase 7",
        "protocol": "Saved Phase 6 artifacts evaluated on corresponding held-out LOPO participants",
        "fall_positive_class": 1,
        "packet_unit": "Each CSV packet row",
        "recording_unit": (
            "Majority vote over packet predicted labels; mean decision score retained "
            "for recording-level ROC-AUC"
        ),
        "threshold": "Default SVM decision threshold 0.0; no test threshold tuning",
        "participant_aggregation": "Macro-average gives each of 10 participants equal weight",
        "runtime_seconds": round(elapsed, 3),
        "models": model_results,
        "limitations": [
            "Packet-level metrics do not prove real-world event detection.",
            "Recording-level majority voting is post-prediction aggregation, not a retrained event classifier.",
            "LOPO estimates generalization to unseen participants but includes only 10 participants.",
            "The Phase 6 inner tuning used packet sampling; outer training and held-out test labels were not used in tuning.",
            "ROC-AUC uses LinearSVC decision scores and is valid for binary ranking, not calibrated probabilities.",
        ],
    }

    json_path = output_dir / "evaluation_results.json"
    markdown_path = output_dir / "evaluation_report.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Phase 7: Independent LOPO Evaluation",
        "",
        "## Protocol",
        "",
        "- Saved Phase 6 models predict only their corresponding held-out outer participant.",
        "- No model was retrained or retuned using held-out participants.",
        "- Fall is positive class 1.",
        "- Packet unit: individual CSV packet rows.",
        "- Recording unit: majority vote over packet predictions; mean decision score is retained.",
        "- Participant macro-average gives each participant equal weight.",
        "- No test threshold was tuned.",
        "",
        "## Aggregate comparison",
        "",
        "| Model | Packet pooled balanced accuracy | Packet pooled recall | Packet pooled specificity | Packet pooled F1 | Packet FN | Participant macro balanced accuracy | Recording pooled balanced accuracy | Recording recall | Recording FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name in MODEL_NAMES:
        packet = model_results[model_name]["packet"]
        recording = model_results[model_name]["recording_majority_vote"]
        pp = packet["pooled"]
        rp = recording["pooled"]
        pm = packet["participant_macro"]
        lines.append(
            f"| {model_name} | {pp['balanced_accuracy']:.6f} | "
            f"{pp['recall_sensitivity']:.6f} | {pp['specificity']:.6f} | "
            f"{pp['f1']:.6f} | {pp['false_negatives']} | "
            f"{pm['balanced_accuracy']:.6f} | "
            f"{rp['balanced_accuracy']:.6f} | "
            f"{rp['recall_sensitivity']:.6f} | "
            f"{rp['false_negatives']} |"
        )

    for model_name in MODEL_NAMES:
        lines.extend(
            [
                "",
                f"## {model_name} packet-level participant results",
                "",
                "| Participant | Accuracy | Balanced accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | FN | FP |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in model_results[model_name]["packet"]["participants"]:
            auc = "N/A" if row["roc_auc"] is None else f"{row['roc_auc']:.6f}"
            lines.append(
                f"| {row['participant_id']} | {row['accuracy']:.6f} | "
                f"{row['balanced_accuracy']:.6f} | {row['precision']:.6f} | "
                f"{row['recall_sensitivity']:.6f} | {row['specificity']:.6f} | "
                f"{row['f1']:.6f} | {auc} | "
                f"{row['false_negatives']} | {row['false_positives']} |"
            )

    lines.extend(
        [
            "",
            "## Recording-level majority-vote results",
            "",
        ]
    )
    for model_name in MODEL_NAMES:
        rp = model_results[model_name]["recording_majority_vote"]["pooled"]
        rm = model_results[model_name]["recording_majority_vote"]["participant_macro"]
        lines.append(
            f"- **{model_name}**: recording pooled balanced accuracy "
            f"{rp['balanced_accuracy']:.6f}, recall "
            f"{rp['recall_sensitivity']:.6f}, specificity "
            f"{rp['specificity']:.6f}, false negatives "
            f"{rp['false_negatives']}; participant macro balanced accuracy "
            f"{rm['balanced_accuracy']:.6f}."
        )

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Packet-level accuracy is not event-level accuracy.",
            "- Recording majority voting is only an aggregation rule and was not trained.",
            "- Participant macro-average prevents ID2 packet volume from dominating every participant result.",
            "- LOPO covers only 10 available participants.",
            "- LinearSVC decision scores are ranking scores, not calibrated probabilities.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("runtime_seconds:", report["runtime_seconds"])
    for model_name in MODEL_NAMES:
        pp = model_results[model_name]["packet"]["pooled"]
        rp = model_results[model_name]["recording_majority_vote"]["pooled"]
        pm = model_results[model_name]["packet"]["participant_macro"]
        print(
            model_name,
            "packet_pooled",
            {key: pp[key] for key in ("accuracy", "balanced_accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "false_negatives")},
            "packet_macro_bacc",
            pm["balanced_accuracy"],
            "recording_pooled",
            {key: rp[key] for key in ("accuracy", "balanced_accuracy", "recall_sensitivity", "specificity", "false_negatives")},
        )
    print("json_report:", json_path)
    print("markdown_report:", markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
