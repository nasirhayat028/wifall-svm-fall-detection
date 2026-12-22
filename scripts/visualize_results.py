#!/usr/bin/env python3
"""Phase 8 visualizations derived strictly from existing Phase 7 predictions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MODELS = (
    "linear_raw",
    "linear_statistical",
    "approx_rbf_statistical",
)
MODEL_LABELS = {
    "linear_raw": "Raw LinearSVC",
    "linear_statistical": "Statistical LinearSVC",
    "approx_rbf_statistical": "Statistical approximate RBF",
}


def model_comparison_chart(results: dict, unit: str, figures_dir: Path) -> Path:
    models = list(MODELS)
    labels = [MODEL_LABELS[name] for name in models]
    packet = unit == "packet"
    metrics = (
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("recall_sensitivity", "Fall recall"),
        ("specificity", "Specificity"),
        ("f1", "F1"),
    )

    x = np.arange(len(labels))
    width = 0.16
    fig, ax = plt.subplots(figsize=(12, 6))
    for index, (key, title) in enumerate(metrics):
        values = []
        for model_name in models:
            if packet:
                values.append(results["models"][model_name]["packet"]["pooled"][key])
            else:
                values.append(
                    results["models"][model_name]["recording_majority_vote"]["pooled"][key]
                )
        ax.bar(
            x + (index - 2) * width,
            values,
            width,
            label=title,
        )

    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Metric value")
    ax.set_title(f"{unit.capitalize()}-level pooled model comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3)
    fig.tight_layout()
    path = figures_dir / f"{unit}_model_comparison.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def false_negative_chart(results: dict, figures_dir: Path) -> tuple[Path, Path]:
    names = [MODEL_LABELS[name] for name in MODELS]
    packet_fn = [
        results["models"][name]["packet"]["pooled"]["false_negatives"]
        for name in MODELS
    ]
    recording_fn = [
        results["models"][name]["recording_majority_vote"]["pooled"]["false_negatives"]
        for name in MODELS
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    ax.bar(x - 0.18, packet_fn, 0.36, label="Packet")
    ax.bar(x + 0.18, recording_fn, 0.36, label="Recording")
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylabel("False negatives")
    ax.set_title("Missed falls: packet versus recording aggregation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    packet_path = figures_dir / "false_negative_packet_vs_recording.png"
    fig.savefig(packet_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(names, packet_fn)
    ax.set_ylabel("Packet false negatives")
    ax.set_title("Packet-level missed falls by model")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    recording_path = figures_dir / "packet_false_negatives.png"
    fig.savefig(recording_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return packet_path, recording_path


def participant_recall_specificity(results: dict, unit: str, figures_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharex=True)
    metric_names = ("recall_sensitivity", "specificity")
    titles = ("Fall recall", "Specificity")
    participants = [
        f"ID{i}" for i in range(10)
    ]

    for axis, metric_name, title in zip(axes, metric_names, titles):
        for model_name in MODELS:
            if unit == "packet":
                rows = results["models"][model_name]["packet"]["participants"]
            else:
                rows = results["models"][model_name]["recording_majority_vote"]["participants"]
            by_participant = {row["participant_id"]: row for row in rows}
            values = [by_participant[participant][metric_name] for participant in participants]
            axis.plot(participants, values, marker="o", label=MODEL_LABELS[model_name])
        axis.set_title(title)
        axis.set_ylabel("Metric value")
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.25)
        axis.tick_params(axis="x", rotation=45)

    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(f"{unit.capitalize()}-level participant recall and specificity")
    fig.tight_layout()
    path = figures_dir / f"{unit}_participant_recall_specificity.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def participant_macro_chart(results: dict, figures_dir: Path) -> Path:
    labels = [MODEL_LABELS[name] for name in MODELS]
    packet_macro = [
        results["models"][name]["packet"]["participant_macro"]["balanced_accuracy"]
        for name in MODELS
    ]
    recording_macro = [
        results["models"][name]["recording_majority_vote"]["participant_macro"]["balanced_accuracy"]
        for name in MODELS
    ]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 0.18, packet_macro, 0.36, label="Packet macro")
    ax.bar(x + 0.18, recording_macro, 0.36, label="Recording macro")
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro balanced accuracy")
    ax.set_title("Participant macro averages")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = figures_dir / "participant_macro_balanced_accuracy.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def curve_charts(predictions_dir: Path, figures_dir: Path) -> list[Path]:
    output_paths = []
    for model_name in MODELS:
        frame = pd.read_csv(
            predictions_dir / f"{model_name}_packet_predictions.csv"
        )
        truth = frame["true_label"].to_numpy()
        scores = frame["decision_score"].to_numpy()

        fpr, tpr, _ = roc_curve(truth, scores)
        precision, recall, _ = precision_recall_curve(truth, scores)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].plot(fpr, tpr, label=MODEL_LABELS[model_name])
        axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
        axes[0].set_xlabel("False positive rate")
        axes[0].set_ylabel("True positive rate")
        axes[0].set_title("ROC curve")
        axes[0].grid(alpha=0.25)
        axes[0].legend()

        axes[1].plot(recall, precision, label=MODEL_LABELS[model_name])
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].set_title("Precision-recall curve")
        axes[1].grid(alpha=0.25)
        axes[1].legend()

        fig.suptitle(f"{MODEL_LABELS[model_name]} - pooled packet curves")
        fig.tight_layout()
        path = figures_dir / f"{model_name}_packet_roc_pr.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        output_paths.append(path)
    return output_paths


def main() -> int:
    phase7 = ROOT / "outputs" / "phase7"
    with (phase7 / "evaluation_results.json").open("r", encoding="utf-8") as handle:
        results = json.load(handle)

    figures_dir = ROOT / "outputs" / "phase8" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    generated.append(model_comparison_chart(results, "packet", figures_dir))
    generated.append(model_comparison_chart(results, "recording", figures_dir))
    generated.extend(false_negative_chart(results, figures_dir))
    generated.append(participant_recall_specificity(results, "packet", figures_dir))
    generated.append(participant_recall_specificity(results, "recording", figures_dir))
    generated.append(participant_macro_chart(results, figures_dir))
    generated.extend(curve_charts(phase7 / "predictions", figures_dir))

    manifest = {
        "generated_from": "outputs/phase7",
        "figures": [str(path) for path in generated],
        "model_labels": MODEL_LABELS,
    }
    path = ROOT / "outputs" / "phase8" / "visualization_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("figures_generated:", len(generated))
    for figure in generated:
        print("figure:", figure)
    print("manifest:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
