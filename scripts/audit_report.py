#!/usr/bin/env python3
"""Cross-check report-critical Phase 7 numbers against saved prediction files."""

from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "linear_raw",
    "linear_statistical",
    "approx_rbf_statistical",
)


def main() -> int:
    results = json.loads(
        (ROOT / "outputs" / "phase7" / "evaluation_results.json").read_text(
            encoding="utf-8"
        )
    )
    report_text = (
        ROOT / "report" / "semester_project_report.md"
    ).read_text(encoding="utf-8")

    required_fragments = [
        "232,941",
        "928",
        "0.503061",
        "0.571889",
        "0.622726",
        "0.529095",
        "0.711207",
        "0.795259",
    ]
    missing = [fragment for fragment in required_fragments if fragment not in report_text]
    if missing:
        raise RuntimeError(f"Report is missing required evidence: {missing}")

    for model_name in MODELS:
        packet = pd.read_csv(
            ROOT
            / "outputs"
            / "phase7"
            / "predictions"
            / f"{model_name}_packet_predictions.csv"
        )
        recording = pd.read_csv(
            ROOT
            / "outputs"
            / "phase7"
            / "predictions"
            / f"{model_name}_recording_predictions.csv"
        )

        if len(packet) != 232941:
            raise RuntimeError(f"{model_name}: packet count mismatch")
        if len(recording) != 928:
            raise RuntimeError(f"{model_name}: recording count mismatch")
        if packet["participant_id"].nunique() != 10:
            raise RuntimeError(f"{model_name}: participant coverage mismatch")
        if packet["recording_id"].nunique() != 928:
            raise RuntimeError(f"{model_name}: recording coverage mismatch")

        tn = int(((packet.true_label == 0) & (packet.predicted_label == 0)).sum())
        fp = int(((packet.true_label == 0) & (packet.predicted_label == 1)).sum())
        fn = int(((packet.true_label == 1) & (packet.predicted_label == 0)).sum())
        tp = int(((packet.true_label == 1) & (packet.predicted_label == 1)).sum())
        pooled = results["models"][model_name]["packet"]["pooled"]
        if (
            tn != pooled["true_negatives"]
            or fp != pooled["false_positives"]
            or fn != pooled["false_negatives"]
            or tp != pooled["true_positives"]
        ):
            raise RuntimeError(f"{model_name}: confusion totals mismatch")

    figure_paths = list(
        (ROOT / "outputs" / "phase8" / "figures").glob("*.png")
    )
    if len(figure_paths) != 10:
        raise RuntimeError(f"Expected 10 Phase 8 figures, found {len(figure_paths)}")

    print("report_file:", ROOT / "report" / "semester_project_report.md")
    print("evidence_fragments: PASSED")
    print("prediction_counts: PASSED")
    print("confusion_totals: PASSED")
    print("phase8_figures: 10")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
