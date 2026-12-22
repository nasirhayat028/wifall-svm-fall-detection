import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_report_deliverables_exist():
    report = ROOT / "report" / "semester_project_report.md"
    gaps = ROOT / "report" / "factual_citation_gaps.md"
    assert report.is_file()
    assert gaps.is_file()
    text = report.read_text(encoding="utf-8")
    assert "# WiFi CSI-Based Human Fall Detection" in text
    assert "232,941" in text
    assert "0.795259" in text


def test_report_metrics_match_phase7_predictions():
    results = json.loads(
        (
            ROOT / "outputs" / "phase7" / "evaluation_results.json"
        ).read_text(encoding="utf-8")
    )

    for model_name in (
        "linear_raw",
        "linear_statistical",
        "approx_rbf_statistical",
    ):
        packet = pd.read_csv(
            ROOT
            / "outputs"
            / "phase7"
            / "predictions"
            / f"{model_name}_packet_predictions.csv"
        )
        pooled = results["models"][model_name]["packet"]["pooled"]
        tn = int(((packet.true_label == 0) & (packet.predicted_label == 0)).sum())
        fp = int(((packet.true_label == 0) & (packet.predicted_label == 1)).sum())
        fn = int(((packet.true_label == 1) & (packet.predicted_label == 0)).sum())
        tp = int(((packet.true_label == 1) & (packet.predicted_label == 1)).sum())
        assert (
            pooled["true_negatives"],
            pooled["false_positives"],
            pooled["false_negatives"],
            pooled["true_positives"],
        ) == (tn, fp, fn, tp)


def test_report_figure_references_exist():
    figures = ROOT / "outputs" / "phase8" / "figures"
    assert len(list(figures.glob("*.png"))) == 10
