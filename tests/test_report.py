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


def test_recording_votes_and_participant_results():
    directory = ROOT / "outputs" / "phase7"
    models = json.loads((directory / "evaluation_results.json").read_text())["models"]
    for name, metrics in models.items():
        files = directory / "predictions"
        packets = pd.read_csv(files / f"{name}_packet_predictions.csv")
        recordings = pd.read_csv(files / f"{name}_recording_predictions.csv")
        keys = ["participant_id", "recording_id"]
        votes = packets.groupby(keys).predicted_label.mean().gt(0.5).astype(int)
        observed = recordings.set_index(keys).predicted_label.sort_index()
        pd.testing.assert_series_equal(votes, observed, check_dtype=False)
        rates = recordings.groupby(["participant_id", "true_label"]).predicted_label.mean().unstack()
        assert rates.shape == (10, 2) and rates.notna().all().all()
        balanced = (1 - rates[0] + rates[1]) / 2
        macro = metrics["recording_majority_vote"]["participant_macro"]["balanced_accuracy"]
        assert abs(balanced.mean() - macro) < 1e-10
        if name == "approx_rbf_statistical":
            assert (recordings.groupby("participant_id").predicted_label.nunique() == 1).sum() == 9
            assert round(balanced["ID2"], 6) == 0.928125
