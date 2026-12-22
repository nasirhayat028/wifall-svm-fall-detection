import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_phase7_prediction_files_cover_all_participants_and_recordings():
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
        recording = pd.read_csv(
            ROOT
            / "outputs"
            / "phase7"
            / "predictions"
            / f"{model_name}_recording_predictions.csv"
        )
        assert len(packet) == 232941
        assert packet["participant_id"].nunique() == 10
        assert packet["recording_id"].nunique() == 928
        assert len(recording) == 928
        assert set(packet["true_label"].unique()) == {0, 1}
        assert set(packet["predicted_label"].unique()).issubset({0, 1})


def test_phase7_json_matches_prediction_confusion_totals():
    results = json.loads(
        (
            ROOT / "outputs" / "phase7" / "evaluation_results.json"
        ).read_text()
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
        tn = int(
            ((packet["true_label"] == 0)
             & (packet["predicted_label"] == 0)).sum()
        )
        fp = int(
            ((packet["true_label"] == 0)
             & (packet["predicted_label"] == 1)).sum()
        )
        fn = int(
            ((packet["true_label"] == 1)
             & (packet["predicted_label"] == 0)).sum()
        )
        tp = int(
            ((packet["true_label"] == 1)
             & (packet["predicted_label"] == 1)).sum()
        )
        pooled = results["models"][model_name]["packet"]["pooled"]
        assert (pooled["true_negatives"], pooled["false_positives"],
                pooled["false_negatives"], pooled["true_positives"]) == (
            tn,
            fp,
            fn,
            tp,
        )
        assert tn + fp + fn + tp == len(packet)


def test_phase8_phase7_macro_is_verified_independently():
    results = json.loads(
        (
            ROOT / "outputs" / "phase7" / "evaluation_results.json"
        ).read_text()
    )

    for model_name in (
        "linear_raw",
        "linear_statistical",
        "approx_rbf_statistical",
    ):
        participants = results["models"][model_name]["packet"]["participants"]
        independent_macro = float(
            np.mean([row["balanced_accuracy"] for row in participants])
        )
        reported_macro = results["models"][model_name]["packet"]["participant_macro"][
            "balanced_accuracy"
        ]
        assert independent_macro == reported_macro
