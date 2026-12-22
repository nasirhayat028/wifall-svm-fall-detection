"""Synthetic tests for the Phase 6 baseline training runner."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from model.dataset import Recording
from scripts import run_baseline_training as runner


def _make_synthetic_recordings() -> list[Recording]:
    rng = np.random.default_rng(42)
    recordings: list[Recording] = []
    for pid, scale in (("ID1", 1.0), ("ID2", 1.5), ("ID3", 2.0)):
        recordings.append(
            Recording(
                participant_id=pid,
                activity="fall",
                recording_id=f"{pid}_fall",
                source_path=Path(f"dataset/WiFall/{pid}/fall/{pid}_fall.csv"),
                packets=pd.DataFrame(),
                csi=rng.normal(loc=10.0 * scale, scale=2.0, size=(75, 104)),
            )
        )
        recordings.append(
            Recording(
                participant_id=pid,
                activity="walk",
                recording_id=f"{pid}_walk",
                source_path=Path(f"dataset/WiFall/{pid}/walk/{pid}_walk.csv"),
                packets=pd.DataFrame(),
                csi=rng.normal(loc=1.0 * scale, scale=0.5, size=(75, 104)),
            )
        )
    return recordings


def test_run_baseline_pipeline_serializes_outputs(monkeypatch, tmp_path: Path) -> None:
    synthetic = _make_synthetic_recordings()
    monkeypatch.setattr(runner, "iter_recordings", lambda root, strict=True: iter(synthetic))

    output_dir = tmp_path / "baseline_out"
    exit_code = runner.main(
        ["--dataset-root", str(tmp_path / "fake_ds"), "--output-dir", str(output_dir)]
    )
    assert exit_code == 0

    predictions_path = output_dir / "predictions.csv"
    summary_path = output_dir / "run_summary.json"
    assert predictions_path.is_file()
    assert summary_path.is_file()

    df = pd.read_csv(predictions_path)
    assert list(df.columns) == [
        "fold_id",
        "participant_id",
        "recording_id",
        "activity",
        "unit_start",
        "unit_end",
        "true_label",
        "predicted_label",
        "decision_score",
    ]
    assert len(df) == 12

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["recording_count"] == 6
    assert summary["fold_count"] == 3
    assert summary["prediction_count"] == 12
    assert summary["excluded_recordings"] == []
    assert summary["config"]["window_size"] == 50
    assert summary["config"]["stride"] == 25
    assert summary["config"]["C"] == 1.0
    assert summary["config"]["max_iter"] == 5000
    assert summary["config"]["random_seed"] == 42

    artifact_paths = [Path(p) for p in summary["artifacts"]["model_artifacts"]]
    assert len(artifact_paths) == 3
    for artifact_path in artifact_paths:
        assert artifact_path.is_file()
        loaded = joblib.load(artifact_path)
        assert "scaler_pipeline" in loaded
        assert "estimator" in loaded
        assert loaded["fold_id"] in {1, 2, 3}


def test_cli_returns_nonzero_on_missing_dataset(tmp_path: Path, capsys) -> None:
    exit_code = runner.main(
        ["--dataset-root", str(tmp_path / "does_not_exist"), "--output-dir", str(tmp_path / "out")]
    )
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Error:" in captured.err
