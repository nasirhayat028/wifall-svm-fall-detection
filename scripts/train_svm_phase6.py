#!/usr/bin/env python3
"""Phase 6 SVM implementation and participant-aware tuning."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wifall_svm.splits import build_recording_index
from wifall_svm.svm_training import (
    build_lopo_splits,
    load_packet_matrices,
    make_approximate_rbf_pipeline,
    make_linear_pipeline,
)
from wifall_svm.features import fit_scaler
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-outer-folds", type=int, default=10)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--tuning-packets-per-recording", type=int, default=32)
    parser.add_argument("--participant-packet-limit", type=int, default=4096)
    parser.add_argument("--nystroem-components", type=int, default=100)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "phase6",
    )
    return parser.parse_args()


def evenly_sample_packet_indices(
    packet_counts: np.ndarray,
    outer_train_recording_positions: np.ndarray,
    recording_index,
    *,
    packets_per_recording: int,
    participant_packet_limit: int,
    random_seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(random_seed)
    participant_indices = {}
    packet_offset = 0
    for position, recording in enumerate(recording_index):
        count = int(packet_counts[position])
        if position in set(outer_train_recording_positions.tolist()):
            if count <= packets_per_recording:
                local = np.arange(count)
            else:
                local = np.linspace(
                    0,
                    count - 1,
                    num=packets_per_recording,
                    dtype=int,
                )
            participant_indices.setdefault(recording.participant_id, []).append(
                packet_offset + local
            )
        packet_offset += count

    selected = []
    for participant_id in sorted(participant_indices):
        values = np.concatenate(participant_indices[participant_id])
        if values.size > participant_packet_limit:
            choices = rng.choice(
                values.size,
                size=participant_packet_limit,
                replace=False,
            )
            values = values[choices]
        selected.append(values)
    return np.concatenate(selected) if selected else np.array([], dtype=int)


def fit_tuning_subset(
    features: np.ndarray,
    labels: np.ndarray,
    participants: np.ndarray,
    tuning_indices: np.ndarray,
    pipeline: Pipeline,
    parameter_grid: dict,
    inner_splits: int,
) -> tuple[Pipeline, dict, float]:
    tuning_features = features[tuning_indices]
    tuning_labels = labels[tuning_indices]
    tuning_participants = participants[tuning_indices]
    actual_splits = min(inner_splits, len(set(tuning_participants.tolist())))
    inner = GroupKFold(n_splits=actual_splits)
    splits = list(
        inner.split(
            tuning_features,
            tuning_labels,
            groups=tuning_participants,
        )
    )
    search = GridSearchCV(
        pipeline,
        param_grid=parameter_grid,
        scoring="balanced_accuracy",
        cv=splits,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(tuning_features, tuning_labels)
    return (
        search.best_estimator_,
        {str(key): value for key, value in search.best_params_.items()},
        float(search.best_score_),
    )


def main() -> int:
    args = parse_args()
    index, mismatches = build_recording_index(ROOT / "WiFall")
    if mismatches:
        raise RuntimeError(f"Dataset label mismatch: {mismatches[:10]}")

    raw, statistical, labels, participants, recording_ids = load_packet_matrices(index)
    packet_counts = np.asarray([row.packet_count for row in index], dtype=int)

    raw_bytes = raw.nbytes
    stat_bytes = statistical.nbytes
    feasibility = {
        "packet_rows": int(raw.shape[0]),
        "raw_shape": list(raw.shape),
        "raw_float32_bytes": int(raw_bytes),
        "statistical_shape": list(statistical.shape),
        "statistical_float32_bytes": int(stat_bytes),
        "exact_rbf_svc": "Not launched: standard RBF requires a quadratic kernel-space or solver cost and is excessive for 232,941 full packet rows.",
        "linear_svc": "Used as a scalable exact linear-SVM baseline.",
        "approximate_rbf": "Used only as Nyström + LinearSVC with 100 default components.",
    }

    lopo = build_lopo_splits(index)
    lopo = lopo[: args.max_outer_folds]

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = output_dir / "models"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    fold_results = []
    failures = []
    model_specs = {
        "linear_raw": {
            "representation": "raw_csi",
            "features": raw,
            "pipeline": make_linear_pipeline(),
            "grid": {"estimator__C": [0.01, 0.1, 1.0]},
        },
        "linear_statistical": {
            "representation": "statistical_csi",
            "features": statistical,
            "pipeline": make_linear_pipeline(),
            "grid": {"estimator__C": [0.01, 0.1, 1.0]},
        },
        "approx_rbf_statistical": {
            "representation": "statistical_csi",
            "features": statistical,
            "pipeline": make_approximate_rbf_pipeline(
                nystroem_components=args.nystroem_components,
                gamma="scale",
            ),
            "grid": {
                "nystroem__gamma": [0.001, 0.01, 0.1],
                "estimator__C": [0.01, 0.1, 1.0],
            },
        },
    }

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
            raise RuntimeError("Recording leakage detected in outer LOPO split")

        outer_train_packets = np.isin(recording_ids, list(train_recording_ids))
        outer_train_features_raw = raw[outer_train_packets]
        outer_train_features_stat = statistical[outer_train_packets]
        outer_train_labels = labels[outer_train_packets]
        outer_train_participants = participants[outer_train_packets]

        tuning_indices = evenly_sample_packet_indices(
            packet_counts,
            train_positions,
            index,
            packets_per_recording=args.tuning_packets_per_recording,
            participant_packet_limit=args.participant_packet_limit,
            random_seed=args.random_seed + outer_fold,
        )

        for model_name, spec in model_specs.items():
            started = time.perf_counter()
            try:
                representation_features = (
                    outer_train_features_raw
                    if spec["representation"] == "raw_csi"
                    else outer_train_features_stat
                )
                pipeline = spec["pipeline"]
                tuning_features = (
                    raw[tuning_indices]
                    if spec["representation"] == "raw_csi"
                    else statistical[tuning_indices]
                )
                tuning_labels = labels[tuning_indices]
                tuning_participants = participants[tuning_indices]

                actual_inner_splits = min(
                    args.inner_folds,
                    len(set(tuning_participants.tolist())),
                )
                inner = GroupKFold(n_splits=actual_inner_splits)
                inner_splits = list(
                    inner.split(
                        tuning_features,
                        tuning_labels,
                        groups=tuning_participants,
                    )
                )
                search = GridSearchCV(
                    pipeline,
                    param_grid=spec["grid"],
                    scoring="balanced_accuracy",
                    cv=inner_splits,
                    n_jobs=-1,
                    refit=True,
                    return_train_score=False,
                    error_score="raise",
                )
                search.fit(tuning_features, tuning_labels)
                best_params = {
                    str(key): value
                    for key, value in search.best_params_.items()
                }

                outer_pipeline = spec["pipeline"]
                if hasattr(outer_pipeline, "clone"):
                    pass
                # Recreate explicitly so no fitted inner search object is reused.
                if model_name == "linear_raw" or model_name == "linear_statistical":
                    outer_pipeline = make_linear_pipeline()
                    outer_pipeline.set_params(
                        estimator__C=best_params["estimator__C"]
                    )
                else:
                    outer_pipeline = make_approximate_rbf_pipeline(
                        nystroem_components=args.nystroem_components,
                        gamma=best_params["nystroem__gamma"],
                    )
                    outer_pipeline.set_params(
                        estimator__C=best_params["estimator__C"]
                    )
                outer_pipeline.fit(
                    representation_features,
                    outer_train_labels,
                )

                artifact_path = (
                    artifacts_dir
                    / f"outer_{outer_fold:02d}_{test_participant}_{model_name}.joblib"
                )
                joblib.dump(
                    {
                        "pipeline": outer_pipeline,
                        "model_name": model_name,
                        "representation": spec["representation"],
                        "test_participant": test_participant,
                        "outer_fold": outer_fold,
                        "best_params": best_params,
                        "inner_cv_score": float(search.best_score_),
                        "random_seed": args.random_seed,
                    },
                    artifact_path,
                )
                elapsed = time.perf_counter() - started
                fold_results.append(
                    {
                        "outer_fold": outer_fold,
                        "test_participant": test_participant,
                        "model_name": model_name,
                        "representation": spec["representation"],
                        "best_params": best_params,
                        "inner_cv_score": float(search.best_score_),
                        "outer_train_rows": int(representation_features.shape[0]),
                        "tuning_rows": int(tuning_indices.size),
                        "training_seconds": round(elapsed, 3),
                        "artifact_path": str(artifact_path),
                    }
                )
                print(
                    f"fold={outer_fold} participant={test_participant} "
                    f"model={model_name} params={best_params} "
                    f"inner_score={search.best_score_:.6f} "
                    f"seconds={elapsed:.3f}"
                )
            except Exception as exc:
                elapsed = time.perf_counter() - started
                failures.append(
                    {
                        "outer_fold": outer_fold,
                        "test_participant": test_participant,
                        "model_name": model_name,
                        "error": f"{type(exc).__name__}: {exc}",
                        "training_seconds": round(elapsed, 3),
                    }
                )
                print(
                    f"FAILED fold={outer_fold} participant={test_participant} "
                    f"model={model_name} error={type(exc).__name__}: {exc}"
                )

    report = {
        "phase": "Phase 6",
        "purpose": "SVM implementation, inner participant-aware tuning, and outer LOPO training",
        "random_seed": args.random_seed,
        "outer_strategy": "LeaveOneParticipantOut",
        "outer_folds_requested": args.max_outer_folds,
        "outer_folds_completed": len(lopo),
        "inner_strategy": f"Participant GroupKFold with up to {args.inner_folds} folds",
        "inner_scoring": "balanced_accuracy",
        "tuning_packet_method": (
            f"Up to {args.tuning_packets_per_recording} evenly spaced packets per recording "
            f"and up to {args.participant_packet_limit} packets per participant"
        ),
        "outer_training": "All packet rows from outer training participants",
        "outer_fold_results": fold_results,
        "failures": failures,
        "feasibility": feasibility,
        "outer_results_warning": (
            "Outer-fold inner-tuning scores and artifacts are not final independent evaluation; "
            "Phase 7 will perform the independent holdout analysis."
        ),
    }

    json_path = output_dir / "svm_training.json"
    markdown_path = output_dir / "svm_training.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Phase 6: SVM Implementation and Parameter Selection",
        "",
        "## Scope",
        "",
        "This phase trains and tunes LinearSVC and Nyström-approximate RBF pipelines. It does not report final independent evaluation.",
        "",
        "## Computational feasibility",
        "",
        f"- Full packet matrix: {raw.shape[0]} rows.",
        f"- Raw float32 matrix: {raw.shape} / {raw_bytes} bytes.",
        f"- Statistical float32 matrix: {statistical.shape} / {stat_bytes} bytes.",
        "- Exact RBF `SVC` was not launched because kernel-cost and kernel-matrix requirements are excessive for 232,941 full packet rows.",
        "- LinearSVC was used for scalable linear training.",
        "- Nyström + LinearSVC was used as an approximate RBF method.",
        "",
        "## Validation protocol",
        "",
        "- Outer validation: 10-fold LOPO.",
        f"- Inner tuning: participant GroupKFold, up to {args.inner_folds} folds.",
        "- Inner scoring: balanced accuracy.",
        f"- Tuning subset: up to {args.tuning_packets_per_recording} evenly spaced packets per recording, capped at {args.participant_packet_limit} packets per participant.",
        "- Outer fit: all packet rows from outer training participants.",
        "- Scalers and transformations fit only on inner-tuning or outer-training partitions.",
        "",
        "## Models",
        "",
        "- LinearSVM on 104-value raw packet features.",
        "- LinearSVM on 16-value statistical packet features.",
        "- Nyström-approximate RBF on 16-value statistical packet features.",
        "",
        "## Fold results",
        "",
        "| Outer fold | Test participant | Model | Representation | Best parameters | Inner score | Tuning rows | Outer train rows | Seconds |",
        "|---:|---|---|---|---|---:|---:|---:|---:|",
    ]
    for result in fold_results:
        lines.append(
            f"| {result['outer_fold']} | {result['test_participant']} | "
            f"{result['model_name']} | {result['representation']} | "
            f"`{result['best_params']}` | {result['inner_cv_score']:.6f} | "
            f"{result['tuning_rows']} | {result['outer_train_rows']} | "
            f"{result['training_seconds']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Failures",
            "",
        ]
    )
    if failures:
        for failure in failures:
            lines.append(
                f"- Fold {failure['outer_fold']} / {failure['test_participant']} / "
                f"{failure['model_name']}: {failure['error']}"
            )
    else:
        lines.append("- None.")

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Exact RBF was not benchmarked on the full dataset.",
            "- Inner tuning uses deterministic packet sampling and is therefore an approximation of tuning on all packets.",
            "- Outer-fold results are implementation-training records, not final independent evaluation.",
            "- Participant packet groups and recording identities prevent train/test participant leakage.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("feasibility:", feasibility)
    print("outer_folds_completed:", len(lopo))
    print("model_runs:", len(fold_results))
    print("failures:", len(failures))
    print("json_report:", json_path)
    print("markdown_report:", markdown_path)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
