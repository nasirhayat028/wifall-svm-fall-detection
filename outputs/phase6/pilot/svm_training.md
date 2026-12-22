# Phase 6: SVM Implementation and Parameter Selection

## Scope

This phase trains and tunes LinearSVC and Nyström-approximate RBF pipelines. It does not report final independent evaluation.

## Computational feasibility

- Full packet matrix: 232941 rows.
- Raw float32 matrix: (232941, 104) / 96903456 bytes.
- Statistical float32 matrix: (232941, 16) / 14908224 bytes.
- Exact RBF `SVC` was not launched because kernel-cost and kernel-matrix requirements are excessive for 232,941 full packet rows.
- LinearSVC was used for scalable linear training.
- Nyström + LinearSVC was used as an approximate RBF method.

## Validation protocol

- Outer validation: 10-fold LOPO.
- Inner tuning: participant GroupKFold, up to 2 folds.
- Inner scoring: balanced accuracy.
- Tuning subset: up to 16 evenly spaced packets per recording, capped at 1024 packets per participant.
- Outer fit: all packet rows from outer training participants.
- Scalers and transformations fit only on inner-tuning or outer-training partitions.

## Models

- LinearSVM on 104-value raw packet features.
- LinearSVM on 16-value statistical packet features.
- Nyström-approximate RBF on 16-value statistical packet features.

## Fold results

| Outer fold | Test participant | Model | Representation | Best parameters | Inner score | Tuning rows | Outer train rows | Seconds |
|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | ID0 | linear_raw | raw_csi | `{'estimator__C': 0.01}` | 0.499239 | 5120 | 225248 | 14.661 |
| 1 | ID0 | linear_statistical | statistical_csi | `{'estimator__C': 1.0}` | 0.529516 | 5120 | 225248 | 2.823 |
| 1 | ID0 | approx_rbf_statistical | statistical_csi | `{'estimator__C': 1.0, 'nystroem__gamma': 0.01}` | 0.525853 | 5120 | 225248 | 6.367 |

## Failures

- None.

## Limitations

- Exact RBF was not benchmarked on the full dataset.
- Inner tuning uses deterministic packet sampling and is therefore an approximation of tuning on all packets.
- Outer-fold results are implementation-training records, not final independent evaluation.
- Participant packet groups and recording identities prevent train/test participant leakage.
