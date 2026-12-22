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
- Inner tuning: participant GroupKFold, up to 3 folds.
- Inner scoring: balanced accuracy.
- Tuning subset: up to 32 evenly spaced packets per recording, capped at 4096 packets per participant.
- Outer fit: all packet rows from outer training participants.
- Scalers and transformations fit only on inner-tuning or outer-training partitions.

## Models

- LinearSVM on 104-value raw packet features.
- LinearSVM on 16-value statistical packet features.
- Nyström-approximate RBF on 16-value statistical packet features.

## Fold results

| Outer fold | Test participant | Model | Representation | Best parameters | Inner score | Tuning rows | Outer train rows | Seconds |
|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | ID0 | linear_raw | raw_csi | `{'estimator__C': 1.0}` | 0.498128 | 12288 | 225248 | 19.709 |
| 1 | ID0 | linear_statistical | statistical_csi | `{'estimator__C': 1.0}` | 0.578486 | 12288 | 225248 | 2.181 |
| 1 | ID0 | approx_rbf_statistical | statistical_csi | `{'estimator__C': 0.1, 'nystroem__gamma': 0.1}` | 0.602980 | 12288 | 225248 | 12.196 |
| 2 | ID1 | linear_raw | raw_csi | `{'estimator__C': 1.0}` | 0.503740 | 12288 | 224601 | 17.550 |
| 2 | ID1 | linear_statistical | statistical_csi | `{'estimator__C': 1.0}` | 0.535593 | 12288 | 224601 | 2.350 |
| 2 | ID1 | approx_rbf_statistical | statistical_csi | `{'estimator__C': 0.1, 'nystroem__gamma': 0.1}` | 0.569181 | 12288 | 224601 | 11.623 |
| 3 | ID2 | linear_raw | raw_csi | `{'estimator__C': 0.1}` | 0.505100 | 9216 | 73044 | 8.812 |
| 3 | ID2 | linear_statistical | statistical_csi | `{'estimator__C': 0.1}` | 0.539171 | 9216 | 73044 | 0.836 |
| 3 | ID2 | approx_rbf_statistical | statistical_csi | `{'estimator__C': 0.1, 'nystroem__gamma': 0.1}` | 0.546007 | 9216 | 73044 | 4.809 |
| 4 | ID3 | linear_raw | raw_csi | `{'estimator__C': 0.1}` | 0.501463 | 12288 | 225047 | 16.557 |
| 4 | ID3 | linear_statistical | statistical_csi | `{'estimator__C': 1.0}` | 0.509783 | 12288 | 225047 | 2.141 |
| 4 | ID3 | approx_rbf_statistical | statistical_csi | `{'estimator__C': 0.1, 'nystroem__gamma': 0.1}` | 0.557652 | 12288 | 225047 | 12.367 |
| 5 | ID4 | linear_raw | raw_csi | `{'estimator__C': 0.01}` | 0.504233 | 12288 | 224855 | 15.196 |
| 5 | ID4 | linear_statistical | statistical_csi | `{'estimator__C': 1.0}` | 0.517288 | 12288 | 224855 | 2.001 |
| 5 | ID4 | approx_rbf_statistical | statistical_csi | `{'estimator__C': 0.1, 'nystroem__gamma': 0.1}` | 0.573592 | 12288 | 224855 | 10.563 |
| 6 | ID5 | linear_raw | raw_csi | `{'estimator__C': 1.0}` | 0.512950 | 12288 | 224465 | 16.619 |
| 6 | ID5 | linear_statistical | statistical_csi | `{'estimator__C': 1.0}` | 0.538053 | 12288 | 224465 | 1.985 |
| 6 | ID5 | approx_rbf_statistical | statistical_csi | `{'estimator__C': 0.01, 'nystroem__gamma': 0.1}` | 0.568349 | 12288 | 224465 | 9.252 |
| 7 | ID6 | linear_raw | raw_csi | `{'estimator__C': 1.0}` | 0.496452 | 12288 | 224987 | 16.491 |
| 7 | ID6 | linear_statistical | statistical_csi | `{'estimator__C': 0.1}` | 0.543298 | 12288 | 224987 | 2.185 |
| 7 | ID6 | approx_rbf_statistical | statistical_csi | `{'estimator__C': 0.1, 'nystroem__gamma': 0.1}` | 0.572239 | 12288 | 224987 | 12.220 |
| 8 | ID7 | linear_raw | raw_csi | `{'estimator__C': 1.0}` | 0.510458 | 12288 | 224661 | 16.863 |
| 8 | ID7 | linear_statistical | statistical_csi | `{'estimator__C': 1.0}` | 0.539187 | 12288 | 224661 | 2.174 |
| 8 | ID7 | approx_rbf_statistical | statistical_csi | `{'estimator__C': 1.0, 'nystroem__gamma': 0.1}` | 0.564446 | 12288 | 224661 | 13.645 |
| 9 | ID8 | linear_raw | raw_csi | `{'estimator__C': 1.0}` | 0.502018 | 12288 | 224867 | 17.273 |
| 9 | ID8 | linear_statistical | statistical_csi | `{'estimator__C': 1.0}` | 0.542425 | 12288 | 224867 | 2.019 |
| 9 | ID8 | approx_rbf_statistical | statistical_csi | `{'estimator__C': 0.01, 'nystroem__gamma': 0.01}` | 0.563807 | 12288 | 224867 | 7.629 |
| 10 | ID9 | linear_raw | raw_csi | `{'estimator__C': 1.0}` | 0.507550 | 12288 | 224694 | 17.811 |
| 10 | ID9 | linear_statistical | statistical_csi | `{'estimator__C': 1.0}` | 0.532225 | 12288 | 224694 | 2.153 |
| 10 | ID9 | approx_rbf_statistical | statistical_csi | `{'estimator__C': 1.0, 'nystroem__gamma': 0.1}` | 0.563689 | 12288 | 224694 | 13.523 |

## Failures

- None.

## Limitations

- Exact RBF was not benchmarked on the full dataset.
- Inner tuning uses deterministic packet sampling and is therefore an approximation of tuning on all packets.
- Outer-fold results are implementation-training records, not final independent evaluation.
- Participant packet groups and recording identities prevent train/test participant leakage.
