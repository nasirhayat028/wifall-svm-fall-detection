# WiFi CSI-Based Human Fall Detection Using Support Vector Machine (SVM)

**Nasir Hayat | CS463 Individual Semester Project Report**  
**Course:** Machine Learning and Expert Systems - CS463 / BS CS (Open/Self)  
**Semester:** Fall 2026  
**Project domain:** Nigraan FYP  
**Algorithm:** Support Vector Machine (SVM)

---

## Abstract

This project independently implements and evaluates binary Support Vector Machine (SVM) fall detection using recorded WiFi Channel State Information (CSI). The implementation addresses a narrower task than the Nigraan FYP domain: fall is the positive class, while Jump, sit, stand, and walk are the negative class. The workspace contains 928 CSV recordings and 232,941 packet rows from 10 participants.

The Phase 2 loader validated the complete dataset. Every CSI packet contained a 104-value numeric vector and no missing, malformed, non-numeric, infinite, or folder-versus-`taget` label mismatches were found. The 104 values had no accompanying I/Q, amplitude, phase, or subcarrier interpretation documentation. Consequently, the implementation preserved the values as positional numeric data.

The validation protocol was Leave-One-Participant-Out (LOPO), with 10 outer folds and participant-aware inner `GroupKFold` tuning. Three Phase 6 models were trained:

1. LinearSVC using all 104 raw positional CSI values.
2. LinearSVC using 16 statistical features derived from each packet.
3. A Nyström-approximate RBF representation with 100 components followed by LinearSVC, using 16 statistical features.

The exact RBF `SVC` was not launched on the 232,941-row packet matrix because of kernel-cost and memory concerns. The approximate RBF is therefore not an exact RBF-SVC implementation.

Independent Phase 7 packet-level pooled metrics gave balanced accuracy values of 0.503061 for raw LinearSVC, 0.571889 for statistical LinearSVC, and 0.622726 for approximate RBF. The corresponding false-negative counts were 57,795, 42,691, and 42,047. At recording level, majority voting produced pooled balanced accuracy values of 0.529095, 0.711207, and 0.795259. The approximate RBF produced 74 recording-level false negatives.

These packet-level and recording-level results are exploratory evidence, not production or clinical validation. Packet rows are correlated within recordings, and participant LOPO is limited to 10 participants.

---

## 1. Introduction

Human falls can cause serious injury, especially for older adults. Privacy-preserving sensing is attractive because WiFi CSI can describe changes in radio propagation without a camera's visual record. The Nigraan FYP is the broader problem domain for this project. This individual semester project implements and evaluates a different, narrowly defined algorithmic component: binary SVM classification of recorded CSI packets and recordings.

The project used only recorded data. It does not implement live CSI collection, ESP32 integration, emergency notification, or deployment.

### Individual contribution

Nigraan provides the fall detection problem. This project compares two representations of the same WiFi packets, tests the effect of a nonlinear kernel approximation and measures errors on unseen participants. The implementation uses scikit-learn estimators. The project code handles label mapping, feature extraction, participant splits, model selection, voting and error analysis.

## 2. Problem Statement and Objectives

### 2.1 Problem Statement

Given a recorded WiFi CSI packet or recording, classify it into:

- Fall: positive class, label 1.
- Non-fall: Jump, sit, stand, or walk, negative class, label 0.

### 2.2 Objectives

The course objectives were:

- implement an individual machine-learning algorithm based on the FYP topic;
- use a suitable dataset;
- test and evaluate the implementation; and
- submit individual report, source code, results, and presentation artifacts.

The technical objectives were:

- validate the WiFall file structure;
- preserve participant and recording identity;
- create binary labels and participant-aware splits;
- compare raw and statistical packet representations;
- compare LinearSVC and an approximate-RBF design;
- report participant, packet, and recording metrics; and
- identify missed falls and false alarms.

## 3. Background and Related Concepts

### 3.1 Channel State Information

WiFi CSI describes channel properties sampled over subcarriers. The supplied CSV format provides a 104-element `data` field for every packet. No source documentation in the workspace explains whether these 104 values are I/Q components, amplitudes, phases, or another flattened representation. The project therefore describes them only as positional numeric CSI values.

The original work associated with the name WiFall used wireless measurements for device-free fall detection [1,2]. This semester implementation does not claim equivalence with the original authors' experiments or reproduce their reported results.

### 3.2 Support Vector Machines

A linear SVM constructs a separating hyperplane in feature space by maximizing margin. LinearSVC is a scalable linear-SVM implementation suitable for this dataset's size [3]. Kernel SVM can represent nonlinear boundaries; the RBF kernel is a common nonlinear choice [4].

The approximate RBF implementation used Nyström feature approximation followed by LinearSVC. Nyström approximates a kernel feature space using sampled landmarks [5]. It can reduce exact-kernel matrix costs, but the approximation changes the model and does not reproduce exact RBF `SVC` results.

### 3.3 Participant-aware evaluation

A packet or window from the same recording must not occur in both training and testing. A participant-level split also prevents packets from the same participant from appearing on both sides of a fold.

LOPO holds out one participant for each outer fold. This design tests participant generalization but gives a highly variable sample for each small participant.

## 4. Dataset Description

### 4.1 Directory and recording structure

The dataset is organized by participant, activity, and CSV recording:

```text
WiFall/<participant>/<activity>/<recording>.csv
```

It contains 10 participant folders: ID0 through ID9. The activity folders are `Jump`, `fall`, `sit`, `stand`, and `walk`.

### 4.2 Counts

| Measure | Fall | Non-fall | Total |
|---|---:|---:|---:|
| Recordings | 464 | 464 | 928 |
| Packet rows | 116,636 | 116,305 | 232,941 |

### 4.3 Participant distribution

| Participant | Jump | Fall | Sit | Stand | Walk | Fall recordings | Non-fall recordings |
|---|---:|---:|---:|---:|---:|---:|---:|
| ID0 | 4 | 16 | 4 | 4 | 4 | 16 | 16 |
| ID1 | 4 | 16 | 4 | 4 | 4 | 16 | 16 |
| ID2 | 80 | 320 | 80 | 78 | 82 | 320 | 320 |
| ID3 | 4 | 16 | 4 | 4 | 4 | 16 | 16 |
| ID4 | 4 | 16 | 4 | 4 | 4 | 16 | 16 |
| ID5 | 4 | 16 | 4 | 4 | 4 | 16 | 16 |
| ID6 | 4 | 16 | 4 | 4 | 4 | 16 | 16 |
| ID7 | 4 | 16 | 4 | 4 | 4 | 16 | 16 |
| ID8 | 4 | 16 | 4 | 4 | 4 | 16 | 16 |
| ID9 | 4 | 16 | 4 | 4 | 4 | 16 | 16 |

ID2 contributes 640 recordings, or 68.97 percent of the 928 recordings. It also contributes 159,897 packets, or 68.64 percent of 232,941 packets. This concentration is a major reason for reporting both participant macro metrics and pooled metrics.

### 4.4 CSI and metadata validation

Every packet row contained 28 CSV columns and no missing values in the schema inspection. The `taget` column existed in every file. Folder labels matched `taget` values in all recordings.

The recording packet count ranged from 184 to 285, with median 252. The median timestamp gap was 12 ms; 95th and 99th percentile gaps were 22 and 31 ms. Sequence increments were almost entirely +1, and no negative timestamp gaps or invalid first-word packets were found.

The CSI numeric range was -44 to 42, mean -0.497, and standard deviation 11.109. Absolute-value percentiles were 8.0, 21.0, and 26.0 at 50th, 95th, and 99th percentiles.

### 4.5 Dataset provenance and licensing gap

The workspace contains the CSV data but no README or license file for the dataset itself. Public metadata identifies the related WiFall conference and journal work [1,2], and Chunmei Han's 2013 HKUST M.Phil. thesis is also related [6]. These sources have not established that the exact CSV files in this workspace came from one public distribution or specify the license of those exact files. Dataset licensing and redistribution rights remain manual verification gaps.

## 5. Methodology

### 5.1 Binary label preparation

The binary mapping was:

| Activity | Binary label |
|---|---:|
| Fall | 1 |
| Jump | 0 |
| Sit | 0 |
| Stand | 0 |
| Walk | 0 |

### 5.2 Validation protocol

LOPO was the primary validation method. It used 10 outer folds. In each fold, all recordings and packet rows for the held-out participant were test data. The remaining nine participants were training data.

Participant-aware `GroupKFold` inner tuning was used within each outer training partition. The inner scoring metric was balanced accuracy. The outer held-out participant was not used for tuning.

No random packet-level train/test split was used. Recording IDs and participant IDs were retained through feature extraction and evaluation.

### 5.3 CSI preprocessing and windowing

No CSI filtering, normalization, missing-value imputation, I/Q conversion, amplitude conversion, phase conversion, or automatic outlier removal was applied.

A 50-packet/25-packet sliding window prototype was implemented. It generated 7,940 windows. Each window preserved participant and recording identity and did not cross recording boundaries. Because this report's trained models use packet-level rows, windowing was not used for the Phase 6 and Phase 7 results.

### 5.4 Feature representations

#### Raw packet representation

The raw representation contained the original 104 numeric values, feature names `csi_000` through `csi_103`, and no physical interpretation.

#### Statistical packet representation

The statistical representation contained 16 features:

- mean;
- standard deviation;
- variance;
- minimum;
- maximum;
- range;
- RMS;
- energy;
- 5th, 25th, 50th, 75th, and 95th percentiles;
- absolute mean;
- skewness; and
- excess kurtosis.

The statistical matrix had 232,941 rows and 16 columns. It had no NaN values, infinite values, constant columns, or duplicate feature names.

Skewness and excess kurtosis were computed as numerical population moments. The window representation was also implemented for analysis, but it was not a trained Phase 6 representation.

### 5.5 Scaling

`StandardScaler` was placed in a scikit-learn pipeline [7]. For every tuning fold, the scaler was fit on inner-training samples only. For every outer fold, outer-training samples fitted the scaler and the held-out participant was only transformed.

## 6. System Implementation

The implementation was organized into reusable modules:

- `dataset.py`: recording discovery and read-only loading.
- `splits.py`: binary labels and LOPO, GroupKFold, and StratifiedGroupKFold design.
- `preprocessing.py`: raw packet validation and window prototype.
- `features.py`: raw and statistical features plus the scaler pipeline.
- `svm_training.py`: LOPO training and inner tuning.
- `evaluation.py`: binary, participant, pooled, and recording metrics.

Model artifacts and scripts were organized under `outputs/phase6/`, `outputs/phase7/`, `scripts/`, and `tests/`.

## 7. Experimental Setup

### 7.1 Computational assessment

The raw float32 matrix was 232,941 by 104, requiring 96,903,456 bytes. The statistical float32 matrix was 232,941 by 16, requiring 14,908,224 bytes.

An exact RBF `SVC` was not launched because a full kernel method's kernel construction and solver cost was excessive for 232,941 packet rows in this environment. This was a feasibility decision, not an experimental result.

### 7.2 Models

The three compared models were:

| Model | Representation | Estimator |
|---|---|---|
| Raw LinearSVC | 104 positional packet values | Scaled LinearSVC |
| Statistical LinearSVC | 16 statistical packet features | Scaled LinearSVC |
| Approximate RBF | 16 statistical packet features | 100-component Nyström RBF + LinearSVC |

All pipelines used `class_weight="balanced"`, random seed 42, and `LinearSVC(max_iter=5000)`. The linear C grid was 0.01, 0.1, and 1.0. The approximate-RBF grid covered C 0.01, 0.1, and 1.0 and Nyström gamma 0.001, 0.01, and 0.1.

Inner tuning sampled at most 32 evenly spaced packets per recording and 4096 packets per participant. The outer models were then fitted on all packet rows from outer-training participants.

### 7.3 Phase 6 runtime

Phase 6 completed 30 model-fold jobs across 10 outer participants with no failures. The logged training-runtime sum was 290.733 seconds. The Nyström component count used by the full run was 100.

## 8. Results and Evaluation

### 8.1 Packet-level pooled metrics

| Model | Accuracy | Balanced accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | False negatives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw LinearSVC | 0.503063 | 0.503061 | 0.503763 | 0.504484 | 0.501638 | 0.504123 | 0.504012 | 57,795 |
| Statistical LinearSVC | 0.571977 | 0.571889 | 0.564647 | 0.633981 | 0.509798 | 0.597308 | 0.585284 | 42,691 |
| Approximate RBF | 0.622750 | 0.622726 | 0.619412 | 0.639502 | 0.605950 | 0.629297 | 0.630728 | 42,047 |

Fall was positive class 1. False negatives were fall packets predicted as non-fall.

### 8.2 Participant macro packet metrics

| Model | Macro accuracy | Macro balanced accuracy | Macro precision | Macro recall | Macro specificity | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Raw LinearSVC | 0.501888 | 0.501906 | 0.503495 | 0.501824 | 0.501988 | 0.502612 |
| Statistical LinearSVC | 0.516017 | 0.517265 | 0.505013 | 0.606451 | 0.428079 | 0.480810 |
| Approximate RBF | 0.531790 | 0.533450 | 0.513606 | 0.557818 | 0.509082 | 0.439477 |

The macro averages give each participant equal weight and differ from the pooled values because ID2 contributes most of the packet and recording volume.

### 8.3 Packet-level participant balanced accuracy and fall recall

| Participant | Raw Linear BAcc | Raw recall | Statistical Linear BAcc | Statistical recall | Approximate RBF BAcc | Approximate RBF recall |
|---|---:|---:|---:|---:|---:|---:|
| ID0 | 0.508604 | 0.495093 | 0.477472 | 0.042355 | 0.497977 | 0.028667 |
| ID1 | 0.496147 | 0.494551 | 0.501620 | 0.959070 | 0.517608 | 0.906031 |
| ID2 | 0.503742 | 0.505932 | 0.601875 | 0.648173 | 0.671339 | 0.682852 |
| ID3 | 0.503518 | 0.510660 | 0.549693 | 0.968919 | 0.565953 | 0.942204 |
| ID4 | 0.501807 | 0.497692 | 0.553889 | 0.197474 | 0.501617 | 0.055137 |
| ID5 | 0.495381 | 0.491702 | 0.483968 | 0.086771 | 0.492342 | 0.044571 |
| ID6 | 0.504140 | 0.496658 | 0.481850 | 0.258975 | 0.488705 | 0.084179 |
| ID7 | 0.502173 | 0.504468 | 0.508950 | 0.956049 | 0.539885 | 0.915962 |
| ID8 | 0.506503 | 0.515375 | 0.505948 | 0.969742 | 0.505786 | 0.975154 |
| ID9 | 0.497046 | 0.506114 | 0.507383 | 0.976984 | 0.553284 | 0.943419 |

Participant results show strong class-direction imbalance for several statistical and approximate-RBF models. For example, statistical LinearSVC produced very high fall recall for ID1, ID3, ID7, ID8, and ID9 but low specificity. Conversely, ID0 and ID5 had low fall recall and high specificity. This indicates that the models were not uniformly generalizing across participants.

### 8.4 Recording-level majority-vote metrics

The recording-level method assigned the most frequent packet prediction to each recording. It was untrained post-processing.

| Model | Recording accuracy | Recording balanced accuracy | Recording precision | Recording recall | Recording specificity | Recording F1 | Recording false negatives |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw LinearSVC | 0.529095 | 0.529095 | 0.529540 | 0.521552 | 0.536638 | 0.525516 | 222 |
| Statistical LinearSVC | 0.711207 | 0.711207 | 0.680812 | 0.795259 | 0.627155 | 0.733598 | 95 |
| Approximate RBF | 0.795259 | 0.795259 | 0.770751 | 0.840517 | 0.750000 | 0.804124 | 74 |

The recording-level majority-vote accuracies should not be interpreted as results of a recording-trained classifier. They also should not be compared directly with packet-level accuracy without acknowledging the difference in sample unit.

### 8.5 Confusion matrices

The Phase 7 and Phase 8 figure set contains packet and recording confusion matrices for all three models. Exact rows and columns were:

- Raw packet: TN 58,343; FP 57,962; FN 57,795; TP 58,841.
- Statistical packet: TN 59,292; FP 57,013; FN 42,691; TP 73,945.
- Approximate-RBF packet: TN 70,475; FP 45,830; FN 42,047; TP 74,589.

Packet false negatives remain particularly important because missed fall packets directly determine recording-level missed fall events.

## 9. Discussion and Error Analysis

### 9.1 Raw versus statistical representations

Raw LinearSVC performed near chance on packet-level pooled data. The raw 104 values did not provide a clear linear participant-held-out pattern at the packet unit. This result does not prove that the raw data contain no useful information; it only establishes that this linear model and feature representation did not generalize strongly under this protocol.

The statistical representation improved packet pooled balanced accuracy and reduced packet false negatives. It compresses each 104-value vector into distribution summaries and removes subcarrier positional detail. The result cannot establish a physical CSI cause.

### 9.2 Approximate RBF

The approximate RBF had the strongest pooled packet balanced accuracy, ROC-AUC, and recording balanced accuracy among the three implementations. However, it was not exact RBF SVC: Nyström approximation used 100 components and LinearSVC on the transformed features. It may improve nonlinear or cross-participant behavior, but the 10-participant sample prevents broader claims.

### 9.3 Pooled versus macro metrics

Pooled metrics weight every packet or recording equally. Packet pooled metrics strongly include ID2 because ID2 contributes 68.64 percent of packets. Macro averages give each participant one equal row. The approximate-RBF macro packet balanced accuracy was 0.533450, while pooled packet balanced accuracy was 0.622726.

Recording macro balanced accuracy values were 0.519062 for raw LinearSVC, 0.539531 for statistical LinearSVC, and 0.542812 for approximate RBF.

For approximate RBF, ID2 supplied 640 of 928 recordings and had 594 correct classifications (92.81%). For ID0, ID4, ID5 and ID6, the classifier labelled every recording as non-fall. For ID1, ID3, ID7, ID8 and ID9, it labelled every recording as a fall. Each of those nine participants therefore scored 50% balanced accuracy. A pooled result of 79.53% substantially overstates how consistently the model worked across people.

### 9.4 Majority-vote effect

Majority voting changed packet to recording accuracy by:

- raw LinearSVC: +0.026032;
- statistical LinearSVC: +0.139229;
- approximate RBF: +0.172509.

Majority voting may smooth correlated packet errors, but it can also produce a false fall or false non-fall from packet-classification imbalance. It was not trained or calibrated.

### 9.5 False-positive and false-negative activity distribution

Recording false-negative events were all fall recordings. Recording false-positive distributions were:

| Model | Jump | Sit | Stand | Walk |
|---|---:|---:|---:|---:|
| Raw LinearSVC | 52 | 53 | 51 | 59 |
| Statistical LinearSVC | 35 | 29 | 61 | 48 |
| Approximate RBF | 23 | 20 | 53 | 20 |

The approximate RBF was especially prone to false alarms on stand recordings. No result establishes that one activity physically causes the predictions. The counts come only from folder labels and majority-vote outcomes.

## 10. Limitations

1. The 104 CSI values are numerically validated but physically undocumented in the supplied workspace.
2. The dataset includes only 10 participants, with ID2 representing 640 recordings.
3. LOPO estimates participant generalization but cannot establish generalization to a broader population.
4. Packet rows within a recording are correlated; reporting them as independent samples can exaggerate apparent sample size.
5. Recording majority voting is not an independently trained event classifier.
6. Exact RBF `SVC` was not tested on the full packet matrix.
7. Nyström approximation was restricted to statistical features and 100 components.
8. Inner tuning used a bounded packet sample, not every packet.
9. Phase 6 outer training used held-out participant-free training, but Phase 7 did not include a separate completely held-out test participant set.
10. Decision scores from LinearSVC are not calibrated probabilities.
11. No confidence intervals or clinical endpoints were calculated.
12. No live CSI or real-time deployment was evaluated.
13. The dataset's exact origin and redistribution license require manual verification.

## 11. Conclusion and Future Work

This project implemented the complete data-loading, binary-label, participant-aware split-design, feature, SVM-training, independent LOPO evaluation, and visualization stages for a binary fall-detection problem.

The approximate RBF pipeline was strongest in the existing packet and recording results, while raw LinearSVC was close to chance packet-level performance. However, participant-level variability and ID2 imbalance prevent claiming robust generalization or real-world superiority.

Future work should first verify CSI representation and dataset provenance. It should then test exact RBF on a justified reduced or windowed sample, improve recording-level modeling, use non-overlapping windows with recording/participant groups, and examine participant-independent test splits. Calibrated probabilities and confidence intervals should be added before discussing deployment.

## 12. References

[1] Y. Wang, K. Wu, and L. M. Ni, "WiFall: Device-Free Fall Detection by Wireless Networks," *IEEE Transactions on Mobile Computing*, vol. 16, no. 2, pp. 581-594, 2017. DOI: 10.1109/TMC.2016.2557792.

[2] C. Han, K. Wu, Y. Wang, and L. M. Ni, "WiFall: Device-free fall detection by wireless networks," IEEE INFOCOM 2014, pp. 271-279, 2014. DOI: 10.1109/INFOCOM.2014.6847948.

[3] C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273-297, 1995. DOI: 10.1007/BF00994018.

[4] Scikit-learn developers, "Support vector machines," scikit-learn documentation, https://scikit-learn.org/stable/modules/svm.html. Accessed: 22 December 2026.

[5] C. Williams and M. Seeger, "Using the Nyström method to speed up kernel machines," Advances in Neural Information Processing Systems 13, 2001, pp. 682-688.

[6] C. Han, "WiFall: Device-free fall detection by wireless networks," M.Phil. thesis, Hong Kong University of Science and Technology, 2013. DOI: 10.14711/thesis-b1255219.

[7] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011. https://jmlr.org/papers/v12/pedregosa11a.html.

[8] Course project brief, "Machine Learning & Expert Systems - CS463," `Semester Project.pdf`, provided in the workspace.

## Appendix A: Reproducibility

The project environment can be created with:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
```

The main Phase 1–8 commands are:

```bash
.venv/bin/python -m scripts.inspect_dataset
.venv/bin/python -m scripts.design_splits
.venv/bin/python -m scripts.analyze_preprocessing
.venv/bin/python -m scripts.analyze_features
.venv/bin/python -m scripts.train_svm_phase6
.venv/bin/python -m scripts.evaluate_models
.venv/bin/python -m scripts.visualize_results
.venv/bin/python -m scripts.analyze_errors
.venv/bin/python -m pytest
```

No raw `WiFall/` file should be modified.

## Appendix B: Remaining Factual and Citation Gaps

- The exact public source, license, and provenance of the CSV files in this workspace have not been verified from a local manifest.
- The physical meaning and subcarrier arrangement of the 104 `data` values are undocumented.
- The original FYP/Nigraan report or source code was not supplied, so no old FYP metrics or implementation details are included.
