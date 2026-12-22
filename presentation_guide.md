For the website demonstration, follow [the recording experiment guide](report/recording_experiment.md). The slides below describe the original packet study.

# Nasir Hayat | CS463 | Nigraan

**Key result for the viva**

The approximate RBF model correctly classified 594 of ID2’s 640 recordings. For each of the other nine participants, it predicted a single class across all 32 recordings. Each scored 50% balanced accuracy. Explain why equal participant weighting gives 54.28% while pooling all recordings gives 79.53%.

# Presentation Guide

## 1. Title slide

**Purpose:** Introduce the project title and academic context.

**Suggested speaking points:**
- This is an individual semester project based on the Nigraan FYP domain.
- The project independently implements binary fall detection using SVM.
- It uses recorded WiFi CSI only.

**Technical concepts:** CSI, FYP, binary classification.

**Likely question:** "What is the difference from Nigraan?"

**Answer:** Nigraan is the broader FYP background; this work implements and evaluates one individual SVM semester-project component. It does not reproduce or claim old FYP results.

## 2. Problem introduction

Explain that fall is positive class 1 and Jump/sit/stand/walk are negative class 0. State that the project does not include live deployment.

## 3. Motivation and objectives

Explain privacy-preserving monitoring and the individual implementation requirement. Avoid clinical claims.

## 4. WiFi CSI concept

Explain that CSI represents radio-channel measurements. State that the exact physical meaning of the 104 values is undocumented in the supplied workspace, so no I/Q, amplitude, or phase interpretation is assumed.

**Likely question:** "Are these amplitude values?"

**Answer:** Not proved by the supplied data. They are positional numeric CSI values without local documentation establishing their physical representation.

## 5. Dataset overview

Report 928 recordings and 232,941 packet rows. Explain the 464/464 fall/non-fall recording balance.

## 6. Dataset challenges

Highlight ID2: 640 recordings versus 32 in every other participant. Explain why pooled metrics and participant macro metrics are both necessary.

## 7. Methodology

Explain read-only loading, label validation, participant/recording preservation, feature extraction, scaling, and participant-aware evaluation.

## 8. LOPO

Explain that each participant is held out once. Inner GroupKFold tunes within the remaining participants. No test participant is used for tuning or fitting.

**Likely question:** "Why not random train/test splitting?"

**Answer:** Random packet splitting would mix packets from the same recordings and participants across train/test, producing leakage and overoptimistic results.

## 9. Feature extraction

Describe raw 104-value features and 16 statistical features. Mention the 50-packet window prototype but emphasize it was not used for Phase 6/7 results.

## 10. SVM implementations

Explain LinearSVC and Nyström + LinearSVC. State that exact RBF SVC was not run on the full 232,941-row dataset.

**Likely question:** "Why not exact RBF?"

**Answer:** The exact kernel method could require excessive kernel/memory and solver cost for the full packet matrix. The Nyström result is approximate.

## 11. Experimental setup

Mention seed 42, C/grid values, balanced accuracy, packet sampling for inner tuning, and full outer-training fits.

**Likely question:** "Did inner tuning use test participants?"

**Answer:** No. The outer held-out participant was excluded before inner tuning.

## 12-13. Pooled and recording model comparison

State packet-level and recording-level values separately.

Packet pooled balanced accuracy:
- Raw 0.503061
- Statistical 0.571889
- Approximate RBF 0.622726

Recording majority-vote balanced accuracy:
- Raw 0.529095
- Statistical 0.711207
- Approximate RBF 0.795259

Explain that recording majority voting was post-processing, not a retrained recording classifier.

## 14. Packet-level table

Use the table to distinguish accuracy, recall, specificity, F1, and false negatives.

**Likely question:** "Which model is best?"

**Answer:** Approximate RBF had stronger existing packet and recording metrics, but the difference must be interpreted with participant variability and the limitation that exact RBF was not tested.

## 15. Recording-level table

Explain majority vote: the most common packet prediction becomes the recording prediction. Mean decision score is descriptive only and not a retrained threshold.

## 16. Participant recall/specificity

Discuss extreme class-direction bias in several participants. No model was uniformly balanced across all held-out participants.

**Likely question:** "Why can one model have high recall but low specificity?"

**Answer:** It predicted fall for many packets, raising fall recall while also raising false alarms in non-fall packets.

## 17. Error analysis

Approximate RBF recording false negatives were 74 and false positives were 116. All recording false negatives were fall recordings. False positives occurred across Jump, sit, stand, and walk; the largest recorded count was stand.

**Likely question:** "Does packet FN 42,047 mean 42,047 missed falls?"

**Answer:** No. It means 42,047 packet rows in fall recordings were predicted non-fall. It is not an event count. Recording false negatives are 74 under majority-vote aggregation.

## 18. Limitations and conclusion

State no clinical or production validation. Mention participant count, ID2 imbalance, correlated packet rows, approximate RBF, no exact RBF, and 104 CSI interpretation uncertainty.

## 19. References

Briefly identify the related WiFall papers, SVM paper, scikit-learn, and Nyström reference. Dataset provenance and license require manual verification.

# Final Question Preparation

## Why use SVM?

The course required an individual ML algorithm, and SVM is appropriate for binary classification with a suitable margin-based decision boundary.

## Why StandardScaler?

Features have different scales. The scaler was fitted within training portions to avoid test influence.

## Why balanced accuracy?

It averages sensitivity and specificity, giving better information when class-direction performance is uneven.

## What is the difference between fall recall and accuracy?

Fall recall is the fraction of actual fall samples classified as fall. Accuracy includes both classes and can hide missed falls or false alarms.

## Can this detect falls live?

Not from this implementation. It uses previously recorded CSI and has no live acquisition or notification system.

## Is the approximate RBF a real RBF model?

It uses an approximate RBF feature map, then LinearSVC. It is not exact RBF SVC.

## Is majority voting final event detection?

No. It is a post-prediction aggregation demonstration, not a trained event-level model.
