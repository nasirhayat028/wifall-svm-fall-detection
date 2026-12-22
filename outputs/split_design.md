# Phase 3: Binary Labels and Split Design

## Binary label mapping

| Activity | Binary label |
|---|---:|
| fall | 1 (positive) |
| Jump | 0 (negative) |
| sit | 0 (negative) |
| stand | 0 (negative) |
| walk | 0 (negative) |

## Recording and packet distributions

- Fall recordings: 464
- Non-fall recordings: 464
- Fall packet rows: 116636
- Non-fall packet rows: 116305

## Participant x activity recording counts

| Participant | Jump | fall | sit | stand | walk |
|---|---:|---:|---:|---:|---:|
| ID0 | 4 | 16 | 4 | 4 | 4 |
| ID1 | 4 | 16 | 4 | 4 | 4 |
| ID2 | 80 | 320 | 80 | 78 | 82 |
| ID3 | 4 | 16 | 4 | 4 | 4 |
| ID4 | 4 | 16 | 4 | 4 | 4 |
| ID5 | 4 | 16 | 4 | 4 | 4 |
| ID6 | 4 | 16 | 4 | 4 | 4 |
| ID7 | 4 | 16 | 4 | 4 | 4 |
| ID8 | 4 | 16 | 4 | 4 | 4 |
| ID9 | 4 | 16 | 4 | 4 | 4 |

## Participant x binary-class recording counts

| Participant | Fall | Non-fall |
|---|---:|---:|
| ID0 | 16 | 16 |
| ID1 | 16 | 16 |
| ID2 | 320 | 320 |
| ID3 | 16 | 16 |
| ID4 | 16 | 16 |
| ID5 | 16 | 16 |
| ID6 | 16 | 16 |
| ID7 | 16 | 16 |
| ID8 | 16 | 16 |
| ID9 | 16 | 16 |

Participants with missing binary classes:
- None.

## LOPO

- Fold count: 10

| Fold | Test participant(s) | Train R | Test R | Train fall/non-fall | Test fall/non-fall | Train both? | Test both? |
|---:|---|---:|---:|---|---|---|---|
| 1 | ID0 | 896 | 32 | 448/448 | 16/16 | True | True |
| 2 | ID1 | 896 | 32 | 448/448 | 16/16 | True | True |
| 3 | ID2 | 288 | 640 | 144/144 | 320/320 | True | True |
| 4 | ID3 | 896 | 32 | 448/448 | 16/16 | True | True |
| 5 | ID4 | 896 | 32 | 448/448 | 16/16 | True | True |
| 6 | ID5 | 896 | 32 | 448/448 | 16/16 | True | True |
| 7 | ID6 | 896 | 32 | 448/448 | 16/16 | True | True |
| 8 | ID7 | 896 | 32 | 448/448 | 16/16 | True | True |
| 9 | ID8 | 896 | 32 | 448/448 | 16/16 | True | True |
| 10 | ID9 | 896 | 32 | 448/448 | 16/16 | True | True |

## GroupKFold

- Fold count: 5

| Fold | Test participant(s) | Train R | Test R | Train fall/non-fall | Test fall/non-fall | Train both? | Test both? |
|---:|---|---:|---:|---|---|---|---|
| 1 | ID2 | 288 | 640 | 144/144 | 320/320 | True | True |
| 2 | ID0, ID5, ID9 | 832 | 96 | 416/416 | 48/48 | True | True |
| 3 | ID4, ID8 | 864 | 64 | 432/432 | 32/32 | True | True |
| 4 | ID3, ID7 | 864 | 64 | 432/432 | 32/32 | True | True |
| 5 | ID1, ID6 | 864 | 64 | 432/432 | 32/32 | True | True |

## StratifiedGroupKFold

- Fold count: 5

| Fold | Test participant(s) | Train R | Test R | Train fall/non-fall | Test fall/non-fall | Train both? | Test both? |
|---:|---|---:|---:|---|---|---|---|
| 1 | ID2, ID8 | 256 | 672 | 128/128 | 336/336 | True | True |
| 2 | ID5, ID9 | 864 | 64 | 432/432 | 32/32 | True | True |
| 3 | ID0, ID4 | 864 | 64 | 432/432 | 32/32 | True | True |
| 4 | ID3, ID7 | 864 | 64 | 432/432 | 32/32 | True | True |
| 5 | ID1, ID6 | 864 | 64 | 432/432 | 32/32 | True | True |

## Leakage validation

- Recording overlap in every fold: 0
- Participant overlap in every fold: 0
- Duplicate test recordings across folds: 0
- Every CSV recording remains indivisible.

## Recommendation

Use Leave-One-Participant-Out (LOPO). It provides 10 participant-held-out folds, has both classes in every training and test fold, and directly tests generalization to unseen participants.

Limitations: ID2 has 640 recordings (20 times the 32 recordings from each other participant), so the ID2 test fold is disproportionately large. The nine small-participant folds may also be statistically unstable.

A five-fold StratifiedGroupKFold can provide a useful supplementary comparison, but LOPO is the clearest primary protocol for this dataset.

No independent held-out participant split is finalized in this phase.
