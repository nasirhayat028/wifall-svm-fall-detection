# Phase 8: Visualization and Error Analysis

## Scope

No models or Phase 7 predictions were retrained, retuned, or threshold-adjusted.

## Aggregate error summary

| Model | Packet FN | Packet FP | Recording FN | Recording FP |
|---|---:|---:|---:|---:|
| linear_raw | 57795 | 57962 | 222 | 215 |
| linear_statistical | 42691 | 57013 | 95 | 173 |
| approx_rbf_statistical | 42047 | 45830 | 74 | 116 |

## Participant errors

### linear_raw

- Top packet-error participant: ID2
- Top recording-error participant: ID2
- Recording false-negative activities: {'fall': 222}
- Recording false-positive activities: {'walk': 59, 'sit': 53, 'Jump': 52, 'stand': 51}

### linear_statistical

- Top packet-error participant: ID2
- Top recording-error participant: ID2
- Recording false-negative activities: {'fall': 95}
- Recording false-positive activities: {'stand': 61, 'walk': 48, 'Jump': 35, 'sit': 29}

### approx_rbf_statistical

- Top packet-error participant: ID2
- Top recording-error participant: ID2
- Recording false-negative activities: {'fall': 74}
- Recording false-positive activities: {'stand': 53, 'Jump': 23, 'sit': 20, 'walk': 20}

## Majority-voting comparison

| Model | Packet accuracy | Recording accuracy | Change |
|---|---:|---:|---:|
| linear_raw | 0.503063 | 0.529095 | +0.026032 |
| linear_statistical | 0.571977 | 0.711207 | +0.139229 |
| approx_rbf_statistical | 0.622750 | 0.795259 | +0.172509 |

## Scientific interpretation

- The raw LinearSVC remains near chance packet-level performance; this is consistent with 104 raw values offering weakly separable or participant-sensitive linear structure, but the data alone does not establish a causal reason.
- Statistical features show a modest packet-level improvement and much larger recording-level majority-vote improvement; distribution summaries may reduce within-recording noise.
- The approximate RBF has the strongest reported recording accuracy and recall in these existing predictions, but it remains a 100-component approximation and not an exact RBF SVC.
- Packet and recording metrics differ substantially because one recording can contribute many correlated packets.
- Macro and pooled metrics differ because ID2 contributes disproportionately many packets and recordings.
- Recording majority voting was not trained or tuned; its improvement should not be interpreted as an optimized event detector.
- False-negative and false-positive lists should be interpreted with the participant-held-out protocol; some participants show extreme class-direction bias.

## Limitations

- Recording activity is inferred only from existing folder structure.
- Participant-level recording tables may be sparse for participants with 32 recordings.
- The data does not contain enough evidence to claim why a feature representation is physically or causally better.
- Curves use raw LinearSVC decision scores as ranking scores, not calibrated probabilities.
- No bootstrap or confidence intervals are reported because packet rows are correlated within recordings.
