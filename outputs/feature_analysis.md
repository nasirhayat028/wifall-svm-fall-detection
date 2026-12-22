# Phase 5: Feature Extraction and Feature Scaling

## Scope

Statistical and raw feature representations plus leakage-safe scaling helpers. No SVM training, tuning, feature selection, or model evaluation.

## Representation comparison

| Representation | Dimensions | Records | Information | Risk/cost |
|---|---:|---:|---|---|
| Raw flattened packet | 104 | 232941 | Preserves each packet vector | 24,225,864 values; high-dimensional |
| Packet statistical | 16 | 232941 | Distribution summaries | Loses subcarrier position; 3,727,056 values |
| 50-packet window statistical | 22 | 7940 | Window distribution and packet mean trajectory | Tail packets dropped; 174680 values |

## Packet statistical features

csi_mean, csi_std, csi_var, csi_min, csi_max, csi_range, csi_rms, csi_energy, csi_p05, csi_p25, csi_p50, csi_p75, csi_p95, csi_abs_mean, csi_skewness, csi_excess_kurtosis

Skewness and excess kurtosis use numerically stable population moments.

## Raw CSI representation

- 104 values per packet are preserved without I/Q, amplitude, or phase conversion.
- Feature names are positional (`csi_000`–`csi_103`) only.
- No claim of physical meaning is made.

## Window statistical features

window_mean, window_std, window_var, window_min, window_max, window_range, window_rms, window_energy, window_p05, window_p25, window_p50, window_p75, window_p95, window_abs_mean, window_skewness, window_excess_kurtosis, packet_mean_mean, packet_mean_std, packet_mean_min, packet_mean_max, packet_mean_range, packet_mean_abs_step

## Temporal features

- Timestamps were not converted into duration features because gaps are irregular.
- Sequence number is not used as a clock.
- Window packet-step summaries describe packet mean changes only.
- Windowing remains separate from timestamp-derived interpretation.

## Feature quality

- Packet feature shape: [232941, 16]
- Packet finite: True; NaNs: 0; infinities: 0
- Packet constant features: 0
- Packet duplicate feature names: 0
- Window feature shape: [7940, 22]
- Window finite: True; NaNs: 0; infinities: 0
- Window constant features: 0
- Window duplicate feature names: 0

## Leakage-safe scaling

- A scaler pipeline is provided only as a fit/transform utility.
- `fit_scaler(training_features)` fits StandardScaler using training samples only.
- `transform_features(fitted_pipeline, heldout_features)` never refits.
- Participant and recording identities are retained outside feature matrices.
- Synthetic tests verify that held-out values do not affect fitted means.

## Recommendation for Phase 6

Phase 6 should compare the raw 104-value packet representation and the 16-statistical-feature packet representation using identical LOPO folds. Window-level statistics should remain a supplementary comparison because they change the sample unit and discard tail packets.
