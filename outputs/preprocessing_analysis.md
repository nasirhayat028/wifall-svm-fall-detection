# Phase 4: CSI Preprocessing and Windowing

## Scope

Read-only CSI diagnostics and a configurable windowing prototype. No final ML features, scaling, training, tuning, or evaluation are performed.

## Recording and packet characteristics

- Recording packet median: 252.0
- Recording packet minimum: 184
- Recording packet maximum: 285
- Median timestamp gap: 12.0 ms
- 95th percentile timestamp gap: 22.0 ms
- 99th percentile timestamp gap: 31.0 ms
- Timestamp parse failures: 0
- Recordings with negative timestamp gaps: 0
- Sequence differences: {'1.0': 232013}

## Packet metadata

- RSSI minimum/median/maximum: -84/-29.0/-25
- Noise-floor minimum/median/maximum: -99/-99.0/-97
- Invalid first-word packets: 0
- `sig_len` values: {'37': 232904, '82': 37}

## CSI numerical characteristics

- Minimum/median/maximum: -44.0/0.0/42.0
- Mean/std: -0.497/11.109
- Absolute value 50th/95th/99th percentile: 8.0/21.0/26.0

### Representation finding

The 104 values are stored without documentation linking them to I/Q components, amplitude, or phase. The alternating pattern in values is consistent with flattened complex CSI, but it is not definitive.

The 104-value vector width, alternating real-looking numerical pairs, and `len=104` are suggestive of flattened complex components, but there is no source documentation to distinguish I/Q arrangement or confirm whether values are already amplitude/phase.

## Packet-level versus window-level approaches

| Approach | Advantages | Risks |
|---|---|---|
| Packet-level | Uses all 232,941 rows and preserves short/irregular timing; simple baseline | Rows are temporally related; aggregation and recording/participant grouping remain critical |
| 50-packet windows | Adds temporal context and creates fixed-size signal segments | Tail packets dropped; window choice may discard relevant dynamics; window units must remain recording-aware |

The timestamps support approximate time-based window analysis (12 ms median gap), but packet gaps are irregular and no fall-duration evidence is supplied. The 50-packet prototype is about 600 ms at median spacing, with a 25-packet stride.

## Proposed preprocessing policy

- Packet baseline: recommended first.
- Missing values: validate and fail clearly; no imputation evidence exists.
- Invalid first-word packets: none found; do not remove without a later evidence-based rule.
- Outliers: retain raw CSI and document threshold tests rather than automatic clipping.
- Filtering: not applied; no justified cutoff or filter order is available.
- Normalization: not applied in this phase.
- CSI interpretation: raw 104 values remain unchanged.
- Windowing: prototype only, with 50 packets and a 25-packet stride.
- Tail policy: drop partial windows.
- Identity: every window retains participant, recording, activity, and source path.

## Window prototype

- Windows created: 7940
- Minimum windows per recording: 6
- Maximum windows per recording: 10
- No window crosses a recording boundary.

## Recommendation

Start with a packet-level raw-CSI baseline in Phase 5. Use 50-packet/25-packet windowing only as a supplementary approach after feature extraction and validation are designed. Do not interpret the 104 values as I/Q, amplitude, or phase without documentation.
