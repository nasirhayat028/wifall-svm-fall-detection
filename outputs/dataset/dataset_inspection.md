# WiFall Dataset Inspection Report

## Scope

Phase 2 performs read-only dataset loading and inspection. It does not preprocess CSI, create windows, extract features, scale values, split data, or train models.

## Overall counts

- CSV recordings: 928
- Packet rows: 232941
- Participants: ID0, ID1, ID2, ID3, ID4, ID5, ID6, ID7, ID8, ID9
- Activity folders: Jump, fall, sit, stand, walk

## Recordings and packets per participant

| Participant | Recordings | Packet rows |
|---|---:|---:|
| ID0 | 32 | 7693 |
| ID1 | 32 | 8340 |
| ID2 | 640 | 159897 |
| ID3 | 32 | 7894 |
| ID4 | 32 | 8086 |
| ID5 | 32 | 8476 |
| ID6 | 32 | 7954 |
| ID7 | 32 | 8280 |
| ID8 | 32 | 8074 |
| ID9 | 32 | 8247 |

## Recordings and packets per activity

| Activity | Recordings | Packet rows |
|---|---:|---:|
| Jump | 116 | 29387 |
| fall | 464 | 116636 |
| sit | 116 | 28764 |
| stand | 114 | 28346 |
| walk | 118 | 29808 |

## Binary counts

- Fall recordings: 464
- Non-fall recordings: 464
- Fall packet rows: 116636
- Non-fall packet rows: 116305

## CSV schema

| Column | Inferred type in first recording |
|---|---|
| aggregation | int64 |
| ampdu_cnt | int64 |
| ant | int64 |
| channel_primary | int64 |
| channel_secondary | int64 |
| cwb | int64 |
| data | str |
| fec_coding | int64 |
| first_word_invalid | int64 |
| len | int64 |
| local_timestamp | int64 |
| mac | str |
| mcs | int64 |
| noise_floor | int64 |
| not_sounding | int64 |
| rate | int64 |
| rssi | int64 |
| rx_state | int64 |
| seq | int64 |
| sgi | int64 |
| sig_len | int64 |
| sig_mode | int64 |
| smoothing | int64 |
| stbc | int64 |
| taget | str |
| taget_seq | int64 |
| timestamp | str |
| type | str |

## Label and CSI validation

- `taget` column present: True
- Folder/internal-label mismatches: 0
- CSI rows with exactly 104 values: 232941
- Invalid CSI rows: 0
- CSI length counts: {'104': 232941}
- All CSI vectors have the expected length: True
- Missing/malformed/non-numeric/infinite counts: {'missing': 0, 'malformed': 0, 'non_numeric': 0, 'non_string': 0, 'infinite': 0}
- `type` values: {'CSI_DATA': 232941}
- Duplicate recording IDs: []

## Missing values

- `aggregation`: 0
- `ampdu_cnt`: 0
- `ant`: 0
- `channel_primary`: 0
- `channel_secondary`: 0
- `cwb`: 0
- `data`: 0
- `fec_coding`: 0
- `first_word_invalid`: 0
- `len`: 0
- `local_timestamp`: 0
- `mac`: 0
- `mcs`: 0
- `noise_floor`: 0
- `not_sounding`: 0
- `rate`: 0
- `rssi`: 0
- `rx_state`: 0
- `seq`: 0
- `sgi`: 0
- `sig_len`: 0
- `sig_mode`: 0
- `smoothing`: 0
- `stbc`: 0
- `taget`: 0
- `taget_seq`: 0
- `timestamp`: 0
- `type`: 0

## CSI representation uncertainty

The 104 values are stored together in the CSV data field, but no CSI representation documentation or I/Q metadata is present in the supplied brief or CSV. Do not interpret the values as I/Q, amplitude, or phase until evidence is available.

## Imbalance observations

- Highest recording count: ID2 (640 recordings).
- Lowest recording count: ID0 (32 recordings).
- Fall and non-fall recording counts should be verified against the table above before considering balancing.

## Folder-label mismatches

- None.
