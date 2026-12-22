# WiFall LOPO Baseline Error Analysis Report

- Total windows analyzed: 7940
- Participants analyzed: 10
- Weakest fall-detection participants (highest FNR): ID0, ID5, ID4
- Weakest non-fall participants (highest FPR): ID9, ID1, ID8
- Recordings with any error: 719 / 928
- Near-threshold windows (|score| <= 0.5): 6244 (0.7864)

## Per-Participant Window Errors

| Participant | Windows | TP | TN | FP | FN | FNR | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| ID0 | 259 | 0 | 129 | 1 | 129 | 1.0000 | 0.0077 |
| ID1 | 287 | 134 | 5 | 140 | 8 | 0.0563 | 0.9655 |
| ID2 | 5452 | 2022 | 1399 | 1321 | 710 | 0.2599 | 0.4857 |
| ID3 | 268 | 128 | 15 | 121 | 4 | 0.0303 | 0.8897 |
| ID4 | 274 | 11 | 133 | 0 | 130 | 0.9220 | 0.0000 |
| ID5 | 289 | 2 | 140 | 4 | 143 | 0.9862 | 0.0278 |
| ID6 | 273 | 14 | 114 | 20 | 125 | 0.8993 | 0.1493 |
| ID7 | 281 | 137 | 21 | 120 | 3 | 0.0214 | 0.8511 |
| ID8 | 276 | 135 | 7 | 129 | 5 | 0.0357 | 0.9485 |
| ID9 | 281 | 141 | 2 | 136 | 2 | 0.0140 | 0.9855 |

## Per-Activity Window Errors

| Activity | Windows | Errors | Error Rate | FP | FN |
|---|---:|---:|---:|---:|---:|
| Jump | 1005 | 503 | 0.5005 | 503 | 0 |
| fall | 3983 | 1259 | 0.3161 | 0 | 1259 |
| sit | 977 | 773 | 0.7912 | 773 | 0 |
| stand | 960 | 448 | 0.4667 | 448 | 0 |
| walk | 1015 | 268 | 0.2640 | 268 | 0 |
