# Phase 7: Independent LOPO Evaluation

## Protocol

- Saved Phase 6 models predict only their corresponding held-out outer participant.
- No model was retrained or retuned using held-out participants.
- Fall is positive class 1.
- Packet unit: individual CSV packet rows.
- Recording unit: majority vote over packet predictions; mean decision score is retained.
- Participant macro-average gives each participant equal weight.
- No test threshold was tuned.

## Aggregate comparison

| Model | Packet pooled balanced accuracy | Packet pooled recall | Packet pooled specificity | Packet pooled F1 | Packet FN | Participant macro balanced accuracy | Recording pooled balanced accuracy | Recording recall | Recording FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_raw | 0.503061 | 0.504484 | 0.501638 | 0.504123 | 57795 | 0.501906 | 0.529095 | 0.521552 | 222 |
| linear_statistical | 0.571889 | 0.633981 | 0.509798 | 0.597308 | 42691 | 0.517265 | 0.711207 | 0.795259 | 95 |
| approx_rbf_statistical | 0.622726 | 0.639502 | 0.605950 | 0.629297 | 42047 | 0.533450 | 0.795259 | 0.840517 | 74 |

## linear_raw packet-level participant results

| Participant | Accuracy | Balanced accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ID0 | 0.508514 | 0.508604 | 0.512156 | 0.495093 | 0.522115 | 0.503480 | 0.513585 | 1955 | 1826 |
| ID1 | 0.496163 | 0.496147 | 0.491220 | 0.494551 | 0.497744 | 0.492880 | 0.500241 | 2087 | 2115 |
| ID2 | 0.503743 | 0.503742 | 0.503991 | 0.505932 | 0.501552 | 0.504960 | 0.503848 | 39521 | 39829 |
| ID3 | 0.503420 | 0.503518 | 0.496628 | 0.510660 | 0.496376 | 0.503546 | 0.507988 | 1905 | 2015 |
| ID4 | 0.501731 | 0.501807 | 0.510973 | 0.497692 | 0.505921 | 0.504245 | 0.509962 | 2068 | 1961 |
| ID5 | 0.495399 | 0.495381 | 0.492988 | 0.491702 | 0.499061 | 0.492344 | 0.497197 | 2144 | 2133 |
| ID6 | 0.504023 | 0.504140 | 0.511996 | 0.496658 | 0.511622 | 0.504210 | 0.502512 | 2033 | 1912 |
| ID7 | 0.502174 | 0.502173 | 0.502284 | 0.504468 | 0.499879 | 0.503373 | 0.503175 | 2052 | 2070 |
| ID8 | 0.506564 | 0.506503 | 0.509856 | 0.515375 | 0.497630 | 0.512601 | 0.509511 | 1970 | 2014 |
| ID9 | 0.497150 | 0.497046 | 0.502859 | 0.506114 | 0.487978 | 0.504481 | 0.496889 | 2060 | 2087 |

## linear_statistical packet-level participant results

| Participant | Accuracy | Balanced accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ID0 | 0.474587 | 0.477472 | 0.329317 | 0.042355 | 0.912588 | 0.075057 | 0.452319 | 3708 | 334 |
| ID1 | 0.497122 | 0.501620 | 0.495930 | 0.959070 | 0.044170 | 0.653789 | 0.511855 | 169 | 4025 |
| ID2 | 0.601900 | 0.601875 | 0.593498 | 0.648173 | 0.555578 | 0.619632 | 0.654341 | 28143 | 35512 |
| ID3 | 0.543957 | 0.549693 | 0.520204 | 0.968919 | 0.130467 | 0.676956 | 0.600801 | 121 | 3479 |
| ID4 | 0.547366 | 0.553889 | 0.695466 | 0.197474 | 0.910305 | 0.307605 | 0.584788 | 3304 | 356 |
| ID5 | 0.485842 | 0.483968 | 0.419725 | 0.086771 | 0.881165 | 0.143811 | 0.496687 | 3852 | 506 |
| ID6 | 0.478376 | 0.481850 | 0.475023 | 0.258975 | 0.704725 | 0.335203 | 0.495048 | 2993 | 1156 |
| ID7 | 0.509058 | 0.508950 | 0.504846 | 0.956049 | 0.061851 | 0.660769 | 0.521879 | 182 | 3883 |
| ID8 | 0.509165 | 0.505948 | 0.506554 | 0.969742 | 0.042155 | 0.665485 | 0.519273 | 123 | 3840 |
| ID9 | 0.512793 | 0.507383 | 0.509566 | 0.976984 | 0.037782 | 0.669790 | 0.568219 | 96 | 3922 |

## approx_rbf_statistical packet-level participant results

| Participant | Accuracy | Balanced accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ID0 | 0.494865 | 0.497977 | 0.470339 | 0.028667 | 0.967286 | 0.054041 | 0.426784 | 3761 | 125 |
| ID1 | 0.513789 | 0.517608 | 0.504995 | 0.906031 | 0.129185 | 0.648522 | 0.581486 | 388 | 3667 |
| ID2 | 0.671345 | 0.671339 | 0.667718 | 0.682852 | 0.659825 | 0.675200 | 0.724575 | 25369 | 27182 |
| ID3 | 0.560806 | 0.565953 | 0.530825 | 0.942204 | 0.189703 | 0.679071 | 0.664822 | 225 | 3242 |
| ID4 | 0.493445 | 0.501617 | 0.524249 | 0.055137 | 0.948098 | 0.099780 | 0.557727 | 3890 | 206 |
| ID5 | 0.494455 | 0.492342 | 0.424379 | 0.044571 | 0.940113 | 0.080669 | 0.499940 | 4030 | 255 |
| ID6 | 0.482399 | 0.488705 | 0.448549 | 0.084179 | 0.893231 | 0.141755 | 0.521884 | 3699 | 418 |
| ID7 | 0.539976 | 0.539885 | 0.522884 | 0.915962 | 0.163808 | 0.665731 | 0.590729 | 348 | 3461 |
| ID8 | 0.509041 | 0.505786 | 0.506452 | 0.975154 | 0.036418 | 0.666667 | 0.547801 | 101 | 3863 |
| ID9 | 0.557779 | 0.553284 | 0.535666 | 0.943419 | 0.163150 | 0.683338 | 0.653938 | 236 | 3411 |

## Recording-level majority-vote results

- **linear_raw**: recording pooled balanced accuracy 0.529095, recall 0.521552, specificity 0.536638, false negatives 222; participant macro balanced accuracy 0.519062.
- **linear_statistical**: recording pooled balanced accuracy 0.711207, recall 0.795259, specificity 0.627155, false negatives 95; participant macro balanced accuracy 0.539531.
- **approx_rbf_statistical**: recording pooled balanced accuracy 0.795259, recall 0.840517, specificity 0.750000, false negatives 74; participant macro balanced accuracy 0.542812.

## Limitations

- Packet-level accuracy is not event-level accuracy.
- Recording majority voting is only an aggregation rule and was not trained.
- Participant macro-average prevents ID2 packet volume from dominating every participant result.
- LOPO covers only 10 available participants.
- LinearSVC decision scores are ranking scores, not calibrated probabilities.
