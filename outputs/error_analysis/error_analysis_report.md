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

## Recording-Level Error Summary

- Total recordings: 928
- Recordings with any window/recording error: 719
- Majority-vote recording errors: 325
- Mean-decision-score recording errors: 324

## Pooled Fall vs Non-Fall Feature Diagnostics

| Feature | Fall Mean | Fall Std | Non-Fall Mean | Non-Fall Std | Cohen's d |
|---|---:|---:|---:|---:|---:|
| window_mean | -0.4925 | 0.3643 | -0.4993 | 0.2696 | 0.0212 |
| window_std | 11.7141 | 0.6869 | 10.3759 | 1.1024 | 1.4578 |
| window_var | 137.6914 | 15.5019 | 108.8754 | 23.9290 | 1.4301 |
| window_min | -32.5508 | 3.4246 | -27.7106 | 4.3722 | -1.2328 |
| window_max | 31.5159 | 3.4489 | 26.7215 | 4.3672 | 1.2187 |
| window_range | 64.0668 | 6.6386 | 54.4321 | 8.5985 | 1.2547 |
| window_rms | 11.7300 | 0.6878 | 10.3915 | 1.1020 | 1.4581 |
| window_energy | 717946.7562 | 80810.0794 | 567826.5133 | 124566.5808 | 1.4306 |
| window_p05 | -19.7729 | 1.5884 | -17.0421 | 2.2897 | -1.3865 |
| window_p25 | -8.8174 | 0.5653 | -8.5456 | 0.6630 | -0.4412 |
| window_p50 | -0.5025 | 0.5671 | -0.4962 | 0.5552 | -0.0112 |
| window_p75 | 7.8335 | 0.5675 | 7.5591 | 0.6518 | 0.4491 |
| window_p95 | 18.8023 | 1.6046 | 16.0426 | 2.2889 | 1.3968 |
| window_abs_mean | 9.6518 | 0.4547 | 8.7323 | 0.7999 | 1.4142 |
| window_skewness | 0.0014 | 0.0313 | -0.0007 | 0.0433 | 0.0550 |
| window_excess_kurtosis | -0.5243 | 0.1906 | -0.7380 | 0.2202 | 1.0383 |
| packet_mean_mean | -0.4925 | 0.3643 | -0.4993 | 0.2696 | 0.0212 |
| packet_mean_std | 2.6207 | 0.7326 | 1.8241 | 0.6504 | 1.1496 |
| packet_mean_min | -4.7943 | 1.2591 | -3.8108 | 1.2013 | -0.7991 |
| packet_mean_max | 3.8090 | 1.2509 | 2.8096 | 1.1964 | 0.8164 |
| packet_mean_range | 8.6032 | 2.4442 | 6.6203 | 2.3156 | 0.8327 |
| packet_mean_abs_step | 3.1715 | 1.0481 | 2.0360 | 0.8338 | 1.1985 |

## Activity vs Fall Feature Comparisons (Top 5 by |Cohen's d|)

| Activity | Feature | Fall Mean | Activity Mean | Cohen's d |
|---|---|---:|---:|---:|
| Jump | window_abs_mean | 9.6518 | 8.5788 | 2.0684 |
| Jump | window_std | 11.7141 | 10.1725 | 2.0496 |
| Jump | window_rms | 11.7300 | 10.1885 | 2.0481 |
| Jump | window_var | 137.6914 | 104.4166 | 1.9796 |
| Jump | window_energy | 717946.7562 | 544650.6438 | 1.9787 |
| sit | window_abs_mean | 9.6518 | 8.3865 | 2.4035 |
| sit | window_std | 11.7141 | 9.9170 | 2.3517 |
| sit | window_rms | 11.7300 | 9.9334 | 2.3500 |
| sit | window_var | 137.6914 | 99.3866 | 2.2648 |
| sit | window_energy | 717946.7562 | 518490.6008 | 2.2637 |
| stand | packet_mean_abs_step | 3.1715 | 2.3916 | 0.7512 |
| stand | packet_mean_std | 2.6207 | 2.0894 | 0.7216 |
| stand | window_excess_kurtosis | -0.5243 | -0.6690 | 0.7103 |
| stand | window_rms | 11.7300 | 11.2348 | 0.6468 |
| stand | window_std | 11.7141 | 11.2199 | 0.6461 |
| walk | window_abs_mean | 9.6518 | 8.6238 | 2.0135 |
| walk | window_std | 11.7141 | 10.2209 | 2.0071 |
| walk | window_rms | 11.7300 | 10.2358 | 2.0067 |
| walk | window_var | 137.6914 | 105.3384 | 1.9466 |
| walk | window_energy | 717946.7562 | 549351.0296 | 1.9465 |

## Per-Participant Feature Diagnostic Summary (Top Feature by |Cohen's d|)

| Participant | Top Feature | Fall Mean | Non-Fall Mean | Cohen's d |
|---|---|---:|---:|---:|
| ID0 | window_std | 9.8641 | 10.0291 | -0.6628 |
| ID1 | packet_mean_abs_step | 3.0054 | 3.3125 | -0.4141 |
| ID2 | window_rms | 11.9719 | 10.0047 | 2.8204 |
| ID3 | packet_mean_abs_step | 3.4705 | 2.8658 | 1.0486 |
| ID4 | packet_mean_std | 0.9738 | 1.1314 | -0.7241 |
| ID5 | window_max | 24.3379 | 25.0069 | -0.3818 |
| ID6 | packet_mean_min | -2.1378 | -2.6083 | 0.8857 |
| ID7 | packet_mean_abs_step | 3.3428 | 2.1246 | 2.0051 |
| ID8 | packet_mean_std | 2.6371 | 2.4158 | 0.6234 |
| ID9 | packet_mean_std | 2.5681 | 2.2630 | 0.9974 |

## Decision-Score Diagnostics

| Subset | Count | Mean | Std | Median | Min | Max |
|---|---:|---:|---:|---:|---:|---:|
| Correct Windows | 4689 | 0.0492 | 0.4048 | 0.0847 | -1.9359 | 1.2300 |
| Incorrect Windows | 3251 | 0.0879 | 0.4086 | 0.1103 | -1.4961 | 1.2483 |

### Decision Scores by Participant and True Class

| Participant | True Label | Count | Mean | Std | Median |
|---|---:|---:|---:|---:|---:|
| ID0 | 0 | 130 | -0.8098 | 0.3129 | -0.8118 |
| ID0 | 1 | 129 | -0.9632 | 0.2216 | -0.9991 |
| ID1 | 0 | 145 | 0.5001 | 0.2767 | 0.5073 |
| ID1 | 1 | 142 | 0.4549 | 0.3042 | 0.4498 |
| ID2 | 0 | 2720 | -0.0040 | 0.3550 | -0.0134 |
| ID2 | 1 | 2732 | 0.1404 | 0.2591 | 0.1455 |
| ID3 | 0 | 136 | 0.3805 | 0.2792 | 0.4233 |
| ID3 | 1 | 132 | 0.5806 | 0.2744 | 0.6225 |
| ID4 | 0 | 133 | -0.4147 | 0.1553 | -0.4018 |
| ID4 | 1 | 141 | -0.3198 | 0.2196 | -0.3317 |
| ID5 | 0 | 144 | -0.3680 | 0.1928 | -0.3723 |
| ID5 | 1 | 145 | -0.3761 | 0.1414 | -0.3836 |
| ID6 | 0 | 134 | -0.2899 | 0.2636 | -0.2636 |
| ID6 | 1 | 139 | -0.2553 | 0.2062 | -0.2514 |
| ID7 | 0 | 141 | 0.2832 | 0.2905 | 0.3266 |
| ID7 | 1 | 140 | 0.5383 | 0.2131 | 0.5482 |
| ID8 | 0 | 136 | 0.4593 | 0.2660 | 0.4946 |
| ID8 | 1 | 140 | 0.5121 | 0.2807 | 0.4848 |
| ID9 | 0 | 138 | 0.4761 | 0.2058 | 0.4766 |
| ID9 | 1 | 143 | 0.5227 | 0.1933 | 0.5413 |
