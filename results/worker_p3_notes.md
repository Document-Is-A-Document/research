# Worker p3 — index size and order on TinyStories (INTERIM, runs in progress)

Branch `main-io9rgj-p3`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.
Setup: `bash experiments/setup_tinystories.sh` printed "TinyStories data identical to the reference".

## Finding that changes how every TinyStories number must be read

**602 of the 1,891 evaluation stories (30.1% of the charged evaluation tokens) occur verbatim in the train stream**
(`experiments/08c_p3_stream_check.py`, `results/p3_stream_check.json`): 0 in the first 3e7 tokens, 350 in the first 1e8,
502 in the first 2e8 (the index of worker w7's runs), 602 in the first 4e8, none in the last 5e7 (my gradient slice).
This is a property of the published dataset (validation file vs train file), not of our split. Every result below is
therefore given for all stories and for the 1,289 "clean" stories that occur nowhere in the train stream.

## Lean index builder (done)

`implementations/lean_index.py`, tests `tests/test_lean_index.py` (identical arrays to the existing builders on random
streams; at 2e8 TinyStories tokens identical to the existing builder's cached arrays).

| tokens | builder | order | threads | build s | peak RSS GB | index GB |
|---|---|---|---|---|---|---|
| 2e8 | existing `escape_lm.build_index` | 4 | 1 | 86 | 8.86 | 0.812 |
| 2e8 | lean | 4 | 4 / 1 | 56.5 / 93.5 | 3.19 / 3.10 | 0.812 |
| 4e8 | lean | 4 | 4 / 1 | 105.8 / 185.6 | 4.94 / 4.75 | 1.224 |
| 2e8 | lean | 5 | 4 | 118.7 | 5.64 | 1.910 |
| 4e8 | lean | 5 | 4 | 225.4 | 9.06 | 3.006 |

## Interim tables (06:25 UTC; clean = the 1,289 evaluation stories not verbatim in train = HEADLINE; "all" = contaminated)

| N | index bytes | bits/byte all | clean | strict | dup | bits/token all | clean | top-1 all | in head all | in head clean | tail rate | KN4 all | KN4 clean | KN5 all | KN5 clean | 2L−KN5 all | 2L−KN5 clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e+07 | 0.105 GB | 0.811 | 0.798 | 0.815 | 0.841 | 3.444 | 3.366 | 46.6% | 88.8% | 89.2% | 16.3% | 1.038 | 1.029 | 1.027 | 1.017 | -0.215 | -0.218 |
| 3e+07 | 0.232 GB | 0.797 | 0.784 | 0.801 | 0.826 | 3.383 | 3.306 | 47.2% | 90.2% | 90.6% | 13.6% | 0.988 | 0.979 | 0.971 | 0.960 | -0.174 | -0.176 |
| 1e+08 | 0.522 GB | 0.751 | 0.768 | 0.786 | 0.710 | 3.187 | 3.240 | 49.1% | 92.4% | 91.7% | 11.0% | 0.911 | 0.941 | 0.859 | 0.914 | -0.108 | -0.145 |
| 2e+08 | 0.812 GB | 0.733 | 0.762 | 0.780 | 0.669 | 3.113 | 3.212 | 49.7% | 93.1% | 92.1% | 9.7% | 0.884 | 0.924 | 0.815 | 0.893 | -0.081 | -0.131 |
| 4e+08 | 1.224 GB | 0.731 | 0.758 | 0.776 | 0.669 | 3.102 | 3.195 | 49.8% | 93.3% | 92.5% | 8.7% | 0.875 | 0.913 | 0.800 | 0.880 | -0.070 | -0.123 |

| run | N | order | m | grad tokens | index GB | bits/byte all | clean | strict | dup | bits/token all | clean | top-1 all | clean | in head all | clean | tail all | clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p3_N1e7 | 1e+07 | 4 | 64 | 2e+07 | 0.105 | 0.811 | 0.798 | 0.815 | 0.841 | 3.444 | 3.366 | 46.6% | 47.4% | 88.8% | 89.2% | 16.3% | 15.5% |
| p3_N1e8 | 1e+08 | 4 | 64 | 2e+07 | 0.522 | 0.751 | 0.768 | 0.786 | 0.710 | 3.187 | 3.240 | 49.1% | 48.7% | 92.4% | 91.7% | 11.0% | 10.8% |
| p3_N2e8 | 2e+08 | 4 | 64 | 2e+07 | 0.812 | 0.733 | 0.762 | 0.780 | 0.669 | 3.113 | 3.212 | 49.7% | 49.0% | 93.1% | 92.1% | 9.7% | 9.6% |
| p3_N2e8_o5 | 2e+08 | 5 | 64 | 2e+07 | 1.910 | 0.692 | 0.757 | 0.776 | 0.546 | 2.938 | 3.190 | 52.4% | 49.5% | 93.8% | 92.3% | 8.1% | 8.6% |
| p3_N3e7 | 3e+07 | 4 | 64 | 2e+07 | 0.232 | 0.797 | 0.784 | 0.801 | 0.826 | 3.383 | 3.306 | 47.2% | 48.0% | 90.2% | 90.6% | 13.6% | 13.0% |
| p3_N4e8 | 4e+08 | 4 | 64 | 2e+07 | 1.224 | 0.731 | 0.758 | 0.776 | 0.669 | 3.102 | 3.195 | 49.8% | 49.3% | 93.3% | 92.5% | 8.7% | 8.6% |

dense 1M: all 0.783  clean 0.776  strict 0.789  dup 0.798  top1 all 48.9% clean 49.7%
dense 3M: all 0.627  clean 0.620  strict 0.632  dup 0.643  top1 all 56.1% clean 56.9%
dense 8M: all 0.524  clean 0.515  strict 0.527  dup 0.545  top1 all 61.1% clean 62.1%
kn4_10000000 {'all': 1.0377, 'clean': 1.0288, 'strict': 1.0507, 'dup': 1.0579, 'dup_not_in_index': 1.0579}
kn5_10000000 {'all': 1.0267, 'clean': 1.0166, 'strict': 1.0399, 'dup': 1.0498, 'dup_not_in_index': 1.0498}

```
kn4_second_200M {'all': 0.9289, 'clean': 0.9243, 'strict': 0.9445, 'dup': 0.9394}
kn5_second_200M {'all': 0.8967, 'clean': 0.8941, 'strict': 0.9167, 'dup': 0.9028}
two_level_all_bits_per_byte slope -0.0567/decade  rms 0.0071  residuals [-0.0029, 0.0098, -0.0069, -0.0071, 0.0072]
kn4_all_bits_per_byte slope -0.1086/decade  rms 0.0107  residuals [0.0034, 0.0056, -0.0147, -0.0092, 0.015]
kn5_all_bits_per_byte slope -0.1535/decade  rms 0.0144  residuals [-0.0021, 0.0157, -0.0164, -0.0145, 0.0174]
two_level_all_bits_per_token slope -0.2406/decade  rms 0.0303  residuals [-0.0124, 0.0414, -0.0294, -0.0303, 0.0306]
kn4_all_bits_per_token slope -0.4611/decade  rms 0.0453  residuals [0.0143, 0.0236, -0.0624, -0.0392, 0.0638]
kn5_all_bits_per_token slope -0.6517/decade  rms 0.0610  residuals [-0.0089, 0.0665, -0.0697, -0.0617, 0.0738]
two_level_clean_bits_per_byte slope -0.0260/decade  rms 0.0018  residuals [0.0014, -0.0004, -0.0023, -0.0013, 0.0026]
kn4_clean_bits_per_byte slope -0.0724/decade  rms 0.0072  residuals [0.0082, -0.007, -0.0077, -0.0023, 0.0088]
kn5_clean_bits_per_byte slope -0.0859/decade  rms 0.0077  residuals [0.0085, -0.0067, -0.0084, -0.0034, 0.01]
two_level_clean_bits_per_token slope -0.1098/decade  rms 0.0074  residuals [0.0058, -0.0017, -0.0097, -0.0053, 0.0109]
kn4_clean_bits_per_token slope -0.3051/decade  rms 0.0303  residuals [0.0347, -0.0295, -0.0325, -0.0097, 0.0369]
kn5_clean_bits_per_token slope -0.3621/decade  rms 0.0326  residuals [0.0359, -0.0283, -0.0354, -0.0142, 0.0421]
two_level_strict_bits_per_byte slope -0.0252/decade  rms 0.0017  residuals [0.0013, -0.0004, -0.0022, -0.0013, 0.0025]
kn4_strict_bits_per_byte slope -0.0735/decade  rms 0.0074  residuals [0.0085, -0.0073, -0.0078, -0.0023, 0.0089]
kn5_strict_bits_per_byte slope -0.0862/decade  rms 0.0079  residuals [0.0087, -0.0069, -0.0085, -0.0035, 0.0102]
two_level_strict_bits_per_token slope -0.1061/decade  rms 0.0073  residuals [0.0057, -0.0016, -0.0094, -0.0054, 0.0107]
kn4_strict_bits_per_token slope -0.3099/decade  rms 0.0311  residuals [0.0358, -0.0307, -0.0329, -0.0099, 0.0377]
kn5_strict_bits_per_token slope -0.3635/decade  rms 0.0332  residuals [0.0367, -0.0292, -0.0357, -0.0147, 0.0429]
```

Runs still to come: m=128 (order 5 and 4), seed 1, full softmax on the same gradient slice, best configuration at 4e7 tokens. Final reading follows.
