### Models (bits/byte: clean / strict / all-contaminated; WikiText: all test tokens / outside train-overlap spans)

| run | model | multiply-adds per token: cheap path / full path | cheap exit bits/byte | full exit bits/byte | top-1 clean: cheap / full | exact greedy needs tail (clean): cheap / full | train s |
|---|---|---|---|---|---|---|---|
| ref_L0 | plain two-level, no core | 8.3k |  | 0.9611 / 0.9820 / 0.9178 |  / 40.6% |  / 10.6% | 1214 |
| ref_L1 | plain two-level, 1 layer | 204.9k |  | 0.7451 / 0.7628 / 0.7192 |  / 49.5% |  / 9.0% | 2897 |
| ref_L2 | plain two-level, 2 layers | 401.5k |  | 0.7248 / 0.7424 / 0.7010 |  / 50.5% |  / 9.5% | 3222 |
| g_is | (iii) 1 layer, static k/v; cheap exit of the brief | 8.3k / 180.5k | 0.9561 / 0.9767 / 0.9143 | 0.7417 / 0.7592 / 0.7165 | 40.6% / 49.6% | 10.4% / 8.9% | 3272 |
| g_isS | 1 layer static + cached summary (trains the full state) | 8.3k / 196.9k | 0.7933 / 0.8122 / 0.7636 | 0.7531 / 0.7711 / 0.7265 | 47.5% / 49.2% | 8.6% / 9.2% | 3406 |
| g_isE | 1 layer static + trigger features | 8.7k / 180.9k | 0.7872 / 0.8060 / 0.7598 | 0.7413 / 0.7590 / 0.7158 | 47.3% / 49.6% | 8.4% / 9.0% | 4076 |
| g_isS2E | 1 layer static + read-only summary + trigger features | 8.7k / 197.2k | 0.7799 / 0.7987 / 0.7525 | 0.7408 / 0.7584 / 0.7152 | 47.7% / 49.6% | 8.3% / 9.0% | 4471 |
| g_isEM | 1 layer static + trigger features + MLP(128) | 41.5k / 213.6k | 0.7576 / 0.7761 / 0.7328 | 0.7410 / 0.7586 / 0.7153 | 48.6% / 49.6% | 9.0% / 8.9% | 3595 |
| g_L0EM | NO core: trigger features + MLP(128) ("full" exit = plain zero-layer model) | 41.5k / 49.8k | 0.7579 / 0.7768 / 0.7330 | 0.9667 / 0.9881 / 0.9222 | 48.6% / 40.6% | 9.1% / 10.5% | 2607 |

For the two models with a cached summary the cheap exit's number depends on the gate pattern; the table gives it for the top-probability gate at 0.5 (56–57% of the tokens full).

### Curves on the clean stories: bits/byte (fraction of tokens that take the full exit)

| model | gate | never | target 0.1 | target 0.2 | target 0.3 | target 0.4 | target 0.5 | target 0.6 | target 0.7 | target 0.8 | target 0.9 | always |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g_is | top | 0.9561 (0.00) | 0.9098 (0.10) | 0.8769 (0.20) | 0.8475 (0.30) | 0.8235 (0.40) | 0.8027 (0.49) | 0.7841 (0.60) | 0.7682 (0.70) | 0.7550 (0.80) | 0.7447 (0.90) | 0.7417 (1.00) |
| g_is | mlptok | 0.9561 (0.00) | 0.8983 (0.10) | 0.8615 (0.20) | 0.8325 (0.30) | 0.8094 (0.40) | 0.7903 (0.50) | 0.7742 (0.60) | 0.7612 (0.70) | 0.7515 (0.80) | 0.7444 (0.90) | 0.7417 (1.00) |
| g_isS | top (threshold on P, in the loop; column = threshold) | 0.9627 (0.00) | 0.9053 (0.02) | 0.8198 (0.15) | 0.7848 (0.30) | 0.7695 (0.45) | 0.7617 (0.57) | 0.7579 (0.67) | 0.7556 (0.75) | 0.7543 (0.82) | 0.7534 (0.90) | 0.7531 (1.00) |
| g_isE | top | 0.7872 (0.00) | 0.7784 (0.09) | 0.7720 (0.19) | 0.7666 (0.29) | 0.7617 (0.38) | 0.7567 (0.48) | 0.7525 (0.58) | 0.7485 (0.69) | 0.7448 (0.79) | 0.7422 (0.89) | 0.7413 (1.00) |
| g_isE | mlptok | 0.7872 (0.00) | 0.7743 (0.09) | 0.7663 (0.18) | 0.7602 (0.28) | 0.7552 (0.39) | 0.7512 (0.49) | 0.7480 (0.59) | 0.7455 (0.69) | 0.7434 (0.80) | 0.7420 (0.90) | 0.7413 (1.00) |
| g_isS2E | top (threshold on P, in the loop; column = threshold) | 0.7932 (0.00) | 0.7972 (0.02) | 0.7798 (0.13) | 0.7648 (0.28) | 0.7558 (0.43) | 0.7506 (0.56) | 0.7469 (0.67) | 0.7442 (0.75) | 0.7426 (0.83) | 0.7412 (0.90) | 0.7408 (1.00) |
| g_isEM | top | 0.7576 (0.00) | 0.7532 (0.09) | 0.7505 (0.19) | 0.7483 (0.28) | 0.7466 (0.38) | 0.7453 (0.48) | 0.7440 (0.58) | 0.7428 (0.68) | 0.7417 (0.79) | 0.7411 (0.89) | 0.7410 (1.00) |
| g_isEM | mlptok | 0.7576 (0.00) | 0.7495 (0.09) | 0.7465 (0.18) | 0.7444 (0.28) | 0.7430 (0.38) | 0.7417 (0.49) | 0.7411 (0.59) | 0.7408 (0.69) | 0.7406 (0.80) | 0.7407 (0.90) | 0.7410 (1.00) |

### Curves on the strict stories: bits/byte (fraction of tokens that take the full exit)

| model | gate | never | target 0.1 | target 0.2 | target 0.3 | target 0.4 | target 0.5 | target 0.6 | target 0.7 | target 0.8 | target 0.9 | always |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g_is | top | 0.9767 (0.00) | 0.9290 (0.10) | 0.8955 (0.20) | 0.8656 (0.30) | 0.8413 (0.40) | 0.8204 (0.50) | 0.8017 (0.60) | 0.7858 (0.70) | 0.7726 (0.80) | 0.7623 (0.90) | 0.7592 (1.00) |
| g_is | mlptok | 0.9767 (0.00) | 0.9171 (0.10) | 0.8797 (0.20) | 0.8505 (0.30) | 0.8270 (0.40) | 0.8080 (0.50) | 0.7916 (0.60) | 0.7786 (0.70) | 0.7691 (0.80) | 0.7620 (0.90) | 0.7592 (1.00) |
| g_isS | top (threshold on P, in the loop; column = threshold) | 0.9831 (0.00) | 0.9231 (0.02) | 0.8375 (0.15) | 0.8026 (0.31) | 0.7876 (0.45) | 0.7798 (0.58) | 0.7759 (0.67) | 0.7737 (0.76) | 0.7723 (0.83) | 0.7714 (0.91) | 0.7711 (1.00) |
| g_isE | top | 0.8060 (0.00) | 0.7969 (0.10) | 0.7903 (0.19) | 0.7847 (0.29) | 0.7797 (0.39) | 0.7747 (0.49) | 0.7704 (0.59) | 0.7663 (0.69) | 0.7626 (0.80) | 0.7600 (0.90) | 0.7590 (1.00) |
| g_isE | mlptok | 0.8060 (0.00) | 0.7925 (0.09) | 0.7844 (0.19) | 0.7782 (0.29) | 0.7732 (0.39) | 0.7691 (0.49) | 0.7658 (0.60) | 0.7632 (0.70) | 0.7611 (0.80) | 0.7598 (0.90) | 0.7590 (1.00) |
| g_isS2E | top (threshold on P, in the loop; column = threshold) | 0.8124 (0.00) | 0.8160 (0.02) | 0.7979 (0.13) | 0.7828 (0.29) | 0.7737 (0.44) | 0.7684 (0.57) | 0.7647 (0.67) | 0.7619 (0.76) | 0.7603 (0.83) | 0.7588 (0.91) | 0.7584 (1.00) |
| g_isEM | top | 0.7761 (0.00) | 0.7714 (0.09) | 0.7687 (0.19) | 0.7663 (0.29) | 0.7645 (0.39) | 0.7631 (0.49) | 0.7618 (0.59) | 0.7605 (0.69) | 0.7594 (0.79) | 0.7588 (0.89) | 0.7586 (1.00) |
| g_isEM | mlptok | 0.7761 (0.00) | 0.7676 (0.09) | 0.7644 (0.19) | 0.7622 (0.29) | 0.7608 (0.39) | 0.7594 (0.49) | 0.7588 (0.59) | 0.7585 (0.69) | 0.7584 (0.80) | 0.7584 (0.90) | 0.7586 (1.00) |

### Speed-up in multiply-adds per token over the plain model of the same depth at equal and near-equal bits/byte, clean stories

head-only cost / with the tail at its measured teacher-forced rate (fraction of tokens taking the full exit). All values are linear interpolations between the two neighbouring measured points of the curve.

| model | reference (bits/byte) | gate | equal | +0.005 | +0.01 | +0.02 |
|---|---|---|---|---|---|---|
| g_is | ref_L1 (0.7451) | top | 1.26× / 1.17× (0.90) | 1.34× / 1.22× (0.84) | 1.41× / 1.26× (0.80) | 1.55× / 1.34× (0.72) |
| g_is | ref_L1 (0.7451) | mlptok | 1.27× / 1.18× (0.89) | 1.38× / 1.24× (0.82) | 1.48× / 1.29× (0.76) | 1.67× / 1.39× (0.66) |
| g_is | ref_L1 (0.7451) | oracle (not a valid gate) | 3.42× / 1.90× (0.30) | 3.58× / 1.93× (0.28) | 3.76× / 1.96× (0.27) | 4.14× / 2.02× (0.24) |
| g_isS | ref_L1 (0.7451) | top | not reached | not reached | 1.32× / 1.19× (0.78) | 1.94× / 1.50× (0.51) |
| g_isE | ref_L1 (0.7451) | top | 1.43× / 1.26× (0.78) | 1.71× / 1.41× (0.65) | 2.08× / 1.58× (0.52) | 3.26× / 2.04× (0.31) |
| g_isE | ref_L1 (0.7451) | mlptok | 1.56× / 1.34× (0.71) | 2.07× / 1.59× (0.52) | 2.71× / 1.85× (0.39) | 4.70× / 2.35× (0.20) |
| g_isE | ref_L1 (0.7451) | oracle (not a valid gate) | 10.63× / 2.74× (0.06) | 11.96× / 2.80× (0.05) | 13.17× / 2.84× (0.04) | 16.20× / 2.93× (0.02) |
| g_isS2E | ref_L1 (0.7451) | top | 1.41× / 1.25× (0.72) | 1.74× / 1.42× (0.58) | 2.18× / 1.63× (0.45) | 3.33× / 2.07× (0.28) |
| g_isEM | ref_L1 (0.7451) | top | 1.61× / 1.37× (0.50) | 2.65× / 1.88× (0.21) | 4.31× / 2.18× (0.04) | 4.94× / 2.20× (0.00) |
| g_isEM | ref_L1 (0.7451) | mlptok | 2.43× / 1.73× (0.25) | 3.75× / 2.06× (0.08) | 4.68× / 2.18× (0.01) | 4.94× / 2.20× (0.00) |
| g_isEM | ref_L1 (0.7451) | oracle (not a valid gate) | 4.68× / 2.16× (0.01) | 4.78× / 2.17× (0.01) | 4.89× / 2.19× (0.00) | 4.94× / 2.20× (0.00) |

### Speed-up in multiply-adds per token over the plain model of the same depth at equal and near-equal bits/byte, strict stories

head-only cost / with the tail at its measured teacher-forced rate (fraction of tokens taking the full exit). All values are linear interpolations between the two neighbouring measured points of the curve.

| model | reference (bits/byte) | gate | equal | +0.005 | +0.01 | +0.02 |
|---|---|---|---|---|---|---|
| g_is | ref_L1 (0.7628) | top | 1.26× / 1.17× (0.90) | 1.33× / 1.21× (0.84) | 1.40× / 1.25× (0.80) | 1.54× / 1.33× (0.72) |
| g_is | ref_L1 (0.7628) | mlptok | 1.27× / 1.17× (0.89) | 1.37× / 1.23× (0.82) | 1.47× / 1.28× (0.76) | 1.66× / 1.38× (0.67) |
| g_is | ref_L1 (0.7628) | oracle (not a valid gate) | 3.41× / 1.88× (0.30) | 3.57× / 1.91× (0.29) | 3.75× / 1.94× (0.27) | 4.12× / 1.99× (0.24) |
| g_isS | ref_L1 (0.7628) | top | not reached | not reached | 1.28× / 1.16× (0.81) | 1.90× / 1.47× (0.53) |
| g_isE | ref_L1 (0.7628) | top | 1.41× / 1.25× (0.79) | 1.68× / 1.39× (0.66) | 2.04× / 1.55× (0.53) | 3.14× / 1.97× (0.33) |
| g_isE | ref_L1 (0.7628) | mlptok | 1.55× / 1.32× (0.72) | 2.04× / 1.56× (0.53) | 2.62× / 1.80× (0.40) | 4.50× / 2.26× (0.21) |
| g_isE | ref_L1 (0.7628) | oracle (not a valid gate) | 10.54× / 2.65× (0.06) | 11.86× / 2.70× (0.05) | 13.02× / 2.74× (0.04) | 15.96× / 2.82× (0.02) |
| g_isS2E | ref_L1 (0.7628) | top | 1.40× / 1.23× (0.73) | 1.71× / 1.40× (0.59) | 2.13× / 1.59× (0.46) | 3.23× / 2.01× (0.29) |
| g_isEM | ref_L1 (0.7628) | top | 1.58× / 1.35× (0.51) | 2.52× / 1.81× (0.23) | 4.05× / 2.13× (0.05) | 4.94× / 2.15× (0.00) |
| g_isEM | ref_L1 (0.7628) | mlptok | 2.36× / 1.69× (0.26) | 3.61× / 2.00× (0.09) | 4.60× / 2.13× (0.02) | 4.94× / 2.15× (0.00) |
| g_isEM | ref_L1 (0.7628) | oracle (not a valid gate) | 4.67× / 2.11× (0.01) | 4.77× / 2.12× (0.01) | 4.87× / 2.14× (0.00) | 4.94× / 2.15× (0.00) |

### The same against the model's OWN full exit (no plain model involved): cost of always running the core / cost at a loss of X bits/byte, clean stories

head-only multiply-adds / with the tail (fraction of tokens taking the full exit); linear interpolation between measured points.

| model | own full exit, bits/byte | gate | +0.005 | +0.01 | +0.02 |
|---|---|---|---|---|---|
| g_is | 0.7417 | top | 1.13× / 1.09× (0.88) | 1.20× / 1.13× (0.83) | 1.32× / 1.20× (0.74) |
| g_is | 0.7417 | mlptok | 1.15× / 1.10× (0.86) | 1.24× / 1.15× (0.80) | 1.42× / 1.25× (0.69) |
| g_isS | 0.7531 | top | 1.48× / 1.28× (0.66) | 1.77× / 1.43× (0.55) | 2.30× / 1.66× (0.41) |
| g_isE | 0.7413 | top | 1.32× / 1.19× (0.75) | 1.58× / 1.33× (0.62) | 2.37× / 1.69× (0.39) |
| g_isE | 0.7413 | mlptok | 1.48× / 1.29× (0.66) | 1.96× / 1.52× (0.49) | 3.35× / 1.99× (0.26) |
| g_isS2E | 0.7408 | top | 1.40× / 1.24× (0.70) | 1.73× / 1.42× (0.56) | 2.64× / 1.82× (0.35) |
| g_isEM | 0.7410 | top | 1.85× / 1.51× (0.43) | 3.01× / 2.03× (0.17) | 5.15× / 2.26× (0.00) |
| g_isEM | 0.7410 | mlptok | 2.77× / 1.86× (0.21) | 4.16× / 2.16× (0.06) | 5.15× / 2.26× (0.00) |

### Where the gain of the core sits (clean stories)

| model | mean gain of the full exit, bits/token | full better by > 0.1 bit | cheap better by > 0.1 bit | both exits pick the same greedy token | share of the positive gain in the top 10% / 20% of tokens | rank correlation gate score vs realised gain: top / mlptok | cheap head's top probability > 0.5 / > 0.9 on |
|---|---|---|---|---|---|---|---|
| g_is | 0.906 | 67% | 21% | 62% | 47% / 68% | 0.28 / 0.35 | 32% / 5% |
| g_isE | 0.193 | 47% | 33% | 75% | 53% / 76% | 0.10 / 0.14 | 43% / 9% |
| g_isEM | 0.070 | 40% | 36% | 78% | 59% / 81% | 0.06 / 0.08 | 45% / 11% |

### The core's gain by the cheap head's confidence (clean stories)

| model | cheap head's top probability | share of tokens | bits/token cheap | bits/token full | gain of the core, bits/token | both exits pick the same greedy token |
|---|---|---|---|---|---|---|
| g_is | 0.0–0.5 | 68.5% | 4.966 | 3.820 | 1.146 | 48.9% |
| g_is | 0.5–0.9 | 26.3% | 2.273 | 1.823 | 0.450 | 89.9% |
| g_is | 0.9–1.0 | 5.2% | 0.329 | 0.277 | 0.053 | 99.8% |
| g_isE | 0.0–0.5 | 56.9% | 4.407 | 4.157 | 0.250 | 60.7% |
| g_isE | 0.5–0.9 | 33.8% | 2.219 | 2.080 | 0.140 | 93.0% |
| g_isE | 0.9–1.0 | 9.3% | 0.452 | 0.420 | 0.032 | 99.9% |
| g_isEM | 0.0–0.5 | 55.0% | 4.360 | 4.259 | 0.101 | 63.7% |
| g_isEM | 0.5–0.9 | 34.2% | 2.149 | 2.108 | 0.041 | 94.7% |
| g_isEM | 0.9–1.0 | 10.8% | 0.400 | 0.396 | 0.004 | 99.9% |

### Decoding, session L1 (cloud CPU child container (4 vCPU; host after the 03:29 restart reports Xeon 2.80 GHz, 1 MiB L2 per core), not target hardware; training queues paused; 1 thread; 50 prompts of 16 tokens from clean stories, 100 new tokens; best of 5 in each of two passes)

| configuration | bits/byte clean / strict (teacher-forced) | tokens taking the full exit: teacher-forced / free-running | exact greedy tok/s: pass 1 / pass 2 | bytes/s (best) | tails per token | head-only tok/s: pass 1 / pass 2 | µs per token after the first: exact / head-only | exact = reference |
|---|---|---|---|---|---|---|---|---|
| plain:ref_L0 | 0.9611 / 0.9820 |  / 1.00 | 21,194 / 21,983 | 88,309 | 0.233 | 314,059 / 315,683 | 45.5 / 2.8 | 4/4 |
| plain:ref_L1 | 0.7451 / 0.7628 |  / 1.00 | 21,130 / 17,977 | 79,368 | 0.039 | 23,847 / 21,570 | 43.3 / 37.9 | 4/4 |
| gated:g_is:always | 0.7417 / 0.7592 | 1.00 / 1.00 | 22,904 / 17,649 | 86,490 | 0.046 | 32,981 / 24,848 | 43.1 / 29.7 | 4/4 |
| gated:g_is:top:@0 | 0.7447 / 0.7623 | 0.90 / 0.90 | 21,351 / 19,490 | 80,627 | 0.046 | 27,246 / 33,422 | 46.4 / 29.3 | 4/4 |
| gated:g_is:top:@0.005 | 0.7490 / 0.7667 | 0.85 / 0.87 | 21,116 / 17,332 | 79,680 | 0.047 | 31,074 / 24,661 | 46.8 / 31.5 | 4/4 |
| gated:g_is:top:@0.01 | 0.7550 / 0.7726 | 0.80 / 0.83 | 19,474 / 20,018 | 75,601 | 0.046 | 30,108 / 28,737 | 49.6 / 32.7 | 4/4 |
| gated:g_is:mlptok:@0.01 | 0.7515 / 0.7691 | 0.80 / 0.82 | 19,346 / 21,602 | 82,060 | 0.042 | 20,009 / 32,412 | 45.8 / 30.2 | 4/4 |
| gated:g_isE:never | 0.7872 / 0.8060 | 0.00 / 0.00 | 23,145 / 29,212 | 112,514 | 0.114 | 134,818 / 148,231 | 33.9 / 6.1 | 4/4 |
| gated:g_isE:top:@0 | 0.7448 / 0.7626 | 0.79 / 0.78 | 17,443 / 24,183 | 92,271 | 0.051 | 22,335 / 37,207 | 40.9 / 26.2 | 4/4 |
| gated:g_isE:mlptok:@0 | 0.7443 / 0.7621 | 0.74 / 0.79 | 17,793 / 24,109 | 90,886 | 0.050 | 31,303 / 33,357 | 40.9 / 29.3 | 4/4 |
| gated:g_isE:mlptok:@0.005 | 0.7496 / 0.7673 | 0.54 / 0.59 | 23,010 / 22,558 | 85,920 | 0.051 | 34,411 / 26,271 | 43.0 / 28.4 | 4/4 |
| gated:g_isE:mlptok:@0.01 | 0.7532 / 0.7712 | 0.44 / 0.47 | 24,116 / 18,991 | 90,534 | 0.052 | 28,764 / 36,195 | 41.0 / 27.0 | 4/4 |
| gated:g_isS2E:theta:@0 | 0.7442 / 0.7619 | 0.75 / 0.72 | 18,269 / 18,034 | 68,617 | 0.046 | 30,802 / 28,800 | 51.4 / 29.0 | 4/4 |
| gated:g_isS2E:theta:@0.01 | 0.7506 / 0.7684 | 0.56 / 0.55 | 21,267 / 25,128 | 94,317 | 0.047 | 35,194 / 37,084 | 37.6 / 24.6 | 4/4 |
| gated:g_isEM:always | 0.7410 / 0.7586 | 1.00 / 1.00 | 20,192 / 18,795 | 76,665 | 0.064 | 33,045 / 27,708 | 49.0 / 29.6 | 4/4 |
| gated:g_isEM:never | 0.7576 / 0.7761 | 0.00 / 0.00 | 40,554 / 38,841 | 159,240 | 0.051 | 105,549 / 109,942 | 24.2 / 8.5 | 4/4 |
| gated:g_isEM:top:@0 | 0.7446 / 0.7624 | 0.53 / 0.52 | 15,994 / 23,224 | 88,656 | 0.060 | 33,864 / 34,673 | 42.6 / 28.2 | 4/4 |
| gated:g_isEM:top:@0.005 | 0.7494 / 0.7675 | 0.24 / 0.21 | 29,892 / 26,818 | 116,256 | 0.051 | 56,227 / 44,175 | 33.0 / 17.2 | 4/4 |
| gated:g_isEM:mlptok:@0 | 0.7444 / 0.7622 | 0.28 / 0.26 | 20,611 / 24,736 | 95,378 | 0.067 | 42,412 / 35,218 | 39.9 / 22.9 | 4/4 |
| gated:g_isEM:mlptok:@0.005 | 0.7495 / 0.7676 | 0.09 / 0.06 | 31,928 / 30,283 | 124,537 | 0.057 | 63,081 / 72,264 | 30.9 / 13.2 | 4/4 |
| gated:g_isEM:mlptok:@0.01 | 0.7544 / 0.7727 | 0.02 / 0.01 | 34,158 / 37,555 | 147,094 | 0.051 | 77,978 / 80,550 | 26.2 / 11.8 | 4/4 |
| gated:g_L0EM:never | 0.7579 / 0.7768 | 0.00 / 0.00 | 36,907 / 35,428 | 142,550 | 0.058 | 113,139 / 129,902 | 26.8 / 7.2 | 4/4 |

### Cheap-exit design mini-runs (6M gradient tokens, d=128, 1 layer; bits/token on the held-out train slice, 13% of which lies in stories that are also in the index)

| run | own token table D | match-order rows | previous-token tables | trigger tables | MLP | cheap loss weight | cheap exit | full exit |
|---|---|---|---|---|---|---|---|---|
| mini_a | 0 | 0 | 0 | 0 | 0 | 1.0 | 4.0361 | 3.5384 |
| mini_b | 1 | 0 | 0 | 0 | 0 | 1.0 | 3.9883 | 3.5097 |
| mini_c | 1 | 1 | 0 | 0 | 0 | 1.0 | 3.9864 | 3.4774 |
| mini_d | 1 | 1 | 1 | 0 | 0 | 1.0 | 3.9675 | 3.4703 |
| mini_e | 1 | 1 | 2 | 0 | 0 | 1.0 | 3.9573 | 3.4692 |
| mini_e3 | 1 | 1 | 0 | 3 | 0 | 1.0 | 3.4898 | 3.4204 |
| mini_e3m | 1 | 1 | 0 | 3 | 128 | 1.0 | 3.4125 | 3.4086 |
| mini_f | 1 | 1 | 0 | 0 | 0 | 0.3 | 4.0019 | 3.4716 |
| mini_plainL1 |  |  |  |  |  |  |  | 3.4719 |
