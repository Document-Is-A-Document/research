### Runs. Bits/byte = bits of story tokens 2.. over the bytes of the same stories (the convention of the reference table). clean = evaluation stories not in the train file (headline), strict = clean without near-duplicates, all = CONTAMINATED (602 of 1,891 stories are verbatim in train)

| run | data | d | L | kv | exit after | summary | trigger tables cheap / core | cheap MLP | tokens | train s | exit | bits/byte clean | strict | all (contaminated) | top-1 clean | needs tail (clean) | held-out bits/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g_is | ts | 128 | 1 | static | 0 | 0 | 0 / 0 | 0 | 4e+07 | 3272 | cheap | 0.9561 | 0.9767 | 0.9143 | 40.6% | 10.4% | 3.979 |
| g_is | ts | 128 | 1 | static | 0 | 0 | 0 / 0 | 0 | 4e+07 | 3272 | full | 0.7417 | 0.7592 | 0.7165 | 49.6% | 8.9% | 3.091 |
| g_isE | ts | 128 | 1 | static | 0 | 0 | 3 / 0 | 0 | 4e+07 | 4076 | cheap | 0.7872 | 0.8060 | 0.7598 | 47.3% | 8.4% | 3.280 |
| g_isE | ts | 128 | 1 | static | 0 | 0 | 3 / 0 | 0 | 4e+07 | 4076 | full | 0.7413 | 0.7590 | 0.7158 | 49.6% | 9.0% | 3.086 |
| g_isS | ts | 128 | 1 | static | 0 | 1 | 0 / 0 | 0 | 4e+07 | 3406 | cheap | 0.7933 | 0.8122 | 0.7636 | 47.5% | 8.6% | 3.303 |
| g_isS | ts | 128 | 1 | static | 0 | 1 | 0 / 0 | 0 | 4e+07 | 3406 | full | 0.7531 | 0.7711 | 0.7265 | 49.2% | 9.2% | 3.135 |
| g_isS2E | ts | 128 | 1 | static | 0 | 2 | 3 / 0 | 0 | 4e+07 | 4471 | cheap | 0.7799 | 0.7987 | 0.7525 | 47.7% | 8.3% | 3.250 |
| g_isS2E | ts | 128 | 1 | static | 0 | 2 | 3 / 0 | 0 | 4e+07 | 4471 | full | 0.7408 | 0.7584 | 0.7152 | 49.6% | 9.0% | 3.084 |
| ref_L0 | ts | 128 | 0 | std | 0 | 0 | 0 / 0 | 0 | 4e+07 | 1214 | full | 0.9611 | 0.9820 | 0.9178 | 40.6% | 10.6% | 3.997 |
| ref_L1 | ts | 128 | 1 | std | 0 | 0 | 0 / 0 | 0 | 4e+07 | 2897 | full | 0.7451 | 0.7628 | 0.7192 | 49.5% | 9.0% | 3.101 |

### Curve of g_is  (multiply-adds per token: {'always': 8320, 'skip': 0, 'full': 172160, 'tail': 1048576}; headline subset: clean)

Reference ref_L1: clean: 0.7451 bits/byte, 204.9k multiply-adds/token head-only, 299.1k with the tail at its teacher-forced rate; strict: 0.7628 bits/byte, 204.9k multiply-adds/token head-only, 304.3k with the tail at its teacher-forced rate; all: 0.7192 bits/byte, 204.9k multiply-adds/token head-only, 300.0k with the tail at its teacher-forced rate.

| target fraction | top: full-exit fraction (clean) | bits/byte clean | strict | all | top-1 | tail rate | madds head-only | madds exact | mlptok: full-exit fraction (clean) | bits/byte clean | strict | all | top-1 | tail rate | madds head-only | madds exact | oracle: full-exit fraction (clean) | bits/byte clean | strict | all | top-1 | tail rate | madds head-only | madds exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | 0.9561 | 0.9767 | 0.9143 | 40.6% | 10.4% | 8.3k | 117.8k | 0.000 | 0.9561 | 0.9767 | 0.9143 | 40.6% | 10.4% | 8.3k | 117.8k | 0.000 | 0.9561 | 0.9767 | 0.9143 | 40.6% | 10.4% | 8.3k | 117.8k |
| 0.02 | 0.020 | 0.9416 | 0.9618 | 0.9006 | 41.1% | 9.8% | 11.7k | 114.0k | 0.019 | 0.9370 | 0.9569 | 0.8955 | 41.2% | 9.7% | 11.6k | 113.7k | 0.018 | 0.9173 | 0.9359 | 0.8786 | 41.5% | 10.5% | 11.4k | 121.6k |
| 0.05 | 0.050 | 0.9280 | 0.9478 | 0.8878 | 41.6% | 8.5% | 16.9k | 105.8k | 0.047 | 0.9206 | 0.9398 | 0.8797 | 41.8% | 8.8% | 16.4k | 108.2k | 0.048 | 0.8786 | 0.8965 | 0.8425 | 42.6% | 10.3% | 16.6k | 124.4k |
| 0.1 | 0.099 | 0.9098 | 0.9290 | 0.8707 | 42.2% | 7.1% | 25.4k | 100.2k | 0.096 | 0.8983 | 0.9171 | 0.8589 | 42.7% | 8.4% | 24.8k | 112.7k | 0.100 | 0.8349 | 0.8528 | 0.8027 | 44.4% | 10.0% | 25.5k | 130.4k |
| 0.15 | 0.148 | 0.8934 | 0.9124 | 0.8556 | 42.9% | 6.8% | 33.8k | 104.6k | 0.146 | 0.8781 | 0.8966 | 0.8401 | 43.7% | 8.1% | 33.5k | 119.0k | 0.150 | 0.8041 | 0.8216 | 0.7741 | 46.3% | 9.8% | 34.2k | 136.8k |
| 0.2 | 0.199 | 0.8769 | 0.8955 | 0.8403 | 43.6% | 6.9% | 42.5k | 114.4k | 0.196 | 0.8615 | 0.8797 | 0.8247 | 44.4% | 7.9% | 42.0k | 125.0k | 0.202 | 0.7796 | 0.7969 | 0.7506 | 48.0% | 9.6% | 43.1k | 143.3k |
| 0.25 | 0.249 | 0.8619 | 0.8803 | 0.8261 | 44.4% | 7.1% | 51.1k | 125.6k | 0.246 | 0.8463 | 0.8642 | 0.8108 | 45.0% | 7.7% | 50.7k | 131.9k | 0.253 | 0.7599 | 0.7770 | 0.7315 | 49.4% | 9.4% | 51.8k | 150.2k |
| 0.3 | 0.298 | 0.8475 | 0.8656 | 0.8125 | 45.0% | 7.3% | 59.5k | 136.5k | 0.297 | 0.8325 | 0.8505 | 0.7985 | 45.5% | 7.8% | 59.5k | 140.9k | 0.303 | 0.7440 | 0.7611 | 0.7159 | 50.7% | 9.3% | 60.5k | 157.8k |
| 0.35 | 0.347 | 0.8353 | 0.8532 | 0.8010 | 45.6% | 7.6% | 68.0k | 147.2k | 0.348 | 0.8202 | 0.8380 | 0.7873 | 46.0% | 7.9% | 68.2k | 151.3k | 0.354 | 0.7310 | 0.7480 | 0.7032 | 51.6% | 9.2% | 69.3k | 165.6k |
| 0.4 | 0.397 | 0.8235 | 0.8413 | 0.7902 | 46.2% | 7.8% | 76.7k | 158.5k | 0.396 | 0.8094 | 0.8270 | 0.7775 | 46.5% | 8.2% | 76.5k | 162.3k | 0.405 | 0.7207 | 0.7376 | 0.6931 | 52.3% | 9.1% | 78.0k | 173.4k |
| 0.45 | 0.446 | 0.8128 | 0.8305 | 0.7802 | 46.7% | 8.0% | 85.1k | 169.1k | 0.446 | 0.7994 | 0.8171 | 0.7686 | 47.0% | 8.4% | 85.0k | 172.8k | 0.456 | 0.7125 | 0.7294 | 0.6850 | 52.7% | 9.0% | 86.8k | 181.5k |
| 0.5 | 0.495 | 0.8027 | 0.8204 | 0.7709 | 47.3% | 8.2% | 93.5k | 179.3k | 0.496 | 0.7903 | 0.8080 | 0.7604 | 47.4% | 8.5% | 93.8k | 183.2k | 0.507 | 0.7063 | 0.7232 | 0.6788 | 53.0% | 9.0% | 95.6k | 189.8k |
| 0.55 | 0.545 | 0.7931 | 0.8106 | 0.7618 | 47.7% | 8.3% | 102.1k | 189.5k | 0.547 | 0.7817 | 0.7992 | 0.7526 | 47.8% | 8.6% | 102.5k | 192.9k | 0.558 | 0.7017 | 0.7188 | 0.6743 | 53.1% | 9.0% | 104.4k | 198.4k |
| 0.6 | 0.595 | 0.7841 | 0.8017 | 0.7537 | 48.2% | 8.5% | 110.8k | 199.6k | 0.596 | 0.7742 | 0.7916 | 0.7457 | 48.1% | 8.7% | 110.9k | 202.2k | 0.610 | 0.6987 | 0.7158 | 0.6712 | 53.1% | 8.9% | 113.4k | 207.0k |
| 0.65 | 0.647 | 0.7757 | 0.7933 | 0.7461 | 48.6% | 8.6% | 119.7k | 209.6k | 0.646 | 0.7674 | 0.7848 | 0.7396 | 48.4% | 8.8% | 119.5k | 211.4k | 0.663 | 0.6968 | 0.7140 | 0.6694 | 53.1% | 8.9% | 122.5k | 215.9k |
| 0.7 | 0.697 | 0.7682 | 0.7858 | 0.7393 | 48.9% | 8.7% | 128.4k | 219.3k | 0.696 | 0.7612 | 0.7786 | 0.7341 | 48.8% | 8.8% | 128.2k | 220.6k | 0.714 | 0.6960 | 0.7132 | 0.6686 | 53.0% | 8.9% | 131.3k | 224.7k |
| 0.75 | 0.747 | 0.7612 | 0.7787 | 0.7329 | 49.2% | 8.7% | 137.0k | 228.7k | 0.746 | 0.7561 | 0.7737 | 0.7295 | 49.0% | 8.8% | 136.8k | 229.6k | 0.763 | 0.6960 | 0.7132 | 0.6687 | 53.0% | 8.9% | 139.7k | 233.0k |
| 0.8 | 0.799 | 0.7550 | 0.7726 | 0.7274 | 49.4% | 8.8% | 145.9k | 238.2k | 0.797 | 0.7515 | 0.7691 | 0.7253 | 49.2% | 8.9% | 145.5k | 238.6k | 0.810 | 0.6971 | 0.7143 | 0.6698 | 52.7% | 8.9% | 147.7k | 241.0k |
| 0.85 | 0.850 | 0.7490 | 0.7667 | 0.7224 | 49.5% | 8.9% | 154.7k | 247.8k | 0.849 | 0.7475 | 0.7651 | 0.7217 | 49.4% | 8.9% | 154.4k | 247.7k | 0.857 | 0.7001 | 0.7173 | 0.6729 | 52.4% | 8.9% | 155.8k | 249.2k |
| 0.9 | 0.899 | 0.7447 | 0.7623 | 0.7191 | 49.5% | 8.9% | 163.1k | 256.6k | 0.898 | 0.7444 | 0.7620 | 0.7189 | 49.5% | 8.9% | 163.0k | 256.4k | 0.904 | 0.7059 | 0.7233 | 0.6790 | 51.6% | 8.9% | 164.0k | 257.7k |
| 0.95 | 0.949 | 0.7423 | 0.7598 | 0.7170 | 49.6% | 8.9% | 171.7k | 265.3k | 0.949 | 0.7426 | 0.7601 | 0.7173 | 49.6% | 8.9% | 171.8k | 265.3k | 0.953 | 0.7168 | 0.7342 | 0.6903 | 50.5% | 9.0% | 172.3k | 266.4k |
| 1.0 | 1.000 | 0.7417 | 0.7592 | 0.7165 | 49.6% | 8.9% | 180.5k | 274.0k | 1.000 | 0.7417 | 0.7592 | 0.7165 | 49.6% | 8.9% | 180.5k | 274.0k | 1.000 | 0.7417 | 0.7592 | 0.7165 | 49.6% | 8.9% | 180.5k | 274.0k |

Speed-up of g_is over ref_L1 in multiply-adds per token, evaluation subset **clean** (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | 1.26x / 1.17x (0.90)* | 1.34x / 1.22x (0.84)* | 1.41x / 1.26x (0.80)* | 1.55x / 1.34x (0.72)* |
| ent | 1.26x / 1.17x (0.89)* | 1.35x / 1.22x (0.84)* | 1.42x / 1.26x (0.79)* | 1.55x / 1.34x (0.72)* |
| count | 1.26x / 1.17x (0.90)* | 1.34x / 1.22x (0.84)* | 1.42x / 1.26x (0.79)* | 1.57x / 1.35x (0.71)* |
| lin | 1.24x / 1.16x (0.91)* | 1.34x / 1.22x (0.84)* | 1.42x / 1.26x (0.79)* | 1.56x / 1.34x (0.71)* |
| mlp | 1.27x / 1.17x (0.89)* | 1.36x / 1.23x (0.83)* | 1.44x / 1.27x (0.78)* | 1.60x / 1.36x (0.70)* |
| mlptok | 1.27x / 1.18x (0.89)* | 1.38x / 1.24x (0.82)* | 1.48x / 1.29x (0.76)* | 1.67x / 1.39x (0.66)* |
| mlph | 1.28x / 1.18x (0.88)* | 1.39x / 1.25x (0.81)* | 1.50x / 1.30x (0.75)* | 1.70x / 1.40x (0.65)* |
| oracle | 3.42x / 1.90x (0.30)* | 3.58x / 1.93x (0.28)* | 3.76x / 1.96x (0.27)* | 4.14x / 2.02x (0.24)* |

Speed-up of g_is over ref_L1 in multiply-adds per token, evaluation subset **strict** (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | 1.26x / 1.17x (0.90)* | 1.33x / 1.21x (0.84)* | 1.40x / 1.25x (0.80)* | 1.54x / 1.33x (0.72)* |
| ent | 1.26x / 1.17x (0.90)* | 1.34x / 1.21x (0.84)* | 1.41x / 1.25x (0.79)* | 1.55x / 1.33x (0.72)* |
| count | 1.26x / 1.16x (0.90)* | 1.34x / 1.21x (0.84)* | 1.42x / 1.26x (0.79)* | 1.57x / 1.34x (0.71)* |
| lin | 1.24x / 1.16x (0.91)* | 1.34x / 1.21x (0.84)* | 1.41x / 1.25x (0.79)* | 1.56x / 1.33x (0.72)* |
| mlp | 1.27x / 1.17x (0.89)* | 1.36x / 1.22x (0.83)* | 1.44x / 1.27x (0.78)* | 1.59x / 1.35x (0.70)* |
| mlptok | 1.27x / 1.17x (0.89)* | 1.37x / 1.23x (0.82)* | 1.47x / 1.28x (0.76)* | 1.66x / 1.38x (0.67)* |
| mlph | 1.28x / 1.18x (0.88)* | 1.39x / 1.24x (0.81)* | 1.49x / 1.30x (0.75)* | 1.69x / 1.39x (0.66)* |
| oracle | 3.41x / 1.88x (0.30)* | 3.57x / 1.91x (0.29)* | 3.75x / 1.94x (0.27)* | 4.12x / 1.99x (0.24)* |

Speed-up of g_is over ref_L1 in multiply-adds per token, evaluation subset **all** (CONTAMINATED) (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | 1.26x / 1.17x (0.90)* | 1.36x / 1.23x (0.83)* | 1.44x / 1.28x (0.78)* | 1.60x / 1.37x (0.69)* |
| ent | 1.26x / 1.17x (0.90)* | 1.36x / 1.23x (0.83)* | 1.44x / 1.28x (0.78)* | 1.60x / 1.37x (0.69)* |
| count | 1.25x / 1.16x (0.91)* | 1.35x / 1.22x (0.83)* | 1.43x / 1.27x (0.78)* | 1.61x / 1.37x (0.69)* |
| lin | 1.24x / 1.16x (0.91)* | 1.36x / 1.23x (0.83)* | 1.44x / 1.27x (0.78)* | 1.61x / 1.36x (0.69)* |
| mlp | 1.26x / 1.17x (0.90)* | 1.36x / 1.23x (0.82)* | 1.45x / 1.28x (0.77)* | 1.63x / 1.37x (0.68)* |
| mlptok | 1.26x / 1.17x (0.89)* | 1.38x / 1.24x (0.81)* | 1.49x / 1.30x (0.75)* | 1.71x / 1.41x (0.65)* |
| mlph | 1.27x / 1.18x (0.89)* | 1.40x / 1.25x (0.80)* | 1.51x / 1.31x (0.74)* | 1.73x / 1.42x (0.64)* |
| oracle | 3.64x / 1.97x (0.28)* | 3.83x / 2.00x (0.26)* | 4.04x / 2.04x (0.25)* | 4.45x / 2.09x (0.22)* |

Gain of the full exit per token (bits, evaluation subset clean): mean 0.906 (positive part 1.098, negative part -0.192); full exit better by > 0.1 bit on 66.7% of tokens, by > 1 bit on 34.6%; cheap exit better by > 0.1 bit on 21.2%. Share of the positive gain in the top 10% / 20% / 50% of tokens: 47% / 68% / 96%. Both exits pick the same greedy token on 62.4% of tokens.

| cheap head's top probability | share of tokens | bits/token cheap | bits/token full | top-1 cheap | top-1 full | same greedy token |
|---|---|---|---|---|---|---|
| 0.00–0.10 | 4.3% | 7.826 | 5.387 | 7.4% | 26.7% | 17.7% |
| 0.10–0.20 | 18.3% | 5.994 | 4.553 | 15.5% | 29.9% | 34.0% |
| 0.20–0.30 | 19.6% | 4.892 | 3.794 | 23.6% | 36.4% | 47.4% |
| 0.30–0.40 | 14.8% | 4.104 | 3.270 | 33.9% | 44.0% | 60.8% |
| 0.40–0.50 | 11.5% | 3.501 | 2.823 | 44.1% | 51.8% | 71.6% |
| 0.50–0.60 | 7.9% | 2.951 | 2.365 | 54.2% | 59.3% | 81.2% |
| 0.60–0.70 | 7.1% | 2.518 | 2.015 | 63.8% | 67.1% | 89.5% |
| 0.70–0.80 | 6.0% | 2.133 | 1.714 | 71.6% | 73.1% | 94.1% |
| 0.80–0.90 | 5.3% | 1.102 | 0.887 | 86.8% | 87.3% | 98.5% |
| 0.90–0.95 | 2.7% | 0.511 | 0.424 | 94.1% | 94.3% | 99.7% |
| 0.95–0.99 | 1.6% | 0.202 | 0.170 | 98.0% | 98.1% | 99.9% |
| 0.99–1.00 | 0.9% | 0.025 | 0.035 | 99.8% | 99.7% | 99.9% |

Rank correlation of each gate's score with the realised gain (held-out threshold part): top 0.285, ent 0.271, count 0.288, lin 0.281, mlp 0.301, mlptok 0.353, mlph 0.364. Held-out data used: held-out targets in stories that do not occur in the index slice (0.868 of the held-out slice).

### Curve of g_isE  (multiply-adds per token: {'always': 8704, 'skip': 0, 'full': 172160, 'tail': 1048576}; headline subset: clean)

Reference ref_L1: clean: 0.7451 bits/byte, 204.9k multiply-adds/token head-only, 299.1k with the tail at its teacher-forced rate; strict: 0.7628 bits/byte, 204.9k multiply-adds/token head-only, 304.3k with the tail at its teacher-forced rate; all: 0.7192 bits/byte, 204.9k multiply-adds/token head-only, 300.0k with the tail at its teacher-forced rate.

| target fraction | top: full-exit fraction (clean) | bits/byte clean | strict | all | top-1 | tail rate | madds head-only | madds exact | mlptok: full-exit fraction (clean) | bits/byte clean | strict | all | top-1 | tail rate | madds head-only | madds exact | oracle: full-exit fraction (clean) | bits/byte clean | strict | all | top-1 | tail rate | madds head-only | madds exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | 0.7872 | 0.8060 | 0.7598 | 47.3% | 8.4% | 8.7k | 97.0k | 0.000 | 0.7872 | 0.8060 | 0.7598 | 47.3% | 8.4% | 8.7k | 97.0k | 0.000 | 0.7872 | 0.8060 | 0.7598 | 47.3% | 8.4% | 8.7k | 97.0k |
| 0.02 | 0.018 | 0.7844 | 0.8031 | 0.7571 | 47.5% | 8.2% | 11.8k | 97.7k | 0.017 | 0.7830 | 0.8016 | 0.7558 | 47.5% | 8.3% | 11.7k | 98.4k | 0.018 | 0.7681 | 0.7860 | 0.7419 | 47.8% | 8.5% | 11.8k | 101.2k |
| 0.05 | 0.045 | 0.7819 | 0.8004 | 0.7546 | 47.6% | 7.7% | 16.5k | 97.1k | 0.043 | 0.7791 | 0.7975 | 0.7519 | 47.7% | 8.0% | 16.1k | 100.3k | 0.047 | 0.7510 | 0.7684 | 0.7255 | 48.5% | 8.6% | 16.8k | 106.6k |
| 0.1 | 0.092 | 0.7784 | 0.7969 | 0.7513 | 47.8% | 7.3% | 24.6k | 100.8k | 0.089 | 0.7743 | 0.7925 | 0.7472 | 47.9% | 7.9% | 24.0k | 106.8k | 0.096 | 0.7311 | 0.7482 | 0.7062 | 49.7% | 8.5% | 25.3k | 114.8k |
| 0.15 | 0.140 | 0.7753 | 0.7937 | 0.7482 | 48.0% | 7.3% | 32.8k | 108.9k | 0.135 | 0.7701 | 0.7881 | 0.7432 | 48.1% | 7.9% | 31.9k | 114.9k | 0.146 | 0.7170 | 0.7339 | 0.6923 | 50.8% | 8.5% | 33.8k | 122.7k |
| 0.2 | 0.188 | 0.7720 | 0.7903 | 0.7451 | 48.2% | 7.4% | 41.1k | 118.8k | 0.184 | 0.7663 | 0.7844 | 0.7396 | 48.3% | 8.0% | 40.4k | 124.0k | 0.195 | 0.7063 | 0.7231 | 0.6817 | 51.7% | 8.4% | 42.3k | 130.8k |
| 0.25 | 0.237 | 0.7691 | 0.7873 | 0.7422 | 48.4% | 7.6% | 49.5k | 129.4k | 0.234 | 0.7630 | 0.7810 | 0.7364 | 48.5% | 8.0% | 48.9k | 133.0k | 0.245 | 0.6982 | 0.7149 | 0.6736 | 52.5% | 8.4% | 50.8k | 139.0k |
| 0.3 | 0.286 | 0.7666 | 0.7847 | 0.7397 | 48.6% | 7.9% | 58.0k | 140.5k | 0.283 | 0.7602 | 0.7782 | 0.7337 | 48.6% | 8.1% | 57.4k | 142.1k | 0.294 | 0.6920 | 0.7087 | 0.6675 | 53.0% | 8.4% | 59.4k | 147.4k |
| 0.35 | 0.335 | 0.7640 | 0.7820 | 0.7372 | 48.7% | 8.1% | 66.4k | 151.1k | 0.334 | 0.7574 | 0.7754 | 0.7311 | 48.8% | 8.1% | 66.2k | 151.2k | 0.345 | 0.6874 | 0.7041 | 0.6629 | 53.3% | 8.4% | 68.1k | 155.9k |
| 0.4 | 0.385 | 0.7617 | 0.7797 | 0.7350 | 48.9% | 8.2% | 75.0k | 161.4k | 0.385 | 0.7552 | 0.7732 | 0.7290 | 48.9% | 8.2% | 75.0k | 160.6k | 0.396 | 0.6841 | 0.7008 | 0.6596 | 53.5% | 8.4% | 76.9k | 164.8k |
| 0.45 | 0.435 | 0.7592 | 0.7771 | 0.7324 | 49.0% | 8.4% | 83.6k | 171.8k | 0.437 | 0.7532 | 0.7712 | 0.7271 | 49.0% | 8.3% | 84.0k | 170.8k | 0.448 | 0.6819 | 0.6986 | 0.6574 | 53.5% | 8.4% | 85.8k | 173.8k |
| 0.5 | 0.485 | 0.7567 | 0.7747 | 0.7301 | 49.2% | 8.5% | 92.1k | 181.7k | 0.488 | 0.7512 | 0.7691 | 0.7252 | 49.1% | 8.4% | 92.8k | 181.0k | 0.500 | 0.6807 | 0.6974 | 0.6562 | 53.6% | 8.4% | 94.8k | 182.9k |
| 0.55 | 0.535 | 0.7545 | 0.7723 | 0.7279 | 49.3% | 8.7% | 100.8k | 191.5k | 0.539 | 0.7496 | 0.7673 | 0.7236 | 49.2% | 8.5% | 101.5k | 191.0k | 0.554 | 0.6801 | 0.6969 | 0.6556 | 53.6% | 8.4% | 104.1k | 192.4k |
| 0.6 | 0.585 | 0.7525 | 0.7704 | 0.7260 | 49.4% | 8.7% | 109.4k | 201.0k | 0.590 | 0.7480 | 0.7658 | 0.7221 | 49.2% | 8.7% | 110.3k | 201.2k | 0.606 | 0.6801 | 0.6969 | 0.6556 | 53.6% | 8.4% | 113.0k | 201.4k |
| 0.65 | 0.635 | 0.7505 | 0.7683 | 0.7240 | 49.5% | 8.8% | 118.1k | 210.5k | 0.640 | 0.7467 | 0.7645 | 0.7209 | 49.3% | 8.8% | 119.0k | 210.8k | 0.657 | 0.6806 | 0.6974 | 0.6562 | 53.5% | 8.4% | 121.7k | 210.3k |
| 0.7 | 0.686 | 0.7485 | 0.7663 | 0.7222 | 49.5% | 8.9% | 126.9k | 219.9k | 0.692 | 0.7455 | 0.7632 | 0.7196 | 49.4% | 8.8% | 127.8k | 220.3k | 0.706 | 0.6820 | 0.6988 | 0.6575 | 53.4% | 8.5% | 130.3k | 219.3k |
| 0.75 | 0.738 | 0.7466 | 0.7644 | 0.7204 | 49.5% | 8.9% | 135.7k | 229.2k | 0.744 | 0.7443 | 0.7621 | 0.7186 | 49.4% | 8.9% | 136.8k | 229.7k | 0.756 | 0.6845 | 0.7013 | 0.6601 | 53.2% | 8.5% | 138.9k | 228.2k |
| 0.8 | 0.789 | 0.7448 | 0.7626 | 0.7188 | 49.6% | 8.9% | 144.6k | 238.3k | 0.796 | 0.7434 | 0.7611 | 0.7177 | 49.5% | 8.9% | 145.8k | 239.0k | 0.805 | 0.6885 | 0.7053 | 0.6641 | 52.9% | 8.6% | 147.2k | 237.1k |
| 0.85 | 0.841 | 0.7434 | 0.7611 | 0.7176 | 49.6% | 9.0% | 153.4k | 247.3k | 0.846 | 0.7426 | 0.7604 | 0.7170 | 49.5% | 8.9% | 154.4k | 247.9k | 0.855 | 0.6946 | 0.7114 | 0.6702 | 52.3% | 8.7% | 155.8k | 246.6k |
| 0.9 | 0.892 | 0.7422 | 0.7600 | 0.7165 | 49.6% | 9.0% | 162.3k | 256.3k | 0.897 | 0.7420 | 0.7598 | 0.7165 | 49.5% | 8.9% | 163.2k | 256.9k | 0.903 | 0.7033 | 0.7203 | 0.6789 | 51.5% | 8.8% | 164.2k | 256.2k |
| 0.95 | 0.946 | 0.7416 | 0.7593 | 0.7160 | 49.6% | 9.0% | 171.5k | 265.6k | 0.949 | 0.7417 | 0.7594 | 0.7161 | 49.5% | 9.0% | 172.1k | 265.9k | 0.952 | 0.7163 | 0.7334 | 0.6917 | 50.4% | 8.9% | 172.6k | 265.8k |
| 1.0 | 1.000 | 0.7413 | 0.7590 | 0.7158 | 49.6% | 9.0% | 180.9k | 274.9k | 1.000 | 0.7413 | 0.7590 | 0.7158 | 49.6% | 9.0% | 180.9k | 274.9k | 1.000 | 0.7413 | 0.7590 | 0.7158 | 49.6% | 9.0% | 180.9k | 274.9k |

Speed-up of g_isE over ref_L1 in multiply-adds per token, evaluation subset **clean** (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | 1.43x / 1.26x (0.78)* | 1.71x / 1.41x (0.65)* | 2.08x / 1.58x (0.52)* | 3.26x / 2.04x (0.31)* |
| ent | 1.42x / 1.25x (0.79)* | 1.68x / 1.39x (0.66)* | 1.98x / 1.52x (0.55)* | 2.92x / 1.85x (0.36)* |
| count | 1.46x / 1.28x (0.76)* | 1.80x / 1.44x (0.61)* | 2.20x / 1.61x (0.49)* | 3.46x / 1.98x (0.29)* |
| lin | 1.46x / 1.28x (0.76)* | 1.80x / 1.45x (0.61)* | 2.25x / 1.64x (0.48)* | 3.63x / 2.07x (0.28)* |
| mlp | 1.49x / 1.30x (0.75)* | 1.86x / 1.47x (0.59)* | 2.31x / 1.66x (0.47)* | 3.67x / 2.13x (0.27)* |
| mlptok | 1.56x / 1.34x (0.71)* | 2.07x / 1.59x (0.52)* | 2.71x / 1.85x (0.39)* | 4.70x / 2.35x (0.20)* |
| mlph | 1.51x / 1.32x (0.74)* | 2.02x / 1.57x (0.54)* | 2.69x / 1.83x (0.39)* | 4.94x / 2.36x (0.19)* |
| oracle | 10.63x / 2.74x (0.06)* | 11.96x / 2.80x (0.05)* | 13.17x / 2.84x (0.04)* | 16.20x / 2.93x (0.02)* |

Speed-up of g_isE over ref_L1 in multiply-adds per token, evaluation subset **strict** (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | 1.41x / 1.25x (0.79)* | 1.68x / 1.39x (0.66)* | 2.04x / 1.55x (0.53)* | 3.14x / 1.97x (0.33)* |
| ent | 1.40x / 1.24x (0.80)* | 1.66x / 1.37x (0.67)* | 1.94x / 1.49x (0.56)* | 2.81x / 1.79x (0.37)* |
| count | 1.45x / 1.27x (0.77)* | 1.78x / 1.42x (0.62)* | 2.17x / 1.58x (0.50)* | 3.36x / 1.92x (0.30)* |
| lin | 1.45x / 1.27x (0.77)* | 1.78x / 1.43x (0.62)* | 2.21x / 1.60x (0.49)* | 3.51x / 2.01x (0.29)* |
| mlp | 1.48x / 1.28x (0.75)* | 1.83x / 1.45x (0.60)* | 2.27x / 1.63x (0.47)* | 3.54x / 2.06x (0.29)* |
| mlptok | 1.55x / 1.32x (0.72)* | 2.04x / 1.56x (0.53)* | 2.62x / 1.80x (0.40)* | 4.50x / 2.26x (0.21)* |
| mlph | 1.49x / 1.30x (0.75)* | 1.99x / 1.54x (0.55)* | 2.63x / 1.78x (0.40)* | 4.70x / 2.27x (0.20)* |
| oracle | 10.54x / 2.65x (0.06)* | 11.86x / 2.70x (0.05)* | 13.02x / 2.74x (0.04)* | 15.96x / 2.82x (0.02)* |

Speed-up of g_isE over ref_L1 in multiply-adds per token, evaluation subset **all** (CONTAMINATED) (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | 1.43x / 1.26x (0.78)* | 1.74x / 1.42x (0.63)* | 2.14x / 1.61x (0.51)* | 3.42x / 2.09x (0.30)* |
| ent | 1.42x / 1.26x (0.79)* | 1.70x / 1.40x (0.65)* | 2.02x / 1.54x (0.54)* | 3.03x / 1.87x (0.34)* |
| count | 1.45x / 1.27x (0.77)* | 1.82x / 1.45x (0.60)* | 2.25x / 1.62x (0.48)* | 3.58x / 2.00x (0.28)* |
| lin | 1.47x / 1.28x (0.76)* | 1.84x / 1.46x (0.60)* | 2.29x / 1.65x (0.47)* | 3.79x / 2.11x (0.26)* |
| mlp | 1.51x / 1.30x (0.74)* | 1.90x / 1.49x (0.58)* | 2.37x / 1.69x (0.45)* | 3.84x / 2.17x (0.26)* |
| mlptok | 1.56x / 1.34x (0.71)* | 2.09x / 1.60x (0.52)* | 2.75x / 1.86x (0.38)* | 4.90x / 2.37x (0.19)* |
| mlph | 1.48x / 1.30x (0.76)* | 2.00x / 1.56x (0.54)* | 2.71x / 1.82x (0.39)* | 5.12x / 2.36x (0.18)* |
| oracle | 10.71x / 2.71x (0.06)* | 12.08x / 2.76x (0.05)* | 13.38x / 2.80x (0.04)* | 16.55x / 2.88x (0.02)* |

Gain of the full exit per token (bits, evaluation subset clean): mean 0.193 (positive part 0.450, negative part -0.257); full exit better by > 0.1 bit on 47.4% of tokens, by > 1 bit on 15.2%; cheap exit better by > 0.1 bit on 32.7%. Share of the positive gain in the top 10% / 20% / 50% of tokens: 53% / 76% / 99%. Both exits pick the same greedy token on 75.3% of tokens.

| cheap head's top probability | share of tokens | bits/token cheap | bits/token full | top-1 cheap | top-1 full | same greedy token |
|---|---|---|---|---|---|---|
| 0.00–0.10 | 2.1% | 6.857 | 6.241 | 12.1% | 19.2% | 32.3% |
| 0.10–0.20 | 11.0% | 5.696 | 5.385 | 15.6% | 19.8% | 44.1% |
| 0.20–0.30 | 15.5% | 4.628 | 4.375 | 24.1% | 28.3% | 56.2% |
| 0.30–0.40 | 15.3% | 3.858 | 3.647 | 33.6% | 36.7% | 67.1% |
| 0.40–0.50 | 12.9% | 3.300 | 3.116 | 42.7% | 45.2% | 77.3% |
| 0.50–0.60 | 10.4% | 2.849 | 2.682 | 52.5% | 53.8% | 86.2% |
| 0.60–0.70 | 8.5% | 2.461 | 2.297 | 61.9% | 62.3% | 93.1% |
| 0.70–0.80 | 7.6% | 1.955 | 1.833 | 72.1% | 72.1% | 96.6% |
| 0.80–0.90 | 7.3% | 1.311 | 1.220 | 82.9% | 83.0% | 99.0% |
| 0.90–0.95 | 4.0% | 0.699 | 0.646 | 91.9% | 91.9% | 99.8% |
| 0.95–0.99 | 3.4% | 0.355 | 0.333 | 96.5% | 96.5% | 99.9% |
| 0.99–1.00 | 1.8% | 0.084 | 0.081 | 99.3% | 99.3% | 100.0% |

Rank correlation of each gate's score with the realised gain (held-out threshold part): top 0.103, ent 0.086, count 0.087, lin 0.106, mlp 0.109, mlptok 0.136, mlph 0.128. Held-out data used: held-out targets in stories that do not occur in the index slice (0.868 of the held-out slice).

### Curve of g_isS  (multiply-adds per token: {'always': 8320, 'skip': 0, 'full': 188544, 'tail': 1048576}; headline subset: clean)

Reference ref_L1: clean: 0.7451 bits/byte, 204.9k multiply-adds/token head-only, 299.1k with the tail at its teacher-forced rate; strict: 0.7628 bits/byte, 204.9k multiply-adds/token head-only, 304.3k with the tail at its teacher-forced rate; all: 0.7192 bits/byte, 204.9k multiply-adds/token head-only, 300.0k with the tail at its teacher-forced rate.

| theta | top: full-exit fraction (clean) | bits/byte clean | strict | all | top-1 | tail rate | madds head-only | madds exact |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | 0.9627 | 0.9831 | 0.9215 | 40.4% | 10.8% | 8.3k | 121.7k |
| 0.1 | 0.023 | 0.9053 | 0.9231 | 0.8672 | 42.0% | 6.9% | 12.7k | 84.6k |
| 0.2 | 0.147 | 0.8198 | 0.8375 | 0.7878 | 46.0% | 7.4% | 36.1k | 113.8k |
| 0.3 | 0.299 | 0.7848 | 0.8026 | 0.7550 | 48.0% | 8.3% | 64.8k | 151.8k |
| 0.4 | 0.445 | 0.7695 | 0.7876 | 0.7409 | 48.7% | 8.8% | 92.3k | 184.8k |
| 0.5 | 0.568 | 0.7617 | 0.7798 | 0.7340 | 49.1% | 9.0% | 115.4k | 210.2k |
| 0.6 | 0.667 | 0.7579 | 0.7759 | 0.7304 | 49.1% | 9.1% | 134.0k | 229.8k |
| 0.7 | 0.749 | 0.7556 | 0.7737 | 0.7284 | 49.2% | 9.2% | 149.5k | 245.6k |
| 0.8 | 0.825 | 0.7543 | 0.7723 | 0.7273 | 49.2% | 9.2% | 163.8k | 260.1k |
| 0.9 | 0.900 | 0.7534 | 0.7714 | 0.7266 | 49.1% | 9.2% | 178.1k | 274.4k |
| 1.01 | 1.000 | 0.7531 | 0.7711 | 0.7265 | 49.2% | 9.2% | 196.9k | 293.2k |

Speed-up of g_isS over ref_L1 in multiply-adds per token, evaluation subset **clean** (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | not reached | not reached | 1.32x / 1.19x (0.78)* | 1.94x / 1.50x (0.51)* |

Speed-up of g_isS over ref_L1 in multiply-adds per token, evaluation subset **strict** (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | not reached | not reached | 1.28x / 1.16x (0.81)* | 1.90x / 1.47x (0.53)* |

Speed-up of g_isS over ref_L1 in multiply-adds per token, evaluation subset **all** (CONTAMINATED) (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | not reached | not reached | 1.43x / 1.25x (0.72)* | 2.09x / 1.56x (0.47)* |

### Curve of g_isS2E  (multiply-adds per token: {'always': 8704, 'skip': 0, 'full': 188544, 'tail': 1048576}; headline subset: clean)

Reference ref_L1: clean: 0.7451 bits/byte, 204.9k multiply-adds/token head-only, 299.1k with the tail at its teacher-forced rate; strict: 0.7628 bits/byte, 204.9k multiply-adds/token head-only, 304.3k with the tail at its teacher-forced rate; all: 0.7192 bits/byte, 204.9k multiply-adds/token head-only, 300.0k with the tail at its teacher-forced rate.

| theta | top: full-exit fraction (clean) | bits/byte clean | strict | all | top-1 | tail rate | madds head-only | madds exact |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | 0.7932 | 0.8124 | 0.7657 | 47.1% | 8.5% | 8.7k | 97.9k |
| 0.1 | 0.020 | 0.7972 | 0.8160 | 0.7692 | 46.8% | 8.1% | 12.5k | 97.9k |
| 0.2 | 0.129 | 0.7798 | 0.7979 | 0.7521 | 47.7% | 7.2% | 33.0k | 109.0k |
| 0.3 | 0.283 | 0.7648 | 0.7828 | 0.7378 | 48.6% | 7.9% | 62.0k | 145.2k |
| 0.4 | 0.434 | 0.7558 | 0.7737 | 0.7290 | 49.2% | 8.5% | 90.5k | 179.7k |
| 0.5 | 0.563 | 0.7506 | 0.7684 | 0.7240 | 49.4% | 8.8% | 114.9k | 207.3k |
| 0.6 | 0.666 | 0.7469 | 0.7647 | 0.7206 | 49.6% | 8.9% | 134.2k | 227.9k |
| 0.7 | 0.751 | 0.7442 | 0.7619 | 0.7181 | 49.6% | 9.0% | 150.2k | 244.5k |
| 0.8 | 0.828 | 0.7426 | 0.7603 | 0.7167 | 49.6% | 9.0% | 164.9k | 259.5k |
| 0.9 | 0.903 | 0.7412 | 0.7588 | 0.7155 | 49.6% | 9.0% | 178.9k | 273.7k |
| 1.01 | 1.000 | 0.7408 | 0.7584 | 0.7152 | 49.6% | 9.0% | 197.2k | 292.1k |

Speed-up of g_isS2E over ref_L1 in multiply-adds per token, evaluation subset **clean** (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | 1.41x / 1.25x (0.72)* | 1.74x / 1.42x (0.58)* | 2.18x / 1.63x (0.45)* | 3.33x / 2.07x (0.28)* |

Speed-up of g_isS2E over ref_L1 in multiply-adds per token, evaluation subset **strict** (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | 1.40x / 1.23x (0.73)* | 1.71x / 1.40x (0.59)* | 2.13x / 1.59x (0.46)* | 3.23x / 2.01x (0.29)* |

Speed-up of g_isS2E over ref_L1 in multiply-adds per token, evaluation subset **all** (CONTAMINATED) (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | 1.43x / 1.26x (0.71)* | 1.80x / 1.45x (0.56)* | 2.28x / 1.67x (0.43)* | 3.46x / 2.10x (0.27)* |

### Curve of mini_c  (multiply-adds per token: {'always': 8320, 'skip': 32768, 'full': 204928, 'tail': 1048576}; headline subset: clean)

Reference mini_plainL1: all: 0.8162 bits/byte, 204.9k multiply-adds/token head-only, 301.5k with the tail at its teacher-forced rate.

| target fraction | top: full-exit fraction (clean) | bits/byte clean | strict | all | top-1 | tail rate | madds head-only | madds exact | mlptok: full-exit fraction (clean) | bits/byte clean | strict | all | top-1 | tail rate | madds head-only | madds exact | oracle: full-exit fraction (clean) | bits/byte clean | strict | all | top-1 | tail rate | madds head-only | madds exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | 0.9696 | 0.9910 | 0.9250 | 40.5% | 10.2% | 41.1k | 148.2k | 0.000 | 0.9696 | 0.9910 | 0.9250 | 40.5% | 10.2% | 41.1k | 148.2k | 0.000 | 0.9696 | 0.9910 | 0.9250 | 40.5% | 10.2% | 41.1k | 148.2k |
| 0.02 | 0.018 | 0.9625 | 0.9837 | 0.9181 | 40.8% | 9.9% | 44.2k | 147.6k | 0.021 | 0.9581 | 0.9791 | 0.9134 | 40.9% | 9.6% | 44.7k | 145.4k | 0.021 | 0.9426 | 0.9628 | 0.8994 | 41.2% | 10.1% | 44.7k | 150.7k |
| 0.05 | 0.041 | 0.9572 | 0.9782 | 0.9130 | 40.9% | 9.1% | 48.1k | 143.9k | 0.050 | 0.9484 | 0.9691 | 0.9039 | 41.3% | 9.1% | 49.7k | 145.3k | 0.047 | 0.9222 | 0.9423 | 0.8808 | 42.0% | 10.0% | 49.2k | 154.3k |
| 0.1 | 0.087 | 0.9479 | 0.9686 | 0.9044 | 41.3% | 8.0% | 56.1k | 140.5k | 0.092 | 0.9367 | 0.9573 | 0.8927 | 42.0% | 9.1% | 56.9k | 152.0k | 0.089 | 0.8994 | 0.9194 | 0.8597 | 43.2% | 9.9% | 56.4k | 160.6k |
| 0.15 | 0.135 | 0.9396 | 0.9600 | 0.8964 | 41.6% | 7.7% | 64.4k | 144.7k | 0.136 | 0.9248 | 0.9454 | 0.8815 | 42.6% | 9.0% | 64.5k | 159.3k | 0.133 | 0.8811 | 0.9009 | 0.8424 | 44.4% | 9.8% | 64.0k | 167.3k |
| 0.2 | 0.185 | 0.9309 | 0.9512 | 0.8884 | 42.1% | 7.7% | 72.9k | 153.8k | 0.176 | 0.9159 | 0.9365 | 0.8735 | 43.0% | 8.9% | 71.4k | 165.2k | 0.180 | 0.8659 | 0.8854 | 0.8277 | 45.5% | 9.8% | 72.1k | 174.5k |
| 0.25 | 0.235 | 0.9220 | 0.9422 | 0.8800 | 42.5% | 7.9% | 81.5k | 164.5k | 0.215 | 0.9088 | 0.9294 | 0.8671 | 43.3% | 8.8% | 78.1k | 170.6k | 0.229 | 0.8531 | 0.8725 | 0.8153 | 46.4% | 9.7% | 80.5k | 182.0k |
| 0.3 | 0.286 | 0.9136 | 0.9337 | 0.8721 | 43.0% | 8.1% | 90.4k | 175.8k | 0.257 | 0.9026 | 0.9230 | 0.8616 | 43.6% | 8.7% | 85.4k | 177.0k | 0.277 | 0.8429 | 0.8623 | 0.8054 | 47.1% | 9.6% | 88.8k | 189.5k |
| 0.35 | 0.339 | 0.9058 | 0.9259 | 0.8647 | 43.4% | 8.4% | 99.5k | 187.3k | 0.308 | 0.8963 | 0.9166 | 0.8558 | 43.8% | 8.7% | 94.1k | 185.0k | 0.326 | 0.8346 | 0.8539 | 0.7971 | 47.7% | 9.5% | 97.3k | 197.2k |
| 0.4 | 0.389 | 0.8989 | 0.9189 | 0.8582 | 43.8% | 8.6% | 108.0k | 198.1k | 0.364 | 0.8900 | 0.9103 | 0.8500 | 44.1% | 8.7% | 103.7k | 194.9k | 0.376 | 0.8279 | 0.8473 | 0.7906 | 48.1% | 9.5% | 105.7k | 205.1k |
| 0.45 | 0.440 | 0.8929 | 0.9129 | 0.8525 | 44.1% | 8.8% | 116.9k | 208.9k | 0.418 | 0.8848 | 0.9050 | 0.8452 | 44.4% | 8.8% | 113.0k | 204.8k | 0.425 | 0.8228 | 0.8421 | 0.7855 | 48.4% | 9.4% | 114.3k | 213.1k |
| 0.5 | 0.490 | 0.8872 | 0.9072 | 0.8472 | 44.4% | 8.9% | 125.5k | 219.1k | 0.468 | 0.8803 | 0.9004 | 0.8411 | 44.6% | 8.9% | 121.7k | 214.8k | 0.476 | 0.8189 | 0.8383 | 0.7816 | 48.6% | 9.4% | 123.1k | 221.8k |
| 0.55 | 0.540 | 0.8820 | 0.9020 | 0.8423 | 44.7% | 9.1% | 134.1k | 229.1k | 0.520 | 0.8760 | 0.8960 | 0.8371 | 44.8% | 8.9% | 130.6k | 224.4k | 0.527 | 0.8162 | 0.8356 | 0.7789 | 48.7% | 9.4% | 131.8k | 230.2k |
| 0.6 | 0.589 | 0.8772 | 0.8971 | 0.8379 | 45.0% | 9.1% | 142.4k | 238.3k | 0.573 | 0.8719 | 0.8920 | 0.8334 | 45.0% | 9.1% | 139.7k | 234.7k | 0.580 | 0.8144 | 0.8339 | 0.7771 | 48.7% | 9.4% | 140.9k | 239.3k |
| 0.65 | 0.635 | 0.8730 | 0.8929 | 0.8340 | 45.2% | 9.2% | 150.5k | 247.1k | 0.627 | 0.8680 | 0.8881 | 0.8298 | 45.2% | 9.2% | 149.1k | 245.1k | 0.634 | 0.8135 | 0.8330 | 0.7762 | 48.7% | 9.4% | 150.3k | 248.7k |
| 0.7 | 0.686 | 0.8689 | 0.8888 | 0.8302 | 45.4% | 9.3% | 159.3k | 256.6k | 0.680 | 0.8648 | 0.8848 | 0.8269 | 45.4% | 9.2% | 158.2k | 254.8k | 0.698 | 0.8134 | 0.8329 | 0.7761 | 48.7% | 9.4% | 161.3k | 259.7k |
| 0.75 | 0.732 | 0.8653 | 0.8853 | 0.8269 | 45.6% | 9.3% | 167.2k | 265.0k | 0.732 | 0.8621 | 0.8820 | 0.8243 | 45.5% | 9.3% | 167.1k | 264.2k | 0.750 | 0.8140 | 0.8335 | 0.7768 | 48.6% | 9.4% | 170.2k | 268.7k |
| 0.8 | 0.781 | 0.8621 | 0.8820 | 0.8239 | 45.7% | 9.4% | 175.6k | 273.8k | 0.783 | 0.8596 | 0.8796 | 0.8221 | 45.6% | 9.3% | 175.9k | 273.4k | 0.801 | 0.8158 | 0.8353 | 0.7786 | 48.4% | 9.4% | 178.9k | 277.7k |
| 0.85 | 0.830 | 0.8590 | 0.8790 | 0.8212 | 45.7% | 9.4% | 184.0k | 282.5k | 0.833 | 0.8575 | 0.8775 | 0.8202 | 45.7% | 9.4% | 184.5k | 282.6k | 0.853 | 0.8193 | 0.8388 | 0.7822 | 48.0% | 9.4% | 187.9k | 286.6k |
| 0.9 | 0.881 | 0.8562 | 0.8762 | 0.8190 | 45.8% | 9.4% | 192.7k | 291.6k | 0.888 | 0.8557 | 0.8757 | 0.8187 | 45.8% | 9.4% | 194.0k | 292.5k | 0.902 | 0.8249 | 0.8445 | 0.7879 | 47.4% | 9.5% | 196.4k | 295.5k |
| 0.95 | 0.931 | 0.8547 | 0.8747 | 0.8178 | 45.8% | 9.4% | 201.4k | 300.4k | 0.946 | 0.8546 | 0.8746 | 0.8178 | 45.8% | 9.4% | 204.0k | 302.8k | 0.953 | 0.8346 | 0.8543 | 0.7977 | 46.6% | 9.5% | 205.1k | 304.6k |
| 1.0 | 1.000 | 0.8540 | 0.8740 | 0.8172 | 45.8% | 9.4% | 213.2k | 312.3k | 1.000 | 0.8540 | 0.8740 | 0.8172 | 45.8% | 9.4% | 213.2k | 312.3k | 1.000 | 0.8540 | 0.8740 | 0.8172 | 45.8% | 9.4% | 213.2k | 312.3k |

Speed-up of mini_c over mini_plainL1 in multiply-adds per token, evaluation subset **all** (CONTAMINATED) (head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):

| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |
|---|---|---|---|---|
| top | not reached | 1.12x / 1.07x (0.83)* | 1.22x / 1.13x (0.74)* | 1.41x / 1.25x (0.60)* |
| ent | not reached | 1.12x / 1.07x (0.83)* | 1.21x / 1.13x (0.74)* | 1.40x / 1.24x (0.61)* |
| count | not reached | 1.11x / 1.06x (0.83)* | 1.21x / 1.13x (0.74)* | 1.42x / 1.25x (0.60)* |
| lin | not reached | 1.09x / 1.05x (0.85)* | 1.20x / 1.12x (0.76)* | 1.40x / 1.24x (0.61)* |
| mlp | not reached | 1.11x / 1.06x (0.84)* | 1.21x / 1.13x (0.74)* | 1.42x / 1.25x (0.60)* |
| mlptok | not reached | 1.14x / 1.08x (0.81)* | 1.28x / 1.17x (0.69)* | 1.55x / 1.33x (0.53)* |
| mlph | not reached | 1.15x / 1.09x (0.79)* | 1.30x / 1.18x (0.68)* | 1.58x / 1.34x (0.51)* |
| oracle | 2.62x / 1.69x (0.21)* | 2.74x / 1.72x (0.20)* | 2.87x / 1.75x (0.18)* | 3.11x / 1.80x (0.14)* |

Gain of the full exit per token (bits, evaluation subset clean): mean 0.491 (positive part 0.662, negative part -0.171); full exit better by > 0.1 bit on 58.4% of tokens, by > 1 bit on 22.6%; cheap exit better by > 0.1 bit on 24.7%. Share of the positive gain in the top 10% / 20% / 50% of tokens: 48% / 70% / 97%. Both exits pick the same greedy token on 71.0% of tokens.

| cheap head's top probability | share of tokens | bits/token cheap | bits/token full | top-1 cheap | top-1 full | same greedy token |
|---|---|---|---|---|---|---|
| 0.00–0.10 | 4.3% | 7.970 | 6.710 | 6.8% | 17.0% | 29.6% |
| 0.10–0.20 | 18.1% | 6.117 | 5.348 | 15.3% | 23.6% | 47.2% |
| 0.20–0.30 | 19.5% | 4.940 | 4.315 | 23.7% | 32.0% | 57.5% |
| 0.30–0.40 | 14.9% | 4.157 | 3.706 | 33.7% | 39.8% | 70.6% |
| 0.40–0.50 | 11.6% | 3.549 | 3.173 | 43.8% | 48.4% | 80.0% |
| 0.50–0.60 | 7.9% | 2.966 | 2.645 | 54.4% | 57.4% | 88.6% |
| 0.60–0.70 | 7.1% | 2.564 | 2.294 | 63.6% | 65.0% | 95.4% |
| 0.70–0.80 | 6.1% | 2.155 | 1.939 | 71.9% | 72.4% | 97.8% |
| 0.80–0.90 | 5.5% | 1.099 | 0.992 | 87.0% | 87.2% | 99.6% |
| 0.90–0.95 | 2.6% | 0.497 | 0.462 | 94.6% | 94.7% | 99.9% |
| 0.95–0.99 | 1.5% | 0.175 | 0.175 | 98.3% | 98.4% | 99.9% |
| 0.99–1.00 | 0.8% | 0.028 | 0.032 | 99.9% | 99.9% | 100.0% |

Rank correlation of each gate's score with the realised gain (held-out threshold part): top 0.249, ent 0.240, count 0.254, lin 0.237, mlp 0.261, mlptok 0.327, mlph 0.333. Held-out data used: all held-out targets.

### Decoding session s0  (cloud CPU child container (4 vCPU; host after the 03:29 restart reports Xeon 2.80 GHz), not target hardware; training queues paused; 1 thread; 50 prompts of 16 tokens, 100 new tokens; best of 3 in each of two passes; prompts: first stories of the evaluation set with >= 40 tokens that are not in the train file (dup = 0))

| configuration | bits/byte clean / strict (teacher-forced) | full-exit fraction (teacher-forced clean / free-running) | exact greedy tok/s (pass 1 / pass 2) | bytes/s (best) | us/token after the first | tails per token | head-only tok/s (pass 1 / pass 2) | head-only us/token after the first | checked against reference |
|---|---|---|---|---|---|---|---|---|---|
| plain:ref_L0 | 0.9611 / 0.9820 |  / 1.000 | 16244 / 16241 | 65257 | 61.7 | 0.233 | 207206 / 249054 | 3.6 | 4/4 |
| plain:ref_L1 | 0.7451 / 0.7628 |  / 1.000 | 12898 / 18538 | 69632 | 50.4 | 0.039 | 18576 / 21004 | 44.0 | 4/4 |
| gated:g_is:always | 0.7417 / 0.7592 | 1.000 / 1.000 | 17466 / 17039 | 65955 | 56.7 | 0.046 | 20449 / 33384 | 29.1 | 4/4 |
| gated:g_is:never | 0.9561 / 0.9767 | 0.000 / 0.000 | 14539 / 17675 | 70397 | 56.5 | 0.227 | 166643 / 273679 | 3.0 | 4/4 |
| gated:g_is:top:0.5 | 0.8027 / 0.8204 | 0.495 / 0.557 | 17367 / 27565 | 102524 | 35.9 | 0.057 | 26531 / 51790 | 18.7 | 4/4 |
| gated:g_is:top:0.8 | 0.7550 / 0.7726 | 0.799 / 0.830 | 14419 / 24439 | 92297 | 40.5 | 0.046 | 19674 / 29497 | 33.4 | 4/4 |
| gated:g_is:mlptok:0.8 | 0.7515 / 0.7691 | 0.797 / 0.822 | 13993 / 21713 | 82484 | 45.6 | 0.042 | 23304 / 33835 | 28.9 | 4/4 |

### Decoding session s1  (cloud CPU child container (4 vCPU; host after the 03:29 restart reports Xeon 2.80 GHz), not target hardware; training queues paused; 1 thread; 50 prompts of 16 tokens, 100 new tokens; best of 3 in each of two passes; prompts: first stories of the evaluation set with >= 40 tokens that are not in the train file (dup = 0))

| configuration | bits/byte clean / strict (teacher-forced) | full-exit fraction (teacher-forced clean / free-running) | exact greedy tok/s (pass 1 / pass 2) | bytes/s (best) | us/token after the first | tails per token | head-only tok/s (pass 1 / pass 2) | head-only us/token after the first | checked against reference |
|---|---|---|---|---|---|---|---|---|---|
| plain:ref_L0 | 0.9611 / 0.9820 |  / 1.000 | 16474 / 22386 | 89927 | 44.7 | 0.233 | 211671 / 324753 | 2.7 | 4/4 |
| plain:ref_L1 | 0.7451 / 0.7628 |  / 1.000 | 13764 / 19541 | 73399 | 45.8 | 0.039 | 16774 / 28293 | 29.8 | 4/4 |
| gated:g_is:top:0.8 | 0.7550 / 0.7726 | 0.799 / 0.830 | 17319 / 16821 | 65409 | 57.4 | 0.046 | 37117 / 32342 | 26.3 | 4/4 |
| gated:g_isE:always | 0.7413 / 0.7590 | 1.000 / 1.000 | 23990 / 24735 | 94685 | 39.9 | 0.049 | 31793 / 35973 | 27.1 | 4/4 |
| gated:g_isE:never | 0.7872 / 0.8060 | 0.000 / 0.000 | 23806 / 32717 | 126012 | 30.2 | 0.114 | 122775 / 197365 | 4.5 | 4/4 |
| gated:g_isE:top:0.3 | 0.7666 / 0.7847 | 0.286 / 0.280 | 23210 / 34725 | 133746 | 28.3 | 0.049 | 41759 / 68991 | 13.9 | 4/4 |
| gated:g_isE:top:0.5 | 0.7567 / 0.7747 | 0.485 / 0.493 | 19236 / 30333 | 116297 | 32.5 | 0.051 | 41848 / 53473 | 18.1 | 4/4 |
| gated:g_isE:top:0.8 | 0.7448 / 0.7626 | 0.789 / 0.777 | 25005 / 25726 | 98159 | 38.4 | 0.051 | 36030 / 39055 | 25.0 | 4/4 |
| gated:g_isE:mlptok:0.2 | 0.7663 / 0.7844 | 0.184 / 0.171 | 31904 / 36212 | 138495 | 27.2 | 0.058 | 72611 / 81393 | 11.7 | 4/4 |
| gated:g_isE:mlptok:0.4 | 0.7552 / 0.7732 | 0.385 / 0.399 | 28054 / 31741 | 120255 | 31.0 | 0.049 | 48644 / 50130 | 19.3 | 4/4 |
| gated:g_isE:mlptok:0.5 | 0.7512 / 0.7691 | 0.488 / 0.531 | 22634 / 23113 | 87375 | 42.7 | 0.051 | 26443 / 43671 | 22.2 | 4/4 |
| gated:g_isE:mlptok:0.7 | 0.7455 / 0.7632 | 0.692 / 0.733 | 16299 / 23152 | 87373 | 42.7 | 0.045 | 22615 / 31343 | 31.3 | 4/4 |
