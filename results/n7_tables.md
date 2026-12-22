## WikiText-103 test, 8,192-token BPE, index = first 80% of train (107,764,627 tokens), 321,472 scored tokens

| Model | gradient tokens | trained params | bits/token, all | outside the verbatim-overlap spans | inside | first / second half | top-1 exact greedy | true token among 64 candidates |
|---|---|---|---|---|---|---|---|---|
| Count model alone: Kneser-Ney order 5 on the same index | 0 | 0 | 5.606 | 5.813 | 2.566 | 5.410 / 5.803 | - | - |
| Two-level, no transformer layer (d=128, L=0) (trained here, 04g) | 20.0M (sampled windows) | 1,065,216 | 6.056 | 6.216 | 3.703 | 5.883 / 6.229 | 31.5% | 76.5% |
| Two-level, d=64, 1 layer (trained here, 04g) | 20.0M (sampled windows) | 582,336 | 5.603 | 5.751 | 3.433 | 5.431 / 5.776 | 33.6% | 76.5% |
| Two-level, d=128, 1 layer (trained here, 04g) | 20.0M (sampled windows) | 1,262,976 | 5.508 | 5.652 | 3.383 | 5.334 / 5.681 | 34.1% | 76.5% |
| Context mixing: ORDER-4 index (2.24 GB), orders 1-4 only (`w4_base`) | 20.0M (one pass) | 113,692 | **5.665** | 5.808 | 3.557 | 5.501 / 5.829 | 32.3% | 77.0% |
| Context mixing: ORDER-4 index, + cache + skip contexts (`w4_c8s`) | 20.0M (one pass) | 189,397 | **5.414** | 5.548 | 3.451 | 5.258 / 5.571 | 35.6% | 78.4% |
| Context mixing: orders 1-5 only (`w_base`) | 20.0M (one pass) | 133,134 | **5.532** | 5.737 | 2.508 | 5.340 / 5.724 | 34.5% | 77.3% |
| Context mixing: orders 1-5, + hashed 2-token weight sets (`w_base_h2`) | 20.0M (one pass) | 1,050,638 | **5.531** | 5.737 | 2.508 | 5.339 / 5.723 | 34.5% | 77.3% |
| Context mixing: orders 1-5, lean (one count input) (`w_base_lean`) | 20.0M (one pass) | 93,578 | **5.553** | 5.759 | 2.519 | 5.361 / 5.745 | 34.3% | 77.3% |
| Context mixing: orders 1-5 + skip contexts (no cache) (`w_bases`) | 20.0M (one pass) | 158,985 | **5.514** | 5.719 | 2.509 | 5.322 / 5.707 | 34.7% | 77.3% |
| Context mixing: + window cache (`w_c8`) | 20.0M (one pass) | 183,564 | **5.301** | 5.496 | 2.429 | 5.116 / 5.486 | 37.4% | 78.6% |
| Context mixing: + cache, + hashed 2-token weight sets (`w_c8_h2`) | 20.0M (one pass) | 1,297,676 | **5.299** | 5.495 | 2.427 | 5.115 / 5.484 | 37.4% | 78.6% |
| Context mixing: + cache, per-order state weight sets only (`w_c8_min`) | 20.0M (one pass) | 43,532 | **5.330** | 5.527 | 2.438 | 5.145 / 5.515 | 37.1% | 78.6% |
| Context mixing: + cache, lean (`w_c8_lean`) | 20.0M (one pass) | 144,008 | **5.320** | 5.515 | 2.442 | 5.134 / 5.505 | 37.2% | 78.6% |
| Context mixing: + cache + skip contexts (`w_c8s`) | 20.0M (one pass) | 209,415 | **5.286** | 5.481 | 2.429 | 5.102 / 5.471 | 37.6% | 78.6% |
| Context mixing: + cache + skip, + hashed 2-token weight sets (`w_c8s_h2`) | 20.0M (one pass) | 1,520,135 | **5.285** | 5.479 | 2.427 | 5.100 / 5.470 | 37.6% | 78.6% |
| Context mixing: + cache + skip, second mixing layer (`w_c8s_l2`) | 20.0M (one pass) | 217,095 | **5.286** | 5.480 | 2.429 | 5.101 / 5.470 | 37.6% | 78.6% |
| Context mixing: + cache + skip, lean (`w_c8s_lean`) | 20.0M (one pass) | 169,859 | **5.302** | 5.495 | 2.462 | 5.117 / 5.487 | 37.4% | 78.6% |

| Context-mixing model | validation bits/token | step 0 train / held-out (first 40k validation tokens) | bits per position: true token in head / in tail | P(ESC) mean | positions where ESCAPE > best candidate | positions where a tail token is the argmax | positions with the order-5 tail | train seconds (1 thread, shared machine) |
|---|---|---|---|---|---|---|---|---|
| `w4_base` | 5.636 | 5.802 / 5.675 | 3.685 / 12.309 | 0.229 | 45.8% | 0.1% | 100.0% | 404 |
| `w4_c8s` | 5.425 | 5.857 / 5.728 | 3.448 / 12.535 | 0.215 | 41.7% | 0.1% | 81.1% | 643 |
| `w_base` | 5.527 | 5.695 / 5.600 | 3.540 / 12.307 | 0.228 | 44.4% | 0.1% | 100.0% | 570 |
| `w_base_h2` | 5.527 | 5.695 / 5.600 | 3.539 / 12.306 | 0.228 | 44.3% | 0.1% | 100.0% | 578 |
| `w_base_lean` | 5.548 | 5.695 / 5.600 | 3.566 / 12.311 | 0.228 | 44.4% | 0.1% | 100.0% | 297 |
| `w_bases` | 5.508 | 5.695 / 5.600 | 3.518 / 12.305 | 0.228 | 44.2% | 0.1% | 100.0% | 581 |
| `w_c8` | 5.335 | 5.745 / 5.651 | 3.334 / 12.519 | 0.214 | 41.0% | 0.0% | 81.0% | 599 |
| `w_c8_h2` | 5.333 | 5.745 / 5.651 | 3.332 / 12.521 | 0.215 | 40.8% | 0.1% | 81.0% | 549 |
| `w_c8_min` | 5.363 | 5.745 / 5.651 | 3.370 / 12.524 | 0.215 | 41.4% | 0.0% | 81.0% | 470 |
| `w_c8_lean` | 5.354 | 5.745 / 5.651 | 3.358 / 12.519 | 0.215 | 41.1% | 0.0% | 81.0% | 398 |
| `w_c8s` | 5.318 | 5.745 / 5.651 | 3.315 / 12.521 | 0.214 | 40.7% | 0.1% | 81.0% | 812 |
| `w_c8s_h2` | 5.317 | 5.745 / 5.651 | 3.313 / 12.522 | 0.214 | 40.5% | 0.1% | 81.0% | 847 |
| `w_c8s_l2` | 5.317 | 5.745 / 5.651 | 3.314 / 12.522 | 0.214 | 40.7% | 0.1% | 81.0% | 735 |
| `w_c8s_lean` | 5.334 | 5.745 / 5.651 | 3.336 / 12.518 | 0.215 | 40.9% | 0.1% | 81.0% | 562 |

### WikiText-103 decoding speed, session A (`results/n7_timing_wt103_sessionA.json`; cloud CPU child container, 1 thread, nothing else running; not target hardware; 200 prompts x 112 new tokens, 7 interleaved rounds)

| Configuration | bits/token | exact for its model? | new tokens/s best | median | microseconds/token (best) | tail work per new token | sequences identical to exact greedy |
|---|---|---|---|---|---|---|---|
| `n7_esc64_prior_L0` exact greedy (two-level) | 6.056 | yes | 19,777 | 15,081 | 50.57 | 0.606 | - |
| `n7_esc64_prior_L0` head only (two-level) | 6.056 | no (never a tail token) | 518,830 | 355,843 | 1.93 | 0.000 | 100.0% |
| `n7_esc64_prior_d64L1` exact greedy (two-level) | 5.603 | yes | 34,234 | 29,542 | 29.21 | 0.433 | - |
| `n7_esc64_prior_d64L1` head only (two-level) | 5.603 | no (never a tail token) | 131,377 | 121,489 | 7.61 | 0.000 | 86.0% |
| `n7_esc64_prior_L1` exact greedy (two-level) | 5.508 | yes | 15,782 | 14,155 | 63.36 | 0.433 | - |
| `n7_esc64_prior_L1` head only (two-level) | 5.508 | no (never a tail token) | 56,154 | 50,851 | 17.81 | 0.000 | 69.0% |
| `w_base` exact greedy (context mixing, cm_infer_fast) | 5.532 | yes | 378,864 | 351,334 | 2.64 | 0.223 | - |
| `w_base` head only (context mixing, cm_infer_fast) | 5.532 | no (never a tail token) | 462,346 | 440,400 | 2.16 | 0.000 | 98.0% |
| `w_base` exact greedy reference decoder (context mixing, cm_infer) | 5.532 | yes | 116,799 | 95,261 | 8.56 | 0.223 | - |
| `w_base` replay real text exact (context mixing, cm_infer_fast) | 5.532 | yes | 296,822 | 185,262 | 3.37 | 0.436 | - |
| `w_bases` exact greedy (context mixing, cm_infer_fast) | 5.514 | yes | 295,207 | 161,062 | 3.39 | 0.225 | - |
| `w_bases` head only (context mixing, cm_infer_fast) | 5.514 | no (never a tail token) | 322,259 | 174,903 | 3.10 | 0.000 | 96.5% |
| `w_bases` exact greedy reference decoder (context mixing, cm_infer) | 5.514 | yes | 95,123 | 69,052 | 10.51 | 0.225 | - |
| `w_bases` replay real text exact (context mixing, cm_infer_fast) | 5.514 | yes | 194,442 | 135,499 | 5.14 | 0.434 | - |
| `w_base_lean` exact greedy (context mixing, cm_infer_fast) | 5.553 | yes | 686,375 | 416,625 | 1.46 | 0.232 | - |
| `w_base_lean` head only (context mixing, cm_infer_fast) | 5.553 | no (never a tail token) | 834,636 | 480,555 | 1.20 | 0.000 | 97.0% |
| `w_base_lean` exact greedy reference decoder (context mixing, cm_infer) | 5.553 | yes | 114,818 | 78,662 | 8.71 | 0.232 | - |
| `w_base_lean` replay real text exact (context mixing, cm_infer_fast) | 5.553 | yes | 443,260 | 303,695 | 2.26 | 0.436 | - |
| `w_c8` exact greedy (context mixing, cm_infer_fast) | 5.301 | yes | 326,061 | 195,723 | 3.07 | 0.197 | - |
| `w_c8` head only (context mixing, cm_infer_fast) | 5.301 | no (never a tail token) | 351,837 | 339,664 | 2.84 | 0.000 | 98.5% |
| `w_c8` exact greedy reference decoder (context mixing, cm_infer) | 5.301 | yes | 102,873 | 90,784 | 9.72 | 0.197 | - |
| `w_c8` replay real text exact (context mixing, cm_infer_fast) | 5.301 | yes | 271,964 | 176,760 | 3.68 | 0.405 | - |
| `w_c8_lean` exact greedy (context mixing, cm_infer_fast) | 5.320 | yes | 506,131 | 326,499 | 1.98 | 0.188 | - |
| `w_c8_lean` head only (context mixing, cm_infer_fast) | 5.320 | no (never a tail token) | 574,671 | 375,361 | 1.74 | 0.000 | 97.5% |
| `w_c8_lean` exact greedy reference decoder (context mixing, cm_infer) | 5.320 | yes | 104,359 | 75,338 | 9.58 | 0.188 | - |
| `w_c8_lean` replay real text exact (context mixing, cm_infer_fast) | 5.320 | yes | 351,152 | 246,442 | 2.85 | 0.410 | - |
| `w_c8s` exact greedy (context mixing, cm_infer_fast) | 5.286 | yes | 242,852 | 150,755 | 4.12 | 0.225 | - |
| `w_c8s` head only (context mixing, cm_infer_fast) | 5.286 | no (never a tail token) | 253,039 | 157,371 | 3.95 | 0.000 | 97.5% |
| `w_c8s` exact greedy reference decoder (context mixing, cm_infer) | 5.286 | yes | 85,880 | 61,359 | 11.64 | 0.225 | - |
| `w_c8s` replay real text exact (context mixing, cm_infer_fast) | 5.286 | yes | 186,317 | 126,111 | 5.37 | 0.401 | - |
| `w_c8s_lean` exact greedy (context mixing, cm_infer_fast) | 5.302 | yes | 312,633 | 211,103 | 3.20 | 0.193 | - |
| `w_c8s_lean` head only (context mixing, cm_infer_fast) | 5.302 | no (never a tail token) | 339,479 | 223,469 | 2.95 | 0.000 | 97.5% |
| `w_c8s_lean` exact greedy reference decoder (context mixing, cm_infer) | 5.302 | yes | 92,513 | 64,710 | 10.81 | 0.193 | - |
| `w_c8s_lean` replay real text exact (context mixing, cm_infer_fast) | 5.302 | yes | 216,866 | 162,149 | 4.61 | 0.408 | - |
| `w_c8_min` exact greedy (context mixing, cm_infer_fast) | 5.330 | yes | 371,480 | 226,201 | 2.69 | 0.176 | - |
| `w_c8_min` head only (context mixing, cm_infer_fast) | 5.330 | no (never a tail token) | 340,974 | 242,580 | 2.93 | 0.000 | 99.0% |
| `w_c8_min` exact greedy reference decoder (context mixing, cm_infer) | 5.330 | yes | 100,290 | 74,695 | 9.97 | 0.176 | - |
| `w_c8_min` replay real text exact (context mixing, cm_infer_fast) | 5.330 | yes | 265,538 | 188,963 | 3.77 | 0.404 | - |

Same-session speed ratios, context mixing (exact greedy) over each two-level configuration: median of the per-round ratios [minimum - maximum over the rounds].

| Context mixing (bits/token) | `2L_L0` exact greedy (6.056) | `2L_L0` head only (6.056) | `2L_d64L1` exact greedy (5.603) | `2L_d64L1` head only (5.603) | `2L_L1` exact greedy (5.508) | `2L_L1` head only (5.508) |
|---|---|---|---|---|---|---|
| `w_base` (5.532) | 18.7x [11.7 - 31.3] | 0.8x [0.4 - 1.1] | 11.4x [5.9 - 14.6] | 2.9x [1.5 - 3.8] | 23.5x [13.8 - 34.5] | 6.6x [5.4 - 9.6] |
| `w_bases` (5.514) | 12.6x [8.8 - 24.4] | 0.5x [0.3 - 0.9] | 7.1x [4.5 - 12.5] | 1.7x [1.2 - 3.3] | 14.6x [10.7 - 24.1] | 4.1x [3.0 - 7.5] |
| `w_base_lean` (5.553) | 30.0x [22.4 - 56.6] | 1.2x [0.7 - 2.0] | 15.9x [11.3 - 24.3] | 3.8x [3.0 - 6.3] | 38.5x [24.0 - 50.6] | 10.4x [7.5 - 17.3] |
| `w_c8` (5.301) | 13.9x [10.5 - 26.7] | 0.6x [0.4 - 1.0] | 8.3x [5.6 - 11.4] | 2.2x [1.5 - 2.6] | 17.9x [11.3 - 23.8] | 4.4x [3.6 - 8.8] |
| `w_c8_lean` (5.320) | 23.5x [17.5 - 38.0] | 0.9x [0.6 - 1.4] | 13.8x [9.3 - 16.3] | 3.6x [2.6 - 4.1] | 29.2x [19.9 - 34.6] | 7.7x [5.9 - 13.2] |
| `w_c8s` (5.286) | 11.3x [8.2 - 14.0] | 0.4x [0.3 - 0.5] | 6.4x [4.3 - 7.1] | 1.6x [1.1 - 1.8] | 12.5x [9.7 - 17.2] | 3.6x [2.8 - 6.5] |
| `w_c8s_lean` (5.302) | 15.8x [8.4 - 25.1] | 0.6x [0.4 - 0.9] | 9.0x [6.1 - 10.7] | 2.3x [1.7 - 2.6] | 19.3x [12.7 - 22.4] | 5.5x [2.9 - 8.3] |
| `w_c8_min` (5.330) | 16.3x [11.7 - 26.3] | 0.7x [0.4 - 1.0] | 9.2x [6.2 - 14.4] | 2.4x [1.6 - 3.5] | 20.9x [14.9 - 23.5] | 5.7x [4.0 - 8.4] |

Checks in that session (ALL PASSED): two-level fast engine = reference engine on the first 20 prompts; context-mixing reference decoder = PyTorch reference model on every generated token of the first 20 prompts (exact greedy and head-only); fast decoder = reference decoder on all 200 prompts, both modes.

## TinyStories (CLEAN data), 8,192-token BPE, index = first 200M tokens of the clean train stream, gradient tokens from 200M-260M

bits/byte: bits of story tokens 2.. divided by the UTF-8 bytes of all text of the stories of the group (the convention of results/reference_table_clean.md).

| Model | bits/byte, all clean evaluation stories | bits/byte, strict (no near-duplicates) | bits/token (tokens 2..) all / strict | top-1 (tokens 2..) all / strict | true token among 64 candidates all / strict |
|---|---|---|---|---|---|
| Context mixing: orders 1-5 only (`ts_base`) | **0.875** | **0.899** | 3.693 / 3.796 | 43.5% / 42.4% | 92.5% / 92.0% |
| Context mixing: + window cache (`ts_c8`) | **0.820** | **0.843** | 3.463 / 3.559 | 46.2% / 45.1% | 93.5% / 93.1% |
| Context mixing: + cache, lean (`ts_c8_lean`) | **0.824** | **0.847** | 3.478 / 3.574 | 46.0% / 45.0% | 93.5% / 93.1% |
| Context mixing: + cache + skip contexts (`ts_c8s`) | **0.817** | **0.840** | 3.450 / 3.545 | 46.3% / 45.2% | 93.5% / 93.1% |
| Context mixing: + cache + skip, + hashed 2-token weight sets (`ts_c8s_h2`) | **0.815** | **0.838** | 3.443 / 3.538 | 46.4% / 45.4% | 93.5% / 93.1% |
| Context mixing: + cache + skip, lean (`ts_c8s_lean`) | **0.820** | **0.843** | 3.462 / 3.557 | 46.1% / 45.1% | 93.5% / 93.1% |
| Two-level, no transformer layer (d=128, L=0) (trained here, 06d) | 0.965 | 0.989 | 4.073 / 4.176 | 40.5% / 39.6% | 92.1% / 91.6% |
| Two-level, d=64, 1 layer (trained here, 06d) | 0.806 | 0.828 | 3.405 / 3.497 | 47.0% / 45.9% | 92.1% / 91.6% |
| Two-level, d=128, 1 layer (trained here, 06d) | 0.771 | 0.792 | 3.255 / 3.344 | 48.5% / 47.4% | 92.1% / 91.6% |

### TinyStories decoding speed, session A (`results/n7_timing_ts_sessionA.json`; cloud CPU child container, 1 thread, nothing else running; not target hardware; 200 prompts x 112 new tokens, 9 interleaved rounds)

| Configuration | bits/token | exact for its model? | new tokens/s best | median | microseconds/token (best) | tail work per new token | sequences identical to exact greedy |
|---|---|---|---|---|---|---|---|
| `n7_esc64_prior_L0` exact greedy (two-level) | 4.056 | yes | 66,232 | 54,900 | 15.10 | 0.161 | - |
| `n7_esc64_prior_L0` head only (two-level) | 4.056 | no (never a tail token) | 505,009 | 452,675 | 1.98 | 0.000 | 100.0% |
| `n7_esc64_prior_d64L1` exact greedy (two-level) | 3.386 | yes | 95,216 | 90,933 | 10.50 | 0.044 | - |
| `n7_esc64_prior_d64L1` head only (two-level) | 3.386 | no (never a tail token) | 120,902 | 106,647 | 8.27 | 0.000 | 90.5% |
| `n7_esc64_prior_L1` exact greedy (two-level) | 3.236 | yes | 38,293 | 36,169 | 26.11 | 0.055 | - |
| `n7_esc64_prior_L1` head only (two-level) | 3.236 | no (never a tail token) | 51,978 | 48,817 | 19.24 | 0.000 | 77.5% |
| `ts_base` exact greedy (context mixing, cm_infer_fast) | 3.678 | yes | 434,306 | 404,795 | 2.30 | 0.040 | - |
| `ts_base` head only (context mixing, cm_infer_fast) | 3.678 | no (never a tail token) | 471,608 | 458,420 | 2.12 | 0.000 | 100.0% |
| `ts_base` exact greedy reference decoder (context mixing, cm_infer) | 3.678 | yes | 110,486 | 103,977 | 9.05 | 0.040 | - |
| `ts_base` replay real text exact (context mixing, cm_infer_fast) | 3.678 | yes | 317,655 | 236,292 | 3.15 | 0.118 | - |
| `ts_c8` exact greedy (context mixing, cm_infer_fast) | 3.450 | yes | 363,992 | 352,797 | 2.75 | 0.039 | - |
| `ts_c8` head only (context mixing, cm_infer_fast) | 3.450 | no (never a tail token) | 374,964 | 335,879 | 2.67 | 0.000 | 100.0% |
| `ts_c8` exact greedy reference decoder (context mixing, cm_infer) | 3.450 | yes | 100,992 | 78,079 | 9.90 | 0.039 | - |
| `ts_c8` replay real text exact (context mixing, cm_infer_fast) | 3.450 | yes | 282,018 | 250,298 | 3.55 | 0.092 | - |
| `ts_c8_lean` exact greedy (context mixing, cm_infer_fast) | 3.464 | yes | 568,605 | 468,361 | 1.76 | 0.047 | - |
| `ts_c8_lean` head only (context mixing, cm_infer_fast) | 3.464 | no (never a tail token) | 619,112 | 481,354 | 1.62 | 0.000 | 100.0% |
| `ts_c8_lean` exact greedy reference decoder (context mixing, cm_infer) | 3.464 | yes | 101,148 | 86,666 | 9.89 | 0.047 | - |
| `ts_c8_lean` replay real text exact (context mixing, cm_infer_fast) | 3.464 | yes | 381,105 | 337,019 | 2.62 | 0.096 | - |
| `ts_c8s` exact greedy (context mixing, cm_infer_fast) | 3.436 | yes | 251,773 | 198,839 | 3.97 | 0.037 | - |
| `ts_c8s` head only (context mixing, cm_infer_fast) | 3.436 | no (never a tail token) | 257,765 | 203,027 | 3.88 | 0.000 | 100.0% |
| `ts_c8s` exact greedy reference decoder (context mixing, cm_infer) | 3.436 | yes | 78,078 | 73,945 | 12.81 | 0.037 | - |
| `ts_c8s` replay real text exact (context mixing, cm_infer_fast) | 3.436 | yes | 184,962 | 149,081 | 5.41 | 0.091 | - |
| `ts_c8s_lean` exact greedy (context mixing, cm_infer_fast) | 3.448 | yes | 333,363 | 232,527 | 3.00 | 0.046 | - |
| `ts_c8s_lean` head only (context mixing, cm_infer_fast) | 3.448 | no (never a tail token) | 353,802 | 311,136 | 2.83 | 0.000 | 100.0% |
| `ts_c8s_lean` exact greedy reference decoder (context mixing, cm_infer) | 3.448 | yes | 85,661 | 72,742 | 11.67 | 0.046 | - |
| `ts_c8s_lean` replay real text exact (context mixing, cm_infer_fast) | 3.448 | yes | 227,417 | 178,061 | 4.40 | 0.097 | - |

Same-session speed ratios, context mixing (exact greedy) over each two-level configuration: median of the per-round ratios [minimum - maximum over the rounds].

| Context mixing (bits/token) | `2L_L0` exact greedy (4.056) | `2L_L0` head only (4.056) | `2L_d64L1` exact greedy (3.386) | `2L_d64L1` head only (3.386) | `2L_L1` exact greedy (3.236) | `2L_L1` head only (3.236) |
|---|---|---|---|---|---|---|
| `ts_base` (3.678) | 7.0x [3.6 - 9.5] | 0.9x [0.4 - 1.3] | 4.3x [2.5 - 5.6] | 3.8x [1.7 - 4.0] | 10.7x [5.6 - 14.5] | 8.1x [5.3 - 9.3] |
| `ts_c8` (3.450) | 5.7x [3.1 - 6.7] | 0.7x [0.4 - 1.1] | 3.8x [2.1 - 4.4] | 3.0x [1.5 - 3.5] | 9.4x [4.9 - 11.1] | 7.0x [4.3 - 7.4] |
| `ts_c8_lean` (3.464) | 8.6x [5.4 - 10.1] | 1.1x [0.7 - 1.5] | 5.3x [3.5 - 6.7] | 4.3x [2.7 - 5.2] | 12.2x [8.9 - 17.4] | 9.8x [6.9 - 11.1] |
| `ts_c8s` (3.436) | 3.4x [3.1 - 4.6] | 0.4x [0.4 - 0.6] | 2.2x [1.8 - 3.1] | 1.9x [1.4 - 2.3] | 5.4x [5.0 - 7.0] | 4.1x [3.2 - 5.0] |
| `ts_c8s_lean` (3.448) | 4.6x [3.3 - 6.4] | 0.5x [0.4 - 1.0] | 2.8x [2.1 - 3.7] | 2.1x [1.9 - 2.9] | 7.0x [5.0 - 10.1] | 4.6x [4.2 - 6.8] |

Checks in that session (ALL PASSED): two-level fast engine = reference engine on the first 20 prompts; context-mixing reference decoder = PyTorch reference model on every generated token of the first 20 prompts (exact greedy and head-only); fast decoder = reference decoder on all 200 prompts, both modes.

