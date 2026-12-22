## WikiText-103 test, 8,192-token BPE, index = first 80% of train (107,764,627 tokens), 321,472 scored tokens

| Model | gradient tokens | trained params | bits/token, all | outside the verbatim-overlap spans | inside | first / second half | top-1 exact greedy | true token among 64 candidates |
|---|---|---|---|---|---|---|---|---|
| Count model alone: Kneser-Ney order 5 on the same index | 0 | 0 | 5.606 | 5.813 | 2.566 | 5.410 / 5.803 | - | - |
| Two-level, no transformer layer (d=128, L=0) (trained here, 04g) | 20.0M (sampled windows) | 1,065,216 | 6.056 | 6.216 | 3.703 | 5.883 / 6.229 | 31.5% | 76.5% |
| Two-level, d=64, 1 layer (trained here, 04g) | 20.0M (sampled windows) | 582,336 | 5.603 | 5.751 | 3.433 | 5.431 / 5.776 | 33.6% | 76.5% |
| Two-level, d=128, 1 layer (trained here, 04g) | 20.0M (sampled windows) | 1,262,976 | 5.508 | 5.652 | 3.383 | 5.334 / 5.681 | 34.1% | 76.5% |
| Two-level, d=128, 2 layers (trained here, 04g) | 20.0M (sampled windows) | 1,460,736 | 5.477 | 5.618 | 3.391 | 5.304 / 5.649 | 34.2% | 76.5% |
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
| Form B (bitwise over a code tree): orders 1-5 only, frequency-ordered codes, lr 0.01 (`b_base_lr1`) | 20.0M (one pass) | 206,298 | **5.518** | 5.720 | 2.543 | 5.329 / 5.706 | 34.4% | - |
| Form B (bitwise over a code tree): orders 1-5 only, frequency-ordered codes (`b_base_lr2`) | 20.0M (one pass) | 206,298 | **5.517** | 5.719 | 2.540 | 5.329 / 5.705 | 34.4% | - |
| Form B (bitwise over a code tree): + window cache, frequency-ordered codes, lr 0.01 (`b_c_lr1`) | 20.0M (one pass) | 313,335 | **5.201** | 5.387 | 2.472 | 5.018 / 5.384 | 37.2% | - |
| Form B (bitwise over a code tree): + window cache, frequency-ordered codes (`b_c_lr2`) | 20.0M (one pass) | 313,335 | **5.197** | 5.382 | 2.469 | 5.014 / 5.380 | 37.2% | - |
| Form B (bitwise over a code tree): + window cache, token-id codes (`b_c_id`) | 20.0M (one pass) | 313,335 | **5.207** | 5.393 | 2.470 | 5.023 / 5.391 | 37.2% | - |
| Form B (bitwise over a code tree): + window cache, frequency-ordered codes, no current-token weight sets (`b_c_notok`) | 20.0M (one pass) | 92,151 | **5.219** | 5.406 | 2.473 | 5.034 / 5.404 | 37.0% | - |
| Form B (bitwise over a code tree): orders 1-5 only, similarity codes (`bs_base`) | 20.0M (one pass) | 255,450 | **5.449** | 5.646 | 2.556 | 5.266 / 5.632 | 34.4% | - |
| Form B (bitwise over a code tree): + window cache, similarity codes (`bs_c`) | 20.0M (one pass) | 387,063 | **5.085** | 5.264 | 2.458 | 4.908 / 5.262 | 37.4% | - |
| Form B (bitwise over a code tree): + window cache, similarity codes, second seed (window order) (`bs_c_s1`) | 20.0M (one pass) | 387,063 | **5.086** | 5.264 | 2.462 | 4.909 / 5.263 | 37.4% | - |
| Form B (bitwise over a code tree): + window cache, similarity codes, no class-context weight sets (`bs_c_nocls`) | 20.0M (one pass) | 313,335 | **5.093** | 5.272 | 2.459 | 4.915 / 5.271 | 37.4% | - |
| Form B (bitwise over a code tree): ORDER-4 index (1.25 GB in all), orders 1-4 only, similarity codes (`bs4_base`) | 20.0M (one pass) | 210,890 | **5.587** | 5.721 | 3.614 | 5.433 / 5.741 | 32.2% | - |
| Form B (bitwise over a code tree): ORDER-4 index, + window cache, similarity codes (`bs4_c`) | 20.0M (one pass) | 340,880 | **5.212** | 5.332 | 3.451 | 5.061 / 5.364 | 35.4% | - |

| Form B model | validation bits/token | step 0 train / held-out (first 40k validation tokens) | top-1 of the descent (approximate greedy) | search nodes per token on the test text: mean / median / 90% / 99% / max | token-sorted lists + context tables (GB) | train seconds (1 thread, shared machine) |
|---|---|---|---|---|---|---|
| `b_base_lr1` | 5.512 | 5.693 / 5.600 | 32.4% | 19.2 / 14 / 30 / 83 / 393 | 1.05 + 1.91 | 932 |
| `b_base_lr2` | 5.511 | 5.693 / 5.600 | 32.4% | 19.2 / 14 / 30 / 83 / 370 | 1.05 + 1.91 | 929 |
| `b_c_lr1` | 5.238 | 5.693 / 5.600 | 35.2% | 17.9 / 13 / 27 / 66 / 240 | 1.05 + 1.91 | 988 |
| `b_c_lr2` | 5.234 | 5.693 / 5.600 | 35.3% | 17.9 / 13 / 27 / 65 / 245 | 1.05 + 1.91 | 985 |
| `b_c_id` | 5.242 | 5.693 / 5.600 | 35.5% | 18.0 / 13 / 28 / 65 / 367 | 1.05 + 1.91 | 1,046 |
| `b_c_notok` | 5.253 | 5.693 / 5.600 | 35.1% | 17.9 / 13 / 28 / 64 / 267 | 1.05 + 1.91 | 1,030 |
| `bs_base` | 5.443 | 5.693 / 5.600 | 31.8% | 21.5 / 15 / 36 / 92 / 401 | 1.05 + 1.91 | 456 |
| `bs_c` | 5.123 | 5.693 / 5.600 | 34.8% | 20.0 / 15 / 33 / 72 / 249 | 1.05 + 1.91 | 491 |
| `bs_c_s1` | 5.123 | 5.658 / 5.600 | 34.8% | 20.0 / 15 / 33 / 72 / 262 | 1.05 + 1.91 | 393 |
| `bs_c_nocls` | 5.131 | 5.693 / 5.600 | 34.7% | 20.0 / 15 / 33 / 72 / 258 | 1.05 + 1.91 | 469 |
| `bs4_base` | 5.558 | 5.800 / 5.675 | 29.6% | 22.1 / 16 / 38 / 95 / 366 | 0.56 + 0.69 | 322 |
| `bs4_c` | 5.230 | 5.800 / 5.675 | 32.8% | 20.4 / 15 / 34 / 75 / 248 | 0.56 + 0.69 | 421 |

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

| Configuration | bits/token | exact for its model? | new tokens/s best | median | microseconds/token (best) | tail work (form B: search nodes) per new token | sequences identical to exact greedy |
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

### WikiText-103 decoding speed, session B (repeat, with the d=128 L=2 two-level model and form B) (`results/n7_timing_wt103_sessionB.json`; cloud CPU child container, 1 thread, nothing else running; not target hardware; 200 prompts x 112 new tokens, 9 interleaved rounds)

| Configuration | bits/token | exact for its model? | new tokens/s best | median | microseconds/token (best) | tail work (form B: search nodes) per new token | sequences identical to exact greedy |
|---|---|---|---|---|---|---|---|
| `n7_esc64_prior_L0` exact greedy (two-level) | 6.056 | yes | 17,166 | 12,706 | 58.25 | 0.606 | - |
| `n7_esc64_prior_L0` head only (two-level) | 6.056 | no (never a tail token) | 496,220 | 329,495 | 2.02 | 0.000 | 100.0% |
| `n7_esc64_prior_d64L1` exact greedy (two-level) | 5.603 | yes | 33,311 | 22,018 | 30.02 | 0.433 | - |
| `n7_esc64_prior_d64L1` head only (two-level) | 5.603 | no (never a tail token) | 120,077 | 88,700 | 8.33 | 0.000 | 86.0% |
| `n7_esc64_prior_L1` exact greedy (two-level) | 5.508 | yes | 11,768 | 11,060 | 84.98 | 0.433 | - |
| `n7_esc64_prior_L1` head only (two-level) | 5.508 | no (never a tail token) | 51,729 | 37,537 | 19.33 | 0.000 | 69.0% |
| `n7_esc64_prior` exact greedy (two-level) | 5.477 | yes | 8,374 | 7,921 | 119.42 | 0.423 | - |
| `n7_esc64_prior` head only (two-level) | 5.477 | no (never a tail token) | 22,730 | 16,514 | 43.99 | 0.000 | 73.0% |
| `w_base` exact greedy (context mixing, cm_infer_fast) | 5.532 | yes | 347,561 | 203,117 | 2.88 | 0.223 | - |
| `w_base` head only (context mixing, cm_infer_fast) | 5.532 | no (never a tail token) | 356,652 | 234,958 | 2.80 | 0.000 | 98.0% |
| `w_base` exact greedy reference decoder (context mixing, cm_infer) | 5.532 | yes | 101,287 | 71,142 | 9.87 | 0.223 | - |
| `w_base` replay real text exact (context mixing, cm_infer_fast) | 5.532 | yes | 287,563 | 186,364 | 3.48 | 0.436 | - |
| `w_bases` exact greedy (context mixing, cm_infer_fast) | 5.514 | yes | 167,396 | 157,607 | 5.97 | 0.225 | - |
| `w_bases` head only (context mixing, cm_infer_fast) | 5.514 | no (never a tail token) | 190,007 | 174,116 | 5.26 | 0.000 | 96.5% |
| `w_bases` exact greedy reference decoder (context mixing, cm_infer) | 5.514 | yes | 65,111 | 61,781 | 15.36 | 0.225 | - |
| `w_bases` replay real text exact (context mixing, cm_infer_fast) | 5.514 | yes | 134,032 | 126,947 | 7.46 | 0.434 | - |
| `w_base_lean` exact greedy (context mixing, cm_infer_fast) | 5.553 | yes | 574,908 | 403,800 | 1.74 | 0.232 | - |
| `w_base_lean` head only (context mixing, cm_infer_fast) | 5.553 | no (never a tail token) | 807,924 | 467,773 | 1.24 | 0.000 | 97.0% |
| `w_base_lean` exact greedy reference decoder (context mixing, cm_infer) | 5.553 | yes | 110,668 | 75,423 | 9.04 | 0.232 | - |
| `w_base_lean` replay real text exact (context mixing, cm_infer_fast) | 5.553 | yes | 388,329 | 294,685 | 2.58 | 0.436 | - |
| `w_c8` exact greedy (context mixing, cm_infer_fast) | 5.301 | yes | 293,349 | 189,579 | 3.41 | 0.197 | - |
| `w_c8` head only (context mixing, cm_infer_fast) | 5.301 | no (never a tail token) | 220,191 | 200,489 | 4.54 | 0.000 | 98.5% |
| `w_c8` exact greedy reference decoder (context mixing, cm_infer) | 5.301 | yes | 68,488 | 67,647 | 14.60 | 0.197 | - |
| `w_c8` replay real text exact (context mixing, cm_infer_fast) | 5.301 | yes | 208,292 | 165,135 | 4.80 | 0.405 | - |
| `w_c8_lean` exact greedy (context mixing, cm_infer_fast) | 5.320 | yes | 316,952 | 302,435 | 3.16 | 0.188 | - |
| `w_c8_lean` head only (context mixing, cm_infer_fast) | 5.320 | no (never a tail token) | 415,960 | 351,164 | 2.40 | 0.000 | 97.5% |
| `w_c8_lean` exact greedy reference decoder (context mixing, cm_infer) | 5.320 | yes | 74,057 | 69,019 | 13.50 | 0.188 | - |
| `w_c8_lean` replay real text exact (context mixing, cm_infer_fast) | 5.320 | yes | 242,731 | 230,599 | 4.12 | 0.410 | - |
| `w_c8s` exact greedy (context mixing, cm_infer_fast) | 5.286 | yes | 157,606 | 140,689 | 6.34 | 0.225 | - |
| `w_c8s` head only (context mixing, cm_infer_fast) | 5.286 | no (never a tail token) | 153,826 | 143,976 | 6.50 | 0.000 | 97.5% |
| `w_c8s` exact greedy reference decoder (context mixing, cm_infer) | 5.286 | yes | 62,698 | 58,328 | 15.95 | 0.225 | - |
| `w_c8s` replay real text exact (context mixing, cm_infer_fast) | 5.286 | yes | 124,643 | 119,180 | 8.02 | 0.401 | - |
| `w_c8s_lean` exact greedy (context mixing, cm_infer_fast) | 5.302 | yes | 210,289 | 197,975 | 4.76 | 0.193 | - |
| `w_c8s_lean` head only (context mixing, cm_infer_fast) | 5.302 | no (never a tail token) | 233,721 | 218,150 | 4.28 | 0.000 | 97.5% |
| `w_c8s_lean` exact greedy reference decoder (context mixing, cm_infer) | 5.302 | yes | 63,330 | 60,775 | 15.79 | 0.193 | - |
| `w_c8s_lean` replay real text exact (context mixing, cm_infer_fast) | 5.302 | yes | 161,699 | 145,793 | 6.18 | 0.408 | - |
| `w_c8_min` exact greedy (context mixing, cm_infer_fast) | 5.330 | yes | 223,683 | 213,295 | 4.47 | 0.176 | - |
| `w_c8_min` head only (context mixing, cm_infer_fast) | 5.330 | no (never a tail token) | 237,169 | 227,660 | 4.22 | 0.000 | 99.0% |
| `w_c8_min` exact greedy reference decoder (context mixing, cm_infer) | 5.330 | yes | 78,372 | 68,984 | 12.76 | 0.176 | - |
| `w_c8_min` replay real text exact (context mixing, cm_infer_fast) | 5.330 | yes | 214,682 | 189,090 | 4.66 | 0.404 | - |
| `bs_base` exact greedy (context mixing form B, cm_bit_fast) | 5.449 | yes | 52,490 | 49,888 | 19.05 | 19.907 | - |
| `bs_base` descent (context mixing form B, cm_bit_fast) | 5.449 | no (descent) | 73,607 | 70,104 | 13.59 | 13.000 | 0.0% |
| `bs_base` exact greedy reference decoder (context mixing form B, cm_bit) | 5.449 | yes | 38,622 | 33,095 | 25.89 | 19.907 | - |
| `bs_base` replay real text exact (context mixing form B, cm_bit_fast) | 5.449 | yes | 58,212 | 43,771 | 17.18 | 21.285 | - |
| `bs_c` exact greedy (context mixing form B, cm_bit_fast) | 5.085 | yes | 79,329 | 60,416 | 12.61 | 14.959 | - |
| `bs_c` descent (context mixing form B, cm_bit_fast) | 5.085 | no (descent) | 109,038 | 68,805 | 9.17 | 13.000 | 1.0% |
| `bs_c` exact greedy reference decoder (context mixing form B, cm_bit) | 5.085 | yes | 51,763 | 43,704 | 19.32 | 14.959 | - |
| `bs_c` replay real text exact (context mixing form B, cm_bit_fast) | 5.085 | yes | 61,880 | 43,653 | 16.16 | 19.917 | - |

Same-session speed ratios, context mixing (exact greedy) over each two-level configuration: median of the per-round ratios [minimum - maximum over the rounds].

| Context mixing (bits/token) | `2L_L0` exact greedy (6.056) | `2L_L0` head only (6.056) | `2L_d64L1` exact greedy (5.603) | `2L_d64L1` head only (5.603) | `2L_L1` exact greedy (5.508) | `2L_L1` head only (5.508) | `2L` exact greedy (5.477) | `2L` head only (5.477) |
|---|---|---|---|---|---|---|---|---|
| `w_base` (5.532) | 16.1x [14.1 - 29.3] | 0.6x [0.4 - 1.1] | 9.0x [6.1 - 16.6] | 2.3x [2.0 - 3.7] | 18.1x [16.4 - 33.5] | 5.4x [3.9 - 10.5] | 24.9x [23.8 - 41.9] | 12.9x [10.9 - 19.1] |
| `w_bases` (5.514) | 12.2x [9.4 - 18.3] | 0.5x [0.3 - 0.5] | 6.9x [4.8 - 10.1] | 1.7x [1.3 - 1.9] | 14.2x [12.3 - 18.8] | 4.2x [3.1 - 5.1] | 19.2x [17.1 - 26.8] | 9.4x [7.1 - 11.6] |
| `w_base_lean` (5.553) | 32.0x [27.2 - 49.2] | 1.2x [0.9 - 1.9] | 17.9x [13.2 - 27.2] | 4.3x [3.9 - 5.2] | 36.5x [31.2 - 50.6] | 10.6x [8.5 - 18.2] | 49.7x [43.4 - 72.6] | 24.3x [22.2 - 31.2] |
| `w_c8` (5.301) | 15.1x [13.7 - 23.5] | 0.6x [0.4 - 0.9] | 8.5x [6.1 - 13.0] | 2.0x [2.0 - 2.5] | 17.3x [15.8 - 25.8] | 5.0x [3.9 - 9.3] | 24.4x [21.9 - 37.0] | 11.5x [10.4 - 14.9] |
| `w_c8_lean` (5.320) | 23.0x [18.2 - 35.1] | 0.9x [0.6 - 1.0] | 13.7x [9.0 - 19.4] | 3.3x [2.6 - 3.7] | 27.4x [25.4 - 36.0] | 8.1x [5.8 - 9.8] | 39.3x [34.1 - 51.3] | 17.7x [13.7 - 22.6] |
| `w_c8s` (5.286) | 11.2x [7.9 - 16.4] | 0.4x [0.3 - 0.5] | 6.4x [4.7 - 9.1] | 1.6x [1.1 - 1.8] | 13.1x [11.3 - 16.8] | 3.8x [3.0 - 4.3] | 17.9x [15.7 - 24.0] | 8.5x [6.0 - 10.4] |
| `w_c8s_lean` (5.302) | 15.1x [11.7 - 23.7] | 0.6x [0.4 - 0.7] | 9.1x [5.9 - 13.1] | 2.2x [1.7 - 2.5] | 18.1x [16.8 - 24.3] | 5.2x [3.8 - 6.3] | 25.9x [22.4 - 34.7] | 11.6x [8.8 - 15.1] |
| `w_c8_min` (5.330) | 16.6x [12.9 - 23.5] | 0.7x [0.4 - 0.7] | 9.6x [6.5 - 13.0] | 2.4x [1.8 - 2.5] | 19.4x [15.0 - 24.1] | 5.8x [4.2 - 7.0] | 27.0x [20.9 - 34.3] | 12.2x [9.7 - 14.9] |
| `bs_base` (5.449) | 3.9x [3.0 - 5.5] | 0.2x [0.1 - 0.2] | 2.2x [1.5 - 3.1] | 0.5x [0.4 - 0.6] | 4.5x [4.2 - 5.7] | 1.3x [1.0 - 1.6] | 6.4x [5.6 - 8.1] | 3.0x [2.2 - 3.5] |
| `bs_c` (5.085) | 4.7x [3.5 - 6.7] | 0.2x [0.2 - 0.2] | 2.7x [2.4 - 3.7] | 0.7x [0.5 - 0.9] | 5.7x [5.2 - 6.8] | 1.6x [1.4 - 2.0] | 7.6x [7.1 - 9.7] | 3.7x [2.7 - 4.4] |

Checks in that session (ALL PASSED): two-level fast engine = reference engine on the first 20 prompts; context-mixing reference decoder = PyTorch reference model on every generated token of the first 20 prompts (exact greedy and head-only); fast decoder = reference decoder on all 200 prompts, both modes.

### WikiText-103 decoding speed, session C (repeat for form B) (`results/n7_timing_wt103_sessionC.json`; cloud CPU child container, 1 thread, nothing else running; not target hardware; 200 prompts x 112 new tokens, 9 interleaved rounds)

| Configuration | bits/token | exact for its model? | new tokens/s best | median | microseconds/token (best) | tail work (form B: search nodes) per new token | sequences identical to exact greedy |
|---|---|---|---|---|---|---|---|
| `n7_esc64_prior_L0` exact greedy (two-level) | 6.056 | yes | 17,462 | 13,370 | 57.27 | 0.606 | - |
| `n7_esc64_prior_L0` head only (two-level) | 6.056 | no (never a tail token) | 484,632 | 353,239 | 2.06 | 0.000 | 100.0% |
| `n7_esc64_prior_d64L1` exact greedy (two-level) | 5.603 | yes | 30,230 | 24,228 | 33.08 | 0.433 | - |
| `n7_esc64_prior_d64L1` head only (two-level) | 5.603 | no (never a tail token) | 125,976 | 90,876 | 7.94 | 0.000 | 86.0% |
| `n7_esc64_prior_L1` exact greedy (two-level) | 5.508 | yes | 12,781 | 11,599 | 78.24 | 0.433 | - |
| `n7_esc64_prior_L1` head only (two-level) | 5.508 | no (never a tail token) | 43,250 | 37,834 | 23.12 | 0.000 | 69.0% |
| `n7_esc64_prior` exact greedy (two-level) | 5.477 | yes | 8,837 | 7,969 | 113.16 | 0.423 | - |
| `n7_esc64_prior` head only (two-level) | 5.477 | no (never a tail token) | 20,278 | 16,934 | 49.31 | 0.000 | 73.0% |
| `w_base` exact greedy (context mixing, cm_infer_fast) | 5.532 | yes | 383,922 | 211,459 | 2.60 | 0.223 | - |
| `w_base` head only (context mixing, cm_infer_fast) | 5.532 | no (never a tail token) | 359,134 | 244,114 | 2.78 | 0.000 | 98.0% |
| `w_base` exact greedy reference decoder (context mixing, cm_infer) | 5.532 | yes | 95,911 | 75,868 | 10.43 | 0.223 | - |
| `w_base` replay real text exact (context mixing, cm_infer_fast) | 5.532 | yes | 271,254 | 194,803 | 3.69 | 0.436 | - |
| `w_c8` exact greedy (context mixing, cm_infer_fast) | 5.301 | yes | 344,110 | 203,200 | 2.91 | 0.197 | - |
| `w_c8` head only (context mixing, cm_infer_fast) | 5.301 | no (never a tail token) | 358,818 | 216,017 | 2.79 | 0.000 | 98.5% |
| `w_c8` exact greedy reference decoder (context mixing, cm_infer) | 5.301 | yes | 87,809 | 70,644 | 11.39 | 0.197 | - |
| `w_c8` replay real text exact (context mixing, cm_infer_fast) | 5.301 | yes | 246,768 | 176,815 | 4.05 | 0.405 | - |
| `w_c8_lean` exact greedy (context mixing, cm_infer_fast) | 5.320 | yes | 432,877 | 321,577 | 2.31 | 0.188 | - |
| `w_c8_lean` head only (context mixing, cm_infer_fast) | 5.320 | no (never a tail token) | 469,518 | 370,719 | 2.13 | 0.000 | 97.5% |
| `w_c8_lean` exact greedy reference decoder (context mixing, cm_infer) | 5.320 | yes | 91,645 | 72,685 | 10.91 | 0.188 | - |
| `w_c8_lean` replay real text exact (context mixing, cm_infer_fast) | 5.320 | yes | 305,588 | 243,296 | 3.27 | 0.410 | - |
| `bs_base` exact greedy (context mixing form B, cm_bit_fast) | 5.449 | yes | 67,005 | 52,347 | 14.92 | 19.907 | - |
| `bs_base` descent (context mixing form B, cm_bit_fast) | 5.449 | no (descent) | 98,829 | 75,429 | 10.12 | 13.000 | 0.0% |
| `bs_base` exact greedy reference decoder (context mixing form B, cm_bit) | 5.449 | yes | 47,499 | 34,347 | 21.05 | 19.907 | - |
| `bs_base` replay real text exact (context mixing form B, cm_bit_fast) | 5.449 | yes | 59,390 | 45,013 | 16.84 | 21.285 | - |
| `bs_c` exact greedy (context mixing form B, cm_bit_fast) | 5.085 | yes | 75,055 | 62,815 | 13.32 | 14.959 | - |
| `bs_c` descent (context mixing form B, cm_bit_fast) | 5.085 | no (descent) | 87,062 | 74,350 | 11.49 | 13.000 | 1.0% |
| `bs_c` exact greedy reference decoder (context mixing form B, cm_bit) | 5.085 | yes | 52,909 | 45,019 | 18.90 | 14.959 | - |
| `bs_c` replay real text exact (context mixing form B, cm_bit_fast) | 5.085 | yes | 57,130 | 44,451 | 17.50 | 19.917 | - |
| `b_c_lr2` exact greedy (context mixing form B, cm_bit_fast) | 5.197 | yes | 69,701 | 64,337 | 14.35 | 14.226 | - |
| `b_c_lr2` descent (context mixing form B, cm_bit_fast) | 5.197 | no (descent) | 96,887 | 74,001 | 10.32 | 13.000 | 1.5% |
| `b_c_lr2` exact greedy reference decoder (context mixing form B, cm_bit) | 5.197 | yes | 55,437 | 47,630 | 18.04 | 14.226 | - |
| `b_c_lr2` replay real text exact (context mixing form B, cm_bit_fast) | 5.197 | yes | 66,730 | 49,074 | 14.99 | 17.883 | - |

Same-session speed ratios, context mixing (exact greedy) over each two-level configuration: median of the per-round ratios [minimum - maximum over the rounds].

| Context mixing (bits/token) | `2L_L0` exact greedy (6.056) | `2L_L0` head only (6.056) | `2L_d64L1` exact greedy (5.603) | `2L_d64L1` head only (5.603) | `2L_L1` exact greedy (5.508) | `2L_L1` head only (5.508) | `2L` exact greedy (5.477) | `2L` head only (5.477) |
|---|---|---|---|---|---|---|---|---|
| `w_base` (5.532) | 15.8x [11.7 - 32.5] | 0.6x [0.4 - 1.1] | 8.7x [6.7 - 17.5] | 2.3x [1.8 - 4.0] | 18.9x [15.3 - 35.0] | 5.4x [4.6 - 10.6] | 25.9x [20.8 - 47.8] | 12.2x [10.7 - 19.6] |
| `w_c8` (5.301) | 16.5x [10.6 - 25.4] | 0.6x [0.4 - 0.9] | 10.0x [6.3 - 13.7] | 2.2x [1.7 - 3.8] | 18.9x [15.9 - 30.9] | 5.3x [4.8 - 9.1] | 25.9x [22.0 - 45.9] | 12.2x [10.4 - 17.0] |
| `w_c8_lean` (5.320) | 26.1x [17.0 - 31.2] | 0.9x [0.6 - 1.2] | 13.9x [10.4 - 16.4] | 3.5x [2.9 - 4.8] | 27.3x [25.6 - 38.9] | 8.2x [7.3 - 11.5] | 40.4x [35.4 - 57.7] | 19.0x [15.8 - 21.3] |
| `bs_base` (5.449) | 4.0x [3.0 - 5.2] | 0.1x [0.1 - 0.2] | 2.2x [1.6 - 2.7] | 0.6x [0.4 - 0.6] | 4.5x [4.2 - 5.2] | 1.3x [1.2 - 1.6] | 6.6x [5.7 - 8.3] | 3.0x [2.4 - 3.5] |
| `bs_c` (5.085) | 4.6x [4.3 - 5.4] | 0.2x [0.1 - 0.2] | 2.6x [1.9 - 3.1] | 0.7x [0.5 - 0.8] | 5.2x [4.7 - 6.7] | 1.6x [1.4 - 2.0] | 7.4x [7.1 - 9.9] | 3.7x [3.0 - 4.7] |
| `b_c_lr2` (5.197) | 4.7x [3.9 - 5.9] | 0.2x [0.1 - 0.2] | 2.6x [2.1 - 3.2] | 0.7x [0.5 - 0.8] | 5.7x [4.8 - 6.4] | 1.7x [1.5 - 1.9] | 8.1x [7.3 - 9.1] | 3.7x [3.2 - 4.3] |

Checks in that session (ALL PASSED): two-level fast engine = reference engine on the first 20 prompts; context-mixing reference decoder = PyTorch reference model on every generated token of the first 20 prompts (exact greedy and head-only); fast decoder = reference decoder on all 200 prompts, both modes.

### WikiText-103 decoding speed, order-4 index variants (`results/n7_timing_wt103_order4.json`; cloud CPU child container, 1 thread, nothing else running; not target hardware; 200 prompts x 112 new tokens, 9 interleaved rounds)

| Configuration | bits/token | exact for its model? | new tokens/s best | median | microseconds/token (best) | tail work (form B: search nodes) per new token | sequences identical to exact greedy |
|---|---|---|---|---|---|---|---|
| `n7_esc64_prior_d64L1` exact greedy (two-level) | 5.603 | yes | 30,993 | 22,370 | 32.26 | 0.433 | - |
| `n7_esc64_prior_d64L1` head only (two-level) | 5.603 | no (never a tail token) | 120,912 | 88,826 | 8.27 | 0.000 | 86.0% |
| `n7_esc64_prior_L1` exact greedy (two-level) | 5.508 | yes | 14,741 | 11,455 | 67.84 | 0.433 | - |
| `n7_esc64_prior_L1` head only (two-level) | 5.508 | no (never a tail token) | 45,106 | 36,826 | 22.17 | 0.000 | 69.0% |
| `n7_esc64_prior` exact greedy (two-level) | 5.477 | yes | 9,211 | 8,427 | 108.57 | 0.423 | - |
| `n7_esc64_prior` head only (two-level) | 5.477 | no (never a tail token) | 23,016 | 19,192 | 43.45 | 0.000 | 73.0% |
| `w4_base` exact greedy (context mixing, cm_infer_fast) | 5.665 | yes | 461,037 | 258,521 | 2.17 | 0.222 | - |
| `w4_base` head only (context mixing, cm_infer_fast) | 5.665 | no (never a tail token) | 522,037 | 295,900 | 1.92 | 0.000 | 92.0% |
| `w4_base` exact greedy reference decoder (context mixing, cm_infer) | 5.665 | yes | 130,922 | 89,207 | 7.64 | 0.222 | - |
| `w4_base` replay real text exact (context mixing, cm_infer_fast) | 5.665 | yes | 323,500 | 217,934 | 3.09 | 0.454 | - |
| `w4_c8s` exact greedy (context mixing, cm_infer_fast) | 5.414 | yes | 269,054 | 208,611 | 3.72 | 0.279 | - |
| `w4_c8s` head only (context mixing, cm_infer_fast) | 5.414 | no (never a tail token) | 313,759 | 195,793 | 3.19 | 0.000 | 97.0% |
| `w4_c8s` exact greedy reference decoder (context mixing, cm_infer) | 5.414 | yes | 105,421 | 76,765 | 9.49 | 0.279 | - |
| `w4_c8s` replay real text exact (context mixing, cm_infer_fast) | 5.414 | yes | 203,752 | 136,079 | 4.91 | 0.414 | - |
| `bs4_base` exact greedy (context mixing form B, cm_bit_fast) | 5.587 | yes | 66,541 | 59,466 | 15.03 | 21.336 | - |
| `bs4_base` descent (context mixing form B, cm_bit_fast) | 5.587 | no (descent) | 117,075 | 90,023 | 8.54 | 13.000 | 0.0% |
| `bs4_base` exact greedy reference decoder (context mixing form B, cm_bit) | 5.587 | yes | 49,357 | 41,485 | 20.26 | 21.336 | - |
| `bs4_base` replay real text exact (context mixing form B, cm_bit_fast) | 5.587 | yes | 63,839 | 51,196 | 15.66 | 22.037 | - |
| `bs4_c` exact greedy (context mixing form B, cm_bit_fast) | 5.212 | yes | 96,518 | 74,034 | 10.36 | 14.714 | - |
| `bs4_c` descent (context mixing form B, cm_bit_fast) | 5.212 | no (descent) | 116,041 | 90,136 | 8.62 | 13.000 | 2.0% |
| `bs4_c` exact greedy reference decoder (context mixing form B, cm_bit) | 5.212 | yes | 65,001 | 57,679 | 15.38 | 14.714 | - |
| `bs4_c` replay real text exact (context mixing form B, cm_bit_fast) | 5.212 | yes | 70,148 | 48,590 | 14.26 | 20.518 | - |

Same-session speed ratios, context mixing (exact greedy) over each two-level configuration: median of the per-round ratios [minimum - maximum over the rounds].

| Context mixing (bits/token) | `2L_d64L1` exact greedy (5.603) | `2L_d64L1` head only (5.603) | `2L_L1` exact greedy (5.508) | `2L_L1` head only (5.508) | `2L` exact greedy (5.477) | `2L` head only (5.477) |
|---|---|---|---|---|---|---|
| `w4_base` (5.665) | 11.7x [8.6 - 19.5] | 2.9x [2.1 - 5.6] | 22.5x [17.1 - 38.1] | 6.9x [5.7 - 12.7] | 31.5x [27.8 - 60.2] | 13.7x [12.2 - 23.2] |
| `w4_c8s` (5.414) | 8.0x [6.6 - 11.5] | 2.2x [1.5 - 3.3] | 19.3x [11.5 - 22.5] | 5.2x [4.0 - 7.4] | 25.3x [18.6 - 35.1] | 11.0x [8.8 - 13.5] |
| `bs4_base` (5.587) | 2.5x [1.9 - 3.0] | 0.6x [0.5 - 0.7] | 4.9x [3.8 - 5.9] | 1.5x [1.3 - 1.7] | 7.1x [6.1 - 8.2] | 3.0x [2.4 - 4.0] |
| `bs4_c` (5.212) | 3.3x [2.7 - 3.7] | 0.9x [0.6 - 1.1] | 6.1x [5.3 - 8.1] | 2.0x [1.6 - 2.5] | 8.7x [7.6 - 11.9] | 4.0x [3.2 - 4.9] |

Checks in that session (ALL PASSED): two-level fast engine = reference engine on the first 20 prompts; context-mixing reference decoder = PyTorch reference model on every generated token of the first 20 prompts (exact greedy and head-only); fast decoder = reference decoder on all 200 prompts, both modes.

### WikiText-103 decoding speed: every session side by side (new tokens per second, best / median of the session's rounds; cloud CPU child container, 1 thread; not target hardware)

| Configuration | bits/token | sessionA | sessionB | sessionC | order4 |
|---|---|---|---|---|---|
| `n7_esc64_prior_L0` exact greedy (two-level) | 6.056 | 19,777 / 15,081 | 17,166 / 12,706 | 17,462 / 13,370 | - |
| `n7_esc64_prior_L0` head only (two-level) | 6.056 | 518,830 / 355,843 | 496,220 / 329,495 | 484,632 / 353,239 | - |
| `n7_esc64_prior_d64L1` exact greedy (two-level) | 5.603 | 34,234 / 29,542 | 33,311 / 22,018 | 30,230 / 24,228 | 30,993 / 22,370 |
| `n7_esc64_prior_d64L1` head only (two-level) | 5.603 | 131,377 / 121,489 | 120,077 / 88,700 | 125,976 / 90,876 | 120,912 / 88,826 |
| `n7_esc64_prior_L1` exact greedy (two-level) | 5.508 | 15,782 / 14,155 | 11,768 / 11,060 | 12,781 / 11,599 | 14,741 / 11,455 |
| `n7_esc64_prior_L1` head only (two-level) | 5.508 | 56,154 / 50,851 | 51,729 / 37,537 | 43,250 / 37,834 | 45,106 / 36,826 |
| `w_base` exact greedy (context mixing) | 5.532 | 378,864 / 351,334 | 347,561 / 203,117 | 383,922 / 211,459 | - |
| `w_base` head only (context mixing) | 5.532 | 462,346 / 440,400 | 356,652 / 234,958 | 359,134 / 244,114 | - |
| `w_base` exact greedy reference decoder (context mixing) | 5.532 | 116,799 / 95,261 | 101,287 / 71,142 | 95,911 / 75,868 | - |
| `w_base` replay real text exact (context mixing) | 5.532 | 296,822 / 185,262 | 287,563 / 186,364 | 271,254 / 194,803 | - |
| `w_bases` exact greedy (context mixing) | 5.514 | 295,207 / 161,062 | 167,396 / 157,607 | - | - |
| `w_bases` head only (context mixing) | 5.514 | 322,259 / 174,903 | 190,007 / 174,116 | - | - |
| `w_bases` exact greedy reference decoder (context mixing) | 5.514 | 95,123 / 69,052 | 65,111 / 61,781 | - | - |
| `w_bases` replay real text exact (context mixing) | 5.514 | 194,442 / 135,499 | 134,032 / 126,947 | - | - |
| `w_base_lean` exact greedy (context mixing) | 5.553 | 686,375 / 416,625 | 574,908 / 403,800 | - | - |
| `w_base_lean` head only (context mixing) | 5.553 | 834,636 / 480,555 | 807,924 / 467,773 | - | - |
| `w_base_lean` exact greedy reference decoder (context mixing) | 5.553 | 114,818 / 78,662 | 110,668 / 75,423 | - | - |
| `w_base_lean` replay real text exact (context mixing) | 5.553 | 443,260 / 303,695 | 388,329 / 294,685 | - | - |
| `w_c8` exact greedy (context mixing) | 5.301 | 326,061 / 195,723 | 293,349 / 189,579 | 344,110 / 203,200 | - |
| `w_c8` head only (context mixing) | 5.301 | 351,837 / 339,664 | 220,191 / 200,489 | 358,818 / 216,017 | - |
| `w_c8` exact greedy reference decoder (context mixing) | 5.301 | 102,873 / 90,784 | 68,488 / 67,647 | 87,809 / 70,644 | - |
| `w_c8` replay real text exact (context mixing) | 5.301 | 271,964 / 176,760 | 208,292 / 165,135 | 246,768 / 176,815 | - |
| `w_c8_lean` exact greedy (context mixing) | 5.320 | 506,131 / 326,499 | 316,952 / 302,435 | 432,877 / 321,577 | - |
| `w_c8_lean` head only (context mixing) | 5.320 | 574,671 / 375,361 | 415,960 / 351,164 | 469,518 / 370,719 | - |
| `w_c8_lean` exact greedy reference decoder (context mixing) | 5.320 | 104,359 / 75,338 | 74,057 / 69,019 | 91,645 / 72,685 | - |
| `w_c8_lean` replay real text exact (context mixing) | 5.320 | 351,152 / 246,442 | 242,731 / 230,599 | 305,588 / 243,296 | - |
| `w_c8s` exact greedy (context mixing) | 5.286 | 242,852 / 150,755 | 157,606 / 140,689 | - | - |
| `w_c8s` head only (context mixing) | 5.286 | 253,039 / 157,371 | 153,826 / 143,976 | - | - |
| `w_c8s` exact greedy reference decoder (context mixing) | 5.286 | 85,880 / 61,359 | 62,698 / 58,328 | - | - |
| `w_c8s` replay real text exact (context mixing) | 5.286 | 186,317 / 126,111 | 124,643 / 119,180 | - | - |
| `w_c8s_lean` exact greedy (context mixing) | 5.302 | 312,633 / 211,103 | 210,289 / 197,975 | - | - |
| `w_c8s_lean` head only (context mixing) | 5.302 | 339,479 / 223,469 | 233,721 / 218,150 | - | - |
| `w_c8s_lean` exact greedy reference decoder (context mixing) | 5.302 | 92,513 / 64,710 | 63,330 / 60,775 | - | - |
| `w_c8s_lean` replay real text exact (context mixing) | 5.302 | 216,866 / 162,149 | 161,699 / 145,793 | - | - |
| `w_c8_min` exact greedy (context mixing) | 5.330 | 371,480 / 226,201 | 223,683 / 213,295 | - | - |
| `w_c8_min` head only (context mixing) | 5.330 | 340,974 / 242,580 | 237,169 / 227,660 | - | - |
| `w_c8_min` exact greedy reference decoder (context mixing) | 5.330 | 100,290 / 74,695 | 78,372 / 68,984 | - | - |
| `w_c8_min` replay real text exact (context mixing) | 5.330 | 265,538 / 188,963 | 214,682 / 189,090 | - | - |
| `n7_esc64_prior` exact greedy (two-level) | 5.477 | - | 8,374 / 7,921 | 8,837 / 7,969 | 9,211 / 8,427 |
| `n7_esc64_prior` head only (two-level) | 5.477 | - | 22,730 / 16,514 | 20,278 / 16,934 | 23,016 / 19,192 |
| `bs_base` exact greedy (context mixing form B) | 5.449 | - | 52,490 / 49,888 | 67,005 / 52,347 | - |
| `bs_base` descent (context mixing form B) | 5.449 | - | 73,607 / 70,104 | 98,829 / 75,429 | - |
| `bs_base` exact greedy reference decoder (context mixing form B) | 5.449 | - | 38,622 / 33,095 | 47,499 / 34,347 | - |
| `bs_base` replay real text exact (context mixing form B) | 5.449 | - | 58,212 / 43,771 | 59,390 / 45,013 | - |
| `bs_c` exact greedy (context mixing form B) | 5.085 | - | 79,329 / 60,416 | 75,055 / 62,815 | - |
| `bs_c` descent (context mixing form B) | 5.085 | - | 109,038 / 68,805 | 87,062 / 74,350 | - |
| `bs_c` exact greedy reference decoder (context mixing form B) | 5.085 | - | 51,763 / 43,704 | 52,909 / 45,019 | - |
| `bs_c` replay real text exact (context mixing form B) | 5.085 | - | 61,880 / 43,653 | 57,130 / 44,451 | - |
| `b_c_lr2` exact greedy (context mixing form B) | 5.197 | - | - | 69,701 / 64,337 | - |
| `b_c_lr2` descent (context mixing form B) | 5.197 | - | - | 96,887 / 74,001 | - |
| `b_c_lr2` exact greedy reference decoder (context mixing form B) | 5.197 | - | - | 55,437 / 47,630 | - |
| `b_c_lr2` replay real text exact (context mixing form B) | 5.197 | - | - | 66,730 / 49,074 | - |
| `w4_base` exact greedy (context mixing) | 5.665 | - | - | - | 461,037 / 258,521 |
| `w4_base` head only (context mixing) | 5.665 | - | - | - | 522,037 / 295,900 |
| `w4_base` exact greedy reference decoder (context mixing) | 5.665 | - | - | - | 130,922 / 89,207 |
| `w4_base` replay real text exact (context mixing) | 5.665 | - | - | - | 323,500 / 217,934 |
| `w4_c8s` exact greedy (context mixing) | 5.414 | - | - | - | 269,054 / 208,611 |
| `w4_c8s` head only (context mixing) | 5.414 | - | - | - | 313,759 / 195,793 |
| `w4_c8s` exact greedy reference decoder (context mixing) | 5.414 | - | - | - | 105,421 / 76,765 |
| `w4_c8s` replay real text exact (context mixing) | 5.414 | - | - | - | 203,752 / 136,079 |
| `bs4_base` exact greedy (context mixing form B) | 5.587 | - | - | - | 66,541 / 59,466 |
| `bs4_base` descent (context mixing form B) | 5.587 | - | - | - | 117,075 / 90,023 |
| `bs4_base` exact greedy reference decoder (context mixing form B) | 5.587 | - | - | - | 49,357 / 41,485 |
| `bs4_base` replay real text exact (context mixing form B) | 5.587 | - | - | - | 63,839 / 51,196 |
| `bs4_c` exact greedy (context mixing form B) | 5.212 | - | - | - | 96,518 / 74,034 |
| `bs4_c` descent (context mixing form B) | 5.212 | - | - | - | 116,041 / 90,136 |
| `bs4_c` exact greedy reference decoder (context mixing form B) | 5.212 | - | - | - | 65,001 / 57,679 |
| `bs4_c` replay real text exact (context mixing form B) | 5.212 | - | - | - | 70,148 / 48,590 |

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
| Form B (bitwise over a code tree): orders 1-5 only, frequency-ordered codes (`ts_b_base`) | **0.873** | **0.897** | 3.686 / 3.789 | 43.5% / 42.4% | - |
| Form B (bitwise over a code tree): + window cache, frequency-ordered codes (`ts_b_c`) | **0.814** | **0.836** | 3.439 / 3.530 | 45.2% / 44.2% | - |
| Form B (bitwise over a code tree): orders 1-5 only, similarity codes (`ts_bs_base`) | **0.866** | **0.890** | 3.658 / 3.759 | 43.5% / 42.4% | - |
| Form B (bitwise over a code tree): + window cache, similarity codes (`ts_bs_c`) | **0.789** | **0.810** | 3.333 / 3.420 | 45.8% / 44.8% | - |
| Two-level, no transformer layer (d=128, L=0) (trained here, 06d) | 0.965 | 0.989 | 4.073 / 4.176 | 40.5% / 39.6% | 92.1% / 91.6% |
| Two-level, d=64, 1 layer (trained here, 06d) | 0.806 | 0.828 | 3.405 / 3.497 | 47.0% / 45.9% | 92.1% / 91.6% |
| Two-level, d=128, 1 layer (trained here, 06d) | 0.771 | 0.792 | 3.255 / 3.344 | 48.5% / 47.4% | 92.1% / 91.6% |

### TinyStories decoding speed, session A (`results/n7_timing_ts_sessionA.json`; cloud CPU child container, 1 thread, nothing else running; not target hardware; 200 prompts x 112 new tokens, 9 interleaved rounds)

| Configuration | bits/token | exact for its model? | new tokens/s best | median | microseconds/token (best) | tail work (form B: search nodes) per new token | sequences identical to exact greedy |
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

### TinyStories decoding speed, session B (repeat, with form B) (`results/n7_timing_ts_sessionB.json`; cloud CPU child container, 1 thread, nothing else running; not target hardware; 200 prompts x 112 new tokens, 9 interleaved rounds)

| Configuration | bits/token | exact for its model? | new tokens/s best | median | microseconds/token (best) | tail work (form B: search nodes) per new token | sequences identical to exact greedy |
|---|---|---|---|---|---|---|---|
| `n7_esc64_prior_L0` exact greedy (two-level) | 4.056 | yes | 64,035 | 45,702 | 15.62 | 0.161 | - |
| `n7_esc64_prior_L0` head only (two-level) | 4.056 | no (never a tail token) | 491,361 | 358,381 | 2.04 | 0.000 | 100.0% |
| `n7_esc64_prior_d64L1` exact greedy (two-level) | 3.386 | yes | 104,846 | 90,886 | 9.54 | 0.044 | - |
| `n7_esc64_prior_d64L1` head only (two-level) | 3.386 | no (never a tail token) | 138,049 | 115,626 | 7.24 | 0.000 | 90.5% |
| `n7_esc64_prior_L1` exact greedy (two-level) | 3.236 | yes | 38,151 | 29,345 | 26.21 | 0.055 | - |
| `n7_esc64_prior_L1` head only (two-level) | 3.236 | no (never a tail token) | 53,859 | 42,582 | 18.57 | 0.000 | 77.5% |
| `ts_base` exact greedy (context mixing, cm_infer_fast) | 3.678 | yes | 447,765 | 256,205 | 2.23 | 0.040 | - |
| `ts_base` head only (context mixing, cm_infer_fast) | 3.678 | no (never a tail token) | 439,344 | 278,253 | 2.28 | 0.000 | 100.0% |
| `ts_base` exact greedy reference decoder (context mixing, cm_infer) | 3.678 | yes | 104,085 | 76,260 | 9.61 | 0.040 | - |
| `ts_base` replay real text exact (context mixing, cm_infer_fast) | 3.678 | yes | 237,635 | 188,491 | 4.21 | 0.118 | - |
| `ts_c8` exact greedy (context mixing, cm_infer_fast) | 3.450 | yes | 354,683 | 221,892 | 2.82 | 0.039 | - |
| `ts_c8` head only (context mixing, cm_infer_fast) | 3.450 | no (never a tail token) | 360,026 | 233,811 | 2.78 | 0.000 | 100.0% |
| `ts_c8` exact greedy reference decoder (context mixing, cm_infer) | 3.450 | yes | 91,953 | 69,043 | 10.88 | 0.039 | - |
| `ts_c8` replay real text exact (context mixing, cm_infer_fast) | 3.450 | yes | 274,791 | 182,080 | 3.64 | 0.092 | - |
| `ts_c8_lean` exact greedy (context mixing, cm_infer_fast) | 3.464 | yes | 574,831 | 367,798 | 1.74 | 0.047 | - |
| `ts_c8_lean` head only (context mixing, cm_infer_fast) | 3.464 | no (never a tail token) | 624,407 | 403,895 | 1.60 | 0.000 | 100.0% |
| `ts_c8_lean` exact greedy reference decoder (context mixing, cm_infer) | 3.464 | yes | 101,717 | 78,682 | 9.83 | 0.047 | - |
| `ts_c8_lean` replay real text exact (context mixing, cm_infer_fast) | 3.464 | yes | 379,675 | 308,170 | 2.63 | 0.096 | - |
| `ts_c8s` exact greedy (context mixing, cm_infer_fast) | 3.436 | yes | 241,923 | 196,670 | 4.13 | 0.037 | - |
| `ts_c8s` head only (context mixing, cm_infer_fast) | 3.436 | no (never a tail token) | 237,594 | 192,512 | 4.21 | 0.000 | 100.0% |
| `ts_c8s` exact greedy reference decoder (context mixing, cm_infer) | 3.436 | yes | 83,346 | 71,767 | 12.00 | 0.037 | - |
| `ts_c8s` replay real text exact (context mixing, cm_infer_fast) | 3.436 | yes | 182,057 | 159,540 | 5.49 | 0.091 | - |
| `ts_c8s_lean` exact greedy (context mixing, cm_infer_fast) | 3.448 | yes | 327,318 | 249,048 | 3.06 | 0.046 | - |
| `ts_c8s_lean` head only (context mixing, cm_infer_fast) | 3.448 | no (never a tail token) | 340,221 | 237,248 | 2.94 | 0.000 | 100.0% |
| `ts_c8s_lean` exact greedy reference decoder (context mixing, cm_infer) | 3.448 | yes | 77,599 | 65,997 | 12.89 | 0.046 | - |
| `ts_c8s_lean` replay real text exact (context mixing, cm_infer_fast) | 3.448 | yes | 228,372 | 189,017 | 4.38 | 0.097 | - |
| `ts_bs_base` exact greedy (context mixing form B, cm_bit_fast) | 3.644 | yes | 103,082 | 81,475 | 9.70 | 16.407 | - |
| `ts_bs_base` descent (context mixing form B, cm_bit_fast) | 3.644 | no (descent) | 126,429 | 83,363 | 7.91 | 13.000 | 1.0% |
| `ts_bs_base` exact greedy reference decoder (context mixing form B, cm_bit) | 3.644 | yes | 61,699 | 42,647 | 16.21 | 16.407 | - |
| `ts_bs_base` replay real text exact (context mixing form B, cm_bit_fast) | 3.644 | yes | 80,898 | 64,782 | 12.36 | 17.074 | - |
| `ts_bs_c` exact greedy (context mixing form B, cm_bit_fast) | 3.323 | yes | 99,194 | 62,796 | 10.08 | 14.223 | - |
| `ts_bs_c` descent (context mixing form B, cm_bit_fast) | 3.323 | no (descent) | 111,414 | 84,565 | 8.98 | 13.000 | 2.0% |
| `ts_bs_c` exact greedy reference decoder (context mixing form B, cm_bit) | 3.323 | yes | 66,172 | 51,408 | 15.11 | 14.223 | - |
| `ts_bs_c` replay real text exact (context mixing form B, cm_bit_fast) | 3.323 | yes | 81,953 | 55,899 | 12.20 | 16.249 | - |

Same-session speed ratios, context mixing (exact greedy) over each two-level configuration: median of the per-round ratios [minimum - maximum over the rounds].

| Context mixing (bits/token) | `2L_L0` exact greedy (4.056) | `2L_L0` head only (4.056) | `2L_d64L1` exact greedy (3.386) | `2L_d64L1` head only (3.386) | `2L_L1` exact greedy (3.236) | `2L_L1` head only (3.236) |
|---|---|---|---|---|---|---|
| `ts_base` (3.678) | 5.8x [3.7 - 12.1] | 0.8x [0.5 - 1.5] | 3.8x [2.5 - 7.6] | 2.8x [1.9 - 5.6] | 9.1x [6.4 - 18.4] | 6.7x [4.7 - 10.5] |
| `ts_c8` (3.450) | 5.1x [3.2 - 7.8] | 0.7x [0.4 - 1.0] | 3.3x [2.2 - 3.8] | 2.5x [1.7 - 2.8] | 8.1x [5.3 - 12.1] | 5.9x [3.8 - 8.2] |
| `ts_c8_lean` (3.464) | 8.3x [5.9 - 13.4] | 1.1x [0.7 - 1.6] | 5.2x [3.6 - 8.5] | 4.1x [2.6 - 6.2] | 13.1x [9.0 - 20.4] | 9.6x [7.9 - 11.7] |
| `ts_c8s` (3.436) | 3.8x [2.7 - 5.3] | 0.5x [0.4 - 0.7] | 2.3x [1.8 - 2.9] | 1.8x [1.4 - 2.2] | 5.7x [4.6 - 8.2] | 4.3x [3.4 - 5.5] |
| `ts_c8s_lean` (3.448) | 5.3x [3.8 - 6.7] | 0.7x [0.5 - 0.9] | 3.3x [2.0 - 4.3] | 2.4x [1.5 - 3.2] | 8.0x [6.5 - 10.2] | 5.9x [3.9 - 9.0] |
| `ts_bs_base` (3.644) | 1.6x [1.2 - 2.4] | 0.2x [0.1 - 0.3] | 1.0x [0.6 - 1.5] | 0.8x [0.5 - 1.1] | 2.5x [1.9 - 3.6] | 1.9x [1.2 - 2.4] |
| `ts_bs_c` (3.323) | 1.5x [1.0 - 2.2] | 0.2x [0.1 - 0.3] | 0.9x [0.6 - 1.4] | 0.8x [0.5 - 1.0] | 2.2x [1.6 - 3.3] | 1.7x [1.2 - 1.9] |

Checks in that session (ALL PASSED): two-level fast engine = reference engine on the first 20 prompts; context-mixing reference decoder = PyTorch reference model on every generated token of the first 20 prompts (exact greedy and head-only); fast decoder = reference decoder on all 200 prompts, both modes.

### TinyStories decoding speed, session C (repeat for form B) (`results/n7_timing_ts_sessionC.json`; cloud CPU child container, 1 thread, nothing else running; not target hardware; 200 prompts x 112 new tokens, 9 interleaved rounds)

| Configuration | bits/token | exact for its model? | new tokens/s best | median | microseconds/token (best) | tail work (form B: search nodes) per new token | sequences identical to exact greedy |
|---|---|---|---|---|---|---|---|
| `n7_esc64_prior_L0` exact greedy (two-level) | 4.056 | yes | 68,613 | 56,867 | 14.57 | 0.161 | - |
| `n7_esc64_prior_L0` head only (two-level) | 4.056 | no (never a tail token) | 523,469 | 482,156 | 1.91 | 0.000 | 100.0% |
| `n7_esc64_prior_d64L1` exact greedy (two-level) | 3.386 | yes | 104,464 | 88,347 | 9.57 | 0.044 | - |
| `n7_esc64_prior_d64L1` head only (two-level) | 3.386 | no (never a tail token) | 138,961 | 119,790 | 7.20 | 0.000 | 90.5% |
| `n7_esc64_prior_L1` exact greedy (two-level) | 3.236 | yes | 41,919 | 35,668 | 23.86 | 0.055 | - |
| `n7_esc64_prior_L1` head only (two-level) | 3.236 | no (never a tail token) | 55,929 | 51,686 | 17.88 | 0.000 | 77.5% |
| `ts_c8` exact greedy (context mixing, cm_infer_fast) | 3.450 | yes | 371,580 | 316,876 | 2.69 | 0.039 | - |
| `ts_c8` head only (context mixing, cm_infer_fast) | 3.450 | no (never a tail token) | 379,192 | 323,478 | 2.64 | 0.000 | 100.0% |
| `ts_c8` exact greedy reference decoder (context mixing, cm_infer) | 3.450 | yes | 102,211 | 90,883 | 9.78 | 0.039 | - |
| `ts_c8` replay real text exact (context mixing, cm_infer_fast) | 3.450 | yes | 286,588 | 272,972 | 3.49 | 0.092 | - |
| `ts_c8_lean` exact greedy (context mixing, cm_infer_fast) | 3.464 | yes | 591,139 | 505,086 | 1.69 | 0.047 | - |
| `ts_c8_lean` head only (context mixing, cm_infer_fast) | 3.464 | no (never a tail token) | 649,433 | 537,253 | 1.54 | 0.000 | 100.0% |
| `ts_c8_lean` exact greedy reference decoder (context mixing, cm_infer) | 3.464 | yes | 102,168 | 94,278 | 9.79 | 0.047 | - |
| `ts_c8_lean` replay real text exact (context mixing, cm_infer_fast) | 3.464 | yes | 390,957 | 332,407 | 2.56 | 0.096 | - |
| `ts_bs_base` exact greedy (context mixing form B, cm_bit_fast) | 3.644 | yes | 100,894 | 86,908 | 9.91 | 16.407 | - |
| `ts_bs_base` descent (context mixing form B, cm_bit_fast) | 3.644 | no (descent) | 127,256 | 105,989 | 7.86 | 13.000 | 1.0% |
| `ts_bs_base` exact greedy reference decoder (context mixing form B, cm_bit) | 3.644 | yes | 62,955 | 53,837 | 15.88 | 16.407 | - |
| `ts_bs_base` replay real text exact (context mixing form B, cm_bit_fast) | 3.644 | yes | 83,741 | 75,373 | 11.94 | 17.074 | - |
| `ts_bs_c` exact greedy (context mixing form B, cm_bit_fast) | 3.323 | yes | 95,062 | 76,794 | 10.52 | 14.223 | - |
| `ts_bs_c` descent (context mixing form B, cm_bit_fast) | 3.323 | no (descent) | 99,544 | 73,942 | 10.05 | 13.000 | 2.0% |
| `ts_bs_c` exact greedy reference decoder (context mixing form B, cm_bit) | 3.323 | yes | 68,473 | 52,262 | 14.60 | 14.223 | - |
| `ts_bs_c` replay real text exact (context mixing form B, cm_bit_fast) | 3.323 | yes | 79,238 | 65,464 | 12.62 | 16.249 | - |
| `ts_b_c` exact greedy (context mixing form B, cm_bit_fast) | 3.428 | yes | 104,257 | 84,664 | 9.59 | 13.579 | - |
| `ts_b_c` descent (context mixing form B, cm_bit_fast) | 3.428 | no (descent) | 110,731 | 92,682 | 9.03 | 13.000 | 0.0% |
| `ts_b_c` exact greedy reference decoder (context mixing form B, cm_bit) | 3.428 | yes | 69,051 | 66,009 | 14.48 | 13.579 | - |
| `ts_b_c` replay real text exact (context mixing form B, cm_bit_fast) | 3.428 | yes | 83,612 | 72,568 | 11.96 | 14.875 | - |

Same-session speed ratios, context mixing (exact greedy) over each two-level configuration: median of the per-round ratios [minimum - maximum over the rounds].

| Context mixing (bits/token) | `2L_L0` exact greedy (4.056) | `2L_L0` head only (4.056) | `2L_d64L1` exact greedy (3.386) | `2L_d64L1` head only (3.386) | `2L_L1` exact greedy (3.236) | `2L_L1` head only (3.236) |
|---|---|---|---|---|---|---|
| `ts_c8` (3.450) | 5.2x [2.7 - 7.9] | 0.6x [0.4 - 1.0] | 3.6x [1.8 - 5.0] | 2.8x [1.3 - 3.9] | 8.7x [4.4 - 10.8] | 6.0x [3.6 - 8.8] |
| `ts_c8_lean` (3.464) | 8.9x [5.1 - 13.7] | 1.1x [0.7 - 1.8] | 5.7x [3.4 - 8.7] | 4.4x [2.5 - 6.7] | 13.9x [8.2 - 18.5] | 10.5x [6.8 - 13.1] |
| `ts_bs_base` (3.644) | 1.5x [0.9 - 1.9] | 0.2x [0.1 - 0.2] | 1.0x [0.6 - 1.1] | 0.7x [0.5 - 1.1] | 2.4x [1.5 - 3.0] | 1.6x [1.2 - 2.3] |
| `ts_bs_c` (3.323) | 1.3x [0.9 - 2.3] | 0.2x [0.1 - 0.3] | 0.8x [0.6 - 1.5] | 0.7x [0.5 - 1.1] | 2.0x [1.7 - 3.0] | 1.5x [1.1 - 2.1] |
| `ts_b_c` (3.428) | 1.5x [1.2 - 1.8] | 0.2x [0.1 - 0.2] | 1.0x [0.8 - 1.3] | 0.7x [0.6 - 1.3] | 2.3x [1.8 - 2.9] | 1.9x [1.2 - 2.2] |

Checks in that session (ALL PASSED): two-level fast engine = reference engine on the first 20 prompts; context-mixing reference decoder = PyTorch reference model on every generated token of the first 20 prompts (exact greedy and head-only); fast decoder = reference decoder on all 200 prompts, both modes.

### TinyStories decoding speed: every session side by side (new tokens per second, best / median of the session's rounds; cloud CPU child container, 1 thread; not target hardware)

| Configuration | bits/token | sessionA | sessionB | sessionC |
|---|---|---|---|---|
| `n7_esc64_prior_L0` exact greedy (two-level) | 4.056 | 66,232 / 54,900 | 64,035 / 45,702 | 68,613 / 56,867 |
| `n7_esc64_prior_L0` head only (two-level) | 4.056 | 505,009 / 452,675 | 491,361 / 358,381 | 523,469 / 482,156 |
| `n7_esc64_prior_d64L1` exact greedy (two-level) | 3.386 | 95,216 / 90,933 | 104,846 / 90,886 | 104,464 / 88,347 |
| `n7_esc64_prior_d64L1` head only (two-level) | 3.386 | 120,902 / 106,647 | 138,049 / 115,626 | 138,961 / 119,790 |
| `n7_esc64_prior_L1` exact greedy (two-level) | 3.236 | 38,293 / 36,169 | 38,151 / 29,345 | 41,919 / 35,668 |
| `n7_esc64_prior_L1` head only (two-level) | 3.236 | 51,978 / 48,817 | 53,859 / 42,582 | 55,929 / 51,686 |
| `ts_base` exact greedy (context mixing) | 3.678 | 434,306 / 404,795 | 447,765 / 256,205 | - |
| `ts_base` head only (context mixing) | 3.678 | 471,608 / 458,420 | 439,344 / 278,253 | - |
| `ts_base` exact greedy reference decoder (context mixing) | 3.678 | 110,486 / 103,977 | 104,085 / 76,260 | - |
| `ts_base` replay real text exact (context mixing) | 3.678 | 317,655 / 236,292 | 237,635 / 188,491 | - |
| `ts_c8` exact greedy (context mixing) | 3.450 | 363,992 / 352,797 | 354,683 / 221,892 | 371,580 / 316,876 |
| `ts_c8` head only (context mixing) | 3.450 | 374,964 / 335,879 | 360,026 / 233,811 | 379,192 / 323,478 |
| `ts_c8` exact greedy reference decoder (context mixing) | 3.450 | 100,992 / 78,079 | 91,953 / 69,043 | 102,211 / 90,883 |
| `ts_c8` replay real text exact (context mixing) | 3.450 | 282,018 / 250,298 | 274,791 / 182,080 | 286,588 / 272,972 |
| `ts_c8_lean` exact greedy (context mixing) | 3.464 | 568,605 / 468,361 | 574,831 / 367,798 | 591,139 / 505,086 |
| `ts_c8_lean` head only (context mixing) | 3.464 | 619,112 / 481,354 | 624,407 / 403,895 | 649,433 / 537,253 |
| `ts_c8_lean` exact greedy reference decoder (context mixing) | 3.464 | 101,148 / 86,666 | 101,717 / 78,682 | 102,168 / 94,278 |
| `ts_c8_lean` replay real text exact (context mixing) | 3.464 | 381,105 / 337,019 | 379,675 / 308,170 | 390,957 / 332,407 |
| `ts_c8s` exact greedy (context mixing) | 3.436 | 251,773 / 198,839 | 241,923 / 196,670 | - |
| `ts_c8s` head only (context mixing) | 3.436 | 257,765 / 203,027 | 237,594 / 192,512 | - |
| `ts_c8s` exact greedy reference decoder (context mixing) | 3.436 | 78,078 / 73,945 | 83,346 / 71,767 | - |
| `ts_c8s` replay real text exact (context mixing) | 3.436 | 184,962 / 149,081 | 182,057 / 159,540 | - |
| `ts_c8s_lean` exact greedy (context mixing) | 3.448 | 333,363 / 232,527 | 327,318 / 249,048 | - |
| `ts_c8s_lean` head only (context mixing) | 3.448 | 353,802 / 311,136 | 340,221 / 237,248 | - |
| `ts_c8s_lean` exact greedy reference decoder (context mixing) | 3.448 | 85,661 / 72,742 | 77,599 / 65,997 | - |
| `ts_c8s_lean` replay real text exact (context mixing) | 3.448 | 227,417 / 178,061 | 228,372 / 189,017 | - |
| `ts_bs_base` exact greedy (context mixing form B) | 3.644 | - | 103,082 / 81,475 | 100,894 / 86,908 |
| `ts_bs_base` descent (context mixing form B) | 3.644 | - | 126,429 / 83,363 | 127,256 / 105,989 |
| `ts_bs_base` exact greedy reference decoder (context mixing form B) | 3.644 | - | 61,699 / 42,647 | 62,955 / 53,837 |
| `ts_bs_base` replay real text exact (context mixing form B) | 3.644 | - | 80,898 / 64,782 | 83,741 / 75,373 |
| `ts_bs_c` exact greedy (context mixing form B) | 3.323 | - | 99,194 / 62,796 | 95,062 / 76,794 |
| `ts_bs_c` descent (context mixing form B) | 3.323 | - | 111,414 / 84,565 | 99,544 / 73,942 |
| `ts_bs_c` exact greedy reference decoder (context mixing form B) | 3.323 | - | 66,172 / 51,408 | 68,473 / 52,262 |
| `ts_bs_c` replay real text exact (context mixing form B) | 3.323 | - | 81,953 / 55,899 | 79,238 / 65,464 |
| `ts_b_c` exact greedy (context mixing form B) | 3.428 | - | - | 104,257 / 84,664 |
| `ts_b_c` descent (context mixing form B) | 3.428 | - | - | 110,731 / 92,682 |
| `ts_b_c` exact greedy reference decoder (context mixing form B) | 3.428 | - | - | 69,051 / 66,009 |
| `ts_b_c` replay real text exact (context mixing form B) | 3.428 | - | - | 83,612 / 72,568 |

