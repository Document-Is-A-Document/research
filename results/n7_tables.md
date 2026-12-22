## WikiText-103 test, 8,192-token BPE, index = first 80% of train (107,764,627 tokens), 321,472 scored tokens

| Model | gradient tokens | trained params | bits/token, all | outside the verbatim-overlap spans | inside | first / second half | top-1 exact greedy | true token among 64 candidates |
|---|---|---|---|---|---|---|---|---|
| Count model alone: Kneser-Ney order 5 on the same index | 0 | 0 | 5.606 | 5.813 | 2.566 | 5.410 / 5.803 | - | - |
| Two-level, no transformer layer (d=128, L=0) (trained here, 04g) | 20.0M (sampled windows) | 1,065,216 | 6.056 | 6.216 | 3.703 | 5.883 / 6.229 | 31.5% | 76.5% |
| Two-level, d=64, 1 layer (trained here, 04g) | 20.0M (sampled windows) | 582,336 | 5.603 | 5.751 | 3.433 | 5.431 / 5.776 | 33.6% | 76.5% |
| Two-level, d=128, 1 layer (trained here, 04g) | 20.0M (sampled windows) | 1,262,976 | 5.508 | 5.652 | 3.383 | 5.334 / 5.681 | 34.1% | 76.5% |
| Context mixing: orders 1-5 only (`w_base`) | 20.0M (one pass) | 133,134 | **5.532** | 5.737 | 2.508 | 5.340 / 5.724 | 34.5% | 77.3% |
| Context mixing: orders 1-5, + hashed 2-token weight sets (`w_base_h2`) | 20.0M (one pass) | 1,050,638 | **5.531** | 5.737 | 2.508 | 5.339 / 5.723 | 34.5% | 77.3% |
| Context mixing: orders 1-5, lean (one count input) (`w_base_lean`) | 20.0M (one pass) | 93,578 | **5.553** | 5.759 | 2.519 | 5.361 / 5.745 | 34.3% | 77.3% |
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
| `w_base` | 5.527 | 5.695 / 5.600 | 3.540 / 12.307 | 0.228 | 44.4% | 0.1% | 100.0% | 570 |
| `w_base_h2` | 5.527 | 5.695 / 5.600 | 3.539 / 12.306 | 0.228 | 44.3% | 0.1% | 100.0% | 578 |
| `w_base_lean` | 5.548 | 5.695 / 5.600 | 3.566 / 12.311 | 0.228 | 44.4% | 0.1% | 100.0% | 297 |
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

Checks in that session: `n7_esc64_prior_L0`: {'fast_engine_equals_reference_engine': True}; `n7_esc64_prior_d64L1`: {'fast_engine_equals_reference_engine': True}; `n7_esc64_prior_L1`: {'fast_engine_equals_reference_engine': True}; `w_base`: {'generated_tokens_checked_against_pytorch': 2240, 'exact_greedy_tokens_not_equal_to_pytorch_reference': 0, 'head_only_tokens_not_equal_to_pytorch_reference': 0, 'fast_decoder_identical_to_reference_decoder_on_all_prompts': True}; `w_bases`: {'generated_tokens_checked_against_pytorch': 2240, 'exact_greedy_tokens_not_equal_to_pytorch_reference': 0, 'head_only_tokens_not_equal_to_pytorch_reference': 0, 'fast_decoder_identical_to_reference_decoder_on_all_prompts': True}; `w_base_lean`: {'generated_tokens_checked_against_pytorch': 2240, 'exact_greedy_tokens_not_equal_to_pytorch_reference': 0, 'head_only_tokens_not_equal_to_pytorch_reference': 0, 'fast_decoder_identical_to_reference_decoder_on_all_prompts': True}; `w_c8`: {'generated_tokens_checked_against_pytorch': 2240, 'exact_greedy_tokens_not_equal_to_pytorch_reference': 0, 'head_only_tokens_not_equal_to_pytorch_reference': 0, 'fast_decoder_identical_to_reference_decoder_on_all_prompts': True}; `w_c8_lean`: {'generated_tokens_checked_against_pytorch': 2240, 'exact_greedy_tokens_not_equal_to_pytorch_reference': 0, 'head_only_tokens_not_equal_to_pytorch_reference': 0, 'fast_decoder_identical_to_reference_decoder_on_all_prompts': True}; `w_c8s`: {'generated_tokens_checked_against_pytorch': 2240, 'exact_greedy_tokens_not_equal_to_pytorch_reference': 0, 'head_only_tokens_not_equal_to_pytorch_reference': 0, 'fast_decoder_identical_to_reference_decoder_on_all_prompts': True}; `w_c8s_lean`: {'generated_tokens_checked_against_pytorch': 2240, 'exact_greedy_tokens_not_equal_to_pytorch_reference': 0, 'head_only_tokens_not_equal_to_pytorch_reference': 0, 'fast_decoder_identical_to_reference_decoder_on_all_prompts': True}; `w_c8_min`: {'generated_tokens_checked_against_pytorch': 2240, 'exact_greedy_tokens_not_equal_to_pytorch_reference': 0, 'head_only_tokens_not_equal_to_pytorch_reference': 0, 'fast_decoder_identical_to_reference_decoder_on_all_prompts': True}

