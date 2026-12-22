# p9 tables — original store of M15/M19 (includes store prompts identical to test prompts)


## SmolLM2-135M-Instruct

Test: 300 prompts, 29,757 generated tokens. Store (orig): 7712 prompts, 931,245 tokens of the model's own answers (successor tables 459 MB); 0 entries removed as duplicates of test prompts.

### Step 1. Rank of the model's token in the candidate list (teacher-forced, all 300 prompts)

| drafter | rank 1 | ≤ 2 | ≤ 3 | ≤ 4 | ≤ 8 | ≤ 16 | absent | mean list length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| context | 37.3% | 40.0% | 41.2% | 41.7% | 42.1% | 42.2% | 57.8% | 1.7 |
| store | 33.8% | 42.8% | 47.7% | 50.6% | 57.0% | 62.0% | 38.0% | 13.8 |
| both | 54.5% | 62.4% | 66.6% | 69.1% | 74.3% | 78.1% | 21.9% | 13.9 |

Share of positions at each exact rank, drafter `both`: 1: 54.5%, 2: 7.9%, 3: 4.2%, 4: 2.6%, 5: 1.8%, 6: 1.4%, 7: 1.1%, 8: 0.9%, 9: 0.7%, 10: 0.6%, 11: 0.5%, 12: 0.4%, 13: 0.4%, 14: 0.4%, 15: 0.3%, 16: 0.3%; absent 21.9%.

By longest match length (drafter `both`, longest of context and store match):

| match length | share of positions | rank 1 | ≤ 2 | ≤ 4 | ≤ 16 | absent |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (no candidate) | 0.5% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| 1 | 10.1% | 26.8% | 36.9% | 47.1% | 59.7% | 40.3% |
| 2 | 18.5% | 34.8% | 45.0% | 54.8% | 68.6% | 31.4% |
| 3 | 15.7% | 44.3% | 54.1% | 62.7% | 74.1% | 25.9% |
| 4 | 10.9% | 47.3% | 56.6% | 64.3% | 74.9% | 25.1% |
| 5-8 | 19.2% | 57.0% | 65.6% | 72.0% | 80.5% | 19.5% |
| 9-15 | 9.2% | 77.2% | 83.6% | 87.5% | 91.4% | 8.6% |
| 16+ | 15.7% | 96.1% | 97.3% | 98.0% | 98.9% | 1.1% |

Precision of each source's own first candidate by that source's longest match (all 300 prompts): n=1: context 20% / store 17%; n=2: context 50% / store 26%; n=3: context 64% / store 34%; n=4: context 70% / store 37%; n=6: context 83% / store 46%; n=8: context 87% / store 44%; n=12: context 92% / store 70%; n=16: context 97% / store 95%.

Level order fitted on one half (levels by measured precision), other half: fit_A_eval_B: rank 1 54.4% (default order 53.6%), ≤ 16 77.8% (77.6%); fit_B_eval_A: rank 1 56.5% (default order 55.4%), ≤ 16 78.9% (78.5%).

### Step 2. Tokens per weight pass versus tree size N (offline replay)

M15/M19 check (legacy chain through the tree harness, all 300 prompts; exp03b used the original store): all pass counts identical to exp03b = True; k=4: 15776 passes here, 15776 in exp03b (1.8862 vs 1.8862); k=8: 14883 passes here, 14883 in exp03b (1.9994 vs 1.9994); k=16: 14470 passes here, 14470 in exp03b (2.0565 vs 2.0565); k=32: 14313 passes here, 14313 in exp03b (2.0790 vs 2.0790); k=64: 14251 passes here, 14251 in exp03b (2.0881 vs 2.0881).

**Evaluation half B (prompts 0-149), everything fitted on half A (prompts 150-299)**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.851 | 1.957 | 2.008 | 2.028 | 2.034 | 2.037 | 2.037 |
| chain, re-queried (1,1,1,…) | 1.913 | 2.034 | 2.095 | 2.120 | 2.129 | 2.134 | 2.134 |
| best full(w,D) ≤ N nodes | 1.651 (w=4,D=1) | 1.890 (w=2,D=2) | 2.082 (w=2,D=3) | 2.202 (w=2,D=4) | 2.278 (w=2,D=5) | 2.388 (w=3,D=4) | 2.377 (w=2,D=7) |
| best comb(w,D) ≤ N nodes | 1.850 (w=2,D=2) | 2.094 (w=2,D=4) | 2.238 (w=2,D=8) | 2.422 (w=4,D=8) | 2.554 (w=8,D=8) | 2.653 (w=8,D=16) | 2.750 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.913 | 2.147 | 2.393 | 2.597 | 2.776 | 2.924 | 3.059 |
| best-first, independence (bf0) | 1.920 | 2.161 | 2.408 | 2.614 | 2.792 | 2.954 | 3.083 |
| best-first, given longest match (bf1) | 1.985 | 2.260 | 2.486 | 2.692 | 2.891 | 3.056 | 3.212 |
| best-first, given context & store match (bf2) | 2.008 | 2.294 | 2.526 | 2.735 | 2.936 | 3.102 | 3.256 |
| bf2 + agreement of top level (bf3) | 2.014 | 2.297 | 2.524 | 2.739 | 2.924 | 3.076 | 3.219 |
| bf2 + rank class of the previous token (bf4) | 2.004 | 2.289 | 2.516 | 2.723 | 2.913 | 3.077 | 3.227 |
| bf2 + run of first-candidate hits (bf5) | 2.004 | 2.292 | 2.519 | 2.729 | 2.908 | 3.082 | 3.230 |
| bf2, fitted level order | 2.026 | 2.317 | 2.538 | 2.751 | 2.962 | 3.127 | 3.291 |
| bf2, context drafts only | 1.476 | 1.554 | 1.595 | 1.626 | 1.648 | 1.664 | 1.674 |
| bf2, store drafts only | 1.555 | 1.700 | 1.813 | 1.934 | 2.023 | 2.091 | 2.177 |
| bf2: 95% interval over prompts | 1.91–2.11 | 2.17–2.44 | 2.37–2.71 | 2.55–2.96 | 2.73–3.18 | 2.89–3.37 | 3.02–3.54 |
| bf2: nodes drafted per pass | 3.9 | 7.9 | 15.7 | 31.2 | 62.3 | 124.3 | 248.1 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 2.13, w=2: 2.57, w=4: 3.10, w=8: 3.69, w=16: 4.30.

bf2 gain per doubling of N: 4→8: +0.286, 8→16: +0.232, 16→32: +0.208, 32→64: +0.202, 64→128: +0.166, 128→256: +0.154; least-squares slope over N = 4..256: 0.206 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.474, N=2: 1.714, N=3: 1.885, N=4: 2.008, N=6: 2.176, N=8: 2.294, N=12: 2.429, N=16: 2.526, N=24: 2.650, N=32: 2.735, N=48: 2.851, N=64: 2.936, N=96: 3.036, N=128: 3.102, N=192: 3.195, N=256: 3.256.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.45 tok/pass at 0.7 nodes/pass, θ=0.4: 1.54 tok/pass at 1.0 nodes/pass, θ=0.3: 1.73 tok/pass at 1.5 nodes/pass, θ=0.2: 1.87 tok/pass at 2.3 nodes/pass, θ=0.15: 1.94 tok/pass at 2.9 nodes/pass, θ=0.1: 2.08 tok/pass at 4.2 nodes/pass, θ=0.07: 2.17 tok/pass at 5.5 nodes/pass, θ=0.05: 2.28 tok/pass at 7.7 nodes/pass, θ=0.03: 2.44 tok/pass at 11.5 nodes/pass, θ=0.02: 2.56 tok/pass at 16.2 nodes/pass, θ=0.015: 2.63 tok/pass at 20.8 nodes/pass, θ=0.01: 2.74 tok/pass at 29.6 nodes/pass, θ=0.007: 2.82 tok/pass at 39.2 nodes/pass, θ=0.005: 2.89 tok/pass at 51.8 nodes/pass, θ=0.003: 3.00 tok/pass at 77.3 nodes/pass, θ=0.002: 3.07 tok/pass at 105.8 nodes/pass, θ=0.001: 3.18 tok/pass at 183.4 nodes/pass.

**Reverse direction: evaluation half A, fitted on half B**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.921 | 2.041 | 2.104 | 2.131 | 2.142 | 2.146 | 2.146 |
| chain, re-queried (1,1,1,…) | 1.965 | 2.099 | 2.169 | 2.199 | 2.214 | 2.218 | 2.218 |
| best full(w,D) ≤ N nodes | 1.666 (w=4,D=1) | 1.914 (w=2,D=2) | 2.123 (w=2,D=3) | 2.251 (w=2,D=4) | 2.332 (w=2,D=5) | 2.430 (w=3,D=4) | 2.430 (w=3,D=4) |
| best comb(w,D) ≤ N nodes | 1.873 (w=2,D=2) | 2.135 (w=2,D=4) | 2.296 (w=4,D=4) | 2.485 (w=4,D=8) | 2.621 (w=8,D=8) | 2.731 (w=8,D=16) | 2.829 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.965 | 2.200 | 2.443 | 2.669 | 2.839 | 3.041 | 3.177 |
| best-first, independence (bf0) | 1.974 | 2.208 | 2.465 | 2.690 | 2.875 | 3.063 | 3.206 |
| best-first, given longest match (bf1) | 2.040 | 2.309 | 2.567 | 2.795 | 2.990 | 3.183 | 3.344 |
| best-first, given context & store match (bf2) | 2.057 | 2.351 | 2.599 | 2.845 | 3.046 | 3.221 | 3.363 |
| bf2 + agreement of top level (bf3) | 2.058 | 2.363 | 2.622 | 2.847 | 3.034 | 3.208 | 3.358 |
| bf2 + rank class of the previous token (bf4) | 2.055 | 2.346 | 2.603 | 2.828 | 3.029 | 3.196 | 3.361 |
| bf2 + run of first-candidate hits (bf5) | 2.054 | 2.341 | 2.600 | 2.820 | 3.018 | 3.183 | 3.341 |
| bf2, fitted level order | 2.080 | 2.381 | 2.639 | 2.876 | 3.075 | 3.259 | 3.415 |
| bf2, context drafts only | 1.503 | 1.587 | 1.636 | 1.670 | 1.693 | 1.708 | 1.718 |
| bf2, store drafts only | 1.575 | 1.702 | 1.827 | 1.945 | 2.034 | 2.116 | 2.183 |
| bf2: 95% interval over prompts | 1.97–2.17 | 2.22–2.51 | 2.44–2.80 | 2.66–3.09 | 2.84–3.31 | 3.00–3.52 | 3.12–3.67 |
| bf2: nodes drafted per pass | 3.9 | 7.9 | 15.7 | 31.3 | 62.4 | 124.5 | 248.3 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 2.22, w=2: 2.67, w=4: 3.24, w=8: 3.88, w=16: 4.49.

bf2 gain per doubling of N: 4→8: +0.294, 8→16: +0.249, 16→32: +0.246, 32→64: +0.201, 64→128: +0.175, 128→256: +0.142; least-squares slope over N = 4..256: 0.218 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.497, N=2: 1.750, N=3: 1.929, N=4: 2.057, N=6: 2.225, N=8: 2.351, N=12: 2.492, N=16: 2.599, N=24: 2.756, N=32: 2.845, N=48: 2.958, N=64: 3.046, N=96: 3.158, N=128: 3.221, N=192: 3.312, N=256: 3.363.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.46 tok/pass at 0.7 nodes/pass, θ=0.4: 1.57 tok/pass at 0.9 nodes/pass, θ=0.3: 1.76 tok/pass at 1.5 nodes/pass, θ=0.2: 1.92 tok/pass at 2.2 nodes/pass, θ=0.15: 2.00 tok/pass at 2.7 nodes/pass, θ=0.1: 2.12 tok/pass at 3.9 nodes/pass, θ=0.07: 2.24 tok/pass at 5.3 nodes/pass, θ=0.05: 2.34 tok/pass at 7.2 nodes/pass, θ=0.03: 2.51 tok/pass at 11.1 nodes/pass, θ=0.02: 2.60 tok/pass at 15.4 nodes/pass, θ=0.015: 2.69 tok/pass at 19.7 nodes/pass, θ=0.01: 2.83 tok/pass at 28.5 nodes/pass, θ=0.007: 2.91 tok/pass at 37.5 nodes/pass, θ=0.005: 2.98 tok/pass at 49.0 nodes/pass, θ=0.003: 3.10 tok/pass at 74.6 nodes/pass, θ=0.002: 3.18 tok/pass at 102.4 nodes/pass, θ=0.001: 3.30 tok/pass at 177.4 nodes/pass.

**All 300 prompts, cross-fitted (each half evaluated with tables fitted on the other)**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.886 | 1.999 | 2.056 | 2.079 | 2.088 | 2.091 | 2.091 |
| chain, re-queried (1,1,1,…) | 1.939 | 2.067 | 2.132 | 2.160 | 2.171 | 2.176 | 2.176 |
| best full(w,D) ≤ N nodes (picked on these prompts) | 1.658 (w=4,D=1) | 1.902 (w=2,D=2) | 2.102 (w=2,D=3) | 2.227 (w=2,D=4) | 2.305 (w=2,D=5) | 2.409 (w=3,D=4) | 2.410 (w=2,D=7) |
| best comb(w,D) ≤ N nodes (picked on these prompts) | 1.861 (w=2,D=2) | 2.114 (w=2,D=4) | 2.277 (w=4,D=4) | 2.454 (w=4,D=8) | 2.588 (w=8,D=8) | 2.692 (w=8,D=16) | 2.790 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.939 | 2.174 | 2.418 | 2.633 | 2.808 | 2.983 | 3.118 |
| best-first, independence (bf0) | 1.947 | 2.185 | 2.437 | 2.652 | 2.834 | 3.009 | 3.145 |
| best-first, given longest match (bf1) | 2.013 | 2.284 | 2.527 | 2.744 | 2.941 | 3.120 | 3.278 |
| best-first, given context & store match (bf2) | 2.032 | 2.323 | 2.563 | 2.790 | 2.992 | 3.162 | 3.310 |
| bf2 + agreement of top level (bf3) | 2.036 | 2.330 | 2.573 | 2.793 | 2.979 | 3.142 | 3.288 |
| bf2 + rank class of the previous token (bf4) | 2.030 | 2.318 | 2.560 | 2.776 | 2.971 | 3.137 | 3.294 |
| bf2 + run of first-candidate hits (bf5) | 2.030 | 2.317 | 2.560 | 2.775 | 2.964 | 3.133 | 3.286 |
| bf2, fitted level order | 2.053 | 2.349 | 2.589 | 2.813 | 3.019 | 3.193 | 3.353 |
| bf2, context drafts only | 1.490 | 1.570 | 1.616 | 1.648 | 1.671 | 1.686 | 1.696 |
| bf2, store drafts only | 1.565 | 1.701 | 1.820 | 1.940 | 2.029 | 2.104 | 2.180 |
| bf2: 95% interval over prompts | 1.97–2.10 | 2.23–2.42 | 2.45–2.68 | 2.66–2.93 | 2.84–3.15 | 3.00–3.34 | 3.14–3.50 |
| bf2 ÷ M15 chain k=16, same prompts (paired 95%) | 0.988 (0.972–1.003) | 1.129 (1.118–1.141) | 1.246 (1.237–1.256) | 1.357 (1.346–1.368) | 1.455 (1.442–1.469) | 1.538 (1.521–1.555) | 1.609 (1.590–1.630) |
| bf2: nodes drafted per pass | 3.9 | 7.9 | 15.7 | 31.3 | 62.4 | 124.4 | 248.2 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 2.18, w=2: 2.62, w=4: 3.17, w=8: 3.78, w=16: 4.39.

bf2 gain per doubling of N: 4→8: +0.290, 8→16: +0.240, 16→32: +0.227, 32→64: +0.202, 64→128: +0.170, 128→256: +0.148; least-squares slope over N = 4..256: 0.212 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.485, N=2: 1.732, N=3: 1.907, N=4: 2.032, N=6: 2.201, N=8: 2.323, N=12: 2.461, N=16: 2.563, N=24: 2.703, N=32: 2.790, N=48: 2.905, N=64: 2.992, N=96: 3.097, N=128: 3.162, N=192: 3.254, N=256: 3.310.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.46 tok/pass at 0.7 nodes/pass, θ=0.4: 1.56 tok/pass at 0.9 nodes/pass, θ=0.3: 1.74 tok/pass at 1.5 nodes/pass, θ=0.2: 1.90 tok/pass at 2.2 nodes/pass, θ=0.15: 1.97 tok/pass at 2.8 nodes/pass, θ=0.1: 2.10 tok/pass at 4.1 nodes/pass, θ=0.07: 2.20 tok/pass at 5.4 nodes/pass, θ=0.05: 2.31 tok/pass at 7.4 nodes/pass, θ=0.03: 2.48 tok/pass at 11.3 nodes/pass, θ=0.02: 2.58 tok/pass at 15.8 nodes/pass, θ=0.015: 2.66 tok/pass at 20.2 nodes/pass, θ=0.01: 2.78 tok/pass at 29.1 nodes/pass, θ=0.007: 2.86 tok/pass at 38.4 nodes/pass, θ=0.005: 2.94 tok/pass at 50.4 nodes/pass, θ=0.003: 3.05 tok/pass at 75.9 nodes/pass, θ=0.002: 3.12 tok/pass at 104.1 nodes/pass, θ=0.001: 3.24 tok/pass at 180.4 nodes/pass.

Shape of the bf2 trees (half B): N=16: 5.3 nodes at depth 1, mean maximum depth 6.4, accepted tokens that were rank 1 / 2 / 3: 82% / 9% / 4%, passes accepting nothing 40%; N=64: 11.0 nodes at depth 1, mean maximum depth 14.1, accepted tokens that were rank 1 / 2 / 3: 77% / 9% / 4%, passes accepting nothing 34%; N=256: 12.5 nodes at depth 1, mean maximum depth 25.2, accepted tokens that were rank 1 / 2 / 3: 74% / 10% / 5%, passes accepting nothing 33%.

Calibration of the bf2 path probabilities, N=16, half B: expected accepted tokens per pass under the fitted table 1.508, measured 1.533; by score bin (mean score → accepted fraction, nodes): 0.0008 → 0.0000 (43); 0.0039 → 0.0022 (459); 0.0078 → 0.0075 (1,476); 0.0162 → 0.0172 (16,074); 0.0317 → 0.0346 (33,735); 0.0678 → 0.0701 (16,357); 0.1313 → 0.1304 (10,071); 0.3111 → 0.3010 (8,401); 0.6680 → 0.6941 (3,413).

Calibration of the bf2 path probabilities, N=64, half B: expected accepted tokens per pass under the fitted table 1.802, measured 1.946; by score bin (mean score → accepted fraction, nodes): 0.0014 → 0.0018 (7,149); 0.0038 → 0.0044 (70,683); 0.0070 → 0.0080 (88,235); 0.0140 → 0.0150 (64,057); 0.0307 → 0.0385 (42,713); 0.0677 → 0.0752 (16,398); 0.1314 → 0.1364 (9,741); 0.3066 → 0.3094 (7,528); 0.6288 → 0.6208 (1,767).

Calibration of the bf2 path probabilities, N=256, half B: expected accepted tokens per pass under the fitted table 1.976, measured 2.267; by score bin (mean score → accepted fraction, nodes): 0.0011 → 0.0014 (636,954); 0.0031 → 0.0044 (241,634); 0.0069 → 0.0093 (98,933); 0.0139 → 0.0166 (60,362); 0.0307 → 0.0385 (38,499); 0.0677 → 0.0771 (14,494); 0.1305 → 0.1278 (8,418); 0.3043 → 0.3028 (6,183); 0.6089 → 0.5820 (1,189).

By task, all 300 prompts, tokens per pass:

| task | tokens | M15 chain k=16 | bf2 N=16 | bf2 N=64 | bf2 N=256 |
| --- | --- | --- | --- | --- | --- |
| brainstorming | 3125 | 1.83 | 2.30 | 2.62 | 2.89 |
| classification | 2578 | 1.98 | 2.52 | 2.89 | 3.18 |
| closed_qa | 4075 | 3.24 | 3.98 | 4.90 | 5.56 |
| creative_writing | 1408 | 1.73 | 2.15 | 2.48 | 2.71 |
| general_qa | 5672 | 1.80 | 2.26 | 2.65 | 2.91 |
| information_extraction | 2850 | 3.70 | 4.36 | 5.56 | 6.35 |
| open_qa | 7337 | 1.69 | 2.11 | 2.41 | 2.66 |
| summarization | 2712 | 2.43 | 2.98 | 3.53 | 3.93 |

### Step 4. Predicted wall-clock ratio to plain greedy, M7 with N nodes: tokens / (passes + α · nodes drafted)

A prediction for hardware where α was not measured; not a timing.

**all 300 prompts, cross-fitted**

| α | bf2, best fixed N | predicted ratio | tok/pass there | bf2 by threshold, best θ | predicted ratio | nodes/pass there | M15 chain, best k | predicted ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | N=24 | 2.42 | 2.70 | θ=0.01 | 2.43 | 29.1 | k=8 | 1.93 |
| 0.01 | N=16 | 2.22 | 2.56 | θ=0.02 | 2.23 | 15.8 | k=8 | 1.86 |
| 0.02 | N=8 | 2.01 | 2.32 | θ=0.03 | 2.02 | 11.3 | k=4 | 1.75 |
| 0.05 | N=6 | 1.70 | 2.20 | θ=0.1 | 1.75 | 4.1 | k=3 | 1.59 |
| 0.1 | N=3 | 1.47 | 1.91 | θ=0.2 | 1.55 | 2.2 | k=2 | 1.43 |
| 0.2 | N=2 | 1.24 | 1.73 | θ=0.3 | 1.34 | 1.5 | k=1 | 1.24 |

Predicted ratio for every N (bf2): 

| α | N=1 | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=24 | N=32 | N=48 | N=64 | N=96 | N=128 | N=192 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (tokens/pass) | 1.49 | 1.73 | 1.91 | 2.03 | 2.20 | 2.32 | 2.46 | 2.56 | 2.70 | 2.79 | 2.90 | 2.99 | 3.10 | 3.16 | 3.25 | 3.31 |
| 0.005 | 1.48 | 1.72 | 1.88 | 1.99 | 2.14 | 2.23 | 2.32 | 2.38 | 2.42 | 2.41 | 2.35 | 2.28 | 2.11 | 1.95 | 1.68 | 1.48 |
| 0.01 | 1.47 | 1.70 | 1.85 | 1.96 | 2.08 | 2.15 | 2.20 | 2.22 | 2.19 | 2.13 | 1.98 | 1.84 | 1.60 | 1.41 | 1.14 | 0.95 |
| 0.02 | 1.46 | 1.67 | 1.80 | 1.88 | 1.97 | 2.01 | 1.99 | 1.95 | 1.84 | 1.72 | 1.50 | 1.33 | 1.08 | 0.91 | 0.69 | 0.55 |
| 0.05 | 1.42 | 1.58 | 1.66 | 1.70 | 1.70 | 1.67 | 1.55 | 1.44 | 1.24 | 1.09 | 0.87 | 0.73 | 0.55 | 0.44 | 0.32 | 0.25 |
| 0.1 | 1.35 | 1.45 | 1.47 | 1.46 | 1.38 | 1.30 | 1.13 | 1.00 | 0.81 | 0.68 | 0.51 | 0.41 | 0.30 | 0.24 | 0.17 | 0.13 |
| 0.2 | 1.24 | 1.24 | 1.20 | 1.14 | 1.01 | 0.90 | 0.73 | 0.62 | 0.47 | 0.38 | 0.28 | 0.22 | 0.16 | 0.12 | 0.09 | 0.07 |

**half B**

| α | bf2, best fixed N | predicted ratio | tok/pass there | bf2 by threshold, best θ | predicted ratio | nodes/pass there | M15 chain, best k | predicted ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | N=24 | 2.37 | 2.65 | θ=0.01 | 2.38 | 29.6 | k=8 | 1.89 |
| 0.01 | N=16 | 2.18 | 2.53 | θ=0.02 | 2.20 | 16.2 | k=8 | 1.82 |
| 0.02 | N=8 | 1.98 | 2.29 | θ=0.03 | 1.99 | 11.5 | k=4 | 1.72 |
| 0.05 | N=6 | 1.68 | 2.18 | θ=0.1 | 1.72 | 4.2 | k=3 | 1.56 |
| 0.1 | N=3 | 1.46 | 1.89 | θ=0.2 | 1.52 | 2.3 | k=2 | 1.41 |
| 0.2 | N=1 | 1.23 | 1.47 | θ=0.3 | 1.32 | 1.5 | k=1 | 1.23 |

Predicted ratio for every N (bf2): 

| α | N=1 | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=24 | N=32 | N=48 | N=64 | N=96 | N=128 | N=192 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (tokens/pass) | 1.47 | 1.71 | 1.89 | 2.01 | 2.18 | 2.29 | 2.43 | 2.53 | 2.65 | 2.73 | 2.85 | 2.94 | 3.04 | 3.10 | 3.19 | 3.26 |
| 0.005 | 1.47 | 1.70 | 1.86 | 1.97 | 2.11 | 2.21 | 2.29 | 2.34 | 2.37 | 2.37 | 2.31 | 2.24 | 2.07 | 1.91 | 1.65 | 1.45 |
| 0.01 | 1.46 | 1.68 | 1.83 | 1.93 | 2.05 | 2.13 | 2.17 | 2.18 | 2.15 | 2.08 | 1.94 | 1.81 | 1.57 | 1.38 | 1.12 | 0.94 |
| 0.02 | 1.45 | 1.65 | 1.78 | 1.86 | 1.95 | 1.98 | 1.97 | 1.92 | 1.80 | 1.68 | 1.47 | 1.31 | 1.06 | 0.89 | 0.68 | 0.55 |
| 0.05 | 1.40 | 1.56 | 1.64 | 1.68 | 1.68 | 1.65 | 1.53 | 1.42 | 1.22 | 1.07 | 0.85 | 0.71 | 0.54 | 0.43 | 0.31 | 0.24 |
| 0.1 | 1.34 | 1.43 | 1.46 | 1.44 | 1.37 | 1.28 | 1.12 | 0.98 | 0.79 | 0.66 | 0.50 | 0.41 | 0.29 | 0.23 | 0.16 | 0.13 |
| 0.2 | 1.23 | 1.23 | 1.19 | 1.12 | 1.00 | 0.89 | 0.72 | 0.61 | 0.47 | 0.38 | 0.28 | 0.22 | 0.15 | 0.12 | 0.08 | 0.06 |


## SmolLM2-360M-Instruct

Test: 300 prompts, 23,992 generated tokens. Store (orig): 4999 prompts, 492,004 tokens of the model's own answers (successor tables 251 MB); 0 entries removed as duplicates of test prompts.

### Step 1. Rank of the model's token in the candidate list (teacher-forced, all 300 prompts)

| drafter | rank 1 | ≤ 2 | ≤ 3 | ≤ 4 | ≤ 8 | ≤ 16 | absent | mean list length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| context | 34.3% | 37.0% | 38.2% | 38.5% | 38.9% | 39.0% | 61.0% | 1.7 |
| store | 29.7% | 37.7% | 42.2% | 45.3% | 51.8% | 56.5% | 43.5% | 13.1 |
| both | 50.7% | 58.1% | 62.2% | 64.8% | 70.1% | 73.7% | 26.3% | 13.2 |

Share of positions at each exact rank, drafter `both`: 1: 50.7%, 2: 7.4%, 3: 4.1%, 4: 2.6%, 5: 1.9%, 6: 1.4%, 7: 1.1%, 8: 1.0%, 9: 0.7%, 10: 0.6%, 11: 0.5%, 12: 0.5%, 13: 0.3%, 14: 0.3%, 15: 0.3%, 16: 0.3%; absent 26.3%.

By longest match length (drafter `both`, longest of context and store match):

| match length | share of positions | rank 1 | ≤ 2 | ≤ 4 | ≤ 16 | absent |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (no candidate) | 1.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| 1 | 14.6% | 25.6% | 34.0% | 42.7% | 54.1% | 45.9% |
| 2 | 21.7% | 31.9% | 40.6% | 50.5% | 64.7% | 35.3% |
| 3 | 14.9% | 40.6% | 50.6% | 58.8% | 69.8% | 30.2% |
| 4 | 9.0% | 47.6% | 55.9% | 62.5% | 72.5% | 27.5% |
| 5-8 | 15.4% | 56.9% | 64.7% | 70.8% | 79.1% | 20.9% |
| 9-15 | 8.0% | 77.7% | 84.1% | 88.3% | 92.3% | 7.7% |
| 16+ | 15.5% | 95.2% | 97.3% | 98.5% | 99.0% | 1.0% |

Precision of each source's own first candidate by that source's longest match (all 300 prompts): n=1: context 19% / store 17%; n=2: context 50% / store 22%; n=3: context 62% / store 31%; n=4: context 70% / store 34%; n=6: context 81% / store 42%; n=8: context 83% / store 44%; n=12: context 88% / store 70%; n=16: context 97% / store 91%.

Level order fitted on one half (levels by measured precision), other half: fit_A_eval_B: rank 1 52.2% (default order 52.1%), ≤ 16 73.5% (74.5%); fit_B_eval_A: rank 1 50.3% (default order 49.4%), ≤ 16 73.2% (73.0%).

### Step 2. Tokens per weight pass versus tree size N (offline replay)

M15/M19 check (legacy chain through the tree harness, all 300 prompts; exp03b used the original store): all pass counts identical to exp03b = True; k=4: 13624 passes here, 13624 in exp03b (1.7610 vs 1.7610); k=8: 12914 passes here, 12914 in exp03b (1.8578 vs 1.8578); k=16: 12608 passes here, 12608 in exp03b (1.9029 vs 1.9029); k=32: 12482 passes here, 12482 in exp03b (1.9221 vs 1.9221); k=64: 12428 passes here, 12428 in exp03b (1.9305 vs 1.9305).

**Evaluation half B (prompts 0-149), everything fitted on half A (prompts 150-299)**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.790 | 1.899 | 1.946 | 1.967 | 1.977 | 1.979 | 1.979 |
| chain, re-queried (1,1,1,…) | 1.845 | 1.965 | 2.018 | 2.043 | 2.053 | 2.056 | 2.056 |
| best full(w,D) ≤ N nodes | 1.608 (w=4,D=1) | 1.816 (w=2,D=2) | 1.975 (w=2,D=3) | 2.075 (w=2,D=4) | 2.145 (w=2,D=5) | 2.232 (w=3,D=4) | 2.232 (w=3,D=4) |
| best comb(w,D) ≤ N nodes | 1.782 (w=2,D=2) | 1.991 (w=2,D=4) | 2.137 (w=4,D=4) | 2.294 (w=4,D=8) | 2.422 (w=8,D=8) | 2.510 (w=16,D=8) | 2.599 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.870 | 2.066 | 2.257 | 2.424 | 2.591 | 2.729 | 2.832 |
| best-first, independence (bf0) | 1.878 | 2.077 | 2.275 | 2.452 | 2.616 | 2.754 | 2.855 |
| best-first, given longest match (bf1) | 1.922 | 2.171 | 2.377 | 2.564 | 2.711 | 2.871 | 2.980 |
| best-first, given context & store match (bf2) | 1.942 | 2.194 | 2.408 | 2.593 | 2.748 | 2.896 | 3.009 |
| bf2 + agreement of top level (bf3) | 1.954 | 2.200 | 2.423 | 2.589 | 2.752 | 2.882 | 2.994 |
| bf2 + rank class of the previous token (bf4) | 1.932 | 2.190 | 2.407 | 2.572 | 2.729 | 2.874 | 2.989 |
| bf2 + run of first-candidate hits (bf5) | 1.942 | 2.189 | 2.404 | 2.576 | 2.723 | 2.865 | 2.966 |
| bf2, fitted level order | 1.940 | 2.189 | 2.407 | 2.564 | 2.721 | 2.854 | 2.951 |
| bf2, context drafts only | 1.475 | 1.554 | 1.596 | 1.623 | 1.645 | 1.658 | 1.663 |
| bf2, store drafts only | 1.477 | 1.596 | 1.701 | 1.785 | 1.854 | 1.912 | 1.960 |
| bf2: 95% interval over prompts | 1.84–2.06 | 2.05–2.36 | 2.23–2.61 | 2.40–2.81 | 2.53–2.99 | 2.67–3.16 | 2.77–3.29 |
| bf2: nodes drafted per pass | 3.9 | 7.8 | 15.6 | 31.0 | 61.9 | 123.5 | 246.4 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 2.06, w=2: 2.40, w=4: 2.83, w=8: 3.30, w=16: 3.75.

bf2 gain per doubling of N: 4→8: +0.252, 8→16: +0.214, 16→32: +0.185, 32→64: +0.155, 64→128: +0.148, 128→256: +0.113; least-squares slope over N = 4..256: 0.177 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.452, N=2: 1.684, N=3: 1.829, N=4: 1.942, N=6: 2.098, N=8: 2.194, N=12: 2.325, N=16: 2.408, N=24: 2.517, N=32: 2.593, N=48: 2.685, N=64: 2.748, N=96: 2.843, N=128: 2.896, N=192: 2.965, N=256: 3.009.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.39 tok/pass at 0.6 nodes/pass, θ=0.4: 1.52 tok/pass at 0.8 nodes/pass, θ=0.3: 1.63 tok/pass at 1.3 nodes/pass, θ=0.2: 1.80 tok/pass at 2.0 nodes/pass, θ=0.15: 1.86 tok/pass at 2.5 nodes/pass, θ=0.1: 1.95 tok/pass at 3.5 nodes/pass, θ=0.07: 2.06 tok/pass at 4.7 nodes/pass, θ=0.05: 2.17 tok/pass at 6.5 nodes/pass, θ=0.03: 2.29 tok/pass at 10.1 nodes/pass, θ=0.02: 2.40 tok/pass at 13.9 nodes/pass, θ=0.015: 2.47 tok/pass at 17.7 nodes/pass, θ=0.01: 2.55 tok/pass at 24.6 nodes/pass, θ=0.007: 2.62 tok/pass at 32.5 nodes/pass, θ=0.005: 2.69 tok/pass at 43.4 nodes/pass, θ=0.003: 2.77 tok/pass at 63.7 nodes/pass, θ=0.002: 2.83 tok/pass at 86.4 nodes/pass, θ=0.001: 2.93 tok/pass at 146.1 nodes/pass.

**Reverse direction: evaluation half A, fitted on half B**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.733 | 1.819 | 1.862 | 1.880 | 1.887 | 1.890 | 1.890 |
| chain, re-queried (1,1,1,…) | 1.781 | 1.877 | 1.925 | 1.944 | 1.952 | 1.955 | 1.955 |
| best full(w,D) ≤ N nodes | 1.592 (w=4,D=1) | 1.781 (w=2,D=2) | 1.922 (w=2,D=3) | 2.015 (w=2,D=4) | 2.072 (w=2,D=5) | 2.170 (w=3,D=4) | 2.170 (w=3,D=4) |
| best comb(w,D) ≤ N nodes | 1.747 (w=2,D=2) | 1.933 (w=2,D=4) | 2.077 (w=4,D=4) | 2.206 (w=4,D=8) | 2.335 (w=8,D=8) | 2.420 (w=16,D=8) | 2.498 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.781 | 2.016 | 2.189 | 2.358 | 2.502 | 2.619 | 2.731 |
| best-first, independence (bf0) | 1.793 | 2.031 | 2.213 | 2.377 | 2.530 | 2.649 | 2.749 |
| best-first, given longest match (bf1) | 1.859 | 2.080 | 2.288 | 2.457 | 2.612 | 2.738 | 2.851 |
| best-first, given context & store match (bf2) | 1.869 | 2.106 | 2.310 | 2.485 | 2.622 | 2.744 | 2.860 |
| bf2 + agreement of top level (bf3) | 1.891 | 2.111 | 2.311 | 2.478 | 2.610 | 2.725 | 2.823 |
| bf2 + rank class of the previous token (bf4) | 1.867 | 2.103 | 2.307 | 2.466 | 2.603 | 2.731 | 2.841 |
| bf2 + run of first-candidate hits (bf5) | 1.871 | 2.108 | 2.315 | 2.476 | 2.609 | 2.728 | 2.832 |
| bf2, fitted level order | 1.887 | 2.131 | 2.334 | 2.509 | 2.638 | 2.768 | 2.883 |
| bf2, context drafts only | 1.404 | 1.471 | 1.504 | 1.526 | 1.541 | 1.554 | 1.563 |
| bf2, store drafts only | 1.494 | 1.615 | 1.717 | 1.813 | 1.886 | 1.953 | 2.007 |
| bf2: 95% interval over prompts | 1.77–1.98 | 1.98–2.27 | 2.15–2.51 | 2.30–2.72 | 2.43–2.88 | 2.54–3.01 | 2.64–3.15 |
| bf2: nodes drafted per pass | 3.9 | 7.8 | 15.6 | 31.0 | 61.8 | 123.4 | 245.9 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 1.96, w=2: 2.29, w=4: 2.70, w=8: 3.15, w=16: 3.55.

bf2 gain per doubling of N: 4→8: +0.237, 8→16: +0.204, 16→32: +0.175, 32→64: +0.136, 64→128: +0.122, 128→256: +0.116; least-squares slope over N = 4..256: 0.163 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.429, N=2: 1.637, N=3: 1.780, N=4: 1.869, N=6: 2.018, N=8: 2.106, N=12: 2.232, N=16: 2.310, N=24: 2.424, N=32: 2.485, N=48: 2.568, N=64: 2.622, N=96: 2.694, N=128: 2.744, N=192: 2.815, N=256: 2.860.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.38 tok/pass at 0.6 nodes/pass, θ=0.4: 1.45 tok/pass at 0.8 nodes/pass, θ=0.3: 1.59 tok/pass at 1.3 nodes/pass, θ=0.2: 1.72 tok/pass at 1.9 nodes/pass, θ=0.15: 1.78 tok/pass at 2.4 nodes/pass, θ=0.1: 1.85 tok/pass at 3.2 nodes/pass, θ=0.07: 1.98 tok/pass at 4.8 nodes/pass, θ=0.05: 2.07 tok/pass at 6.4 nodes/pass, θ=0.03: 2.19 tok/pass at 9.9 nodes/pass, θ=0.02: 2.29 tok/pass at 14.0 nodes/pass, θ=0.015: 2.35 tok/pass at 18.0 nodes/pass, θ=0.01: 2.44 tok/pass at 25.0 nodes/pass, θ=0.007: 2.50 tok/pass at 33.5 nodes/pass, θ=0.005: 2.56 tok/pass at 44.0 nodes/pass, θ=0.003: 2.64 tok/pass at 64.5 nodes/pass, θ=0.002: 2.69 tok/pass at 87.2 nodes/pass, θ=0.001: 2.78 tok/pass at 148.9 nodes/pass.

**All 300 prompts, cross-fitted (each half evaluated with tables fitted on the other)**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.761 | 1.858 | 1.903 | 1.922 | 1.930 | 1.933 | 1.933 |
| chain, re-queried (1,1,1,…) | 1.812 | 1.920 | 1.970 | 1.992 | 2.001 | 2.004 | 2.004 |
| best full(w,D) ≤ N nodes (picked on these prompts) | 1.600 (w=4,D=1) | 1.798 (w=2,D=2) | 1.948 (w=2,D=3) | 2.044 (w=2,D=4) | 2.107 (w=2,D=5) | 2.200 (w=3,D=4) | 2.200 (w=3,D=4) |
| best comb(w,D) ≤ N nodes (picked on these prompts) | 1.764 (w=2,D=2) | 1.962 (w=2,D=4) | 2.106 (w=4,D=4) | 2.249 (w=4,D=8) | 2.377 (w=8,D=8) | 2.464 (w=16,D=8) | 2.547 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.824 | 2.040 | 2.222 | 2.390 | 2.545 | 2.672 | 2.780 |
| best-first, independence (bf0) | 1.834 | 2.053 | 2.243 | 2.413 | 2.572 | 2.700 | 2.801 |
| best-first, given longest match (bf1) | 1.889 | 2.124 | 2.331 | 2.509 | 2.660 | 2.802 | 2.913 |
| best-first, given context & store match (bf2) | 1.905 | 2.149 | 2.358 | 2.538 | 2.683 | 2.817 | 2.932 |
| bf2 + agreement of top level (bf3) | 1.922 | 2.154 | 2.365 | 2.532 | 2.678 | 2.801 | 2.905 |
| bf2 + rank class of the previous token (bf4) | 1.899 | 2.145 | 2.356 | 2.517 | 2.664 | 2.800 | 2.913 |
| bf2 + run of first-candidate hits (bf5) | 1.905 | 2.148 | 2.358 | 2.524 | 2.664 | 2.794 | 2.897 |
| bf2, fitted level order | 1.913 | 2.160 | 2.369 | 2.536 | 2.679 | 2.810 | 2.916 |
| bf2, context drafts only | 1.438 | 1.511 | 1.548 | 1.573 | 1.591 | 1.604 | 1.611 |
| bf2, store drafts only | 1.485 | 1.606 | 1.709 | 1.799 | 1.870 | 1.932 | 1.983 |
| bf2: 95% interval over prompts | 1.83–1.99 | 2.05–2.26 | 2.24–2.49 | 2.40–2.70 | 2.53–2.86 | 2.66–3.01 | 2.76–3.14 |
| bf2 ÷ M15 chain k=16, same prompts (paired 95%) | 1.001 (0.982–1.018) | 1.129 (1.118–1.141) | 1.239 (1.229–1.248) | 1.334 (1.321–1.345) | 1.410 (1.396–1.425) | 1.481 (1.463–1.497) | 1.541 (1.521–1.561) |
| bf2: nodes drafted per pass | 3.9 | 7.8 | 15.6 | 31.0 | 61.8 | 123.4 | 246.1 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 2.00, w=2: 2.34, w=4: 2.77, w=8: 3.23, w=16: 3.65.

bf2 gain per doubling of N: 4→8: +0.244, 8→16: +0.209, 16→32: +0.180, 32→64: +0.145, 64→128: +0.134, 128→256: +0.115; least-squares slope over N = 4..256: 0.169 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.440, N=2: 1.660, N=3: 1.804, N=4: 1.905, N=6: 2.057, N=8: 2.149, N=12: 2.277, N=16: 2.358, N=24: 2.469, N=32: 2.538, N=48: 2.625, N=64: 2.683, N=96: 2.766, N=128: 2.817, N=192: 2.887, N=256: 2.932.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.39 tok/pass at 0.6 nodes/pass, θ=0.4: 1.48 tok/pass at 0.8 nodes/pass, θ=0.3: 1.61 tok/pass at 1.3 nodes/pass, θ=0.2: 1.76 tok/pass at 1.9 nodes/pass, θ=0.15: 1.82 tok/pass at 2.4 nodes/pass, θ=0.1: 1.90 tok/pass at 3.3 nodes/pass, θ=0.07: 2.02 tok/pass at 4.8 nodes/pass, θ=0.05: 2.12 tok/pass at 6.4 nodes/pass, θ=0.03: 2.24 tok/pass at 10.0 nodes/pass, θ=0.02: 2.34 tok/pass at 13.9 nodes/pass, θ=0.015: 2.41 tok/pass at 17.9 nodes/pass, θ=0.01: 2.49 tok/pass at 24.8 nodes/pass, θ=0.007: 2.56 tok/pass at 33.0 nodes/pass, θ=0.005: 2.62 tok/pass at 43.7 nodes/pass, θ=0.003: 2.70 tok/pass at 64.1 nodes/pass, θ=0.002: 2.76 tok/pass at 86.8 nodes/pass, θ=0.001: 2.85 tok/pass at 147.5 nodes/pass.

Shape of the bf2 trees (half B): N=16: 5.7 nodes at depth 1, mean maximum depth 6.2, accepted tokens that were rank 1 / 2 / 3: 82% / 8% / 4%, passes accepting nothing 44%; N=64: 10.6 nodes at depth 1, mean maximum depth 13.8, accepted tokens that were rank 1 / 2 / 3: 77% / 9% / 5%, passes accepting nothing 40%; N=256: 11.5 nodes at depth 1, mean maximum depth 25.1, accepted tokens that were rank 1 / 2 / 3: 75% / 9% / 5%, passes accepting nothing 40%.

Calibration of the bf2 path probabilities, N=16, half B: expected accepted tokens per pass under the fitted table 1.341, measured 1.420; by score bin (mean score → accepted fraction, nodes): 0.0009 → 0.0000 (74); 0.0038 → 0.0045 (663); 0.0080 → 0.0095 (3,988); 0.0154 → 0.0165 (16,529); 0.0316 → 0.0353 (27,041); 0.0706 → 0.0777 (13,401); 0.1363 → 0.1411 (6,223); 0.3090 → 0.3147 (6,667); 0.6851 → 0.7283 (2,378).

Calibration of the bf2 path probabilities, N=64, half B: expected accepted tokens per pass under the fitted table 1.538, measured 1.767; by score bin (mean score → accepted fraction, nodes): 0.0014 → 0.0025 (16,793); 0.0034 → 0.0042 (78,232); 0.0070 → 0.0106 (69,783); 0.0140 → 0.0184 (44,999); 0.0307 → 0.0397 (31,720); 0.0705 → 0.0809 (13,407); 0.1367 → 0.1439 (6,040); 0.3019 → 0.3025 (5,799); 0.6667 → 0.6628 (1,121).

Calibration of the bf2 path probabilities, N=256, half B: expected accepted tokens per pass under the fitted table 1.631, measured 2.030; by score bin (mean score → accepted fraction, nodes): 0.0009 → 0.0014 (637,908); 0.0031 → 0.0049 (169,131); 0.0069 → 0.0116 (74,593); 0.0140 → 0.0198 (42,277); 0.0306 → 0.0393 (28,248); 0.0707 → 0.0814 (11,837); 0.1366 → 0.1390 (4,915); 0.2979 → 0.2945 (4,829); 0.6434 → 0.6441 (694).

By task, all 300 prompts, tokens per pass:

| task | tokens | M15 chain k=16 | bf2 N=16 | bf2 N=64 | bf2 N=256 |
| --- | --- | --- | --- | --- | --- |
| brainstorming | 2636 | 1.84 | 2.25 | 2.53 | 2.77 |
| classification | 1802 | 1.90 | 2.36 | 2.69 | 2.92 |
| closed_qa | 3193 | 2.63 | 3.27 | 3.87 | 4.34 |
| creative_writing | 1277 | 1.54 | 1.96 | 2.21 | 2.35 |
| general_qa | 4479 | 1.60 | 1.99 | 2.23 | 2.40 |
| information_extraction | 2560 | 3.54 | 4.16 | 5.17 | 5.84 |
| open_qa | 5180 | 1.58 | 1.99 | 2.21 | 2.42 |
| summarization | 2865 | 2.04 | 2.52 | 2.91 | 3.20 |

### Step 4. Predicted wall-clock ratio to plain greedy, M7 with N nodes: tokens / (passes + α · nodes drafted)

A prediction for hardware where α was not measured; not a timing.

**all 300 prompts, cross-fitted**

| α | bf2, best fixed N | predicted ratio | tok/pass there | bf2 by threshold, best θ | predicted ratio | nodes/pass there | M15 chain, best k | predicted ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | N=24 | 2.21 | 2.47 | θ=0.01 | 2.22 | 24.8 | k=8 | 1.79 |
| 0.01 | N=16 | 2.04 | 2.36 | θ=0.02 | 2.05 | 13.9 | k=8 | 1.73 |
| 0.02 | N=8 | 1.86 | 2.15 | θ=0.05 | 1.88 | 6.4 | k=4 | 1.64 |
| 0.05 | N=4 | 1.59 | 1.90 | θ=0.07 | 1.63 | 4.8 | k=3 | 1.49 |
| 0.1 | N=3 | 1.39 | 1.80 | θ=0.2 | 1.47 | 1.9 | k=2 | 1.35 |
| 0.2 | N=1 | 1.20 | 1.44 | θ=0.3 | 1.29 | 1.3 | k=1 | 1.20 |

Predicted ratio for every N (bf2): 

| α | N=1 | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=24 | N=32 | N=48 | N=64 | N=96 | N=128 | N=192 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (tokens/pass) | 1.44 | 1.66 | 1.80 | 1.90 | 2.06 | 2.15 | 2.28 | 2.36 | 2.47 | 2.54 | 2.62 | 2.68 | 2.77 | 2.82 | 2.89 | 2.93 |
| 0.005 | 1.43 | 1.64 | 1.78 | 1.87 | 2.00 | 2.07 | 2.15 | 2.19 | 2.21 | 2.20 | 2.13 | 2.05 | 1.89 | 1.74 | 1.50 | 1.31 |
| 0.01 | 1.43 | 1.63 | 1.75 | 1.83 | 1.94 | 1.99 | 2.04 | 2.04 | 2.00 | 1.94 | 1.79 | 1.66 | 1.44 | 1.26 | 1.01 | 0.85 |
| 0.02 | 1.41 | 1.60 | 1.70 | 1.77 | 1.84 | 1.86 | 1.85 | 1.80 | 1.68 | 1.57 | 1.36 | 1.20 | 0.97 | 0.81 | 0.61 | 0.50 |
| 0.05 | 1.37 | 1.51 | 1.57 | 1.59 | 1.59 | 1.55 | 1.44 | 1.33 | 1.14 | 1.00 | 0.79 | 0.66 | 0.49 | 0.39 | 0.28 | 0.22 |
| 0.1 | 1.31 | 1.39 | 1.39 | 1.37 | 1.30 | 1.21 | 1.05 | 0.92 | 0.74 | 0.62 | 0.47 | 0.37 | 0.27 | 0.21 | 0.15 | 0.11 |
| 0.2 | 1.20 | 1.19 | 1.14 | 1.07 | 0.95 | 0.84 | 0.68 | 0.57 | 0.44 | 0.35 | 0.26 | 0.20 | 0.14 | 0.11 | 0.08 | 0.06 |

**half B**

| α | bf2, best fixed N | predicted ratio | tok/pass there | bf2 by threshold, best θ | predicted ratio | nodes/pass there | M15 chain, best k | predicted ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | N=24 | 2.25 | 2.52 | θ=0.01 | 2.27 | 24.6 | k=8 | 1.83 |
| 0.01 | N=16 | 2.08 | 2.41 | θ=0.02 | 2.10 | 13.9 | k=8 | 1.77 |
| 0.02 | N=8 | 1.90 | 2.19 | θ=0.05 | 1.92 | 6.5 | k=4 | 1.66 |
| 0.05 | N=4 | 1.62 | 1.94 | θ=0.07 | 1.67 | 4.7 | k=3 | 1.51 |
| 0.1 | N=3 | 1.41 | 1.83 | θ=0.2 | 1.50 | 2.0 | k=2 | 1.37 |
| 0.2 | N=1 | 1.21 | 1.45 | θ=0.3 | 1.31 | 1.3 | k=1 | 1.21 |

Predicted ratio for every N (bf2): 

| α | N=1 | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=24 | N=32 | N=48 | N=64 | N=96 | N=128 | N=192 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (tokens/pass) | 1.45 | 1.68 | 1.83 | 1.94 | 2.10 | 2.19 | 2.33 | 2.41 | 2.52 | 2.59 | 2.69 | 2.75 | 2.84 | 2.90 | 2.96 | 3.01 |
| 0.005 | 1.44 | 1.67 | 1.80 | 1.90 | 2.04 | 2.11 | 2.20 | 2.23 | 2.25 | 2.25 | 2.18 | 2.10 | 1.94 | 1.79 | 1.54 | 1.35 |
| 0.01 | 1.44 | 1.65 | 1.78 | 1.87 | 1.98 | 2.04 | 2.08 | 2.08 | 2.04 | 1.98 | 1.83 | 1.70 | 1.48 | 1.30 | 1.04 | 0.87 |
| 0.02 | 1.42 | 1.62 | 1.73 | 1.80 | 1.88 | 1.90 | 1.88 | 1.84 | 1.72 | 1.60 | 1.39 | 1.23 | 1.00 | 0.83 | 0.63 | 0.51 |
| 0.05 | 1.38 | 1.53 | 1.59 | 1.62 | 1.62 | 1.58 | 1.47 | 1.35 | 1.16 | 1.02 | 0.81 | 0.67 | 0.50 | 0.40 | 0.29 | 0.23 |
| 0.1 | 1.32 | 1.41 | 1.41 | 1.40 | 1.32 | 1.23 | 1.07 | 0.94 | 0.76 | 0.63 | 0.48 | 0.38 | 0.28 | 0.22 | 0.15 | 0.12 |
| 0.2 | 1.21 | 1.21 | 1.15 | 1.09 | 0.97 | 0.86 | 0.70 | 0.59 | 0.44 | 0.36 | 0.26 | 0.21 | 0.15 | 0.11 | 0.08 | 0.06 |


## Store-size scaling (p9e): tokens per pass versus store tokens, all 300 prompts, cross-fitted

**SmolLM2-135M-Instruct** (means over 3 random subsets; the full store is one point)

| store prompts | store tokens | rank 1 | ≤ 16 | legacy_chain_16 | chain_requery_16 | bf2_N4 | bf2_N16 | bf2_N64 | bf2_N256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | 3,522 | 42.5% | 54.4% | 1.636 | 1.703 | 1.639 | 1.866 | 1.987 | 2.063 |
| 120 | 14,075 | 45.2% | 60.1% | 1.714 | 1.786 | 1.720 | 1.987 | 2.159 | 2.273 |
| 482 | 57,772 | 47.9% | 66.2% | 1.808 | 1.876 | 1.812 | 2.156 | 2.385 | 2.548 |
| 1928 | 232,395 | 50.6% | 72.3% | 1.902 | 1.972 | 1.905 | 2.332 | 2.648 | 2.886 |
| 3856 | 465,201 | 52.6% | 75.4% | 1.980 | 2.051 | 1.972 | 2.452 | 2.822 | 3.104 |
| 7712 | 931,245 | 54.5% | 78.1% | 2.056 | 2.132 | 2.032 | 2.563 | 2.992 | 3.310 |
| slope, tokens/pass per decade of store |  |  |  | 0.164 | 0.166 | 0.158 | 0.281 | 0.402 | 0.501 |
| power-law exponent of (tokens/pass − 1) |  |  |  | 0.088 | 0.082 | 0.085 | 0.106 | 0.126 | 0.140 |

**SmolLM2-360M-Instruct** (means over 3 random subsets; the full store is one point)

| store prompts | store tokens | rank 1 | ≤ 16 | legacy_chain_16 | chain_requery_16 | bf2_N4 | bf2_N16 | bf2_N64 | bf2_N256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 1,661 | 37.8% | 48.2% | 1.510 | 1.580 | 1.534 | 1.702 | 1.785 | 1.834 |
| 78 | 7,451 | 41.7% | 55.2% | 1.612 | 1.679 | 1.627 | 1.851 | 1.976 | 2.058 |
| 312 | 30,598 | 44.5% | 60.9% | 1.693 | 1.761 | 1.702 | 1.983 | 2.157 | 2.270 |
| 1250 | 123,877 | 47.6% | 67.5% | 1.790 | 1.860 | 1.809 | 2.167 | 2.410 | 2.580 |
| 2500 | 246,892 | 49.1% | 70.8% | 1.845 | 1.911 | 1.857 | 2.264 | 2.546 | 2.751 |
| 4999 | 492,004 | 50.7% | 73.7% | 1.903 | 1.970 | 1.905 | 2.358 | 2.683 | 2.932 |
| slope, tokens/pass per decade of store |  |  |  | 0.154 | 0.153 | 0.149 | 0.261 | 0.355 | 0.429 |
| power-law exponent of (tokens/pass − 1) |  |  |  | 0.099 | 0.089 | 0.093 | 0.116 | 0.134 | 0.147 |


## Step 3. The real loop (timings: cloud CPU child container, not target hardware)

**p9c_tree_loop_SmolLM2-135M-Instruct_t1_origstore.json** — SmolLM2-135M-Instruct, 100 prompts, 1 thread(s), repeats 1, store orig, machine: cloud CPU child container (4 vCPU), 1 thread, not target hardware

| configuration | tokens | passes | tok/pass | nodes/pass | ≠ reference | ≠ greedy this run | passes ≠ replay | accept lengths ≠ replay | tok/s | ratio to greedy | model ms/pass | draft / prep / cache ms per pass | α in loop (model only / all overheads) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 9607 | 9607 (replay 9607) | 1.000 | 0.0 | 0 | 0 | 0 | 0 | 17.03 | 1 | 56.6 | 0.00 / 0.04 / 0.05 | - |
| bf2_N16 | 9607 | 3699 (replay 3699) | 2.597 | 15.7 | 0 | 0 | 0 | 0 | 18.14 | 1.065 | 137.6 | 0.12 / 0.23 / 0.75 | 0.0913 / 0.0925 |
| bf2_N64 | 9607 | 3176 (replay 3176) | 3.025 | 62.4 | 0 | 0 | 0 | 0 | 11.98 | 0.703 | 245.5 | 0.32 / 0.32 / 1.06 | 0.0534 / 0.0539 |
| legacy_chain16 | 9607 | 4655 (replay 4655) | 2.064 | 13.9 | 0 | 0 | 0 | 5 | 14.43 | 0.847 | 138.6 | 0.32 / 0.18 / 0.33 | 0.1039 / 0.1050 |
| bf2_thr0.1 | 9607 | 4487 (replay 4487) | 2.141 | 4.4 | 0 | 0 | 0 | 0 | 19.12 | 1.123 | 107.6 | 0.07 / 0.20 / 0.35 | 0.2061 / 0.2086 |

Per-node cost α(N) = (pass over 1 + N positions ÷ one-token pass − 1) ÷ N, cache of 99 tokens, best of 4 round medians:

| N | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tree mask: pass ms | 66.2 | 71.4 | 106.5 | 131.4 | 127.5 | 157.6 | 225.3 | 349.5 | 682.6 |
| tree mask: α | 0.3270 | 0.2151 | 0.2833 | 0.2041 | 0.0972 | 0.0675 | 0.0549 | 0.0469 | 0.0495 |
| plain chain: α | 0.3138 | 0.2175 | 0.2946 | 0.2251 | 0.1002 | 0.0682 | 0.0563 | 0.0476 | 0.0478 |

One-token pass: 49.9 ms.

**p9c_tree_loop_SmolLM2-135M-Instruct_t1_rep3_origstore.json** — SmolLM2-135M-Instruct, 20 prompts, 1 thread(s), repeats 3, store orig, machine: cloud CPU child container (4 vCPU), 1 thread, not target hardware

| configuration | tokens | passes | tok/pass | nodes/pass | ≠ reference | ≠ greedy this run | passes ≠ replay | accept lengths ≠ replay | tok/s | ratio to greedy | model ms/pass | draft / prep / cache ms per pass | α in loop (model only / all overheads) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 1919 | 1919 (replay 1919) | 1.000 | 0.0 | 0 | 0 | 0 | 0 | 16.50 | 1 | 59.1 | 0.00 / 0.04 / 0.05 | - |
| bf2_N16 | 1919 | 817 (replay 817) | 2.349 | 15.7 | 0 | 0 | 0 | 0 | 16.19 | 0.981 (by repeat: 0.981, 0.980, 0.952) | 140.9 | 0.13 / 0.25 / 0.73 | 0.0883 / 0.0895 |
| bf2_N64 | 1919 | 700 (replay 700) | 2.741 | 62.4 | 0 | 0 | 0 | 0 | 10.76 | 0.653 (by repeat: 0.609, 0.644, 0.656) | 249.2 | 0.34 / 0.33 / 1.03 | 0.0516 / 0.0520 |
| bf2_thr0.1 | 1919 | 1009 (replay 1009) | 1.902 | 3.9 | 0 | 0 | 0 | 0 | 17.06 | 1.034 (by repeat: 1.034, 0.987, 1.021) | 108.4 | 0.07 / 0.21 / 0.36 | 0.2166 / 0.2194 |

Per-node cost α(N) = (pass over 1 + N positions ÷ one-token pass − 1) ÷ N, cache of 99 tokens, best of 4 round medians:

| N | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tree mask: pass ms | 68.5 | 75.2 | 98.2 | 127.5 | 127.0 | 155.8 | 217.3 | 364.6 | 733.6 |
| tree mask: α | 0.2779 | 0.2019 | 0.2082 | 0.1723 | 0.0856 | 0.0596 | 0.0477 | 0.0453 | 0.0496 |
| plain chain: α | 0.0954 | 0.1017 | 0.1647 | 0.1566 | 0.0635 | 0.0479 | 0.0432 | 0.0375 | 0.0408 |

One-token pass: 53.6 ms.

**p9c_tree_loop_SmolLM2-135M-Instruct_t4_origstore.json** — SmolLM2-135M-Instruct, 100 prompts, 4 thread(s), repeats 1, store orig, machine: cloud CPU child container (4 vCPU), 4 threads, not target hardware

| configuration | tokens | passes | tok/pass | nodes/pass | ≠ reference | ≠ greedy this run | passes ≠ replay | accept lengths ≠ replay | tok/s | ratio to greedy | model ms/pass | draft / prep / cache ms per pass | α in loop (model only / all overheads) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 9607 | 9607 (replay 9607) | 1.000 | 0.0 | 0 | 0 | 0 | 0 | 36.76 | 1 | 26.4 | 0.00 / 0.03 / 0.04 | - |
| bf2_N16 | 9607 | 3699 (replay 3699) | 2.597 | 15.7 | 0 | 0 | 0 | 0 | 43.51 | 1.184 | 57.2 | 0.12 / 0.21 / 0.64 | 0.0743 / 0.0767 |
| bf2_N64 | 9607 | 3176 (replay 3176) | 3.025 | 62.4 | 0 | 0 | 0 | 0 | 31.47 | 0.856 | 92.9 | 0.31 / 0.29 / 0.87 | 0.0403 / 0.0412 |
| legacy_chain16 | 9607 | 4655 (replay 4655) | 2.064 | 13.9 | 0 | 0 | 0 | 0 | 36.21 | 0.985 | 55.0 | 0.30 / 0.17 / 0.29 | 0.0776 / 0.0797 |
| bf2_thr0.1 | 9607 | 4487 (replay 4487) | 2.141 | 4.4 | 0 | 0 | 0 | 0 | 49.23 | 1.339 | 41.6 | 0.07 / 0.19 / 0.31 | 0.1310 / 0.1360 |

Per-node cost α(N) = (pass over 1 + N positions ÷ one-token pass − 1) ÷ N, cache of 99 tokens, best of 4 round medians:

| N | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tree mask: pass ms | 31.3 | 34.9 | 44.0 | 51.9 | 64.0 | 62.3 | 98.0 | 143.8 | 242.0 |
| tree mask: α | 0.3927 | 0.2769 | 0.2395 | 0.1635 | 0.1154 | 0.0554 | 0.0525 | 0.0422 | 0.0382 |
| plain chain: α | 0.2320 | 0.2346 | 0.2258 | 0.1455 | 0.0792 | 0.0614 | 0.0489 | 0.0394 | 0.0385 |

One-token pass: 22.5 ms.

**p9c_tree_loop_SmolLM2-360M-Instruct_t4_origstore.json** — SmolLM2-360M-Instruct, 100 prompts, 4 thread(s), repeats 1, store orig, machine: cloud CPU child container (4 vCPU), 4 threads, not target hardware

| configuration | tokens | passes | tok/pass | nodes/pass | ≠ reference | ≠ greedy this run | passes ≠ replay | accept lengths ≠ replay | tok/s | ratio to greedy | model ms/pass | draft / prep / cache ms per pass | α in loop (model only / all overheads) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 8100 | 8100 (replay 8100) | 1.000 | 0.0 | 0 | 0 | 0 | 0 | 18.39 | 1 | 51.8 | 0.00 / 0.04 / 0.05 | - |
| bf2_N16 | 8100 | 3218 (replay 3218) | 2.517 | 15.6 | 0 | 0 | 0 | 0 | 19.27 | 1.048 | 124.4 | 0.12 / 0.22 / 0.73 | 0.0897 / 0.0911 |
| bf2_N64 | 8100 | 2800 (replay 2800) | 2.893 | 62.0 | 0 | 0 | 0 | 0 | 12.96 | 0.705 | 216.1 | 0.30 / 0.31 / 1.03 | 0.0511 / 0.0517 |
| legacy_chain16 | 8100 | 3981 (replay 3981) | 2.035 | 13.5 | 0 | 0 | 0 | 0 | 15.82 | 0.860 | 123.8 | 0.35 / 0.18 / 0.35 | 0.1025 / 0.1038 |
| bf2_thr0.1 | 8100 | 3979 (replay 3979) | 2.036 | 3.6 | 0 | 0 | 0 | 0 | 23.48 | 1.277 | 81.5 | 0.07 / 0.20 / 0.31 | 0.1571 / 0.1602 |

Per-node cost α(N) = (pass over 1 + N positions ÷ one-token pass − 1) ÷ N, cache of 99 tokens, best of 4 round medians:

| N | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tree mask: pass ms | 62.5 | 65.0 | 91.9 | 112.3 | 121.2 | 143.4 | 234.8 | 350.2 | 629.8 |
| tree mask: α | 0.1929 | 0.1200 | 0.1886 | 0.1428 | 0.0820 | 0.0543 | 0.0544 | 0.0444 | 0.0430 |
| plain chain: α | 0.2419 | 0.1421 | 0.2421 | 0.1799 | 0.0880 | 0.0709 | 0.0589 | 0.0496 | 0.0421 |

One-token pass: 52.4 ms.

