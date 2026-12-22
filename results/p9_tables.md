# p9 tables — de-duplicated store (store entries whose prompt equals a test prompt removed); the headline version

## Effect of the de-duplication (original store → de-duplicated store)

**SmolLM2-135M-Instruct**: 8 store entries removed (their prompt is token-identical to one of 7 test prompts, indices [75, 77, 82, 121, 185, 189, 263]); store prompts 7712 → 7704, store tokens 931,245 → 930,190.

| quantity (all 300 prompts) | original store | de-duplicated store |
| --- | --- | --- |
| drafter `both`, rank ≤ 1 | 54.5% | 53.0% |
| drafter `both`, rank ≤ 4 | 69.1% | 68.2% |
| drafter `both`, rank ≤ 16 | 78.1% | 77.4% |
| M15/M19 chain k=4: passes, tokens/pass | 15776, 1.886 | 16081, 1.850 |
| M15/M19 chain k=16: passes, tokens/pass | 14470, 2.056 | 14871, 2.001 |
| M15/M19 chain k=64: passes, tokens/pass | 14251, 2.088 | 14687, 2.026 |
| M15/M19 chain k=16: 95% interval over prompts | 1.96–2.16 | 1.92–2.10 |
| bf2 tree, N=4, cross-fitted | 2.032 | 1.995 |
| bf2 tree, N=8, cross-fitted | 2.323 | 2.269 |
| bf2 tree, N=16, cross-fitted | 2.563 | 2.503 |
| bf2 tree, N=32, cross-fitted | 2.790 | 2.724 |
| bf2 tree, N=64, cross-fitted | 2.992 | 2.910 |
| bf2 tree, N=128, cross-fitted | 3.162 | 3.075 |
| bf2 tree, N=256, cross-fitted | 3.310 | 3.221 |
| bf2 N=16 ÷ chain k=16 (paired 95%) | 1.246 (1.237–1.256) | 1.251 (1.241–1.261) |
| bf2 N=64 ÷ chain k=16 (paired 95%) | 1.455 (1.442–1.469) | 1.454 (1.442–1.468) |
| bf2 N=256 ÷ chain k=16 (paired 95%) | 1.609 (1.590–1.630) | 1.610 (1.591–1.629) |
| limit of unlimited nodes, w=16 | 4.39 | 4.27 |

The affected test prompts, M15/M19 chain k=16 (tokens ÷ passes, original → de-duplicated): prompt 75: 128 tokens, 8 → 81 passes; prompt 77: 67 tokens, 4 → 43 passes; prompt 82: 128 tokens, 9 → 68 passes; prompt 121: 84 tokens, 5 → 49 passes; prompt 185: 128 tokens, 8 → 82 passes; prompt 189: 128 tokens, 8 → 56 passes; prompt 263: 128 tokens, 9 → 70 passes. All other prompts together: 28966 tokens, 14419 → 14422 passes.

**SmolLM2-360M-Instruct**: 7 store entries removed (their prompt is token-identical to one of 6 test prompts, indices [75, 77, 121, 185, 189, 263]); store prompts 4999 → 4992, store tokens 492,004 → 491,302.

| quantity (all 300 prompts) | original store | de-duplicated store |
| --- | --- | --- |
| drafter `both`, rank ≤ 1 | 50.7% | 49.6% |
| drafter `both`, rank ≤ 4 | 64.8% | 64.0% |
| drafter `both`, rank ≤ 16 | 73.7% | 73.2% |
| M15/M19 chain k=4: passes, tokens/pass | 13624, 1.761 | 13814, 1.737 |
| M15/M19 chain k=16: passes, tokens/pass | 12608, 1.903 | 12851, 1.867 |
| M15/M19 chain k=64: passes, tokens/pass | 12428, 1.930 | 12695, 1.890 |
| M15/M19 chain k=16: 95% interval over prompts | 1.80–2.02 | 1.78–1.97 |
| bf2 tree, N=4, cross-fitted | 1.905 | 1.880 |
| bf2 tree, N=8, cross-fitted | 2.149 | 2.113 |
| bf2 tree, N=16, cross-fitted | 2.358 | 2.315 |
| bf2 tree, N=32, cross-fitted | 2.538 | 2.490 |
| bf2 tree, N=64, cross-fitted | 2.683 | 2.632 |
| bf2 tree, N=128, cross-fitted | 2.817 | 2.764 |
| bf2 tree, N=256, cross-fitted | 2.932 | 2.873 |
| bf2 N=16 ÷ chain k=16 (paired 95%) | 1.239 (1.229–1.248) | 1.240 (1.230–1.249) |
| bf2 N=64 ÷ chain k=16 (paired 95%) | 1.410 (1.396–1.425) | 1.410 (1.395–1.424) |
| bf2 N=256 ÷ chain k=16 (paired 95%) | 1.541 (1.521–1.561) | 1.539 (1.519–1.560) |
| limit of unlimited nodes, w=16 | 3.65 | 3.58 |

The affected test prompts, M15/M19 chain k=16 (tokens ÷ passes, original → de-duplicated): prompt 75: 77 tokens, 5 → 49 passes; prompt 77: 61 tokens, 4 → 42 passes; prompt 121: 43 tokens, 3 → 27 passes; prompt 185: 128 tokens, 8 → 86 passes; prompt 189: 73 tokens, 7 → 30 passes; prompt 263: 128 tokens, 8 → 42 passes. All other prompts together: 23482 tokens, 12573 → 12575 passes.


## SmolLM2-135M-Instruct

Test: 300 prompts, 29,757 generated tokens. Store (dedup): 7704 prompts, 930,190 tokens of the model's own answers (successor tables 458 MB); 8 entries removed as duplicates of test prompts.

### Step 1. Rank of the model's token in the candidate list (teacher-forced, all 300 prompts)

| drafter | rank 1 | ≤ 2 | ≤ 3 | ≤ 4 | ≤ 8 | ≤ 16 | absent | mean list length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| context | 37.3% | 40.0% | 41.2% | 41.7% | 42.1% | 42.2% | 57.8% | 1.7 |
| store | 32.2% | 41.4% | 46.5% | 49.5% | 56.1% | 61.3% | 38.7% | 13.8 |
| both | 53.0% | 61.2% | 65.5% | 68.2% | 73.6% | 77.4% | 22.6% | 13.9 |

Share of positions at each exact rank, drafter `both`: 1: 53.0%, 2: 8.2%, 3: 4.3%, 4: 2.7%, 5: 1.9%, 6: 1.4%, 7: 1.1%, 8: 0.9%, 9: 0.7%, 10: 0.6%, 11: 0.6%, 12: 0.5%, 13: 0.4%, 14: 0.4%, 15: 0.3%, 16: 0.3%; absent 22.6%.

By longest match length (drafter `both`, longest of context and store match):

| match length | share of positions | rank 1 | ≤ 2 | ≤ 4 | ≤ 16 | absent |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (no candidate) | 0.5% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| 1 | 10.4% | 26.9% | 37.0% | 47.3% | 60.0% | 40.0% |
| 2 | 19.2% | 34.4% | 44.6% | 54.5% | 68.5% | 31.5% |
| 3 | 16.1% | 44.1% | 54.1% | 62.8% | 74.1% | 25.9% |
| 4 | 11.3% | 47.4% | 56.7% | 64.3% | 74.9% | 25.1% |
| 5-8 | 19.8% | 56.9% | 65.6% | 72.0% | 80.5% | 19.5% |
| 9-15 | 9.5% | 77.0% | 83.5% | 87.4% | 91.3% | 8.7% |
| 16+ | 13.2% | 95.4% | 96.8% | 97.6% | 98.7% | 1.3% |

Precision of each source's own first candidate by that source's longest match (all 300 prompts): n=1: context 20% / store 18%; n=2: context 50% / store 26%; n=3: context 64% / store 34%; n=4: context 70% / store 37%; n=6: context 83% / store 46%; n=8: context 87% / store 44%; n=12: context 92% / store 70%; n=16: context 97% / store 89%.

Level order fitted on one half (levels by measured precision), other half: fit_A_eval_B: rank 1 52.8% (default order 52.0%), ≤ 16 77.0% (76.9%); fit_B_eval_A: rank 1 55.1% (default order 54.1%), ≤ 16 78.4% (78.0%).

### Step 2. Tokens per weight pass versus tree size N (offline replay)

M15/M19 check (legacy chain through the tree harness, all 300 prompts; exp03b used the original store): all pass counts identical to exp03b = False; k=4: 16081 passes here, 15776 in exp03b (1.8504 vs 1.8862); k=8: 15244 passes here, 14883 in exp03b (1.9520 vs 1.9994); k=16: 14871 passes here, 14470 in exp03b (2.0010 vs 2.0565); k=32: 14737 passes here, 14313 in exp03b (2.0192 vs 2.0790); k=64: 14687 passes here, 14251 in exp03b (2.0261 vs 2.0881).

**Evaluation half B (prompts 0-149), everything fitted on half A (prompts 150-299)**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.814 | 1.908 | 1.951 | 1.966 | 1.971 | 1.973 | 1.973 |
| chain, re-queried (1,1,1,…) | 1.873 | 1.982 | 2.034 | 2.054 | 2.061 | 2.064 | 2.064 |
| best full(w,D) ≤ N nodes | 1.641 (w=4,D=1) | 1.868 (w=2,D=2) | 2.049 (w=2,D=3) | 2.164 (w=2,D=4) | 2.234 (w=2,D=5) | 2.348 (w=3,D=4) | 2.348 (w=3,D=4) |
| best comb(w,D) ≤ N nodes | 1.827 (w=2,D=2) | 2.054 (w=2,D=4) | 2.216 (w=4,D=4) | 2.364 (w=4,D=8) | 2.495 (w=8,D=8) | 2.579 (w=8,D=16) | 2.673 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.873 | 2.103 | 2.343 | 2.543 | 2.694 | 2.862 | 2.985 |
| best-first, independence (bf0) | 1.880 | 2.116 | 2.359 | 2.559 | 2.723 | 2.886 | 3.008 |
| best-first, given longest match (bf1) | 1.945 | 2.204 | 2.423 | 2.621 | 2.810 | 2.966 | 3.119 |
| best-first, given context & store match (bf2) | 1.967 | 2.236 | 2.462 | 2.668 | 2.849 | 3.009 | 3.159 |
| bf2 + agreement of top level (bf3) | 1.974 | 2.237 | 2.455 | 2.659 | 2.845 | 2.985 | 3.129 |
| bf2 + rank class of the previous token (bf4) | 1.963 | 2.227 | 2.450 | 2.648 | 2.834 | 2.988 | 3.135 |
| bf2 + run of first-candidate hits (bf5) | 1.964 | 2.235 | 2.452 | 2.653 | 2.833 | 2.993 | 3.131 |
| bf2, fitted level order | 1.984 | 2.259 | 2.469 | 2.675 | 2.871 | 3.033 | 3.191 |
| bf2, context drafts only | 1.476 | 1.554 | 1.595 | 1.626 | 1.648 | 1.664 | 1.674 |
| bf2, store drafts only | 1.531 | 1.664 | 1.776 | 1.892 | 1.978 | 2.044 | 2.127 |
| bf2: 95% interval over prompts | 1.89–2.06 | 2.13–2.36 | 2.32–2.62 | 2.51–2.86 | 2.67–3.06 | 2.82–3.24 | 2.96–3.41 |
| bf2: nodes drafted per pass | 3.9 | 7.9 | 15.7 | 31.2 | 62.4 | 124.4 | 248.3 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 2.06, w=2: 2.49, w=4: 3.00, w=8: 3.58, w=16: 4.17.

bf2 gain per doubling of N: 4→8: +0.269, 8→16: +0.227, 16→32: +0.206, 32→64: +0.181, 64→128: +0.160, 128→256: +0.150; least-squares slope over N = 4..256: 0.197 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.461, N=2: 1.690, N=3: 1.851, N=4: 1.967, N=6: 2.126, N=8: 2.236, N=12: 2.365, N=16: 2.462, N=24: 2.580, N=32: 2.668, N=48: 2.776, N=64: 2.849, N=96: 2.943, N=128: 3.009, N=192: 3.107, N=256: 3.159.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.41 tok/pass at 0.6 nodes/pass, θ=0.4: 1.50 tok/pass at 0.9 nodes/pass, θ=0.3: 1.67 tok/pass at 1.4 nodes/pass, θ=0.2: 1.81 tok/pass at 2.2 nodes/pass, θ=0.15: 1.88 tok/pass at 2.7 nodes/pass, θ=0.1: 2.02 tok/pass at 4.1 nodes/pass, θ=0.07: 2.10 tok/pass at 5.3 nodes/pass, θ=0.05: 2.21 tok/pass at 7.4 nodes/pass, θ=0.03: 2.37 tok/pass at 11.2 nodes/pass, θ=0.02: 2.48 tok/pass at 15.8 nodes/pass, θ=0.015: 2.55 tok/pass at 20.2 nodes/pass, θ=0.01: 2.65 tok/pass at 29.1 nodes/pass, θ=0.007: 2.74 tok/pass at 38.5 nodes/pass, θ=0.005: 2.81 tok/pass at 50.6 nodes/pass, θ=0.003: 2.91 tok/pass at 76.0 nodes/pass, θ=0.002: 2.98 tok/pass at 104.8 nodes/pass, θ=0.001: 3.09 tok/pass at 180.4 nodes/pass.

**Reverse direction: evaluation half A, fitted on half B**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.887 | 1.996 | 2.051 | 2.073 | 2.082 | 2.084 | 2.084 |
| chain, re-queried (1,1,1,…) | 1.931 | 2.053 | 2.115 | 2.141 | 2.153 | 2.156 | 2.156 |
| best full(w,D) ≤ N nodes | 1.658 (w=4,D=1) | 1.893 (w=2,D=2) | 2.094 (w=2,D=3) | 2.215 (w=2,D=4) | 2.291 (w=2,D=5) | 2.397 (w=3,D=4) | 2.397 (w=3,D=4) |
| best comb(w,D) ≤ N nodes | 1.852 (w=2,D=2) | 2.099 (w=2,D=4) | 2.262 (w=4,D=4) | 2.434 (w=4,D=8) | 2.569 (w=8,D=8) | 2.658 (w=16,D=8) | 2.762 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.955 | 2.172 | 2.398 | 2.620 | 2.793 | 2.964 | 3.099 |
| best-first, independence (bf0) | 1.964 | 2.182 | 2.415 | 2.637 | 2.819 | 2.993 | 3.133 |
| best-first, given longest match (bf1) | 2.004 | 2.259 | 2.513 | 2.727 | 2.922 | 3.104 | 3.259 |
| best-first, given context & store match (bf2) | 2.023 | 2.301 | 2.543 | 2.778 | 2.971 | 3.140 | 3.282 |
| bf2 + agreement of top level (bf3) | 2.024 | 2.309 | 2.558 | 2.782 | 2.962 | 3.124 | 3.272 |
| bf2 + rank class of the previous token (bf4) | 2.021 | 2.298 | 2.538 | 2.766 | 2.957 | 3.115 | 3.271 |
| bf2 + run of first-candidate hits (bf5) | 2.020 | 2.288 | 2.539 | 2.752 | 2.946 | 3.104 | 3.255 |
| bf2, fitted level order | 2.047 | 2.330 | 2.583 | 2.806 | 3.003 | 3.170 | 3.332 |
| bf2, context drafts only | 1.503 | 1.587 | 1.636 | 1.670 | 1.693 | 1.708 | 1.718 |
| bf2, store drafts only | 1.552 | 1.676 | 1.796 | 1.912 | 1.997 | 2.078 | 2.143 |
| bf2: 95% interval over prompts | 1.94–2.13 | 2.19–2.45 | 2.41–2.73 | 2.61–3.00 | 2.79–3.21 | 2.95–3.41 | 3.07–3.57 |
| bf2: nodes drafted per pass | 3.9 | 7.9 | 15.7 | 31.3 | 62.4 | 124.5 | 248.2 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 2.16, w=2: 2.59, w=4: 3.15, w=8: 3.77, w=16: 4.38.

bf2 gain per doubling of N: 4→8: +0.277, 8→16: +0.242, 16→32: +0.235, 32→64: +0.192, 64→128: +0.170, 128→256: +0.142; least-squares slope over N = 4..256: 0.210 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.486, N=2: 1.729, N=3: 1.900, N=4: 2.023, N=6: 2.182, N=8: 2.301, N=12: 2.439, N=16: 2.543, N=24: 2.688, N=32: 2.778, N=48: 2.889, N=64: 2.971, N=96: 3.078, N=128: 3.140, N=192: 3.228, N=256: 3.282.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.42 tok/pass at 0.6 nodes/pass, θ=0.4: 1.53 tok/pass at 0.9 nodes/pass, θ=0.3: 1.71 tok/pass at 1.4 nodes/pass, θ=0.2: 1.86 tok/pass at 2.0 nodes/pass, θ=0.15: 1.94 tok/pass at 2.6 nodes/pass, θ=0.1: 2.06 tok/pass at 3.7 nodes/pass, θ=0.07: 2.17 tok/pass at 5.1 nodes/pass, θ=0.05: 2.28 tok/pass at 7.0 nodes/pass, θ=0.03: 2.45 tok/pass at 10.9 nodes/pass, θ=0.02: 2.53 tok/pass at 14.9 nodes/pass, θ=0.015: 2.62 tok/pass at 19.0 nodes/pass, θ=0.01: 2.75 tok/pass at 27.8 nodes/pass, θ=0.007: 2.83 tok/pass at 36.5 nodes/pass, θ=0.005: 2.91 tok/pass at 48.1 nodes/pass, θ=0.003: 3.02 tok/pass at 72.7 nodes/pass, θ=0.002: 3.09 tok/pass at 100.2 nodes/pass, θ=0.001: 3.21 tok/pass at 173.4 nodes/pass.

**All 300 prompts, cross-fitted (each half evaluated with tables fitted on the other)**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.850 | 1.952 | 2.001 | 2.019 | 2.026 | 2.028 | 2.028 |
| chain, re-queried (1,1,1,…) | 1.902 | 2.017 | 2.075 | 2.098 | 2.107 | 2.110 | 2.110 |
| best full(w,D) ≤ N nodes (picked on these prompts) | 1.649 (w=4,D=1) | 1.881 (w=2,D=2) | 2.072 (w=2,D=3) | 2.190 (w=2,D=4) | 2.263 (w=2,D=5) | 2.373 (w=3,D=4) | 2.373 (w=3,D=4) |
| best comb(w,D) ≤ N nodes (picked on these prompts) | 1.840 (w=2,D=2) | 2.077 (w=2,D=4) | 2.239 (w=4,D=4) | 2.399 (w=4,D=8) | 2.532 (w=8,D=8) | 2.623 (w=8,D=16) | 2.718 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.914 | 2.138 | 2.371 | 2.582 | 2.744 | 2.913 | 3.042 |
| best-first, independence (bf0) | 1.922 | 2.149 | 2.387 | 2.598 | 2.771 | 2.940 | 3.071 |
| best-first, given longest match (bf1) | 1.975 | 2.232 | 2.468 | 2.674 | 2.866 | 3.035 | 3.189 |
| best-first, given context & store match (bf2) | 1.995 | 2.269 | 2.503 | 2.724 | 2.910 | 3.075 | 3.221 |
| bf2 + agreement of top level (bf3) | 1.999 | 2.273 | 2.507 | 2.721 | 2.904 | 3.054 | 3.201 |
| bf2 + rank class of the previous token (bf4) | 1.992 | 2.263 | 2.494 | 2.707 | 2.896 | 3.052 | 3.203 |
| bf2 + run of first-candidate hits (bf5) | 1.992 | 2.262 | 2.495 | 2.703 | 2.890 | 3.049 | 3.193 |
| bf2, fitted level order | 2.016 | 2.295 | 2.526 | 2.740 | 2.937 | 3.102 | 3.262 |
| bf2, context drafts only | 1.490 | 1.570 | 1.616 | 1.648 | 1.671 | 1.686 | 1.696 |
| bf2, store drafts only | 1.542 | 1.670 | 1.786 | 1.902 | 1.988 | 2.062 | 2.135 |
| bf2: 95% interval over prompts | 1.94–2.06 | 2.19–2.36 | 2.41–2.62 | 2.61–2.86 | 2.79–3.06 | 2.94–3.24 | 3.07–3.40 |
| bf2 ÷ M15 chain k=16, same prompts (paired 95%) | 0.997 (0.982–1.011) | 1.134 (1.123–1.145) | 1.251 (1.241–1.261) | 1.361 (1.351–1.372) | 1.454 (1.442–1.468) | 1.537 (1.521–1.554) | 1.610 (1.591–1.629) |
| bf2: nodes drafted per pass | 3.9 | 7.9 | 15.7 | 31.3 | 62.4 | 124.4 | 248.3 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 2.11, w=2: 2.54, w=4: 3.08, w=8: 3.68, w=16: 4.27.

bf2 gain per doubling of N: 4→8: +0.273, 8→16: +0.235, 16→32: +0.220, 32→64: +0.187, 64→128: +0.165, 128→256: +0.146; least-squares slope over N = 4..256: 0.203 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.474, N=2: 1.710, N=3: 1.875, N=4: 1.995, N=6: 2.154, N=8: 2.269, N=12: 2.402, N=16: 2.503, N=24: 2.634, N=32: 2.724, N=48: 2.833, N=64: 2.910, N=96: 3.011, N=128: 3.075, N=192: 3.167, N=256: 3.221.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.41 tok/pass at 0.6 nodes/pass, θ=0.4: 1.51 tok/pass at 0.9 nodes/pass, θ=0.3: 1.69 tok/pass at 1.4 nodes/pass, θ=0.2: 1.84 tok/pass at 2.1 nodes/pass, θ=0.15: 1.91 tok/pass at 2.7 nodes/pass, θ=0.1: 2.04 tok/pass at 3.9 nodes/pass, θ=0.07: 2.13 tok/pass at 5.2 nodes/pass, θ=0.05: 2.25 tok/pass at 7.2 nodes/pass, θ=0.03: 2.41 tok/pass at 11.1 nodes/pass, θ=0.02: 2.50 tok/pass at 15.3 nodes/pass, θ=0.015: 2.58 tok/pass at 19.6 nodes/pass, θ=0.01: 2.70 tok/pass at 28.4 nodes/pass, θ=0.007: 2.78 tok/pass at 37.5 nodes/pass, θ=0.005: 2.86 tok/pass at 49.3 nodes/pass, θ=0.003: 2.96 tok/pass at 74.3 nodes/pass, θ=0.002: 3.04 tok/pass at 102.5 nodes/pass, θ=0.001: 3.15 tok/pass at 176.9 nodes/pass.

Shape of the bf2 trees (half B): N=16: 5.4 nodes at depth 1, mean maximum depth 6.3, accepted tokens that were rank 1 / 2 / 3: 80% / 9% / 5%, passes accepting nothing 39%; N=64: 11.0 nodes at depth 1, mean maximum depth 13.4, accepted tokens that were rank 1 / 2 / 3: 76% / 10% / 5%, passes accepting nothing 34%; N=256: 12.6 nodes at depth 1, mean maximum depth 23.3, accepted tokens that were rank 1 / 2 / 3: 73% / 10% / 5%, passes accepting nothing 33%.

Calibration of the bf2 path probabilities, N=16, half B: expected accepted tokens per pass under the fitted table 1.444, measured 1.469; by score bin (mean score → accepted fraction, nodes): 0.0010 → 0.0000 (46); 0.0040 → 0.0021 (476); 0.0079 → 0.0076 (1,588); 0.0163 → 0.0173 (16,687); 0.0317 → 0.0348 (34,906); 0.0678 → 0.0707 (16,842); 0.1311 → 0.1315 (10,465); 0.3079 → 0.2936 (8,332); 0.6613 → 0.6923 (3,087).

Calibration of the bf2 path probabilities, N=64, half B: expected accepted tokens per pass under the fitted table 1.731, measured 1.859; by score bin (mean score → accepted fraction, nodes): 0.0014 → 0.0020 (7,079); 0.0038 → 0.0043 (75,089); 0.0071 → 0.0082 (91,627); 0.0140 → 0.0152 (65,438); 0.0307 → 0.0371 (43,452); 0.0677 → 0.0743 (16,436); 0.1308 → 0.1319 (9,765); 0.3056 → 0.3048 (7,418); 0.6173 → 0.6361 (1,583).

Calibration of the bf2 path probabilities, N=256, half B: expected accepted tokens per pass under the fitted table 1.914, measured 2.170; by score bin (mean score → accepted fraction, nodes): 0.0010 → 0.0014 (662,308); 0.0031 → 0.0044 (250,055); 0.0070 → 0.0091 (99,040); 0.0139 → 0.0161 (60,706); 0.0306 → 0.0374 (39,073); 0.0676 → 0.0765 (14,557); 0.1298 → 0.1253 (8,499); 0.3031 → 0.2979 (6,137); 0.5966 → 0.5847 (1,086).

By task, all 300 prompts, tokens per pass:

| task | tokens | M15 chain k=16 | bf2 N=16 | bf2 N=64 | bf2 N=256 |
| --- | --- | --- | --- | --- | --- |
| brainstorming | 3125 | 1.83 | 2.30 | 2.62 | 2.89 |
| classification | 2578 | 1.97 | 2.52 | 2.90 | 3.19 |
| closed_qa | 4075 | 3.24 | 3.98 | 4.90 | 5.57 |
| creative_writing | 1408 | 1.63 | 2.05 | 2.35 | 2.57 |
| general_qa | 5672 | 1.67 | 2.11 | 2.45 | 2.70 |
| information_extraction | 2850 | 3.70 | 4.37 | 5.57 | 6.38 |
| open_qa | 7337 | 1.65 | 2.07 | 2.35 | 2.59 |
| summarization | 2712 | 2.43 | 2.98 | 3.55 | 3.93 |

### Step 4. Predicted wall-clock ratio to plain greedy, M7 with N nodes: tokens / (passes + α · nodes drafted)

A prediction for hardware where α was not measured; not a timing.

**all 300 prompts, cross-fitted**

| α | bf2, best fixed N | predicted ratio | tok/pass there | bf2 by threshold, best θ | predicted ratio | nodes/pass there | M15 chain, best k | predicted ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | N=24 | 2.36 | 2.63 | θ=0.01 | 2.37 | 28.4 | k=8 | 1.88 |
| 0.01 | N=16 | 2.16 | 2.50 | θ=0.02 | 2.17 | 15.3 | k=8 | 1.82 |
| 0.02 | N=8 | 1.96 | 2.27 | θ=0.03 | 1.97 | 11.1 | k=4 | 1.72 |
| 0.05 | N=4 | 1.67 | 2.00 | θ=0.1 | 1.71 | 3.9 | k=3 | 1.56 |
| 0.1 | N=3 | 1.45 | 1.88 | θ=0.2 | 1.52 | 2.1 | k=2 | 1.41 |
| 0.2 | N=1 | 1.23 | 1.47 | θ=0.3 | 1.32 | 1.4 | k=1 | 1.23 |

Predicted ratio for every N (bf2): 

| α | N=1 | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=24 | N=32 | N=48 | N=64 | N=96 | N=128 | N=192 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (tokens/pass) | 1.47 | 1.71 | 1.88 | 2.00 | 2.15 | 2.27 | 2.40 | 2.50 | 2.63 | 2.72 | 2.83 | 2.91 | 3.01 | 3.08 | 3.17 | 3.22 |
| 0.005 | 1.47 | 1.69 | 1.85 | 1.96 | 2.09 | 2.18 | 2.27 | 2.32 | 2.36 | 2.36 | 2.30 | 2.22 | 2.05 | 1.90 | 1.64 | 1.44 |
| 0.01 | 1.46 | 1.68 | 1.82 | 1.92 | 2.03 | 2.10 | 2.15 | 2.16 | 2.13 | 2.07 | 1.93 | 1.79 | 1.56 | 1.37 | 1.11 | 0.92 |
| 0.02 | 1.45 | 1.64 | 1.77 | 1.85 | 1.93 | 1.96 | 1.94 | 1.91 | 1.79 | 1.68 | 1.46 | 1.30 | 1.05 | 0.88 | 0.67 | 0.54 |
| 0.05 | 1.40 | 1.56 | 1.63 | 1.67 | 1.66 | 1.63 | 1.51 | 1.40 | 1.21 | 1.06 | 0.85 | 0.71 | 0.53 | 0.43 | 0.31 | 0.24 |
| 0.1 | 1.34 | 1.43 | 1.45 | 1.43 | 1.36 | 1.27 | 1.10 | 0.97 | 0.79 | 0.66 | 0.50 | 0.40 | 0.29 | 0.23 | 0.16 | 0.12 |
| 0.2 | 1.23 | 1.23 | 1.18 | 1.12 | 0.99 | 0.88 | 0.72 | 0.61 | 0.46 | 0.38 | 0.27 | 0.22 | 0.15 | 0.12 | 0.08 | 0.06 |

**half B**

| α | bf2, best fixed N | predicted ratio | tok/pass there | bf2 by threshold, best θ | predicted ratio | nodes/pass there | M15 chain, best k | predicted ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | N=24 | 2.31 | 2.58 | θ=0.015 | 2.32 | 20.2 | k=8 | 1.84 |
| 0.01 | N=16 | 2.13 | 2.46 | θ=0.02 | 2.14 | 15.8 | k=8 | 1.78 |
| 0.02 | N=8 | 1.93 | 2.24 | θ=0.03 | 1.93 | 11.2 | k=4 | 1.68 |
| 0.05 | N=4 | 1.64 | 1.97 | θ=0.1 | 1.68 | 4.1 | k=3 | 1.53 |
| 0.1 | N=3 | 1.43 | 1.85 | θ=0.2 | 1.49 | 2.2 | k=2 | 1.39 |
| 0.2 | N=1 | 1.22 | 1.46 | θ=0.3 | 1.30 | 1.4 | k=1 | 1.21 |

Predicted ratio for every N (bf2): 

| α | N=1 | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=24 | N=32 | N=48 | N=64 | N=96 | N=128 | N=192 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (tokens/pass) | 1.46 | 1.69 | 1.85 | 1.97 | 2.13 | 2.24 | 2.36 | 2.46 | 2.58 | 2.67 | 2.78 | 2.85 | 2.94 | 3.01 | 3.11 | 3.16 |
| 0.005 | 1.45 | 1.67 | 1.82 | 1.93 | 2.07 | 2.15 | 2.23 | 2.28 | 2.31 | 2.31 | 2.25 | 2.17 | 2.01 | 1.86 | 1.61 | 1.41 |
| 0.01 | 1.45 | 1.66 | 1.80 | 1.89 | 2.01 | 2.07 | 2.12 | 2.13 | 2.09 | 2.03 | 1.89 | 1.75 | 1.52 | 1.34 | 1.08 | 0.91 |
| 0.02 | 1.43 | 1.63 | 1.75 | 1.82 | 1.90 | 1.93 | 1.91 | 1.87 | 1.76 | 1.64 | 1.43 | 1.27 | 1.03 | 0.86 | 0.66 | 0.53 |
| 0.05 | 1.39 | 1.54 | 1.61 | 1.64 | 1.64 | 1.61 | 1.49 | 1.38 | 1.19 | 1.04 | 0.83 | 0.69 | 0.52 | 0.42 | 0.30 | 0.24 |
| 0.1 | 1.33 | 1.41 | 1.43 | 1.41 | 1.34 | 1.25 | 1.09 | 0.96 | 0.77 | 0.65 | 0.49 | 0.39 | 0.28 | 0.22 | 0.16 | 0.12 |
| 0.2 | 1.22 | 1.21 | 1.16 | 1.10 | 0.98 | 0.87 | 0.70 | 0.60 | 0.45 | 0.37 | 0.27 | 0.21 | 0.15 | 0.12 | 0.08 | 0.06 |


## SmolLM2-360M-Instruct

Test: 300 prompts, 23,992 generated tokens. Store (dedup): 4992 prompts, 491,302 tokens of the model's own answers (successor tables 250 MB); 7 entries removed as duplicates of test prompts.

### Step 1. Rank of the model's token in the candidate list (teacher-forced, all 300 prompts)

| drafter | rank 1 | ≤ 2 | ≤ 3 | ≤ 4 | ≤ 8 | ≤ 16 | absent | mean list length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| context | 34.3% | 37.0% | 38.2% | 38.5% | 38.9% | 39.0% | 61.0% | 1.7 |
| store | 28.5% | 36.7% | 41.3% | 44.4% | 51.1% | 55.9% | 44.1% | 13.1 |
| both | 49.6% | 57.2% | 61.3% | 64.0% | 69.4% | 73.2% | 26.8% | 13.2 |

Share of positions at each exact rank, drafter `both`: 1: 49.6%, 2: 7.6%, 3: 4.2%, 4: 2.7%, 5: 1.9%, 6: 1.4%, 7: 1.1%, 8: 1.0%, 9: 0.8%, 10: 0.6%, 11: 0.5%, 12: 0.5%, 13: 0.3%, 14: 0.4%, 15: 0.3%, 16: 0.3%; absent 26.8%.

By longest match length (drafter `both`, longest of context and store match):

| match length | share of positions | rank 1 | ≤ 2 | ≤ 4 | ≤ 16 | absent |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (no candidate) | 1.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| 1 | 14.9% | 25.6% | 34.2% | 42.8% | 54.3% | 45.7% |
| 2 | 22.2% | 31.9% | 40.5% | 50.4% | 64.6% | 35.4% |
| 3 | 15.2% | 40.5% | 50.7% | 58.7% | 69.8% | 30.2% |
| 4 | 9.2% | 47.8% | 56.0% | 62.6% | 72.5% | 27.5% |
| 5-8 | 15.6% | 56.8% | 64.6% | 70.7% | 79.1% | 20.9% |
| 9-15 | 8.2% | 77.6% | 84.1% | 88.4% | 92.3% | 7.7% |
| 16+ | 13.7% | 94.4% | 96.9% | 98.3% | 98.9% | 1.1% |

Precision of each source's own first candidate by that source's longest match (all 300 prompts): n=1: context 19% / store 17%; n=2: context 50% / store 22%; n=3: context 62% / store 31%; n=4: context 70% / store 35%; n=6: context 81% / store 43%; n=8: context 83% / store 44%; n=12: context 88% / store 71%; n=16: context 97% / store 86%.

Level order fitted on one half (levels by measured precision), other half: fit_A_eval_B: rank 1 51.3% (default order 51.1%), ≤ 16 73.0% (74.0%); fit_B_eval_A: rank 1 49.0% (default order 48.1%), ≤ 16 72.6% (72.3%).

### Step 2. Tokens per weight pass versus tree size N (offline replay)

M15/M19 check (legacy chain through the tree harness, all 300 prompts; exp03b used the original store): all pass counts identical to exp03b = False; k=4: 13814 passes here, 13624 in exp03b (1.7368 vs 1.7610); k=8: 13141 passes here, 12914 in exp03b (1.8257 vs 1.8578); k=16: 12851 passes here, 12608 in exp03b (1.8669 vs 1.9029); k=32: 12742 passes here, 12482 in exp03b (1.8829 vs 1.9221); k=64: 12695 passes here, 12428 in exp03b (1.8899 vs 1.9305).

**Evaluation half B (prompts 0-149), everything fitted on half A (prompts 150-299)**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.768 | 1.869 | 1.913 | 1.931 | 1.939 | 1.942 | 1.942 |
| chain, re-queried (1,1,1,…) | 1.822 | 1.934 | 1.982 | 2.004 | 2.014 | 2.016 | 2.016 |
| best full(w,D) ≤ N nodes | 1.601 (w=4,D=1) | 1.805 (w=2,D=2) | 1.958 (w=2,D=3) | 2.054 (w=2,D=4) | 2.121 (w=2,D=5) | 2.208 (w=3,D=4) | 2.208 (w=3,D=4) |
| best comb(w,D) ≤ N nodes | 1.769 (w=2,D=2) | 1.969 (w=2,D=4) | 2.112 (w=4,D=4) | 2.258 (w=4,D=8) | 2.385 (w=8,D=8) | 2.475 (w=16,D=8) | 2.557 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.851 | 2.043 | 2.230 | 2.393 | 2.535 | 2.679 | 2.781 |
| best-first, independence (bf0) | 1.859 | 2.054 | 2.247 | 2.417 | 2.569 | 2.707 | 2.818 |
| best-first, given longest match (bf1) | 1.899 | 2.139 | 2.339 | 2.522 | 2.660 | 2.820 | 2.926 |
| best-first, given context & store match (bf2) | 1.918 | 2.161 | 2.369 | 2.550 | 2.701 | 2.846 | 2.960 |
| bf2 + agreement of top level (bf3) | 1.929 | 2.170 | 2.383 | 2.543 | 2.704 | 2.833 | 2.944 |
| bf2 + rank class of the previous token (bf4) | 1.911 | 2.158 | 2.370 | 2.533 | 2.683 | 2.828 | 2.933 |
| bf2 + run of first-candidate hits (bf5) | 1.917 | 2.155 | 2.365 | 2.533 | 2.680 | 2.815 | 2.913 |
| bf2, fitted level order | 1.917 | 2.156 | 2.364 | 2.528 | 2.676 | 2.805 | 2.903 |
| bf2, context drafts only | 1.475 | 1.554 | 1.596 | 1.623 | 1.645 | 1.658 | 1.663 |
| bf2, store drafts only | 1.463 | 1.578 | 1.681 | 1.766 | 1.832 | 1.888 | 1.935 |
| bf2: 95% interval over prompts | 1.82–2.03 | 2.03–2.32 | 2.21–2.56 | 2.36–2.78 | 2.51–2.95 | 2.63–3.11 | 2.73–3.25 |
| bf2: nodes drafted per pass | 3.9 | 7.8 | 15.6 | 31.0 | 61.9 | 123.6 | 246.5 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 2.02, w=2: 2.36, w=4: 2.78, w=8: 3.24, w=16: 3.69.

bf2 gain per doubling of N: 4→8: +0.243, 8→16: +0.208, 16→32: +0.181, 32→64: +0.151, 64→128: +0.145, 128→256: +0.114; least-squares slope over N = 4..256: 0.172 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.444, N=2: 1.669, N=3: 1.810, N=4: 1.918, N=6: 2.068, N=8: 2.161, N=12: 2.293, N=16: 2.369, N=24: 2.473, N=32: 2.550, N=48: 2.639, N=64: 2.701, N=96: 2.789, N=128: 2.846, N=192: 2.912, N=256: 2.960.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.36 tok/pass at 0.5 nodes/pass, θ=0.4: 1.48 tok/pass at 0.8 nodes/pass, θ=0.3: 1.60 tok/pass at 1.2 nodes/pass, θ=0.2: 1.76 tok/pass at 1.9 nodes/pass, θ=0.15: 1.82 tok/pass at 2.4 nodes/pass, θ=0.1: 1.92 tok/pass at 3.3 nodes/pass, θ=0.07: 2.02 tok/pass at 4.6 nodes/pass, θ=0.05: 2.12 tok/pass at 6.2 nodes/pass, θ=0.03: 2.26 tok/pass at 9.8 nodes/pass, θ=0.02: 2.35 tok/pass at 13.8 nodes/pass, θ=0.015: 2.42 tok/pass at 17.4 nodes/pass, θ=0.01: 2.51 tok/pass at 24.0 nodes/pass, θ=0.007: 2.57 tok/pass at 31.8 nodes/pass, θ=0.005: 2.63 tok/pass at 42.7 nodes/pass, θ=0.003: 2.71 tok/pass at 62.6 nodes/pass, θ=0.002: 2.77 tok/pass at 85.3 nodes/pass, θ=0.001: 2.88 tok/pass at 144.0 nodes/pass.

**Reverse direction: evaluation half A, fitted on half B**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.707 | 1.785 | 1.824 | 1.838 | 1.844 | 1.846 | 1.846 |
| chain, re-queried (1,1,1,…) | 1.754 | 1.842 | 1.885 | 1.900 | 1.907 | 1.909 | 1.909 |
| best full(w,D) ≤ N nodes | 1.584 (w=4,D=1) | 1.763 (w=2,D=2) | 1.897 (w=2,D=3) | 1.986 (w=2,D=4) | 2.039 (w=2,D=5) | 2.140 (w=3,D=4) | 2.140 (w=3,D=4) |
| best comb(w,D) ≤ N nodes | 1.730 (w=2,D=2) | 1.906 (w=2,D=4) | 2.047 (w=4,D=4) | 2.167 (w=4,D=8) | 2.295 (w=8,D=8) | 2.377 (w=16,D=8) | 2.446 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.792 | 1.972 | 2.160 | 2.318 | 2.460 | 2.574 | 2.675 |
| best-first, independence (bf0) | 1.800 | 1.986 | 2.182 | 2.336 | 2.484 | 2.602 | 2.700 |
| best-first, given longest match (bf1) | 1.831 | 2.043 | 2.240 | 2.405 | 2.550 | 2.672 | 2.789 |
| best-first, given context & store match (bf2) | 1.843 | 2.067 | 2.264 | 2.433 | 2.567 | 2.688 | 2.792 |
| bf2 + agreement of top level (bf3) | 1.861 | 2.070 | 2.266 | 2.429 | 2.555 | 2.665 | 2.760 |
| bf2 + rank class of the previous token (bf4) | 1.838 | 2.067 | 2.264 | 2.414 | 2.549 | 2.672 | 2.780 |
| bf2 + run of first-candidate hits (bf5) | 1.845 | 2.068 | 2.269 | 2.422 | 2.554 | 2.669 | 2.769 |
| bf2, fitted level order | 1.860 | 2.091 | 2.286 | 2.453 | 2.583 | 2.711 | 2.818 |
| bf2, context drafts only | 1.404 | 1.471 | 1.504 | 1.526 | 1.541 | 1.554 | 1.563 |
| bf2, store drafts only | 1.475 | 1.590 | 1.689 | 1.781 | 1.855 | 1.918 | 1.971 |
| bf2: 95% interval over prompts | 1.75–1.95 | 1.95–2.21 | 2.12–2.45 | 2.26–2.64 | 2.38–2.80 | 2.49–2.94 | 2.58–3.06 |
| bf2: nodes drafted per pass | 3.9 | 7.8 | 15.5 | 31.0 | 61.8 | 123.2 | 245.7 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 1.91, w=2: 2.23, w=4: 2.64, w=8: 3.08, w=16: 3.47.

bf2 gain per doubling of N: 4→8: +0.224, 8→16: +0.197, 16→32: +0.169, 32→64: +0.134, 64→128: +0.121, 128→256: +0.105; least-squares slope over N = 4..256: 0.157 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.419, N=2: 1.619, N=3: 1.754, N=4: 1.843, N=6: 1.983, N=8: 2.067, N=12: 2.190, N=16: 2.264, N=24: 2.374, N=32: 2.433, N=48: 2.511, N=64: 2.567, N=96: 2.639, N=128: 2.688, N=192: 2.754, N=256: 2.792.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.36 tok/pass at 0.6 nodes/pass, θ=0.4: 1.42 tok/pass at 0.7 nodes/pass, θ=0.3: 1.55 tok/pass at 1.2 nodes/pass, θ=0.2: 1.68 tok/pass at 1.8 nodes/pass, θ=0.15: 1.74 tok/pass at 2.3 nodes/pass, θ=0.1: 1.81 tok/pass at 3.1 nodes/pass, θ=0.07: 1.95 tok/pass at 4.8 nodes/pass, θ=0.05: 2.02 tok/pass at 6.3 nodes/pass, θ=0.03: 2.14 tok/pass at 9.7 nodes/pass, θ=0.02: 2.24 tok/pass at 13.7 nodes/pass, θ=0.015: 2.30 tok/pass at 17.7 nodes/pass, θ=0.01: 2.38 tok/pass at 24.6 nodes/pass, θ=0.007: 2.44 tok/pass at 32.8 nodes/pass, θ=0.005: 2.50 tok/pass at 43.2 nodes/pass, θ=0.003: 2.58 tok/pass at 63.6 nodes/pass, θ=0.002: 2.63 tok/pass at 86.5 nodes/pass, θ=0.001: 2.72 tok/pass at 147.2 nodes/pass.

**All 300 prompts, cross-fitted (each half evaluated with tables fitted on the other)**

| tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M15 chain (legacy, k=N) | 1.737 | 1.826 | 1.867 | 1.883 | 1.890 | 1.892 | 1.892 |
| chain, re-queried (1,1,1,…) | 1.787 | 1.887 | 1.932 | 1.951 | 1.958 | 1.961 | 1.961 |
| best full(w,D) ≤ N nodes (picked on these prompts) | 1.592 (w=4,D=1) | 1.784 (w=2,D=2) | 1.927 (w=2,D=3) | 2.019 (w=2,D=4) | 2.079 (w=2,D=5) | 2.173 (w=3,D=4) | 2.173 (w=3,D=4) |
| best comb(w,D) ≤ N nodes (picked on these prompts) | 1.749 (w=2,D=2) | 1.936 (w=2,D=4) | 2.079 (w=4,D=4) | 2.211 (w=4,D=8) | 2.339 (w=8,D=8) | 2.425 (w=16,D=8) | 2.500 (w=16,D=16) |
| N most probable rank paths, independence (fixed trie) | 1.821 | 2.006 | 2.194 | 2.354 | 2.497 | 2.625 | 2.727 |
| best-first, independence (bf0) | 1.829 | 2.019 | 2.214 | 2.375 | 2.525 | 2.653 | 2.757 |
| best-first, given longest match (bf1) | 1.864 | 2.089 | 2.288 | 2.462 | 2.603 | 2.744 | 2.855 |
| best-first, given context & store match (bf2) | 1.880 | 2.113 | 2.315 | 2.490 | 2.632 | 2.764 | 2.873 |
| bf2 + agreement of top level (bf3) | 1.894 | 2.118 | 2.323 | 2.484 | 2.627 | 2.746 | 2.848 |
| bf2 + rank class of the previous token (bf4) | 1.874 | 2.111 | 2.315 | 2.471 | 2.614 | 2.747 | 2.854 |
| bf2 + run of first-candidate hits (bf5) | 1.880 | 2.110 | 2.316 | 2.476 | 2.615 | 2.739 | 2.839 |
| bf2, fitted level order | 1.888 | 2.123 | 2.324 | 2.490 | 2.628 | 2.757 | 2.860 |
| bf2, context drafts only | 1.438 | 1.511 | 1.548 | 1.573 | 1.591 | 1.604 | 1.611 |
| bf2, store drafts only | 1.469 | 1.584 | 1.685 | 1.773 | 1.843 | 1.903 | 1.953 |
| bf2: 95% interval over prompts | 1.81–1.96 | 2.02–2.22 | 2.21–2.45 | 2.37–2.64 | 2.49–2.79 | 2.61–2.94 | 2.72–3.06 |
| bf2 ÷ M15 chain k=16, same prompts (paired 95%) | 1.007 (0.989–1.022) | 1.132 (1.121–1.143) | 1.240 (1.230–1.249) | 1.334 (1.322–1.344) | 1.410 (1.395–1.424) | 1.480 (1.464–1.497) | 1.539 (1.519–1.560) |
| bf2: nodes drafted per pass | 3.9 | 7.8 | 15.6 | 31.0 | 61.8 | 123.4 | 246.1 |

Limit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): w=1: 1.96, w=2: 2.29, w=4: 2.71, w=8: 3.16, w=16: 3.58.

bf2 gain per doubling of N: 4→8: +0.233, 8→16: +0.202, 16→32: +0.174, 32→64: +0.142, 64→128: +0.132, 128→256: +0.109; least-squares slope over N = 4..256: 0.164 tokens/pass per doubling.

bf2 on the finer grid: N=1: 1.431, N=2: 1.644, N=3: 1.781, N=4: 1.880, N=6: 2.024, N=8: 2.113, N=12: 2.240, N=16: 2.315, N=24: 2.422, N=32: 2.490, N=48: 2.573, N=64: 2.632, N=96: 2.712, N=128: 2.764, N=192: 2.830, N=256: 2.873.

Variable-size trees (bf2, every node with path probability ≥ θ): θ=0.5: 1.36 tok/pass at 0.5 nodes/pass, θ=0.4: 1.45 tok/pass at 0.8 nodes/pass, θ=0.3: 1.58 tok/pass at 1.2 nodes/pass, θ=0.2: 1.72 tok/pass at 1.9 nodes/pass, θ=0.15: 1.78 tok/pass at 2.3 nodes/pass, θ=0.1: 1.86 tok/pass at 3.2 nodes/pass, θ=0.07: 1.98 tok/pass at 4.7 nodes/pass, θ=0.05: 2.07 tok/pass at 6.2 nodes/pass, θ=0.03: 2.20 tok/pass at 9.8 nodes/pass, θ=0.02: 2.29 tok/pass at 13.7 nodes/pass, θ=0.015: 2.36 tok/pass at 17.6 nodes/pass, θ=0.01: 2.44 tok/pass at 24.3 nodes/pass, θ=0.007: 2.51 tok/pass at 32.3 nodes/pass, θ=0.005: 2.57 tok/pass at 42.9 nodes/pass, θ=0.003: 2.64 tok/pass at 63.1 nodes/pass, θ=0.002: 2.70 tok/pass at 85.9 nodes/pass, θ=0.001: 2.79 tok/pass at 145.6 nodes/pass.

Shape of the bf2 trees (half B): N=16: 5.8 nodes at depth 1, mean maximum depth 6.2, accepted tokens that were rank 1 / 2 / 3: 81% / 8% / 4%, passes accepting nothing 44%; N=64: 10.7 nodes at depth 1, mean maximum depth 13.3, accepted tokens that were rank 1 / 2 / 3: 76% / 9% / 5%, passes accepting nothing 40%; N=256: 11.6 nodes at depth 1, mean maximum depth 24.1, accepted tokens that were rank 1 / 2 / 3: 74% / 9% / 5%, passes accepting nothing 40%.

Calibration of the bf2 path probabilities, N=16, half B: expected accepted tokens per pass under the fitted table 1.287, measured 1.381; by score bin (mean score → accepted fraction, nodes): 0.0011 → 0.0000 (69); 0.0038 → 0.0030 (660); 0.0082 → 0.0091 (4,516); 0.0155 → 0.0178 (15,877); 0.0320 → 0.0357 (29,032); 0.0722 → 0.0770 (12,953); 0.1360 → 0.1414 (6,547); 0.3076 → 0.3220 (6,462); 0.6802 → 0.7434 (2,112).

Calibration of the bf2 path probabilities, N=64, half B: expected accepted tokens per pass under the fitted table 1.484, measured 1.718; by score bin (mean score → accepted fraction, nodes): 0.0014 → 0.0022 (17,524); 0.0035 → 0.0043 (80,352); 0.0071 → 0.0103 (71,543); 0.0140 → 0.0188 (44,784); 0.0311 → 0.0387 (33,122); 0.0720 → 0.0818 (12,658); 0.1362 → 0.1453 (6,002); 0.3010 → 0.3067 (5,673); 0.6551 → 0.6934 (972).

Calibration of the bf2 path probabilities, N=256, half B: expected accepted tokens per pass under the fitted table 1.580, measured 1.980; by score bin (mean score → accepted fraction, nodes): 0.0009 → 0.0014 (653,032); 0.0031 → 0.0051 (171,902); 0.0070 → 0.0113 (74,237); 0.0140 → 0.0198 (41,135); 0.0310 → 0.0382 (29,473); 0.0723 → 0.0817 (11,096); 0.1360 → 0.1419 (4,890); 0.2973 → 0.3010 (4,727); 0.6263 → 0.6489 (581).

By task, all 300 prompts, tokens per pass:

| task | tokens | M15 chain k=16 | bf2 N=16 | bf2 N=64 | bf2 N=256 |
| --- | --- | --- | --- | --- | --- |
| brainstorming | 2636 | 1.84 | 2.25 | 2.54 | 2.78 |
| classification | 1802 | 1.90 | 2.37 | 2.69 | 2.92 |
| closed_qa | 3193 | 2.64 | 3.27 | 3.87 | 4.33 |
| creative_writing | 1277 | 1.50 | 1.90 | 2.14 | 2.29 |
| general_qa | 4479 | 1.53 | 1.90 | 2.13 | 2.28 |
| information_extraction | 2560 | 3.54 | 4.16 | 5.16 | 5.84 |
| open_qa | 5180 | 1.54 | 1.94 | 2.16 | 2.36 |
| summarization | 2865 | 2.04 | 2.53 | 2.92 | 3.21 |

### Step 4. Predicted wall-clock ratio to plain greedy, M7 with N nodes: tokens / (passes + α · nodes drafted)

A prediction for hardware where α was not measured; not a timing.

**all 300 prompts, cross-fitted**

| α | bf2, best fixed N | predicted ratio | tok/pass there | bf2 by threshold, best θ | predicted ratio | nodes/pass there | M15 chain, best k | predicted ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | N=24 | 2.17 | 2.42 | θ=0.01 | 2.18 | 24.3 | k=8 | 1.76 |
| 0.01 | N=12 | 2.01 | 2.24 | θ=0.02 | 2.02 | 13.7 | k=8 | 1.70 |
| 0.02 | N=8 | 1.83 | 2.11 | θ=0.05 | 1.84 | 6.2 | k=4 | 1.61 |
| 0.05 | N=4 | 1.57 | 1.88 | θ=0.07 | 1.61 | 4.7 | k=3 | 1.47 |
| 0.1 | N=3 | 1.38 | 1.78 | θ=0.2 | 1.45 | 1.9 | k=2 | 1.34 |
| 0.2 | N=1 | 1.20 | 1.43 | θ=0.3 | 1.27 | 1.2 | k=1 | 1.19 |

Predicted ratio for every N (bf2): 

| α | N=1 | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=24 | N=32 | N=48 | N=64 | N=96 | N=128 | N=192 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (tokens/pass) | 1.43 | 1.64 | 1.78 | 1.88 | 2.02 | 2.11 | 2.24 | 2.32 | 2.42 | 2.49 | 2.57 | 2.63 | 2.71 | 2.76 | 2.83 | 2.87 |
| 0.005 | 1.42 | 1.63 | 1.76 | 1.84 | 1.97 | 2.03 | 2.12 | 2.15 | 2.17 | 2.16 | 2.09 | 2.01 | 1.85 | 1.71 | 1.47 | 1.29 |
| 0.01 | 1.42 | 1.61 | 1.73 | 1.81 | 1.91 | 1.96 | 2.01 | 2.00 | 1.96 | 1.90 | 1.76 | 1.63 | 1.41 | 1.24 | 0.99 | 0.83 |
| 0.02 | 1.40 | 1.58 | 1.68 | 1.74 | 1.81 | 1.83 | 1.82 | 1.77 | 1.65 | 1.54 | 1.33 | 1.18 | 0.95 | 0.80 | 0.60 | 0.49 |
| 0.05 | 1.36 | 1.50 | 1.55 | 1.57 | 1.57 | 1.52 | 1.41 | 1.30 | 1.12 | 0.98 | 0.77 | 0.64 | 0.48 | 0.39 | 0.28 | 0.22 |
| 0.1 | 1.30 | 1.37 | 1.38 | 1.35 | 1.28 | 1.19 | 1.03 | 0.91 | 0.73 | 0.61 | 0.46 | 0.37 | 0.26 | 0.21 | 0.15 | 0.11 |
| 0.2 | 1.20 | 1.18 | 1.12 | 1.05 | 0.93 | 0.83 | 0.67 | 0.56 | 0.43 | 0.35 | 0.25 | 0.20 | 0.14 | 0.11 | 0.07 | 0.06 |

**half B**

| α | bf2, best fixed N | predicted ratio | tok/pass there | bf2 by threshold, best θ | predicted ratio | nodes/pass there | M15 chain, best k | predicted ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | N=24 | 2.21 | 2.47 | θ=0.01 | 2.24 | 24.0 | k=8 | 1.80 |
| 0.01 | N=12 | 2.05 | 2.29 | θ=0.02 | 2.07 | 13.8 | k=8 | 1.74 |
| 0.02 | N=8 | 1.87 | 2.16 | θ=0.03 | 1.89 | 9.8 | k=4 | 1.64 |
| 0.05 | N=4 | 1.60 | 1.92 | θ=0.07 | 1.65 | 4.6 | k=3 | 1.50 |
| 0.1 | N=3 | 1.40 | 1.81 | θ=0.2 | 1.48 | 1.9 | k=2 | 1.36 |
| 0.2 | N=1 | 1.21 | 1.44 | θ=0.3 | 1.30 | 1.2 | k=1 | 1.20 |

Predicted ratio for every N (bf2): 

| α | N=1 | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=24 | N=32 | N=48 | N=64 | N=96 | N=128 | N=192 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (tokens/pass) | 1.44 | 1.67 | 1.81 | 1.92 | 2.07 | 2.16 | 2.29 | 2.37 | 2.47 | 2.55 | 2.64 | 2.70 | 2.79 | 2.85 | 2.91 | 2.96 |
| 0.005 | 1.44 | 1.65 | 1.78 | 1.88 | 2.01 | 2.08 | 2.17 | 2.20 | 2.21 | 2.21 | 2.14 | 2.06 | 1.91 | 1.76 | 1.51 | 1.33 |
| 0.01 | 1.43 | 1.64 | 1.76 | 1.85 | 1.95 | 2.00 | 2.05 | 2.05 | 2.01 | 1.95 | 1.80 | 1.67 | 1.45 | 1.27 | 1.02 | 0.85 |
| 0.02 | 1.42 | 1.61 | 1.71 | 1.78 | 1.85 | 1.87 | 1.86 | 1.81 | 1.69 | 1.57 | 1.37 | 1.21 | 0.98 | 0.82 | 0.62 | 0.50 |
| 0.05 | 1.38 | 1.52 | 1.58 | 1.60 | 1.60 | 1.55 | 1.45 | 1.33 | 1.14 | 1.00 | 0.79 | 0.66 | 0.49 | 0.40 | 0.28 | 0.22 |
| 0.1 | 1.31 | 1.40 | 1.40 | 1.38 | 1.30 | 1.21 | 1.06 | 0.93 | 0.74 | 0.62 | 0.47 | 0.38 | 0.27 | 0.21 | 0.15 | 0.12 |
| 0.2 | 1.21 | 1.20 | 1.14 | 1.08 | 0.95 | 0.84 | 0.69 | 0.58 | 0.44 | 0.35 | 0.26 | 0.20 | 0.14 | 0.11 | 0.08 | 0.06 |


## Store-size scaling (p9e): tokens per pass versus store tokens, all 300 prompts, cross-fitted

**SmolLM2-135M-Instruct** (means over 3 random subsets; the full store is one point)

| store prompts | store tokens | rank 1 | ≤ 16 | legacy_chain_16 | chain_requery_16 | bf2_N4 | bf2_N16 | bf2_N64 | bf2_N256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | 3,777 | 42.6% | 55.0% | 1.631 | 1.707 | 1.645 | 1.868 | 1.999 | 2.081 |
| 120 | 14,584 | 45.1% | 60.3% | 1.708 | 1.783 | 1.714 | 1.990 | 2.160 | 2.278 |
| 482 | 57,853 | 47.7% | 66.1% | 1.799 | 1.870 | 1.807 | 2.148 | 2.377 | 2.535 |
| 1926 | 231,821 | 50.4% | 72.1% | 1.893 | 1.965 | 1.899 | 2.324 | 2.636 | 2.863 |
| 3852 | 464,434 | 51.8% | 74.9% | 1.945 | 2.021 | 1.950 | 2.413 | 2.778 | 3.048 |
| 7704 | 930,190 | 53.0% | 77.4% | 2.001 | 2.075 | 1.995 | 2.503 | 2.910 | 3.221 |
| slope, tokens/pass per decade of store |  |  |  | 0.153 | 0.152 | 0.148 | 0.266 | 0.381 | 0.473 |
| power-law exponent of (tokens/pass − 1) |  |  |  | 0.084 | 0.076 | 0.081 | 0.102 | 0.120 | 0.133 |

**SmolLM2-360M-Instruct** (means over 3 random subsets; the full store is one point)

| store prompts | store tokens | rank 1 | ≤ 16 | legacy_chain_16 | chain_requery_16 | bf2_N4 | bf2_N16 | bf2_N64 | bf2_N256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 2,135 | 38.4% | 49.6% | 1.528 | 1.594 | 1.548 | 1.733 | 1.824 | 1.877 |
| 78 | 7,677 | 41.4% | 55.0% | 1.605 | 1.671 | 1.620 | 1.843 | 1.969 | 2.049 |
| 312 | 30,336 | 44.3% | 60.7% | 1.690 | 1.756 | 1.705 | 1.981 | 2.150 | 2.265 |
| 1248 | 122,931 | 47.1% | 67.0% | 1.777 | 1.846 | 1.798 | 2.147 | 2.383 | 2.551 |
| 2496 | 244,902 | 48.3% | 70.2% | 1.821 | 1.884 | 1.840 | 2.235 | 2.511 | 2.711 |
| 4992 | 491,302 | 49.6% | 73.2% | 1.867 | 1.932 | 1.880 | 2.315 | 2.632 | 2.873 |
| slope, tokens/pass per decade of store |  |  |  | 0.143 | 0.142 | 0.143 | 0.247 | 0.339 | 0.413 |
| power-law exponent of (tokens/pass − 1) |  |  |  | 0.092 | 0.083 | 0.089 | 0.110 | 0.127 | 0.140 |


## Step 3. The real loop (timings: cloud CPU child container, not target hardware)

**p9c_tree_loop_SmolLM2-135M-Instruct_t1.json** — SmolLM2-135M-Instruct, 100 prompts, 1 thread(s), repeats 1, store dedup, machine: cloud CPU child container (4 vCPU), 1 thread, not target hardware

| configuration | tokens | passes | tok/pass | nodes/pass | ≠ reference | ≠ greedy this run | passes ≠ replay | accept lengths ≠ replay | tok/s | ratio to greedy | model ms/pass | draft / prep / cache ms per pass | α in loop (model only / all overheads) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 9607 | 9607 (replay 9607) | 1.000 | 0.0 | 0 | 0 | 0 | 0 | 15.73 | 1 | 61.3 | 0.00 / 0.04 / 0.05 | - |
| bf2_N16 | 9607 | 3820 (replay 3820) | 2.515 | 15.7 | 0 | 0 | 0 | 0 | 16.58 | 1.054 | 145.8 | 0.13 / 0.26 / 0.82 | 0.0879 / 0.0892 |
| bf2_N64 | 9607 | 3298 (replay 3298) | 2.913 | 62.5 | 0 | 0 | 0 | 0 | 10.78 | 0.685 | 263.1 | 0.34 / 0.35 / 1.12 | 0.0527 / 0.0532 |
| legacy_chain16 | 9607 | 4824 (replay 4824) | 1.992 | 13.9 | 0 | 0 | 0 | 0 | 13.01 | 0.827 | 148.4 | 0.36 / 0.21 / 0.37 | 0.1021 / 0.1032 |
| bf2_thr0.1 | 9607 | 4659 (replay 4659) | 2.062 | 4.2 | 0 | 0 | 0 | 0 | 17.20 | 1.093 | 115.4 | 0.07 / 0.22 / 0.39 | 0.2113 / 0.2140 |

Per-node cost α(N) = (pass over 1 + N positions ÷ one-token pass − 1) ÷ N, cache of 99 tokens, best of 4 round medians:

| N | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tree mask: pass ms | 61.4 | 70.3 | 100.0 | 136.5 | 126.9 | 156.7 | 221.3 | 361.4 | 762.5 |
| tree mask: α | 0.2658 | 0.2242 | 0.2656 | 0.2268 | 0.1010 | 0.0697 | 0.0557 | 0.0504 | 0.0575 |
| plain chain: α | 0.2146 | 0.2088 | 0.2372 | 0.2011 | 0.1011 | 0.0667 | 0.0534 | 0.0474 | 0.0459 |

One-token pass: 48.5 ms.

**p9c_tree_loop_SmolLM2-135M-Instruct_t1_rep3.json** — SmolLM2-135M-Instruct, 20 prompts, 1 thread(s), repeats 3, store dedup, machine: cloud CPU child container (4 vCPU), 1 thread, not target hardware

| configuration | tokens | passes | tok/pass | nodes/pass | ≠ reference | ≠ greedy this run | passes ≠ replay | accept lengths ≠ replay | tok/s | ratio to greedy | model ms/pass | draft / prep / cache ms per pass | α in loop (model only / all overheads) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 1919 | 1919 (replay 1919) | 1.000 | 0.0 | 0 | 0 | 0 | 0 | 18.65 | 1 | 52.1 | 0.00 / 0.03 / 0.04 | - |
| bf2_N16 | 1919 | 818 (replay 818) | 2.346 | 15.7 | 0 | 0 | 0 | 0 | 17.86 | 0.958 (by repeat: 0.958, 0.962, 0.961) | 128.1 | 0.13 / 0.21 / 0.64 | 0.0928 / 0.0940 |
| bf2_N64 | 1919 | 702 (replay 702) | 2.734 | 62.4 | 0 | 0 | 0 | 0 | 11.78 | 0.632 (by repeat: 0.632, 0.640, 0.635) | 227.8 | 0.30 / 0.29 / 0.94 | 0.0540 / 0.0545 |
| bf2_thr0.1 | 1919 | 1007 (replay 1007) | 1.906 | 3.7 | 0 | 0 | 0 | 0 | 19.07 | 1.022 (by repeat: 1.022, 1.049, 1.013) | 97.3 | 0.06 / 0.19 / 0.30 | 0.2334 / 0.2363 |

Per-node cost α(N) = (pass over 1 + N positions ÷ one-token pass − 1) ÷ N, cache of 99 tokens, best of 4 round medians:

| N | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tree mask: pass ms | 61.2 | 71.3 | 98.1 | 127.7 | 121.8 | 153.2 | 216.3 | 370.8 | 646.9 |
| tree mask: α | 0.1955 | 0.1960 | 0.2289 | 0.1865 | 0.0861 | 0.0622 | 0.0503 | 0.0487 | 0.0454 |
| plain chain: α | 0.2834 | 0.2136 | 0.2582 | 0.2014 | 0.0909 | 0.0656 | 0.0534 | 0.0478 | 0.0484 |

One-token pass: 51.2 ms.

**p9c_tree_loop_SmolLM2-135M-Instruct_t4.json** — SmolLM2-135M-Instruct, 100 prompts, 4 thread(s), repeats 1, store dedup, machine: cloud CPU child container (4 vCPU), 4 threads, not target hardware

| configuration | tokens | passes | tok/pass | nodes/pass | ≠ reference | ≠ greedy this run | passes ≠ replay | accept lengths ≠ replay | tok/s | ratio to greedy | model ms/pass | draft / prep / cache ms per pass | α in loop (model only / all overheads) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 9607 | 9607 (replay 9607) | 1.000 | 0.0 | 0 | 0 | 0 | 0 | 33.73 | 1 | 28.7 | 0.00 / 0.04 / 0.04 | - |
| bf2_N16 | 9607 | 3820 (replay 3820) | 2.515 | 15.7 | 0 | 0 | 0 | 0 | 38.03 | 1.128 | 63.5 | 0.13 / 0.23 / 0.69 | 0.0770 / 0.0794 |
| bf2_N64 | 9607 | 3298 (replay 3298) | 2.913 | 62.5 | 0 | 0 | 0 | 0 | 27.05 | 0.802 | 104.2 | 0.33 / 0.31 / 0.94 | 0.0420 / 0.0429 |
| legacy_chain16 | 9607 | 4824 (replay 4824) | 1.992 | 13.9 | 0 | 0 | 0 | 0 | 31.19 | 0.925 | 61.7 | 0.34 / 0.18 / 0.32 | 0.0822 / 0.0844 |
| bf2_thr0.1 | 9607 | 4659 (replay 4659) | 2.062 | 4.2 | 0 | 0 | 0 | 0 | 42.07 | 1.247 | 46.8 | 0.07 / 0.21 / 0.36 | 0.1508 / 0.1562 |

Per-node cost α(N) = (pass over 1 + N positions ÷ one-token pass − 1) ÷ N, cache of 99 tokens, best of 4 round medians:

| N | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tree mask: pass ms | 29.8 | 33.3 | 38.7 | 49.1 | 56.3 | 71.3 | 102.0 | 145.6 | 216.4 |
| tree mask: α | 0.3196 | 0.2371 | 0.1786 | 0.1468 | 0.0933 | 0.0675 | 0.0550 | 0.0426 | 0.0336 |
| plain chain: α | 0.3266 | 0.2387 | 0.1894 | 0.1570 | 0.0972 | 0.0705 | 0.0485 | 0.0395 | 0.0352 |

One-token pass: 22.6 ms.

**p9c_tree_loop_SmolLM2-360M-Instruct_t4.json** — SmolLM2-360M-Instruct, 100 prompts, 4 thread(s), repeats 1, store dedup, machine: cloud CPU child container (4 vCPU), 4 threads, not target hardware

| configuration | tokens | passes | tok/pass | nodes/pass | ≠ reference | ≠ greedy this run | passes ≠ replay | accept lengths ≠ replay | tok/s | ratio to greedy | model ms/pass | draft / prep / cache ms per pass | α in loop (model only / all overheads) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 8100 | 8100 (replay 8100) | 1.000 | 0.0 | 0 | 0 | 0 | 0 | 18.99 | 1 | 50.3 | 0.00 / 0.04 / 0.04 | - |
| bf2_N16 | 8100 | 3282 (replay 3282) | 2.468 | 15.6 | 0 | 0 | 0 | 0 | 19.57 | 1.030 | 120.5 | 0.12 / 0.22 / 0.72 | 0.0894 / 0.0908 |
| bf2_N64 | 8100 | 2860 (replay 2860) | 2.832 | 62.0 | 0 | 0 | 0 | 0 | 13.17 | 0.693 | 208.2 | 0.30 / 0.30 / 1.02 | 0.0507 / 0.0512 |
| legacy_chain16 | 8100 | 4061 (replay 4061) | 1.995 | 13.6 | 0 | 0 | 0 | 0 | 16.65 | 0.876 | 115.5 | 0.33 / 0.17 / 0.33 | 0.0956 / 0.0968 |
| bf2_thr0.1 | 8100 | 4069 (replay 4069) | 1.991 | 3.5 | 0 | 0 | 0 | 0 | 24.04 | 1.265 | 78.3 | 0.07 / 0.19 / 0.29 | 0.1591 / 0.1623 |

Per-node cost α(N) = (pass over 1 + N positions ÷ one-token pass − 1) ÷ N, cache of 99 tokens, best of 4 round medians:

| N | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tree mask: pass ms | 55.7 | 60.6 | 88.0 | 98.2 | 89.3 | 120.2 | 198.4 | 310.8 | 646.3 |
| tree mask: α | -0.0158 | 0.0358 | 0.1385 | 0.0918 | 0.0362 | 0.0351 | 0.0392 | 0.0351 | 0.0407 |
| plain chain: α | -0.0619 | 0.0687 | 0.0896 | 0.0841 | 0.0412 | 0.0399 | 0.0386 | 0.0277 | 0.0348 |

One-token pass: 56.6 ms.

