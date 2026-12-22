# Worker w8 — faster single-stream CPU engine for the tiny models

Branch `main-io9rgj-w8`. Engine: `implementations/tiny_infer_fast.py`. Tests: `tests/test_tiny_infer_fast.py` (50 new, 72 in total, all pass). Benchmarks: `experiments/07_engine_benchmark.py` → `results/exp07_engine_benchmark.json`; `experiments/07b_kernel_variants.py` → `results/exp07b_kernel_variants.json`.

**Every timing below: cloud CPU child container (Xeon 2.1 GHz with AVX-512, 2 MB L2 per core, shared host), 1 thread, NOT target hardware.** Weights are randomly initialised (`escape_lm.Head` initialisation), vocabulary 8,192, context 128; the n-gram index is the real one (`escape_lm.build_index` on the first 80% of WikiText-103 train, 1.49 GB). Protocol of EXP-05: greedy, KV cache, 100 prompts of 16 test tokens, 112 new tokens each; "us per new token" = wall time / 11,200 and includes the prompt positions. Each cell is timed 5 times with the engines alternated; best and median are both given.

## 1. Result

"old" = `tiny_infer.py` as it was. "new" = `tiny_infer_fast.py`. "new + int8 screen" = the same with the full-vocabulary product screened by an int8 copy of the embedding (section 2, item 8); it applies only to modes that compute that product. All 100 sequences of every cell are token-for-token identical between old and new (last column).

| Model | Mode | old us/token | new us/token | old tok/s | new tok/s | speed-up |
|---|---|---|---|---|---|---|
| d=128, L=2 | full softmax | 273.2 | 125.3 (screened) | 3,660 | 7,984 | 2.18x |
| d=128, L=2 | shortlist m=64 | 60.5 | 40.1 | 16,528 | 24,924 | 1.51x |
| d=128, L=2 | two-level, head only | 68.8 | 38.5 | 14,528 | 25,967 | 1.79x |
| d=128, L=2 | two-level, tail at 25% | 118.8 | 64.0 (screened) | 8,420 | 15,625 | 1.86x |
| d=128, L=2 | two-level, tail at 50% | 198.5 | 96.8 (screened) | 5,037 | 10,328 | 2.05x |
| d=128, L=2 | two-level, tail at 100% | 296.0 | 150.2 (screened) | 3,379 | 6,658 | 1.97x |
| d=128, L=1 | full softmax | 204.4 | 85.9 (screened) | 4,893 | 11,645 | 2.38x |
| d=128, L=1 | shortlist m=64 | 36.3 | 16.4 | 27,582 | 60,985 | 2.21x |
| d=128, L=1 | two-level, head only | 29.7 | 16.1 | 33,648 | 62,168 | 1.85x |
| d=128, L=1 | two-level, tail at 25% | 81.8 | 34.4 (screened) | 12,226 | 29,042 | 2.38x |
| d=128, L=1 | two-level, tail at 50% | 145.4 | 53.9 (screened) | 6,876 | 18,549 | 2.70x |
| d=128, L=1 | two-level, tail at 100% | 240.0 | 99.4 (screened) | 4,167 | 10,064 | 2.42x |
| d=64, L=1 | full softmax | 80.1 | 32.7 (screened) | 12,487 | 30,561 | 2.45x |
| d=64, L=1 | shortlist m=64 | 14.5 | 6.2 | 68,999 | 161,246 | 2.34x |
| d=64, L=1 | two-level, head only | 13.8 | 6.2 | 72,224 | 160,978 | 2.23x |
| d=64, L=1 | two-level, tail at 25% | 49.0 | 17.1 (screened) | 20,398 | 58,623 | 2.87x |
| d=64, L=1 | two-level, tail at 50% | 70.2 | 23.9 (screened) | 14,248 | 41,868 | 2.94x |
| d=64, L=1 | two-level, tail at 100% | 124.5 | 42.5 (screened) | 8,031 | 23,546 | 2.93x |
| d=256, L=2 | full softmax | 651.0 | 367.1 (screened) | 1,536 | 2,724 | 1.77x |
| d=256, L=2 | shortlist m=64 | 340.0 | 301.5 | 2,941 | 3,316 | 1.13x |
| d=256, L=2 | two-level, head only | 344.4 | 275.3 | 2,903 | 3,632 | 1.25x |
| d=256, L=2 | two-level, tail at 25% | 426.2 | 301.2 (screened) | 2,346 | 3,320 | 1.42x |
| d=256, L=2 | two-level, tail at 50% | 532.4 | 331.0 (screened) | 1,878 | 3,022 | 1.61x |
| d=256, L=2 | two-level, tail at 100% | 670.8 | 402.6 (screened) | 1,491 | 2,484 | 1.67x |

Reading the table:

- **Shortlist and head-only decoding (no full-vocabulary product): 1.5–2.3× for the models whose weights fit in the L2 cache** (d=128 L=2: 60.5 → 40.1 us in this run, 68.6 → 33.8 us in the previous full run of the same code; d=64 L=1: 14.5 → 6.2 us, 161,000 tok/s). **d=256 L=2 gains only 1.13–1.25×**: its 6 MB of weights stream from the L3 cache at ~26 GB/s, which both engines hit.
- **Modes that need the full-vocabulary product: 1.8–2.9× with the int8 screen**, 1.2–1.5× without it.
- The host is shared and noisy: the same cell moved by up to ±20% between two full runs half an hour apart (table A gives best and median). Ratios are steadier than absolute values because old and new are timed in alternation. Do not quote a single number to more than two digits.
- Compared with the parent's figure for the reference engine (about 64 us per position, shortlist m=64, d=128 L=2): this container measured 60.5 us per new token (50.0 us per position in the teacher-forced profile), so the two containers agree.

## 2. What changed (all exact; in the order of the gain)

1. **No allocation per token.** The reference `step` allocates about 20 temporary arrays per layer. All work buffers are created once per sequence and written in place; the generation loop is a single loop with one call site of the step.
2. **Candidate scores without `np.dot`.** 64 BLAS calls on 128-element rows cost 4.4 us per token; a plain loop (reordered sum) costs 1.25 us (table D), most of it the cache misses on the embedding rows.
3. **Matrix products in column form on transposed weights**, accumulating into their destination (bias and residual included). The loop has no reduction, so LLVM vectorises it without any reordering and the result does not depend on vector width. This is not faster per multiply-add than BLAS (section 4) but removes the temporaries, the copies and the call overhead: 22.6 → 19.8 us for the four products × 2 layers at d=128.
4. **GELU with a polynomial erf** (degree 18 in x², evaluated in float64 inside a vectorised loop, error < 5·10⁻¹⁰ before rounding to float32, exactly ±1 beyond |x| ≥ 4): 3.5 → 0.8 us per position at d=128 L=2. It is the exact (erf) GELU, not the tanh approximation. Tested: within 6·10⁻⁷ of the float64 value for |x| ≤ 12 (that is the float32 rounding of `0.5·x·(1+erf)` itself; the reference engine has the same error). PyTorch's own float32 GELU is 1.1·10⁻⁶ from the float64 value near x = 3.4, so "1e-6 from PyTorch" holds for |x| ≤ 2 and is limited by PyTorch elsewhere.
5. **LayerNorm as three loops** (reordered sums): 1.5 → 0.2 us.
6. **Attention over the KV cache**: keys stored transposed ([heads, 32, T]) so the scores are a column-form product; softmax with a vectorised exp (Taylor degree 13 at x/128 then 7 squarings, in float64, relative error < 2·10⁻¹⁰); running maximum with 32 independent lanes (a plain running max compiles to a scalar chain); 6.6 → 4.0 us.
7. **Shortlist lookup through a bucket directory.** The keys are hashes, so their top 22 bits index a table of 4 M starting offsets per order (50 MB in total for the three orders, built in 1.3 s). `np.searchsorted` over 60 M keys is replaced by one table read and usually one key comparison; the three lookups are issued before any result is used so their cache misses overlap. 1.8–2.4 → 0.7–1.0 us per position including the filling of the 64 candidates. Same result as `np.searchsorted` by construction (tested against it, runs of equal keys and missing keys included).
8. **Full-vocabulary product screened by an int8 copy of the embedding (optional, `prepare_screen`).** E_w = s_w·Q_w + R_w with Q_w int8; by Cauchy–Schwarz |E_w·h − s_w(Q_w·h)| ≤ ‖R_w‖·‖h‖, and the float32 rounding of both sides is added to the constant (derivation in the docstring of `prepare_screen`). The 1 MB int8 product gives every logit an interval; only rows whose upper bound reaches the largest lower bound can be the argmax, and those rows (1.5–2.4 per token here) are evaluated exactly with the same expression as the float32 product, so the selected token is bit-for-bit the one the float32 product selects, ties included (tested). In isolation: 167.8 us (float32 product + argmax) → 63.8 us (int8 screen) at d=128; 334 → 120 us at d=256; 57.6 → 36.5 us at d=64. Inside the engine the gain is larger than the kernel difference because 4 MB no longer sweeps the layer weights out of L2.
9. **Tail of the two-level model.** (a) log-sum-exp with the vectorised float64 exp: 10 us for 8,192 logits instead of 8,192 scalar `exp` calls; the decision uses the float64 value when it is outside a proven rounding band of the float32 reference (1·10⁻³ + 10⁻⁶·magnitudes) and evaluates the reference formula itself inside the band, so it returns exactly what the reference formula returns (tested against the numba-compiled lines of `tiny_infer.py`, including inputs one float32 step away from a tie). (b) With the screen: the tail argmax is exact as in item 8; the log-sum-exp is computed on the screened logits and bracketed by ±epmax (the largest row bound); if the bracket decides, done, otherwise the float32 product is computed and (a) decides. Nothing is computed when the escape logit is below the best head score, as before.
10. **Weights packed into one 2 MiB-aligned block** (`pack`, default in `prepare`): numpy asks the kernel for transparent huge pages for such a block. Steps only, d=128 L=2, alternated in one process: 32.2 us separate arrays, 21.4 us packed (07b); in an earlier ad-hoc test over 5 processes the packed layout was faster in all 5 (28.5 against 32.8 us on average). d=64 L=1 (192 KB of weights): no difference (3.61 against 3.56 us).

The reference functions `step`, `generate`, `generate_escape`, `teacher_forced` are untouched except for one added branch in `generate_escape`: `tail_mode = 4 + q` evaluates the tail at the fixed fraction q/4 of the positions (the test hook used for the forced tail rates; modes 0–2 behave as before).

### Exactness, stated precisely

- Hidden states of old and new agree within 1·10⁻³ and the tokens are identical in every test (36 random models: d ∈ {64, 128, 256} × L ∈ {0, 1, 2, 4} × {no memory, input memory, input and output memory}; full softmax, shortlists of 4/16/64, the two-level model in all modes, a real-sized model with vocabulary 8,192, and PyTorch as in `tests/test_tiny_infer.py`) and in all 4,800 benchmark sequence comparisons (537,600 tokens; new and new + screen, each against old).
- The logits of old and new differ in the last bits (BLAS and the column loop round differently), so a token can differ only where two logits coincide to float32 precision. One such coincidence turned up while testing and is worth knowing about: two unrelated rows had logits 2.46110704 and 2.46110701 (difference 3·10⁻⁸, below float32 resolution at that magnitude; the sign of the difference even flips between the two engines' hidden states). A first version of the screen, which evaluated the surviving rows with a differently ordered sum, picked the other row there. The surviving rows are now evaluated with the same expression as the float32 product, which makes screened and unscreened outputs bit-identical; old against new remains "identical unless two logits tie numerically".
- Reordered sums (`reassoc`) are used only in LayerNorm, in the candidate and escape dot products and in three plain sums; everything else allows only fused multiply-add. No `fastmath=True` anywhere.

## 3. Timing breakdown before and after

Teacher-forced over 60 test windows of 128 tokens (average context 64), so the lookups see real contexts, each once. Stages are cumulative; because of the host noise a difference of two rows is good to about ±3 us at d=128 and ±20 us at d=256 (some differences even come out negative), which is why lookup and candidate scoring were also timed alone ("lookup_only", "lookup+scores_only": no transformer, constant hidden state).

### B. cumulative stages, teacher-forced on test text, us per position (best of 5; median in brackets)

| Configuration | Stage | old | new | new + int8 screen |
|---|---|---|---|---|
| d128_L2 | steps_only | 38.58 (40.52) | 23.84 (28.08) | — |
| d128_L2 | lookup_only | 2.03 (2.05) | 0.83 (0.87) | — |
| d128_L2 | lookup+scores_only | 6.43 (6.51) | 2.08 (2.09) | — |
| d128_L2 | steps+lookup | 40.56 (41.88) | 23.62 (25.41) | — |
| d128_L2 | steps+lookup+scores | 49.97 (57.09) | 30.67 (36.61) | — |
| d128_L2 | steps+full_product+argmax | 255.83 (284.58) | 224.47 (234.58) | 123.89 (139.55) |
| d128_L2 | steps+two_level_head | 67.32 (69.24) | 39.11 (39.75) | — |
| d128_L2 | steps+two_level_head+tail | 293.42 (298.32) | 255.90 (258.98) | 143.43 (148.65) |
| d128_L1 | steps_only | 17.22 (17.93) | 10.19 (10.47) | — |
| d128_L1 | lookup_only | 1.81 (1.84) | 0.71 (0.75) | — |
| d128_L1 | lookup+scores_only | 6.16 (6.39) | 2.07 (2.08) | — |
| d128_L1 | steps+lookup | 22.74 (26.41) | 12.99 (15.02) | — |
| d128_L1 | steps+lookup+scores | 29.22 (29.53) | 14.52 (14.74) | — |
| d128_L1 | steps+full_product+argmax | 209.09 (221.42) | 181.70 (189.60) | 72.63 (73.37) |
| d128_L1 | steps+two_level_head | 28.04 (28.62) | 14.58 (14.84) | — |
| d128_L1 | steps+two_level_head+tail | 262.55 (295.50) | 185.36 (216.03) | 91.43 (114.53) |
| d64_L1 | steps_only | 7.95 (8.41) | 4.32 (4.98) | — |
| d64_L1 | lookup_only | 1.84 (1.90) | 0.73 (0.79) | — |
| d64_L1 | lookup+scores_only | 6.58 (6.72) | 1.72 (1.78) | — |
| d64_L1 | steps+lookup | 11.58 (11.62) | 6.15 (6.20) | — |
| d64_L1 | steps+lookup+scores | 16.48 (16.61) | 7.10 (7.13) | — |
| d64_L1 | steps+full_product+argmax | 97.67 (100.59) | 58.98 (69.71) | 30.60 (34.32) |
| d64_L1 | steps+two_level_head | 13.48 (14.16) | 5.87 (6.14) | — |
| d64_L1 | steps+two_level_head+tail | 142.24 (160.11) | 80.15 (102.33) | 42.16 (50.92) |
| d256_L2 | steps_only | 266.72 (299.28) | 251.69 (260.62) | — |
| d256_L2 | lookup_only | 2.25 (2.40) | 0.85 (0.93) | — |
| d256_L2 | lookup+scores_only | 8.29 (8.65) | 3.61 (3.69) | — |
| d256_L2 | steps+lookup | 260.19 (297.37) | 230.39 (263.42) | — |
| d256_L2 | steps+lookup+scores | 302.78 (315.43) | 270.88 (292.66) | — |
| d256_L2 | steps+full_product+argmax | 581.39 (637.39) | 537.67 (570.06) | 330.86 (372.83) |
| d256_L2 | steps+two_level_head | 279.40 (300.90) | 238.29 (268.93) | — |
| d256_L2 | steps+two_level_head+tail | 660.51 (689.05) | 569.39 (615.01) | 383.91 (407.27) |
| d128_L2_min18 | steps_only | 38.51 (38.61) | 22.42 (22.72) | — |
| d128_L2_min18 | lookup_only | 2.40 (2.49) | 0.95 (0.99) | — |
| d128_L2_min18 | lookup+scores_only | 7.70 (7.79) | 2.54 (2.59) | — |
| d128_L2_min18 | steps+lookup | 43.72 (44.00) | 24.50 (24.68) | — |
| d128_L2_min18 | steps+lookup+scores | 52.03 (52.56) | 28.88 (29.69) | — |
| d128_L2_min18 | steps+full_product+argmax | 248.20 (270.04) | 208.57 (229.53) | 131.90 (139.82) |

### C. isolated kernels of one transformer step, us per position (best of 5; median in brackets)

| Configuration | Kernel | old | new |
|---|---|---|---|
| d128_L2 | matrix_products | 22.60 (22.63) | 19.75 (20.25) |
| d128_L2 | layernorms | 1.47 (1.47) | 0.20 (0.20) |
| d128_L2 | gelu | 3.47 (4.06) | 0.80 (1.02) |
| d128_L2 | attention_over_cache | 6.63 (6.88) | 3.96 (5.29) |
| d128_L1 | matrix_products | 9.57 (9.65) | 7.00 (7.02) |
| d128_L1 | layernorms | 0.81 (0.81) | 0.12 (0.13) |
| d128_L1 | gelu | 1.58 (1.58) | 0.39 (0.39) |
| d128_L1 | attention_over_cache | 3.35 (3.35) | 1.98 (1.99) |
| d64_L1 | matrix_products | 2.59 (2.65) | 1.99 (2.03) |
| d64_L1 | layernorms | 0.46 (0.47) | 0.08 (0.08) |
| d64_L1 | gelu | 0.80 (0.81) | 0.19 (0.20) |
| d64_L1 | attention_over_cache | 1.74 (2.33) | 0.92 (1.23) |
| d256_L2 | matrix_products | 218.99 (236.93) | 206.21 (216.36) |
| d256_L2 | layernorms | 2.72 (2.87) | 0.46 (0.49) |
| d256_L2 | gelu | 6.35 (6.50) | 1.50 (1.69) |
| d256_L2 | attention_over_cache | 13.21 (15.09) | 7.95 (8.85) |
| d128_L2_min18 | matrix_products | 22.42 (23.32) | 16.69 (17.72) |
| d128_L2_min18 | layernorms | 1.52 (1.75) | 0.21 (0.26) |
| d128_L2_min18 | gelu | 3.16 (3.17) | 0.74 (0.77) |
| d128_L2_min18 | attention_over_cache | 6.65 (6.67) | 3.94 (3.97) |


"Before" in one line for d=128 L=2, shortlist mode: about 45–50 us per position = 22.6 matrix products + 6.6 attention + 3.5 GELU + 1.5 LayerNorm + ~4 allocations and copies in the step + 2.0 lookup + 4.4 candidate scores + the rest. "After": about 26–31 us = 19.8 + 4.0 + 0.8 + 0.2 + ~0 + 0.8 + 1.25.

## 4. What did not help (measured; `results/exp07b_kernel_variants.json` unless marked ad hoc)

- **A faster matrix-vector kernel does not exist on this machine for these shapes.** Multiply-adds per ns, best of 5, weights cycled as in a decoding step:

| Matrices | column, 8 per pass (engine) | column, 16 per pass | row form, 4 rows, reordered | row form, 1 row, reordered | numba `np.dot` (BLAS) |
|---|---|---|---|---|---|
| 384×128 ×2 (384 KB) | 17.0 | 17.5 | 19.2 | 15.2 | 17.3 |
| 128×128 ×2 (128 KB) | 15.3 | 15.7 | 20.1 | 17.4 | 15.2 |
| 512×128 ×2 (512 KB) | 20.6 | 21.5 | 14.8 | 12.3 | 14.2 |
| 128×512 ×2 (512 KB) | 15.3 | 15.8 | 16.7 | 14.1 | 17.7 |
| 192×64 (48 KB) | 22.1 | 24.8 | 16.2 | 14.1 | 11.6 |
| 256×64 (64 KB) | 16.9 | 18.4 | 17.4 | 14.7 | 13.8 |
| 64×256 (64 KB) | 17.0 | 16.9 | 16.4 | 12.6 | 13.9 |
| 768×256 ×2 (1.5 MB) | 20.3 | 21.0 | 16.0 | 13.9 | 16.8 |
| 1024×256 ×2 (2 MB) | 15.1 | 13.9 | 13.3 | 11.4 | 13.5 |
| 256×1024 ×2 (2 MB) | 16.4 | 16.6 | 18.1 | 13.6 | 19.1 |
| 8192×128 (4 MB) | 7.8 | 7.7 | 6.8 | 6.8 | 6.6 |

  Everything that fits in L2 runs at 15–25 multiply-adds per ns whatever the kernel (two 256-bit fused multiply-adds per cycle at 2.1 GHz would be 33); the spread between columns is within the run-to-run noise (an earlier run of the same script had the row form ahead on other rows). Matrices of 4 MB and more run at 6–8 per ns: memory-bound. So the matrix arithmetic was already near what one thread of this CPU delivers, and the gain of the new engine is in everything around it.
- **512-bit vectors** (numba started with `-prefer-256-bit` removed; ad hoc, two alternations): +20–30% on some shapes, −15–30% on others, no consistent gain. Not used. The laptop has no AVX-512 anyway.
- **Wider passes in the attention kernels** (8 cache rows per pass instead of 4; ad hoc): scores 105 → 121 ns, weighted value sum 159 → 190 ns per head at 64 cached positions. Reverted.
- **`fastmath` flags for the running maximum**: the loop stayed scalar (1.4 ns per element); the 32-lane form is what vectorised it (argmax of 8,192 logits: 3.8 us).
- **Larger bucket directory**: 2¹⁶ 1.25 us, 2²⁰ 1.03, 2²² 0.92, 2²⁴ 0.87, 2²⁶ 0.94 us per position (`np.searchsorted` 2.34). 2²² (50 MB) is the default; beyond it nothing is gained. Copying the whole index into a huge-page block: 1.01 against 0.92 us, no gain. The reference lookup is cheaper here than the parent estimated because this host has a 260 MB L3 that holds the upper levels of the binary search; on the laptop (8 MB L3) the reference lookup should cost more and the directory should gain more — untested.
- **int16 instead of int8 for the screen**: 82 against 64 us at d=128, 178 against 120 us at d=256, equal at d=64. It is kept as an option (`prepare_screen(emb, bits=16)`) because its bound is ~256× tighter (see caveat 2 in section 6).
- **An open-addressing hash table for the lookup** and **interleaving successor ids with their log-shares** were not tried: the lookup is 3–12% of the remaining time.

## 5. Remaining cost of the fast engine

Shortlist mode (m = 64), us per position, best of 5. "matrix products", "attention", "GELU + LayerNorm" are the isolated kernels of table C; "rest of the step" is the measured step minus those three (embedding read, cache writes, loop overhead, and cache effects the isolated kernels do not see; noise makes it slightly negative at d=128 L=2).

### D. remaining cost of the fast engine, shortlist mode (m = 64), us per position (best of 5)

| Configuration | total (steps+lookup+scores) | matrix products | attention over cache | GELU + LayerNorm | rest of the step | lookup | candidate scores | fractions: matrix / lookups / everything else |
|---|---|---|---|---|---|---|---|---|
| d128_L2 | 25.9 (measured together: 30.7) | 19.7 | 4.0 | 1.0 | -0.9 | 0.83 | 1.25 | 76% / 3% / 21% |
| d128_L1 | 12.3 (measured together: 14.5) | 7.0 | 2.0 | 0.5 | 0.7 | 0.71 | 1.37 | 57% / 6% / 37% |
| d64_L1 | 6.0 (measured together: 7.1) | 2.0 | 0.9 | 0.3 | 1.2 | 0.73 | 0.99 | 33% / 12% / 55% |
| d256_L2 | 255.3 (measured together: 270.9) | 206.2 | 8.0 | 2.0 | 35.6 | 0.85 | 2.76 | 81% / 0% / 19% |
| d128_L2_min18 | 25.0 (measured together: 28.9) | 16.7 | 3.9 | 1.0 | 0.8 | 0.95 | 1.59 | 67% / 4% / 29% |


- **d=128, L=2: about 76% matrix arithmetic, 3% lookups, 21% everything else** (attention over the cache 15%, candidate scores 5%, GELU and LayerNorm 4%).
- **d=128, L=1: 57% / 6% / 37%. d=64, L=1: 33% / 12% / 55%** (at this size the 64 embedding-row reads and the attention are as large as the matrix products). **d=256, L=2: 81% / <1% / 19%**, and the matrix arithmetic there is memory-bound (6 MB of weights per token from L3).
- With the full-vocabulary product, that product dominates: at d=128 L=2 the screened product adds ~100 us per position to a ~24 us step (the kernel alone is 64 us; the rest is the layer weights being reloaded after 1 MB of int8 plus the 0.5 MB of work arrays went through L2), and the unscreened one adds ~200 us.
- The tail of the two-level model costs about 105–120 us per evaluation with the screen (d=128 L=2: 143 us for step + head + tail against 24–30 without tail) and about 225 us without it; the reference engine pays about 245 us.

## 6. Caveats

1. **Random weights.** Speed does not depend on the values for the step, the lookups and the head. It does for the screen: with these weights 1.5–2.4 rows per token survive the int8 bound, and the bound is 0.09–0.19 of the logit standard deviation (ad hoc: epmax 0.029 nats against a logit standard deviation of 0.226 at d=128 L=2; 0.014 against 0.160 at d=64 L=1; 0.059 against 0.320 at d=256 L=2). A trained embedding with a few very large entries per row would loosen it.
2. **The forced-tail hook does not exercise the screened tail's fallback.** With random weights the escape logit is below the best head score at the forced positions, so the path pays the int8 product, the exact argmax and the log-sum-exp but stops before the bracket test (the "needed the float32 product" counter in the results file reads 0 for that reason, not because the bracket always decides). On a trained model a tail evaluation whose margin |e − best head − log S| is below epmax + 10⁻³ pays the float32 product on top (~200 us at d=128 L=2). How often that happens is unknown until measured on a checkpoint; if it is frequent, `bits=16` shrinks epmax ~256× for +18 us per tail at d=128. The correctness of the fallback is covered by `test_tail_screened_equals_unscreened` (near ties inside both bands).
3. **To get real numbers for a trained model:** `python experiments/07_engine_benchmark.py "<machine>" ckpt=NAME` (two-level checkpoint of 04g, or a plain LM of 04e) adds the real tail-on-demand mode and reports the fallback fraction; it writes `results/exp07_engine_benchmark_NAME.json`. That path was run end to end with untrained checkpoints of the right format only.
4. **This CPU is not the laptop.** The cloud core has 2 MB of L2 and a 260 MB L3; the i5-10300H has 256 KB of L2 and 8 MB of L3. On the laptop the 1.5 MB of weights of d=128 L=2 will come from L3, as d=256 does here, so the matrix arithmetic may be memory-bound there and the speed-up of the engine smaller (as for d=256 here: 1.13–1.25×). Conversely the screen (1 MB instead of 4 MB) and the lookup directory should matter more. None of this is measured.
5. **Memory added by the fast engine:** a transposed copy of the embedding (4 MB) and of the layer weights, the directory (50 MB), the screen (1.1 MB at d=128, 2.2 MB at d=256), and the packed block (a second copy of all small arrays; the hashed memory tables are not copied).
6. **Noise.** Shared host; medians are 2–20% above the bests; two full runs of the same engine code half an hour apart differ by up to ±20% per cell (d=128 L=2 shortlist: 33.8 and 40.1 us; old 68.6 and 60.5 us). The first full run is in git history (commit "EXP-07 first full run"), the file in the tree is the last one.

## 7. Ideas not tried

- A screen for the transformer weights is not possible without changing the hidden states; for d=256 the only exact lever left is memory traffic (e.g. processing two tokens of two streams per weight pass, which is batching, not single-stream).
- Exact skipping of the tail product needs an upper bound on the largest tail logit that does not touch every row; no such bound was found that is tight enough (Cauchy–Schwarz on row norms is far too loose).
- KV cache and work buffers inside the packed block; a 4-bit first-stage screen; AVX-512 VNNI integer kernels (not expressible in numba).

## Appendix: full tables of `results/exp07_engine_benchmark.json`

### A. microseconds per new token (best of 5; median in brackets) and tokens/s (from the best)

| Configuration | Mode | old us | new us | new + int8 screen us | old tok/s | new tok/s | screened tok/s | speed-up (best of new variants) | identical sequences |
|---|---|---|---|---|---|---|---|---|---|
| d128_L2 | full_softmax | 273.2 (285.7) | 222.6 (231.9) | 125.3 (148.1) | 3,660 | 4,493 | 7,984 | 2.18x | 100/100, 100/100 |
| d128_L2 | shortlist_64 | 60.5 (71.5) | 40.1 (43.7) | — | 16,528 | 24,924 | — | 1.51x | 100/100 |
| d128_L2 | two_level_head_only | 68.8 (69.9) | 38.5 (44.0) | — | 14,528 | 25,967 | — | 1.79x | 100/100 |
| d128_L2 | two_level_tail_0pct | 59.7 (67.9) | 35.7 (40.2) | — | 16,760 | 28,049 | — | 1.67x | 100/100 |
| d128_L2 | two_level_tail_25pct | 118.8 (125.0) | 90.2 (92.1) | 64.0 (68.5) | 8,420 | 11,092 | 15,625 | 1.86x | 100/100, 100/100 |
| d128_L2 | two_level_tail_50pct | 198.5 (203.1) | 137.0 (150.6) | 96.8 (111.9) | 5,037 | 7,299 | 10,328 | 2.05x | 100/100, 100/100 |
| d128_L2 | two_level_tail_100pct | 296.0 (305.2) | 230.7 (246.0) | 150.2 (164.5) | 3,379 | 4,334 | 6,658 | 1.97x | 100/100, 100/100 |
| d128_L1 | full_softmax | 204.4 (227.4) | 168.7 (194.8) | 85.9 (94.6) | 4,893 | 5,929 | 11,645 | 2.38x | 100/100, 100/100 |
| d128_L1 | shortlist_64 | 36.3 (36.7) | 16.4 (18.9) | — | 27,582 | 60,985 | — | 2.21x | 100/100 |
| d128_L1 | two_level_head_only | 29.7 (30.5) | 16.1 (17.3) | — | 33,648 | 62,168 | — | 1.85x | 100/100 |
| d128_L1 | two_level_tail_0pct | 28.5 (29.3) | 15.5 (15.8) | — | 35,084 | 64,553 | — | 1.84x | 100/100 |
| d128_L1 | two_level_tail_25pct | 81.8 (86.0) | 59.6 (62.7) | 34.4 (36.7) | 12,226 | 16,781 | 29,042 | 2.38x | 100/100, 100/100 |
| d128_L1 | two_level_tail_50pct | 145.4 (158.4) | 105.7 (119.5) | 53.9 (62.5) | 6,876 | 9,458 | 18,549 | 2.70x | 100/100, 100/100 |
| d128_L1 | two_level_tail_100pct | 240.0 (252.5) | 171.1 (211.1) | 99.4 (114.5) | 4,167 | 5,845 | 10,064 | 2.42x | 100/100, 100/100 |
| d64_L1 | full_softmax | 80.1 (86.4) | 60.3 (62.7) | 32.7 (35.1) | 12,487 | 16,591 | 30,561 | 2.45x | 100/100, 100/100 |
| d64_L1 | shortlist_64 | 14.5 (15.0) | 6.2 (6.4) | — | 68,999 | 161,246 | — | 2.34x | 100/100 |
| d64_L1 | two_level_head_only | 13.8 (16.8) | 6.2 (7.2) | — | 72,224 | 160,978 | — | 2.23x | 100/100 |
| d64_L1 | two_level_tail_0pct | 13.2 (13.6) | 5.9 (6.2) | — | 75,905 | 169,856 | — | 2.24x | 100/100 |
| d64_L1 | two_level_tail_25pct | 49.0 (54.8) | 29.2 (33.4) | 17.1 (20.4) | 20,398 | 34,263 | 58,623 | 2.87x | 100/100, 100/100 |
| d64_L1 | two_level_tail_50pct | 70.2 (78.2) | 42.8 (47.6) | 23.9 (30.1) | 14,248 | 23,386 | 41,868 | 2.94x | 100/100, 100/100 |
| d64_L1 | two_level_tail_100pct | 124.5 (133.9) | 82.0 (94.0) | 42.5 (55.6) | 8,031 | 12,190 | 23,546 | 2.93x | 100/100, 100/100 |
| d256_L2 | full_softmax | 651.0 (677.8) | 557.1 (576.2) | 367.1 (399.4) | 1,536 | 1,795 | 2,724 | 1.77x | 100/100, 100/100 |
| d256_L2 | shortlist_64 | 340.0 (355.7) | 301.5 (313.4) | — | 2,941 | 3,316 | — | 1.13x | 100/100 |
| d256_L2 | two_level_head_only | 344.4 (351.6) | 275.3 (303.1) | — | 2,903 | 3,632 | — | 1.25x | 100/100 |
| d256_L2 | two_level_tail_0pct | 316.4 (336.8) | 273.1 (299.9) | — | 3,160 | 3,661 | — | 1.16x | 100/100 |
| d256_L2 | two_level_tail_25pct | 426.2 (445.7) | 379.1 (392.0) | 301.2 (322.7) | 2,346 | 2,638 | 3,320 | 1.42x | 100/100, 100/100 |
| d256_L2 | two_level_tail_50pct | 532.4 (543.0) | 453.8 (465.9) | 331.0 (363.1) | 1,878 | 2,204 | 3,022 | 1.61x | 100/100, 100/100 |
| d256_L2 | two_level_tail_100pct | 670.8 (727.1) | 586.0 (631.9) | 402.6 (415.6) | 1,491 | 1,706 | 2,484 | 1.67x | 100/100, 100/100 |
| d128_L2_min18 | full_softmax | 235.0 (268.8) | 225.8 (240.1) | 133.5 (137.1) | 4,255 | 4,428 | 7,493 | 1.76x | 100/100, 100/100 |
| d128_L2_min18 | shortlist_64 | 64.6 (75.2) | 42.3 (44.2) | — | 15,469 | 23,637 | — | 1.53x | 100/100 |
| d128_L2_min18 | two_level_head_only | 58.7 (69.7) | 34.1 (44.7) | — | 17,047 | 29,331 | — | 1.72x | 100/100 |

### E. screened tail statistics (random weights)

| Configuration | Mode | tails per new token | screened tails that still needed the float32 product | exact rows per screened tail | decisions resolved by the float32 reference formula |
|---|---|---|---|---|---|
| d128_L2 | two_level_tail_25pct | 0.250 | 0.0000 | 1.63 | 0 |
| d128_L2 | two_level_tail_50pct | 0.500 | 0.0000 | 1.61 | 0 |
| d128_L2 | two_level_tail_100pct | 1.000 | 0.0000 | 1.63 | 0 |
| d128_L1 | two_level_tail_25pct | 0.250 | 0.0000 | 1.81 | 0 |
| d128_L1 | two_level_tail_50pct | 0.500 | 0.0000 | 1.79 | 0 |
| d128_L1 | two_level_tail_100pct | 1.000 | 0.0000 | 1.78 | 0 |
| d64_L1 | two_level_tail_25pct | 0.250 | 0.0000 | 1.46 | 0 |
| d64_L1 | two_level_tail_50pct | 0.500 | 0.0000 | 1.46 | 0 |
| d64_L1 | two_level_tail_100pct | 1.000 | 0.0000 | 1.47 | 0 |
| d256_L2 | two_level_tail_25pct | 0.250 | 0.0000 | 2.38 | 0 |
| d256_L2 | two_level_tail_50pct | 0.500 | 0.0000 | 2.36 | 0 |
| d256_L2 | two_level_tail_100pct | 1.000 | 0.0000 | 2.36 | 0 |
