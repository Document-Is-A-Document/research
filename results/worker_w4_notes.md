# Worker w4 notes — index-size scaling of the two-level shortlist model

Branch `main-io9rgj-w4`. Every timing below is **cloud CPU child container, not target hardware** (4 vCPU, 15 GB, no GPU). Bits/token, accuracies and fractions are hardware-independent.

## Setup check

- `bash experiments/setup_cloud.sh`: finished in about 5 minutes, 21 tests passed.
- `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69fc7c…` (matches). Train split = 134,705,784 tokens (matches). My numbers are directly comparable with the parent's.
- Cross-check: my Kneser–Ney numbers at index_frac = 0.8 are 5.72273 (order 4) and 5.60582 (order 5), identical to the parent's `results/exp04g_count_baseline.json`.

## Commands

Training runs, one at a time, through `experiments/w4_queue.sh` (new; a plain loop over the command in the task):

```
bash experiments/w4_queue.sh 3 w4_idx_0p1:0.1:0:64 w4_idx_0p4:0.4:0:64 w4_idx_0p025:0.025:0:64 w4_idx_0p2:0.2:0:64 w4_idx_0p05:0.05:0:64
bash experiments/w4_queue.sh 3 w4_idx_0p8_seed1:0.8:1:64 w4_idx_0p8_seed2:0.8:2:64
bash experiments/w4_queue.sh 3 w4_idx_0p8_m128:0.8:0:128
# each job runs:
OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3 MKL_NUM_THREADS=3 .venv/bin/python experiments/04g_escape_softmax.py NAME d=128 L=2 m=M prior=1 tokens=2e7 seed=S index_frac=F grad_from=0.8 machine="cloud CPU child container, not target hardware"
```

Count baselines and fit:

```
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/04i_count_baselines.py     # -> results/w4_count_baselines.json
.venv/bin/python experiments/04j_index_scaling_fit.py                                         # -> results/w4_index_scaling.json
```

**Deviation from the task text, on purpose:** training ran with 3 threads, not 4. The parent's reference run (`exp04g_esc64_prior.json`) records `threads: 3`, so 3 keeps my runs like-for-like with it, and it left one core for the count baselines, which ran during the first training run after its index was built (peak memory stayed under 9 GB, nothing was killed). No shared code was changed. New files only: `experiments/04i_count_baselines.py`, `experiments/04j_index_scaling_fit.py`, `experiments/w4_queue.sh`, `results/exp04g_w4_*.json`, `results/w4_count_baselines.json`, `results/w4_index_scaling.json`, this file.

## Wall-clock per run (cloud CPU child container, not target hardware)

| Run | index_frac | seed | m | wall seconds (whole job) | training seconds | index build |
|---|---|---|---|---|---|---|
| w4_idx_0p1 | 0.1 | 0 | 64 | 2,322 | 2,254 | 15 s, 0.28 GB |
| w4_idx_0p4 | 0.4 | 0 | 64 | 2,281 | 2,176 | 55 s, 0.86 GB |
| w4_idx_0p025 | 0.025 | 0 | 64 | 2,181 | 2,129 | 3 s, 0.08 GB |
| w4_idx_0p2 | 0.2 | 0 | 64 | 2,296 | 2,211 | 28 s, 0.49 GB |
| w4_idx_0p05 | 0.05 | 0 | 64 | 2,345 | 2,286 | 7 s, 0.15 GB |
| w4_idx_0p8_seed1 | 0.8 | 1 | 64 | 2,540 | 2,377 | 107 s, 1.49 GB |
| w4_idx_0p8_seed2 | 0.8 | 2 | 64 | 2,181 | 2,031 | 105 s, 1.49 GB |
| w4_idx_0p8_m128 | 0.8 | 0 | 128 | 2,801 | 2,584 | 107 s, 1.49 GB |

Count baselines: 12 models, 447 s of build time in total on one thread (largest: order 5 on 107.8 M tokens, 139 s, 4.3 GB of tables).

## Main table (WikiText-103 test, 321,472 positions scored by the two-level model; 321,514 by the count models)

Fixed: d = 128, L = 2, m = 64, prior = 1, seed = 0, 20 M gradient tokens drawn from the last 20% of the corpus (26.9 M tokens available). Only the index changes. The F = 0.8 row is the parent's run, not mine.

| F | index tokens | index bytes | two-level bits/token | top-1 (exact greedy) | true token in shortlist | mean P(escape) | exact greedy needs the tail | KN order 4 | KN order 5 | two-level − KN4 | two-level − KN5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.025 | 3,367,644 | 0.08 GB | 6.151 | 27.70% | 66.45% | 0.331 | 56.5% | 7.165 | 7.150 | −1.014 | −0.999 |
| 0.05 | 6,735,289 | 0.15 GB | 6.031 | 28.88% | 68.73% | 0.305 | 52.2% | 6.817 | 6.796 | −0.787 | −0.765 |
| 0.1 | 13,470,578 | 0.28 GB | 5.921 | 29.98% | 70.62% | 0.285 | 48.6% | 6.537 | 6.508 | −0.616 | −0.586 |
| 0.2 | 26,941,156 | 0.49 GB | 5.777 | 31.37% | 72.69% | 0.265 | 44.8% | 6.254 | 6.204 | −0.476 | −0.426 |
| 0.4 | 53,882,313 | 0.86 GB | 5.641 | 32.61% | 74.46% | 0.247 | 41.4% | 5.994 | 5.925 | −0.353 | −0.283 |
| 0.8 (parent) | 107,764,627 | 1.49 GB | 5.477 | 34.25% | 76.49% | 0.229 | 37.9% | 5.723 | 5.606 | −0.246 | −0.129 |

Other measured columns are in `results/w4_index_scaling.json` (validation bits, head-only top-1, learned prior scale a, which rises steadily from 0.71 at F = 0.025 to 0.94 at F = 0.8: the model trusts the counts more as the index grows).

## Replicates and m = 128 at index_frac = 0.8 (107,764,627 index tokens; KN4 5.723, KN5 5.606)

| Run | seed | m | test bits/token | valid bits/token | top-1 (exact greedy) | true token in shortlist | mean P(escape) | exact greedy needs the tail | − KN4 | − KN5 |
|---|---|---|---|---|---|---|---|---|---|---|
| esc64_prior (parent) | 0 | 64 | 5.477 | 5.476 | 34.25% | 76.49% | 0.229 | 37.9% | -0.246 | -0.129 |
| w4_idx_0p8_seed1 | 1 | 64 | 5.482 | 5.479 | 34.21% | 76.49% | 0.236 | 39.0% | -0.240 | -0.123 |
| w4_idx_0p8_seed2 | 2 | 64 | 5.483 | 5.484 | 34.20% | 76.49% | 0.232 | 38.6% | -0.239 | -0.123 |
| w4_idx_0p8_m128 | 0 | 128 | 5.434 | 5.435 | 34.40% | 81.81% | 0.176 | 31.3% | -0.289 | -0.172 |

**Run-to-run noise:** 3 seeds at m = 64 give 5.4766, 5.4823, 5.4832 bits/token: range 0.0066, sample standard deviation 0.0036. The seed changes the network initialisation and the batch order; the index and the data are identical. The seed-0 value is the parent's run in its own container; seeds 1 and 2 are mine. The other columns move by at most about one point across seeds (table).

**m = 128 against m = 64 (same seed 0, same index):** 5.434 against 5.477 bits/token (-0.043); true token in shortlist 81.8% against 76.5%; exact greedy needs the tail on 31.3% against 37.9% of positions; top-1 34.40% against 34.25%.

## Fits: bits/token = intercept + slope · log10(index tokens)

Least-squares line through the six seed-0 points (3.4 M to 107.8 M tokens, 1.5 decades).

| Model | slope, bits per decade | rms residual | residuals, smallest index first | slope between neighbouring points |
|---|---|---|---|---|
| Two-level, m = 64 | **−0.444** | 0.015 | −0.017, −0.003, +0.022, +0.011, +0.009, −0.022 | −0.40, −0.36, −0.48, −0.45, −0.55 |
| Kneser–Ney order 4 | **−0.946** | 0.023 | +0.038, −0.025, −0.020, −0.019, +0.006, +0.019 | −1.15, −0.93, −0.94, −0.86, −0.90 |
| Kneser–Ney order 5 | **−1.010** | 0.017 | +0.025, −0.025, −0.009, −0.009, +0.016, +0.001 | −1.18, −0.96, −1.01, −0.93, −1.06 |

Same fit on the upper decade only (F ≥ 0.1, four points): two-level −0.488 (rms 0.007), order 4 −0.898 (rms 0.005), order 5 −0.992 (rms 0.008).

**Plain answer: the two-level model's slope is flatter than the count tier's — about half.** Each tenfold increase of the index buys the two-level model 0.44–0.49 bit/token and buys the count tier 0.90–1.01. The difference (≈0.5 bit/decade) is far larger than the fit residuals (≤ 0.04) and than the seed-to-seed spread measured at F = 0.8 (standard deviation 0.004 bit over 3 seeds).

Two details of the shape:
- The two-level curve is not quite straight: its residuals are negative at both ends and positive in the middle, and the neighbour slopes steepen from about −0.38 at the small end to −0.55 for the last doubling. So the slope at the large end is somewhat steeper than the whole-range fit says, but still well short of the count tier's −0.9 to −1.06 over the same doubling.
- The count tier bends the other way at the small end (−1.15 for the first doubling, then −0.86 to −1.06).

## Extrapolation to 3.9 bits/token (EXTRAPOLATION, not a measurement)

Extending each straight line far outside the measured range (the largest index measured is 1.08 × 10⁸ tokens):

| Model | fit on all six points | fit on F ≥ 0.1 |
|---|---|---|
| Two-level, m = 64, this core | 4.3 × 10¹¹ index tokens | 1.9 × 10¹¹ |
| Kneser–Ney order 4 | 8.7 × 10⁹ | 1.2 × 10¹⁰ |
| Kneser–Ney order 5 | 5.3 × 10⁹ | 5.8 × 10⁹ |

For the two-level model that is 1,700 to 4,000 times the largest index measured, i.e. 3.2 to 3.6 decades beyond 1.5 decades of data. At the 13.8 bytes per index token measured at F = 0.8 it would be 2.6 to 5.9 TB of index (an upper figure: bytes per token fell from 25.2 to 13.8 over the sweep). **Read as: with this core, this training budget and m = 64, growing the index alone does not get the tiny model to 3.9 bits/token at any practical size.** WikiText-103 itself is 1.35 × 10⁸ tokens, so none of these sizes can be tested on this corpus.

## What the numbers mean

1. **The two-level model's advantage over plain counts shrinks as the index grows**: −1.00 bit against order 5 at 3.4 M index tokens, −0.59 at 13.5 M, −0.13 at 107.8 M. The gap closes by about 0.17 bit per doubling. The fitted lines cross at 1.7 × 10⁸ to 2.0 × 10⁸ tokens for order 5 and 2.8 × 10⁸ to 4.1 × 10⁸ for order 4 (EXTRAPOLATION, but only 0.2 to 0.6 decade past the data). Past that point, if the lines held, a count table alone would be better than this two-level model. This is a negative result for "the tiny core plus a bigger index reaches useful quality": the index is doing the scaling, and the two-level model converts index growth into bits only half as efficiently as Kneser–Ney smoothing does.
2. **Where the two-level model is strong is the small-index end.** With a 3.4 M-token index (85 MB) it reaches 6.15 bits/token, a full bit better than counts on the same data, and the 0.4 M-parameter core is carrying most of the prediction there.
3. **Cause of the flat slope: one hypothesis tested.** The obvious candidate is that the shortlist's coverage grows slowly. The true token is in the 64-candidate shortlist 66.5% of the time at 3.4 M tokens and 76.5% at 107.8 M, about +2 points per doubling; mean P(escape) falls only from 0.33 to 0.23. Every token outside the shortlist is priced by the tiny core's softmax over the remaining ~8,100 tokens, which does not improve with the index. Kneser–Ney, by contrast, puts smoothed count mass on every token, uses order 5, and discounts; the two-level model sees raw order-4 successor shares for 64 candidates only. **The m = 128 run tests this and mostly speaks against it:** doubling the shortlist at F = 0.8 raised coverage by 5.3 points (76.5% to 81.8%) but improved the loss by only 0.043 bit (5.477 to 5.434; that is about 12 seed standard deviations, so real, but small). Across the index sweep a 10-point rise in coverage came with 0.67 bit. So shortlist coverage explains only a small part of what a larger index buys, and a wider shortlist will not repair the slope; the tokens added by going from 64 to 128 candidates are low-share ones the model could already price through the escape path at little extra cost. What limits the slope is therefore more likely how well the head ranks and weights the candidates (raw order-4 shares plus a 0.4 M-parameter core, against smoothed order-5 counts), which these runs do not isolate.
4. **Speed side-effect:** the fraction of positions where exact greedy decoding needs the full tail product falls from 56.5% to 37.9% across the sweep (−0.124 per decade), so a larger index makes exact decoding cheaper as well as better. Not timed here.
5. **Limits of this evidence:** one seed per index size (the 3 seeds at F = 0.8 span 0.007 bit with standard deviation 0.0036; if every point has that noise, the difference between two neighbouring rows is resolved, and the slope over a single doubling carries a standard error of about 0.017 bit/decade); one core size; 20 M gradient tokens (0.74 pass over the 26.9 M available), so the core is under-trained and a better-trained or larger core could change both the level and the slope; one corpus, and the index always comes from the start of the corpus while gradient data comes from the end. The comparison across F is clean (same seed, same gradient data, same code); the comparison with a 135 M-parameter model's 3.9 bits/token is only a target line.

## Failures and oddities

- No script crashed and every reported run completed its full 20 M tokens with return code 0. One interruption: the container was restarted at about 02:40 UTC, which killed the m = 128 job at step 0 of its first attempt; it was restarted from scratch at 02:40:16 and the reported m = 128 numbers are from that complete second attempt (wall 2,801 s). No other run was affected.
- M17 in `research/MATHEMATICAL_RESULTS.md` says the escape test fires on 42% of tokens for the parent's m = 64 run; the parent's own results file gives `frac_positions_greedy_needs_tail` = 0.379 on test, which is the figure used in my table. Possibly the 42% comes from the timing script's prompts; I did not check.
- My first attempt to chain the second queue used `pgrep -f` on the queue's own command line, which would have matched the waiting shell itself and never started; replaced with a wait on the process id before it mattered. No run was affected.
