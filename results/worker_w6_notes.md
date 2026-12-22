# Worker w6 notes — EXP-04h: context cache in the two-level shortlist output layer

Branch `main-io9rgj-w6`. All timings: **cloud CPU child container, not target hardware** (4 vCPU, 15 GB, no GPU).
Every number below was produced by the runs listed; nothing is estimated. One seed unless stated.

## What was built

- `implementations/escape_cache_lm.py` — `batch_cache_shortlists` (numba) and `CacheHead` (PyTorch). `escape_lm.py` is unchanged and imported.
- `experiments/04h_escape_cache.py` — training/evaluation (04g with the cache options `c=`, `feats=`, `recent=`), plus `mode=coverage` (model-free shortlist coverage). It caches the index in `data/idx_cache_bpe8k_0.8.npz` (not in git) so later runs skip the 168 s build.
- `experiments/04h_window_analysis.py` — model-free: where is the true token when the index shortlist misses it.
- `tests/test_escape_cache.py` — 10 tests (31 pass in total): future-leak test, Python reference for candidates and all features, c=0 equals the 04g shortlist, the model sums to 1 over the vocabulary.

Model. For position t, reading only tokens at positions <= t of the window:
- cache candidates, up to c of the m=64 slots, placed first, de-duplicated: (1) tokens that followed earlier occurrences of the 2-gram (x[t-1], x[t]), most recent first; (2) tokens that followed earlier occurrences of x[t]; (3) only with `recent=1`: the most recent distinct tokens. The remaining slots are index successors in the 04g order; always exactly m distinct candidates.
- logit(w) = E_w.h + a*log share + off[order] + wc . cf + soff[source]. A candidate that is not among the first m index candidates of the context has no share: it gets the learned constant off[4] instead. cf = [log(1 + times w followed the current 2-gram), log(1 + times w followed the current token), log(1 + occurrences of w in the window so far), 1[w occurred], 0.2*log(1 + distance to its last occurrence)], computed for every candidate (cache slot or index slot). New trained scalars: 1 without features (off[4]), 9 with features (off[4], wc x5, soff x3).
- ESC unit, tail softmax and diagnostics are those of `escape_lm.Head.logp`.

Two remarks on the design:
- "Index share" of a cache candidate is looked up among the first m=64 index candidates of the context (the 04g shortlist), not in the full successor lists. A cache token that is an index successor beyond that rank is treated as non-index.
- The head is a set: slot order does not enter the logits. "Cache first" therefore only decides which index candidates are dropped, and those are the lowest-ranked ones. Placing cache candidates after the first 48 index successors would give the same set, so that variant was not run.

## Setup

`bash experiments/setup_cloud.sh` stalled in `pip install` (no package installed after 8 minutes, process idle). I killed it, installed the same package list with `uv pip install --python .venv/bin/python ...` (7 min; torch 2.16.0, numba 0.68.1, numpy 2.5.5) and ran the remaining lines of the script by hand. The script itself is unchanged.
`sha256sum data/tok/bpe8k_tokenizer.json` = 64b529b29ca16c69…; train split 134,705,784 tokens. Both as expected.

## Commands

```
COMMON='d=128 L=2 m=64 prior=1 tokens=2e7 index_frac=0.8 grad_from=0.8'
M='machine=cloud CPU child container, not target hardware'
OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 .venv/bin/python experiments/04h_escape_cache.py coverage mode=coverage
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/04h_window_analysis.py
# training runs: two at a time, each with OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python experiments/04h_escape_cache.py c16_feats              c=16 feats=1 recent=0 seed=0 $COMMON "$M"   # run 1
.venv/bin/python experiments/04h_escape_cache.py c0_feats               c=0  feats=1 recent=0 seed=0 $COMMON "$M"   # run 3
.venv/bin/python experiments/04h_escape_cache.py c16_nofeats            c=16 feats=0 recent=0 seed=0 $COMMON "$M"   # run 2
.venv/bin/python experiments/04h_escape_cache.py c16_feats_recent       c=16 feats=1 recent=1 seed=0 $COMMON "$M"   # run 4 (source 3)
.venv/bin/python experiments/04h_escape_cache.py c16_feats_recent_seed1 c=16 feats=1 recent=1 seed=1 $COMMON "$M"
.venv/bin/python experiments/04h_escape_cache.py c0_nofeats_seed1       c=0  feats=0 recent=0 seed=1 $COMMON "$M"   # = the 04g model, seed 1
```

Two trainings ran side by side at 2 threads each (the index is loaded from the cache, 1.5 GB each, 3.4 GB resident per process; no index was built while a training ran). Each got about 4,100–4,300 tokens/s, so the pair cost about as much wall-clock as two sequential runs would have.

## Leak safety

- Unit test `test_no_future_leak`: for c in {0, 4, 8, m} with and without source 3, and t in {0, 1, 2, 5, 17, T/2, T-2}, every token after t is replaced by a different one; candidates, index features, orders, sources and all five cache features at positions <= t are bit-identical, and the outputs after t do change (so the test can see a change).
- Step 0, training loss vs held-out (bits/token):

| Run | train, step 0 | valid (40k tokens), step 0 |
|---|---|---|
| 04g baseline (from its JSON) | 6.900 | 6.686 |
| c=0, features | 6.900 | 6.686 |
| c=16, features | 6.899 | 6.731 |
| c=16, no features | 6.899 | 6.731 |
| c=16 + source 3, features, seed 0 | 9.365 | 9.256 |
| c=16 + source 3, features, seed 1 | 9.243 | 9.196 |
| c=0, no features, seed 1 | 6.890 | 6.766 |

  No run has a training loss below held-out, at step 0 or at the end (end-of-training running train loss 5.42–5.55 against 5.24–5.43 on the same 40k validation tokens). The c=0 feature run reproduces the 04g baseline's step-0 numbers to 5 digits, so the script is the same model when the cache is off.
- The 9.3-bit start with source 3 is an initialisation effect, not a leak (train = held-out): 16 non-index candidates start with offset 0 while index candidates carry a negative log-share, so the untrained head puts most of its mass on them. off[4] is learned (-3.0) and the run ends below the others. Initialising off[4] near -3 would remove the bad start; not tried.

## Model-free measurements (validation set, 281,152 scored positions, m = 64)

`results/exp04h_coverage.json`: true next token among the 64 candidates.

| cache slots c | sources 1+2 only | with source 3 (recent tokens) | mean cache slots used (1+2 only) |
|---|---|---|---|
| 0 | 76.44% | — | 0 |
| 4 | 77.58% | 77.31% | 0.75 |
| 8 | 77.64% | 77.14% | 0.82 |
| 16 | 77.64% | 76.69% | 0.826 |
| 32 | 77.64% | 75.42% | 0.826 |
| 48 | — | 72.40% | — |

`results/exp04h_window_analysis.json`: the index shortlist misses the true token on 23.56% of positions; on only **4.98%** of positions is the token both missed and present anywhere earlier in the window (3.39% occurred once, 1.01% twice). So a window cache of this length can raise coverage by at most 4.98 points, and sources 1+2 get 1.26 of them (the token followed the current token before). 18.6% of positions have a true token that is neither in the index shortlist nor in the window.

Consequences: sources 1+2 use under one slot on average, so c = 16 and c = 32 give the same candidate sets (coverage identical to 5 digits). **The requested c = 32 run was therefore not run for sources 1+2**; the slot budget was spent on source 3 instead (run 4), and the last pair on a second seed.

## Results (WikiText-103 test, 321,472 scored tokens; d=128 L=2 m=64 prior=1, 20 M training tokens, index 80% / gradient 20%)

| Run | seed | test bits/token | top-1 (exact greedy) | true token in shortlist | mean P(ESC) | positions needing the tail | valid bits/token | train wall-clock |
|---|---|---|---|---|---|---|---|---|
| 04g baseline (`exp04g_esc64_prior.json`) | 0 | 5.477 | 34.25% | 76.49% | 0.229 | 37.87% | 5.476 | 2,237 s (alone, 3 threads, parent's container) |
| 04g model through the 04h script (c=0, no features) | 1 | 5.482 | 34.21% | 76.49% | 0.236 | 39.00% | 5.479 | 4,048 s |
| Run 1: c=16, sources 1+2, features | 0 | 5.321 | 35.72% | 77.85% | 0.216 | 36.36% | 5.345 | 4,862 s |
| Run 2: c=16, sources 1+2, no features | 0 | 5.404 | 34.39% | 77.85% | 0.217 | 36.66% | 5.414 | 4,746 s |
| Run 3: no cache slots, features on index candidates | 0 | 5.402 | 35.46% | 76.49% | 0.228 | 37.51% | 5.412 | 4,870 s |
| Run 4: c=16, sources 1+2+3, features | 0 | **5.304** | **35.82%** | 77.06% | 0.223 | 37.16% | 5.329 | 4,818 s |
| Run 4, second seed | 1 | 5.306 | 35.79% | 77.06% | 0.230 | 38.06% | 5.333 | 4,161 s |

Wall-clock is for two trainings sharing the 4 vCPUs at 2 threads each (cloud CPU child container, not target hardware); it is not comparable with the baseline's 2,237 s.

Differences in test bits/token:

| Comparison | seed 0 | seed 1 |
|---|---|---|
| Run 1 − baseline | −0.156 | — |
| Run 2 (candidates only) − baseline | −0.073 | — |
| Run 3 (features only) − baseline | −0.075 | — |
| Run 4 − baseline | −0.173 | −0.177 |
| Run 4 − Run 1 | −0.017 | — |

Extra diagnostics (test, seed 0): where the true token sits in a cache slot (11.4% of positions for runs 1–2, 20.5% for run 4) it costs 1.76 bits in run 1, 2.88 bits in run 2 (same candidates, no features) and 2.49 bits in run 4. Where the true token is outside the 04g shortlist it costs 11.83 bits in run 3, 11.50 in run 1 and 11.34 in run 4.

## Learned scalars

| Run | a | off[order 0..3] | off[4] not-index | w: 2-gram succ. | w: token succ. | w: count in window | w: occurred | w: 0.2·log(1+dist) | source offsets 1, 2, 3 |
|---|---|---|---|---|---|---|---|---|---|
| 04g baseline | 0.937 | −3.00, −0.26, −0.10, 0.16 | — | — | — | — | — | — | — |
| baseline, seed 1 | 0.939 | −2.98, −0.26, −0.11, 0.16 | (unused) | — | — | — | — | — | — |
| Run 1 | 0.910 | −2.63, 0.77, 0.94, 1.24 | −2.87 | 0.83 | 1.31 | 0.18 | 0.08 | 0.36 | 0.60, 0.11, (unused) |
| Run 2 | 0.927 | −2.74, 0.37, 0.54, 0.83 | −1.91 | frozen 0 | | | | | frozen 0 |
| Run 3 | 0.925 | −3.00, −0.26, −0.11, 0.15 | (unused) | 1.28 | 1.52 | 0.12 | 0.16 | 0.30 | (unused) |
| Run 4, seed 0 | 0.894 | −1.82, 1.62, 1.72, 2.01 | −3.04 | 0.92 | 1.30 | 0.21 | −0.39 | 0.92 | 0.76, 0.44, 0.05 |
| Run 4, seed 1 | 0.894 | −1.80, 1.61, 1.72, 2.01 | −3.03 | 0.91 | 1.29 | 0.20 | −0.39 | 0.93 | 0.77, 0.42, 0.05 |

Offsets are only defined up to a common shift against the ESC logit and the embeddings, so compare differences. The two "followed this context before" counts carry the weight (0.8–1.5 per log-count); the plain "occurred in the window" count is weak (0.1–0.2). The recency weight is positive, i.e. a token last seen further back gets a higher logit than one seen just now, given the other features. The two seeds of run 4 agree to 0.02 on every scalar.

## Reading

- **The cache helps.** Best variant (16 cache slots from all three sources, with features): 5.304 / 5.306 bits/token on two seeds against 5.477 / 5.482 for the baseline, a gain of 0.173 and 0.177 bit (3.2%), with +1.6 points of top-1 accuracy (35.8% vs 34.2%). The two seeds of each model differ by 0.006 (baseline) and 0.002 (cache), so the gain is about 30 times the seed spread seen here and about 6 times the parent's 0.03-bit estimate. Two seeds only.
- **Where it comes from.** Candidates alone (run 2) and features alone (run 3) are each worth about 0.074 bit and add up when combined (run 1, 0.156). Candidates without features do not improve top-1 (34.4%); the features are what improves ranking (35.5–35.8%). Nine scalars are the only added parameters.
- **Source 3 (recent tokens) is not resolved.** It lowers coverage by 0.8 point, and run 4 is 0.017 bit better than run 1 on seed 0. That is below 0.03 bit and run 1 has one seed, so I cannot say source 3 helps; it does not hurt.
- **Decoding cost is unchanged within noise.** The share of positions where exact greedy needs the tail is 36.4–37.2% on seed 0 (baseline 37.9%) and 38.1% vs 39.0% on seed 1; mean P(ESC) moves by under 0.013. The cache does not make the head-only path noticeably more or less sufficient. Building cache candidates costs a scan of the window per token in this implementation (O(T) per position; not timed, no inference engine was written).
- **Ceiling.** With a 128-token window the cache can add at most 5.0 points of coverage and these sources get 1.3 (sources 1+2) or 0.6 (with source 3). Most misses (18.6% of positions) are tokens absent from both the index shortlist and the window: a longer window or a larger m addresses those, this cache does not.

## Failures, deviations, things to check

- `pip install` in `setup_cloud.sh` stalled; replaced by `uv pip install` with the same package list (see Setup).
- **The session's worker process was restarted at about 02:22 UTC and killed the seed-1 run 4 during its final test evaluation.** Training had finished and the checkpoint and validation result were written. I added an `eval_ckpt=` option to `04h_escape_cache.py` and evaluated the saved checkpoint in a new process: the recomputed validation loss is identical to the one the killed process had written (5.333039189553007), and the test numbers in `exp04h_c16_feats_recent_seed1.json` come from that second process (marked `test_note` in the JSON). The seed-1 baseline finished normally.
- Deviation from the brief: no c = 32 run (reason above); the "append after 48 index successors" variant is the same model (set-based head). Run 4 and the second seed are of the source-3 variant, chosen automatically because its seed-0 test loss was the lowest; run 1 has a single seed.
- The seed-1 baseline was trained with my script (c=0, feats=0), not with `04g_escape_softmax.py`. At step 0 the c=0 path reproduces the 04g seed-0 numbers; I did not retrain seed 0 through my script to the end, so "identical at the end" is not verified.
- Thread count differs from the baseline run (2 vs 3); quality numbers should not depend on it, but floating-point summation order does, so a seed-0 rerun of 04g here would not be bit-identical either.
- Not done: numba inference engine for the cache head, timing of decoding, longer windows, m ≠ 64.
- No file under `research/` and no existing results file, `escape_lm.py` or 04g script was changed. `setup_cloud.sh` rewrites `results/downloads.json` and `results/exp04a_tokenize_bpe8k.json` and restores them; `git status` shows them unmodified.
