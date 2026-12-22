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
