# Worker b1 — a core made of table lookups instead of matrix products (IDEAS_ROUND3 N9 / graph node C2)

Branch `main-io9rgj-b1`. **IN PROGRESS** — this file is rewritten as results arrive; rows that exist are final unless marked.
All timings: **cloud CPU child container (4 vCPU Xeon 2.1 GHz with AVX-512, 15 GB, no GPU), not target hardware**.
Setup line: `TinyStories CLEAN data identical to the reference`.

## Status log (UTC, 2026-12-22)

- 08:13 setup started; 08:30 done (247 tests passed; clean data identical to the reference; index 0.851 GB, 122 s, peak 8.9 GB).
- 08:31 dense d=128 and d=256 reference runs started with the unchanged loss of 06d; step-0 training loss of the d=128 run
  is 5.198570494494772 bits/token, identical to all digits to worker p0's reference run (same data, same initial weights).
- 08:39 both restarted with a cheaper evaluation of the SAME loss (`b1_common.fast_logp`: the tail product only where the
  target is outside the short list; value and gradient equal to 1e-7, tested): 2.6 s instead of 3.9 s per step at d=256.
  The step-0 loss is again 5.198570494494772.
- 08:45 first two lookup runs started (feed-forward block in lookup form, d=256, C=32, K=16, 2e7 tokens): soft-to-hard
  estimator against identity straight-through.

## Design as built (so far)

- `implementations/lookup_lm.py`: product quantiser `PQ` (C codebooks x 16 prototypes, hard assignment in the forward
  value; gradient through a soft assignment with a learned inverse temperature, or identity straight-through),
  `LookupBlock` (any of the four products of a transformer block in lookup form; state-dict compatible with the dense
  block), `AddTable` (free tables: the feed-forward block as ONE sum of rows; pairs of codes; int8 quantisation-aware),
  k-means prototypes from layer inputs (post-hoc route), `deploy()` = evaluation with the exported integer tables.
- `implementations/lookup_infer.py`: numba engine (encoding + row sums; LayerNorm, GELU, attention over the cache, head,
  tail and int8 screen are the functions of `tiny_infer_fast.py`, imported unchanged).
- `experiments/b1_train.py`: trainer (the loop of 06d; snapshots; restart from a checkpoint; clean/strict evaluation;
  development slice `train[300,000,000 : 300,200,000]`, beyond the index and gradient slices).
- `tests/test_lookup_lm.py`: 37 tests (sums to 1, causality, train = eval = deployed forward, engine = deployed PyTorch
  forward incl. table rows and greedy tokens, engine with a dense core = `tiny_infer_fast`, fast loss = 06d loss).
