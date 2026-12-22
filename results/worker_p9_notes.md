# Worker p9 notes — multi-draft ("tree") lossless speculation with free index drafts

> **BEING REWRITTEN (06:25 UTC).** The numbers below are from the ORIGINAL store, in which 8 (135M) / 7 (360M) store entries have a prompt token-identical to one of 7 / 6 test prompts. The corrected numbers on the de-duplicated store are already in `results/p9_tables.md` (first section: side-by-side effect) and in the result files without the `_origstore` suffix; the real-loop reruns on the de-duplicated store are in progress. Headline effect: 135M chain k = 16: 2.056 → 2.001 tokens per pass; bf2 trees N = 16 / 64 / 256: 2.563 / 2.992 / 3.310 → 2.503 / 2.910 / 3.221; the tree ÷ chain ratios do not change (1.25 / 1.45 / 1.61).

Branch `main-io9rgj-p9`. Run 2026-12-22 02:24 UTC → 06:10 UTC. Task brief: `experiments/tasks/p9.md`. All four steps are complete for both models.

**Every timing below is "cloud CPU child container, not target hardware"** (4 vCPU, 15 GB RAM, no GPU, torch 2.16.0+cu132 CPU path, transformers 5.27.1, numba 0.68.1). Token and pass counts are hardware-independent and are the primary result. Nothing is estimated: every number is read from a result file named beside it; the full tables are in `results/p9_tables.md`, printed from the result files by `experiments/p9d_summary.py`. Predictions and extrapolations are labelled as such.

Prior art treated as known and not claimed: SpecTr (2310.15141), Sequoia (2402.12374), The N-Grammys (2411.03786), SuffixDecoding. What is new here is only the measurement: tokens per weight pass of tree-shaped drafts from this project's free drafters on these two models, as a function of the number of tree nodes.

## Answer in brief

| Tokens per weight pass (all 300 test prompts; fitted trees are cross-fitted between the two halves) | 135M, store 931 k tokens | 360M, store 492 k tokens |
|---|---|---|
| plain greedy | 1.00 | 1.00 |
| M15/M19 single chain, 16 drafted tokens (reproduced exactly by the new harness) | 2.056 | 1.903 |
| tree, N = 4 nodes | 2.03 | 1.91 |
| tree, N = 8 | 2.32 | 2.15 |
| tree, N = 16 | **2.56** (95% 2.45–2.68) | **2.36** (2.24–2.49) |
| tree, N = 32 | 2.79 | 2.54 |
| tree, N = 64 | **2.99** (2.84–3.15) | **2.68** (2.53–2.86) |
| tree, N = 128 | 3.16 | 2.82 |
| tree, N = 256 | 3.31 (3.14–3.50) | 2.93 (2.76–3.14) |
| limit of unlimited nodes with these 16-candidate lists | 4.39 | 3.65 |

- A tree of 16 nodes yields 1.25× the tokens per pass of the 16-token chain on the same prompts (paired 95% interval 1.24–1.26 on the 135M, 1.23–1.25 on the 360M); 64 nodes 1.46× / 1.41×; 256 nodes 1.61× / 1.54×. A 4-node tree equals the 16-token chain.
- Each doubling of N adds about 0.2 tokens per pass, and the increment shrinks (135M: +0.29 from 4 to 8 nodes, +0.15 from 128 to 256). It cannot pass 4.4 (135M) or 3.7 (360M), because at 22% / 26% of positions the model's token is not among the drafter's 16 candidates at all.
- Predicted wall-clock ratio to plain greedy (M7 with N nodes; a prediction, α not measured on the target GPU): α = 0.005 → 2.42× at N = 24; α = 0.01 → 2.22× at N = 16; α = 0.02 → 2.01× at N = 8; α = 0.05 → 1.70× at N = 6 (135M). The chain's own best at the same α: 1.93, 1.86, 1.75, 1.59. So the tree is worth +25%, +19%, +15%, +7% over the chain; it does not change the order of magnitude.
- The real loop with a tree attention mask is exact: on 100 prompts, for both models, in every configuration (135M at 1 and 4 threads, 360M at 4 threads), the output equals plain greedy token for token and the pass counts equal the replay. On this CPU a 16-node tree runs at 1.07× (1 thread) and 1.18× (4 threads) of plain greedy, a 64-node tree at 0.70× / 0.86× (135M); on the 360M at 4 threads 1.05× and 0.71×.
- **Plain statement.** Free-drafter tree speculation takes lossless decoding of these models on chat answers from about 2 tokens per pass to 2.5–3 tokens per pass at 16–64 nodes, with a hard ceiling near 4 for these drafters. In wall-clock terms it is a 2× technique where an extra verified position costs 1–2% of a pass and a 1.6–1.7× technique where it costs 5%. It does not open a route to 10×.

## What was built

`implementations/tree_draft.py` (numba; 10 unit tests in `tests/test_tree_draft.py`):

- **`RankedStore`**: for n = 1..16, every n-gram of the store (same 64-bit hash and same store layout as `suffix_store.SuffixStore`: per store prompt the last 16 prompt tokens, the model's answer, a separator) → its successors by count, ties to the most recent occurrence, top 16. One binary search per n. 459 MB for the 135M store (931 k tokens), 251 MB for the 360M store; not optimised for memory (the M15 `SuffixStore` is 244 MB / 129 MB).
- **`candidates()`**: for a context (prompt + output so far, or that plus a hypothetical continuation) the ordered list of up to 16 distinct candidate next tokens. A *level* is (source, n): the running context (successors of earlier occurrences whose preceding n tokens equal the current last n tokens; within a level by count, ties to the most recent) or the store. Levels are visited longest n first, context before store at equal n (the rule of M15); a priority table can replace that order. The list is a pure function of the tokens before the position, so trees are drafted for hypothetical continuations exactly as for real ones, and the offline replay and the real loop share the code. A lookup costs 2.4–2.5 µs on this machine (store + context; `microseconds_per_lookup_this_machine` in the p9a files).
- **Trees** (`TreeDrafter`), one per weight pass:
  - `static`: a fixed prefix-closed set of rank paths as a trie (chains, `full(w,D)`, `comb(w,D)`, "the N most probable rank paths"). Rank paths whose candidate does not exist are simply missing.
  - `bestfirst`: the N candidate nodes with the highest path score ∏ P[key, rank], built per pass with a heap over the candidates that exist. `key` is a feature of the context a candidate list belongs to: none (bf0, independence), the longest match length (bf1), the pair of context-match and store-match buckets, 8 × 8 (bf2), that plus the agreement of the top level's successors (bf3), bf2 plus how the previous token ranked in its own list (first, lower, absent; bf4), or bf2 plus the number of tokens in a row before the context's end that were first-candidate hits (bf5). P is a table of rank frequencies fitted by counting on teacher-forced positions (`fit_tables`; additive smoothing towards the unconditional table, for bf3–bf5 towards the bf2 table). Under such a model the expected number of accepted tokens is the sum of the node probabilities, so the N most probable nodes are the optimal N-node tree; this is the same objective as Sequoia's dynamic programme and is not claimed.
  - `bestfirst` with a score threshold θ instead of a budget: variable-size trees (large when the context is predictable, small when it is not).
  - `legacy`: the M15 chain (calls `suffix_store` unchanged), used for the reproduction check.
  - No node is drafted below an end-of-sequence token or beyond the remaining token budget.
- **`replay()`**: a pass at position t accepts the longest root path equal to the known greedy output y[t:], and emits that many tokens plus one.

`implementations/tree_spec.py` (3 tests in `tests/test_tree_spec.py`, on a tiny randomly initialised Llama, no downloaded weights): the real loop. Input of a pass = [tokens not yet in the cache] + [all tree nodes]; a node sits at position prefix length + depth − 1 and attends to the cache, the uncached tail and its own ancestors (4-D boolean attention mask, which transformers 5.27 passes through unchanged; the per-layer rotary positions come from `position_ids`). After the pass the cache entries of the accepted path are gathered out of the tree block (`index_select` on every layer's keys and values; a plain crop when the path is a contiguous prefix), the rest are dropped. No recomputation of accepted entries was needed; the recompute fallback of the brief exists as `recompute_path=True` and is tested but was not used. Tests: a tree pass gives the same logits as separate sequential passes over every root path; changing one node changes the outputs of exactly that node and its descendants; the gathered cache equals a sequential cache; the loop reproduces plain greedy and the replay's passes, drafted nodes and accepted lengths in six configurations (no drafts, two best-first trees, a comb, the legacy chain, the recompute fallback).

Experiments: `experiments/p9a_rank_stats.py` (step 1), `p9b_tree_replay.py` (step 2), `p9c_tree_loop.py` (step 3), `p9d_summary.py` (tables), `p9e_store_scaling.py`, `p9f_human_store.py`, `p9g_cross_model_store.py` and `p9h_skip_lookup_diag.py` (extras), `p9_common.py` (shared loading, bootstrap).

Fit / evaluation split: test prompts [150:300] are half A, [0:150] half B. Everything fitted (rank tables, the choice of the best fixed shape, level priorities) is fitted on one half and evaluated on the other; both directions were run and their pass counts added give the "cross-fitted, all 300 prompts" rows. Fixed shapes and chains need no fitting. Intervals are bootstrap 95% over prompts (1,000 resamples). The store prompts are disjoint from the test prompts (M15).

## Commands and wall-clock

| Step | Command (from the repository root) | Wall-clock |
|---|---|---|
| Setup | `bash experiments/setup_cloud.sh` | 02:24 → 02:29 UTC, 94 tests passed |
| 1 | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/p9a_rank_stats.py SmolLM2-135M-Instruct` (and `SmolLM2-360M-Instruct`) | 8 s, 5 s |
| 2 | `... experiments/p9b_tree_replay.py <model>` | 360 s, 265 s |
| 3a | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 nohup .venv/bin/python experiments/p9c_tree_loop.py models/SmolLM2-135M-Instruct 100 1 "cloud CPU child container (4 vCPU), 1 thread, not target hardware" t1 greedy,bf2_N16,bf2_N64,legacy_chain16,bf2_thr0.1` | 3,184 s |
| 3b | same with `OMP_NUM_THREADS=4`, third argument `4`, tag `t4` | 1,299 s |
| 3c | same for `models/SmolLM2-360M-Instruct`, 4 threads, tag `t4` | 2,456 s |
| 3d | 135M, 1 thread, first 20 prompts decoded 3 times: `... p9c_tree_loop.py models/SmolLM2-135M-Instruct 20 1 "<label>" t1_rep3 greedy,bf2_N16,bf2_N64,bf2_thr0.1 3` | 1,744 s |
| extra | `... experiments/p9e_store_scaling.py <model>` | 201 s, 157 s |
| extra | `... experiments/p9f_human_store.py <model>` | about 1 min each |
| extra | `... experiments/p9g_cross_model_store.py` | about 2 min |
| extra | `... experiments/p9h_skip_lookup_diag.py <model>` | about 1 min each |
| tables | `.venv/bin/python experiments/p9d_summary.py > results/p9_tables.md` | 1 s |
| tests | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m pytest tests -q` | 107 passed (94 existing + 13 new) |

Timed runs (3a–3d) ran alone on the machine, one at a time (apart from git commands and the one-second table script). Within a run the configurations are interleaved prompt by prompt, so drift of the shared machine affects all of them alike.

## Step 1. Rank of the model's token in the candidate list

Teacher-forced along the greedy outputs, all 300 prompts (`results/p9a_rank_stats_<model>.json`).

| Drafter | model | rank 1 | ≤ 2 | ≤ 4 | ≤ 8 | ≤ 16 | absent | mean list length |
|---|---|---|---|---|---|---|---|---|
| context | 135M | 37.3% | 40.0% | 41.7% | 42.1% | 42.2% | 57.8% | 1.7 |
| store | 135M | 33.8% | 42.8% | 50.6% | 57.0% | 62.0% | 38.0% | 13.8 |
| both | 135M | 54.5% | 62.4% | 69.1% | 74.3% | 78.1% | 21.9% | 13.9 |
| context | 360M | 34.3% | 37.0% | 38.5% | 38.9% | 39.0% | 61.0% | 1.7 |
| store | 360M | 29.7% | 37.7% | 45.3% | 51.8% | 56.5% | 43.5% | 13.1 |
| both | 360M | 50.7% | 58.1% | 64.8% | 70.1% | 73.7% | 26.3% | 13.2 |

Exact ranks, `both`, 135M: 1: 54.5%, 2: 7.9%, 3: 4.2%, 4: 2.6%, 5: 1.8%, 6: 1.4%, 7: 1.1%, 8: 0.9%, 9–16: 3.6% in total, absent 21.9%. 360M: 50.7%, 7.4%, 4.1%, 2.6%, 1.9%, 1.4%, 1.1%, 1.0%, 9–16: 3.5%, absent 26.3%.

By longest match length (`both`; the longer of the context match and the store match):

| Match length | 135M: share of positions | rank 1 | ≤ 4 | ≤ 16 | 360M: share | rank 1 | ≤ 4 | ≤ 16 |
|---|---|---|---|---|---|---|---|---|
| 0 (no candidate) | 0.5% | – | – | – | 1.0% | – | – | – |
| 1 | 10.1% | 26.8% | 47.1% | 59.7% | 14.6% | 25.6% | 42.7% | 54.1% |
| 2 | 18.5% | 34.8% | 54.8% | 68.6% | 21.7% | 31.9% | 50.5% | 64.7% |
| 3 | 15.7% | 44.3% | 62.7% | 74.1% | 14.9% | 40.6% | 58.8% | 69.8% |
| 4 | 10.9% | 47.3% | 64.3% | 74.9% | 9.0% | 47.6% | 62.5% | 72.5% |
| 5–8 | 19.2% | 57.0% | 72.0% | 80.5% | 15.4% | 56.9% | 70.8% | 79.1% |
| 9–15 | 9.2% | 77.2% | 87.5% | 91.4% | 8.0% | 77.7% | 88.3% | 92.3% |
| 16 or more | 15.7% | 96.1% | 98.0% | 98.9% | 15.5% | 95.2% | 98.5% | 99.0% |

What a tree can exploit: the second to sixteenth candidates hold 23.6% (135M) / 23.0% (360M) of the positions, about as many as are absent. Rank 2 alone holds 7.9% / 7.4%. The mass beyond rank 1 sits at short matches: at match length 1–4 the list contains the token 60–75% of the time on the 135M (54–73% on the 360M) but its first entry is right only 26–48% of the time; at match length 16 the first entry is right 95–96% of the time and width adds nothing.

Other observations from the same files:

- At the same match length a context match is about twice as precise as a store match (first candidate correct, 135M: n = 2: 50% vs 26%; n = 4: 70% vs 37%; n = 8: 87% vs 44%; n = 16: 97% vs 95%). The M15 rule "longest match wins" therefore undervalues short context matches.
- Ordering the levels by their measured precision instead (fitted on one half, measured on the other) raises rank 1 by 0.1–1.1 points and leaves ≤ 16 unchanged within ±1 point (135M: 54.4% vs 53.6% and 56.5% vs 55.4%; 360M: 52.2% vs 52.1% and 50.3% vs 49.4%). Small.
- Agreement of the top level (135M): a single match 49.6% of positions, first candidate right 67.8%; several matches all with the same successor 13.0%, 82.5%; a majority successor 16.3%, 39.7%; no majority 21.1%, 17.3%.

## Step 2. Tokens per weight pass versus tree size (offline replay)

`results/p9b_tree_replay_<model>.json`.

**Check against M15 / M19.** The legacy chain through the new harness gives exactly the pass counts of `results/exp03b_replay_*.json` for all 15 combinations checked per model (sources self+context, context, self; k = 4, 8, 16, 32, 64). 135M, self+context: 15,776 / 14,883 / 14,470 / 14,313 / 14,251 passes = 1.886 / 1.999 / 2.056 / 2.079 / 2.088 tokens per pass. 360M: 13,624 / 12,914 / 12,608 / 12,482 / 12,428 = 1.761 / 1.858 / 1.903 / 1.922 / 1.930. `m15_check.all_identical = true` in both files.

**All 300 prompts, cross-fitted, SmolLM2-135M** (29,757 tokens):

| Tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|
| M15 chain (k = N) | 1.886 | 1.999 | 2.056 | 2.079 | 2.088 | 2.091 | 2.091 |
| chain of the ranked drafter, re-queried at every depth | 1.939 | 2.067 | 2.132 | 2.160 | 2.171 | 2.176 | 2.176 |
| best `comb(w,D)` with ≤ N nodes, evaluation half B, shape picked on A | 1.850 (2,2) | 2.094 (2,4) | 2.238 (2,8) | 2.422 (4,8) | 2.554 (8,8) | 2.653 (8,16) | 2.750 (16,16) |
| best `full(w,D)` with ≤ N nodes, half B, picked on A | 1.651 (4,1) | 1.890 (2,2) | 2.082 (2,3) | 2.202 (2,4) | 2.278 (2,5) | 2.388 (3,4) | 2.377 (2,7) |
| N most probable rank paths, independence, fixed trie | 1.939 | 2.174 | 2.418 | 2.633 | 2.808 | 2.983 | 3.118 |
| best-first, independence (bf0) | 1.947 | 2.185 | 2.437 | 2.652 | 2.834 | 3.009 | 3.145 |
| best-first, given the longest match (bf1) | 2.013 | 2.284 | 2.527 | 2.744 | 2.941 | 3.120 | 3.278 |
| **best-first, given context and store match (bf2)** | **2.032** | **2.323** | **2.563** | **2.790** | **2.992** | **3.162** | **3.310** |
| bf2 + agreement of the top level (bf3) | 2.036 | 2.330 | 2.573 | 2.793 | 2.979 | 3.142 | 3.288 |
| bf2 + how the previous token ranked (bf4) | 2.030 | 2.318 | 2.560 | 2.776 | 2.971 | 3.137 | 3.294 |
| bf2 + run of first-candidate hits before the context's end (bf5) | 2.030 | 2.317 | 2.560 | 2.775 | 2.964 | 3.133 | 3.286 |
| bf2 with the fitted level order | 2.053 | 2.349 | 2.589 | 2.813 | 3.019 | 3.193 | 3.353 |
| bf2, context drafts only (no store) | 1.490 | 1.570 | 1.616 | 1.648 | 1.671 | 1.686 | 1.696 |
| bf2, store drafts only | 1.565 | 1.701 | 1.820 | 1.940 | 2.029 | 2.104 | 2.180 |
| bf2, 95% interval over prompts | 1.97–2.10 | 2.23–2.42 | 2.45–2.68 | 2.66–2.93 | 2.84–3.15 | 3.00–3.34 | 3.14–3.50 |
| bf2 ÷ M15 chain k=16, same prompts, paired 95% | 0.988 (0.972–1.003) | 1.129 (1.118–1.141) | 1.246 (1.237–1.256) | 1.357 (1.346–1.368) | 1.455 (1.442–1.469) | 1.538 (1.521–1.555) | 1.609 (1.590–1.630) |
| bf2, nodes actually drafted per pass | 3.9 | 7.9 | 15.7 | 31.3 | 62.4 | 124.4 | 248.2 |

Evaluation half B alone (fitted on A; this is the split the brief asks for), bf2: 2.008 / 2.294 / 2.526 (2.37–2.71) / 2.735 / 2.936 (2.73–3.18) / 3.102 / 3.256 (3.02–3.54); M15 chain on B: 1.851 / 1.957 / 2.008 / 2.028 / 2.034 / 2.037 / 2.037. Half A fitted on B, bf2: 2.057 / 2.351 / 2.599 / 2.845 / 3.046 / 3.221 / 3.363.

**All 300 prompts, cross-fitted, SmolLM2-360M** (23,992 tokens):

| Tree | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|
| M15/M19 chain (k = N) | 1.761 | 1.858 | 1.903 | 1.922 | 1.930 | 1.933 | 1.933 |
| chain of the ranked drafter, re-queried | 1.812 | 1.920 | 1.970 | 1.992 | 2.001 | 2.004 | 2.004 |
| best `comb(w,D)` ≤ N nodes, half B, picked on A | 1.782 (2,2) | 1.991 (2,4) | 2.137 (4,4) | 2.294 (4,8) | 2.422 (8,8) | 2.510 (16,8) | 2.599 (16,16) |
| N most probable rank paths, independence, fixed trie | 1.824 | 2.040 | 2.222 | 2.390 | 2.545 | 2.672 | 2.780 |
| best-first, independence (bf0) | 1.834 | 2.053 | 2.243 | 2.413 | 2.572 | 2.700 | 2.801 |
| best-first, given the longest match (bf1) | 1.889 | 2.124 | 2.331 | 2.509 | 2.660 | 2.802 | 2.913 |
| **bf2** | **1.905** | **2.149** | **2.358** | **2.538** | **2.683** | **2.817** | **2.932** |
| bf3 | 1.922 | 2.154 | 2.365 | 2.532 | 2.678 | 2.801 | 2.905 |
| bf4 | 1.899 | 2.145 | 2.356 | 2.517 | 2.664 | 2.800 | 2.913 |
| bf5 | 1.905 | 2.148 | 2.358 | 2.524 | 2.664 | 2.794 | 2.897 |
| bf2 with the fitted level order | 1.913 | 2.160 | 2.369 | 2.536 | 2.679 | 2.810 | 2.916 |
| bf2, context drafts only | 1.438 | 1.511 | 1.548 | 1.573 | 1.591 | 1.604 | 1.611 |
| bf2, store drafts only | 1.485 | 1.606 | 1.709 | 1.799 | 1.870 | 1.932 | 1.983 |
| bf2, 95% interval over prompts | 1.83–1.99 | 2.05–2.26 | 2.24–2.49 | 2.40–2.70 | 2.53–2.86 | 2.66–3.01 | 2.76–3.14 |
| bf2 ÷ M19 chain k=16, same prompts, paired 95% | 1.001 (0.982–1.018) | 1.129 (1.118–1.141) | 1.239 (1.229–1.248) | 1.334 (1.321–1.345) | 1.410 (1.396–1.425) | 1.481 (1.463–1.497) | 1.541 (1.521–1.561) |

Evaluation half B alone (fitted on A), bf2: 1.942 / 2.194 / 2.408 (2.23–2.61) / 2.593 / 2.748 (2.53–2.99) / 2.896 / 3.009 (2.77–3.29).

Readings:

1. **Fitted trees beat every fixed shape at every size.** At 16 nodes on half B (135M): chain 2.10, best full tree 2.08, best comb 2.24, most probable paths under independence 2.39, bf2 2.53. The fixed shapes waste nodes on candidates that are rarely right at that depth; the comb is the best of them and its best width grows with N (2, 2, 2, 4, 8, 8, 16).
2. **Conditioning on match length is worth about +0.1 tokens per pass** over independence (bf1 over bf0: +0.06 to +0.13, growing with N). The second match length adds 0.02–0.05 (bf2 over bf1). The agreement feature adds nothing (bf3 within ±0.03 of bf2, below it at large N on both models), and neither do the two features aimed at dependence along the path (bf4, bf5: equal to bf2 at small N, 0.01–0.04 below at N ≥ 64). The smoothing constant does not matter (τ = 16 instead of 4 changes bf2 by at most 0.007; not in a results file). The fitted level order adds 0.02–0.04 on the 135M and nothing on the 360M.
3. **Shape of the bf2 trees** (135M, half B): N = 16: 5.3 nodes at depth 1, mean greatest depth 6.4; N = 64: 11.0 and 14.1; N = 256: 12.5 and 25.2. Of the accepted tokens 82% (N = 16) to 74% (N = 256) were rank-1 candidates, 9–10% rank 2, 4–5% rank 3.
4. **Passes that accept nothing** fall from 63% (M15 chain) to 40% (N = 16), 34% (N = 64) and 33% (N = 256) on the 135M; 68% → 44–46% → 40–41% → 40–41% on the 360M. They stop falling well above the 22% / 26% of positions where the list misses the token: a pass starts right after a miss, and those positions are harder than average (after a token that was not a first-candidate hit, the first candidate is right 36% / 32% of the time, against 54% / 51% over all positions; `results/p9h_skip_lookup_diag_<model>.json`). Passes per token (the "decision fraction" of M15): 48.6% → 39.0% → 33.4% → 30.2% on the 135M; 52.6% → 42.4% → 37.3% → 34.1% on the 360M.
5. **Limit of large N.** A full tree of width w and unlimited depth (a pass ends only when the token is not among the first w candidates): w = 1: 2.18, w = 2: 2.62, w = 4: 3.17, w = 8: 3.78, w = 16: 4.39 on the 135M; 2.00, 2.34, 2.77, 3.23, 3.65 on the 360M. With 256 nodes the trees reach 75% (135M) and 80% (360M) of the w = 16 limit.
6. **Both drafters are needed.** Context-only trees saturate at 1.7 (135M) and store-only trees reach 2.18 at 256 nodes; together 3.31.
7. **By task** (all 300 prompts, tokens per pass: M15 chain k = 16 → bf2 N = 16 → N = 64 → N = 256), 135M: information extraction 3.70 → 4.36 → 5.56 → 6.35; closed QA 3.24 → 3.98 → 4.90 → 5.56; summarisation 2.43 → 2.98 → 3.53 → 3.93; classification 1.98 → 2.52 → 2.89 → 3.18; brainstorming 1.83 → 2.30 → 2.62 → 2.89; general QA 1.80 → 2.26 → 2.65 → 2.91; creative writing 1.73 → 2.15 → 2.48 → 2.71; open QA 1.69 → 2.11 → 2.41 → 2.66. 360M: 3.54 → 4.16 → 5.17 → 5.84; 2.63 → 3.27 → 3.87 → 4.34; 2.04 → 2.52 → 2.91 → 3.20; 1.90 → 2.36 → 2.69 → 2.92; 1.84 → 2.25 → 2.53 → 2.77; 1.60 → 1.99 → 2.23 → 2.40; 1.54 → 1.96 → 2.21 → 2.35; 1.58 → 1.99 → 2.21 → 2.42. The relative gain is similar on every task (about 1.2× at 16 nodes, 1.4–1.5× at 64); copy-heavy tasks stay the best in absolute terms.
8. **A drafter side result.** Re-querying the drafter after every drafted token instead of copying the continuation of one match is worth +0.07 on its own (16-node chain: 2.132 vs 2.056 on the 135M, 1.970 vs 1.903 on the 360M).

**Calibration of the fitted path probabilities** (bf2, half B, tables from half A; `tree_shape_bf2_fit_A_eval_B.*.calibration`). Expected accepted tokens per pass under the table against measured: 135M: 1.51 vs 1.53 (N = 16), 1.80 vs 1.95 (N = 64), 1.98 vs 2.27 (N = 256); 360M: 1.34 vs 1.42, 1.54 vs 1.77, 1.63 vs 2.03. Nodes with a path probability above 0.1 are accepted as often as the table says (within about 6%); nodes below 0.05 are accepted more often than it says, by 5–12% in the 16-node trees and by 20–40% (135M) or 30–70% (360M) in the 256-node trees (135M, N = 256: mean score 0.0031 → accepted 0.0044; 0.031 → 0.039). So acceptance along a path is positively dependent beyond what the match lengths carry, and the product model is conservative for deep and low-ranked nodes. Three attempts to capture that dependence in the key (bf3, bf4, bf5) recovered nothing. A monotone recalibration would not change a fixed-budget tree (the N best nodes stay the same); it shifts the meaning of θ for threshold trees.

**Variable-size trees** (bf2, every node whose path probability is at least θ; 135M, cross-fitted): θ = 0.1 → 2.10 tokens per pass at 4.1 nodes per pass; 0.05 → 2.31 at 7.4; 0.02 → 2.58 at 15.8; 0.01 → 2.78 at 29.1; 0.005 → 2.94 at 50.4; 0.002 → 3.12 at 104; 0.001 → 3.24 at 180. At equal mean size they are 0.01–0.05 tokens per pass above the fixed budget (2.58 at 15.8 nodes vs 2.563 at 15.7; 2.10 at 4.1 vs 2.03 at 3.9).

## Step 3. The real loop

`results/p9c_tree_loop_<model>_<tag>.json`. First 100 test prompts (all in half B; rank tables fitted on half A). 135M: 9,607 tokens. Configurations: plain greedy through the same code path; bf2 with 16 and 64 nodes (the best tree of step 2 with the default level order; the fitted level order is 0.02–0.03 higher on the 135M at these sizes and not higher on the 360M, bf3–bf5 are not higher); the M15 chain k = 16 through the tree-mask path; bf2 with threshold θ = 0.1 (4.4 nodes per pass, the size the CPU's α favours).

**Exactness and agreement with the replay, 135M, both runs (1 thread and 4 threads):**

| Configuration | tokens | passes in the loop | passes in the replay | tokens/pass | prompts ≠ 03a reference | prompts ≠ plain greedy of the same run | prompts with passes or drafted nodes ≠ replay |
|---|---|---|---|---|---|---|---|
| greedy | 9,607 | 9,607 | 9,607 | 1.000 | 0 | 0 | 0 |
| bf2, N = 16 | 9,607 | 3,699 | 3,699 | 2.597 | 0 | 0 | 0 |
| bf2, N = 64 | 9,607 | 3,176 | 3,176 | 3.025 | 0 | 0 | 0 |
| M15 chain k = 16 | 9,607 | 4,655 | 4,655 (= M15's loop count) | 2.064 | 0 | 0 | 0 |
| bf2, θ = 0.1 | 9,607 | 4,487 | 4,487 | 2.141 | 0 | 0 | 0 |

The accepted length of every single pass also equals the replay in all configurations (in the 1-thread file the chain shows 5 prompts with unequal accepted lengths; see "suspicious" 1: a bookkeeping difference in the last pass, fixed before the 4-thread run, which shows 0). The accepted path was non-contiguous in the tree block (needing the cache gather) in 1,266 of 3,699 passes at N = 16 and 1,508 of 3,176 at N = 64.

**Wall-clock, 135M, cloud CPU child container, not target hardware:**

| Configuration | 1 thread: tok/s | ratio to greedy | model ms per pass | α in the loop | 4 threads: tok/s | ratio to greedy | model ms per pass | α in the loop |
|---|---|---|---|---|---|---|---|---|
| greedy | 17.03 | 1 | 56.6 | – | 36.76 | 1 | 26.4 | – |
| bf2, N = 16 | 18.14 | 1.065 | 137.6 | 0.091 | 43.51 | 1.184 | 57.2 | 0.074 |
| bf2, N = 64 | 11.98 | 0.703 | 245.5 | 0.053 | 31.47 | 0.856 | 92.9 | 0.040 |
| M15 chain k = 16 | 14.43 | 0.847 | 138.6 | 0.104 | 36.21 | 0.985 | 55.0 | 0.078 |
| bf2, θ = 0.1 (4.4 nodes/pass) | 19.12 | 1.123 | 107.6 | 0.206 | 49.23 | 1.339 | 41.6 | 0.131 |

"α in the loop" = (model seconds per pass after the prompt pass ÷ the same for greedy − 1) ÷ nodes per pass. Overheads per pass at N = 64, 1 thread: drafting the tree 0.32 ms, building inputs and mask 0.32 ms, cache gather or crop 1.06 ms, together 0.7% of the pass; at N = 16: 0.12 + 0.23 + 0.75 ms. One full run per thread count; the repeat on 20 prompts is below.

**Repeat (best-of-3 protocol), 135M, 1 thread, first 20 prompts (1,919 tokens) decoded three times** (`..._t1_rep3.json`; outputs and pass counts again identical to the reference and the replay in all three repeats):

| Configuration | tokens/pass on these prompts | tok/s, repeats 1 / 2 / 3 | ratio to greedy of the same repeat, 1 / 2 / 3 | fastest repeat ÷ fastest greedy | the same 20 prompts in the full run 3a |
|---|---|---|---|---|---|
| greedy | 1.000 | 16.50 / 16.06 / 16.40 | 1 | 1 | 1 |
| bf2, N = 16 | 2.349 | 16.19 / 15.73 / 15.61 | 0.981 / 0.980 / 0.952 | 0.981 | 0.977 |
| bf2, N = 64 | 2.741 | 10.05 / 10.34 / 10.76 | 0.609 / 0.644 / 0.656 | 0.653 | 0.652 |
| bf2, θ = 0.1 | 1.902 | 17.06 / 15.84 / 16.75 | 1.034 / 0.987 / 1.021 | 1.034 | 1.035 |

Repeats differ by up to 5% in a ratio (2.7% in plain greedy); the fastest-repeat ratios agree with the first run on the same prompts to 0.5% (last column: from the 20-prompt progress line of run 3a's log, 106.7 / 109.2 / 163.6 / 103.1 s; the result file of 3a holds only the 100-prompt totals). These 20 prompts accept less than the 100-prompt average (2.35 against 2.60 tokens per pass at N = 16), which is why their ratios are below the 100-prompt ones; the 100-prompt ratios above (1.065, 0.703, 1.123) are single runs, good to about ±5%.

**Per-node cost α(N)** = (time of one pass over 1 + N positions ÷ time of a one-token pass − 1) ÷ N, on a 99-token cache, best of 4 round medians of 7, 135M:

| N | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| 1 thread, tree mask: pass ms (one-token pass 49.9 ms) | 66.2 | 71.4 | 106.5 | 131.4 | 127.5 | 157.6 | 225.3 | 349.5 | 682.6 |
| 1 thread, tree mask: α | 0.327 | 0.215 | 0.283 | 0.204 | 0.097 | 0.068 | 0.055 | 0.047 | 0.050 |
| 1 thread, plain chain of N tokens, no custom mask: α | 0.314 | 0.218 | 0.295 | 0.225 | 0.100 | 0.068 | 0.056 | 0.048 | 0.048 |
| 4 threads, tree mask: pass ms (one-token pass 22.5 ms) | 31.3 | 34.9 | 44.0 | 51.9 | 64.0 | 62.3 | 98.0 | 143.8 | 242.0 |
| 4 threads, tree mask: α | 0.393 | 0.277 | 0.240 | 0.164 | 0.115 | 0.055 | 0.053 | 0.042 | 0.038 |
| 4 threads, plain chain: α | 0.232 | 0.235 | 0.226 | 0.146 | 0.079 | 0.061 | 0.049 | 0.039 | 0.039 |

Readings: (a) the tree mask costs the same as a plain chain of the same number of positions, so on this CPU the tree is free relative to a chain of equal size; (b) α is not a constant: the first drafted position costs 0.2–0.4 of a pass, sixteen add 1.6–1.8 passes of cost in total, and beyond 32 positions the cost is linear at about 0.04–0.05 of a pass per position. The linear law c₀(1 + αN) of M7 holds only for N ≥ 32 on this machine, with an offset; (c) the 4-thread values at N = 16 and 32 (64.0 and 62.3 ms) are within the noise of each other.

**SmolLM2-360M, 4 threads, first 100 test prompts (8,100 tokens), same configurations** (`results/p9c_tree_loop_SmolLM2-360M-Instruct_t4.json`):

| Configuration | passes in the loop | passes in the replay | tokens/pass | prompts ≠ 03a reference | ≠ greedy of this run | passes, nodes or accepted lengths ≠ replay | tok/s | ratio to greedy | model ms per pass | α in the loop |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 8,100 | 8,100 | 1.000 | 0 | 0 | 0 | 18.39 | 1 | 51.8 | – |
| bf2, N = 16 | 3,218 | 3,218 | 2.517 | 0 | 0 | 0 | 19.27 | 1.048 | 124.4 | 0.090 |
| bf2, N = 64 | 2,800 | 2,800 | 2.893 | 0 | 0 | 0 | 12.96 | 0.705 | 216.1 | 0.051 |
| M19 chain k = 16 | 3,981 | 3,981 (= M19's loop count) | 2.035 | 0 | 0 | 0 | 15.82 | 0.860 | 123.8 | 0.103 |
| bf2, θ = 0.1 (3.6 nodes/pass) | 3,979 | 3,979 | 2.036 | 0 | 0 | 0 | 23.48 | 1.277 | 81.5 | 0.157 |

The larger model is exact as well, and the chain reproduces M19 both in passes (3,981) and, roughly, in wall-clock (0.86× here, 0.88× in M19). α(N) for the 360M, 4 threads, tree mask (one-token pass 52.4 ms): N = 1: 0.193, 2: 0.120, 4: 0.189, 8: 0.143, 16: 0.082, 32: 0.054, 64: 0.054, 128: 0.044, 256: 0.043; plain chain: 0.242, 0.142, 0.242, 0.180, 0.088, 0.071, 0.059, 0.050, 0.042. Same picture as the 135M: the tree mask costs nothing extra, the first few positions are expensive, and beyond 32 positions each costs 4–5% of a pass. The 360M was not run at 1 thread.

## Step 4. Predicted wall-clock ratio for per-node costs α

**A prediction for hardware where α was not measured (the laptop GPU), not a timing.** Formula of M7 with the drafted nodes in place of k: ratio = tokens ÷ (passes + α · nodes drafted), i.e. every pass costs c₀(1 + α · its nodes); draft cost c_d taken as 0 (measured on this CPU: 5–8 µs per node, 0.1–0.3 ms per pass). bf2 trees, all 300 prompts, cross-fitted. The N grid for this table is 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256.

SmolLM2-135M:

| α | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 | best N | ratio at best N | best threshold tree (nodes/pass) | M15 chain at its best k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (tokens per pass) | 2.03 | 2.32 | 2.56 | 2.79 | 2.99 | 3.16 | 3.31 | – | – | – | 2.09 |
| 0.005 | 1.99 | 2.23 | 2.38 | 2.41 | 2.28 | 1.95 | 1.48 | 24 | **2.42** | 2.43 (θ = 0.01, 29.1) | 1.93 (k = 8) |
| 0.01 | 1.96 | 2.15 | 2.22 | 2.13 | 1.84 | 1.41 | 0.95 | 16 | **2.22** | 2.23 (θ = 0.02, 15.8) | 1.86 (k = 8) |
| 0.02 | 1.88 | 2.01 | 1.95 | 1.72 | 1.33 | 0.91 | 0.55 | 8 | **2.01** | 2.02 (θ = 0.03, 11.3) | 1.75 (k = 4) |
| 0.05 | 1.70 | 1.67 | 1.44 | 1.09 | 0.73 | 0.44 | 0.25 | 6 | **1.70** | 1.75 (θ = 0.1, 4.1) | 1.59 (k = 3) |
| 0.1 (CPU range) | 1.46 | 1.30 | 1.00 | 0.68 | 0.41 | 0.24 | 0.13 | 3 | 1.47 | 1.55 (θ = 0.2, 2.2) | 1.43 (k = 2) |
| 0.2 (CPU range) | 1.14 | 0.90 | 0.62 | 0.38 | 0.22 | 0.12 | 0.07 | 2 | 1.24 | 1.34 (θ = 0.3, 1.5) | 1.24 (k = 1) |

SmolLM2-360M:

| α | N=4 | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 | best N | ratio at best N | best threshold tree (nodes/pass) | M19 chain at its best k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (tokens per pass) | 1.90 | 2.15 | 2.36 | 2.54 | 2.68 | 2.82 | 2.93 | – | – | – | 1.93 |
| 0.005 | 1.87 | 2.07 | 2.19 | 2.20 | 2.05 | 1.74 | 1.31 | 24 | **2.21** | 2.22 (θ = 0.01, 24.8) | 1.79 (k = 8) |
| 0.01 | 1.83 | 1.99 | 2.04 | 1.94 | 1.66 | 1.26 | 0.85 | 16 | **2.04** | 2.05 (θ = 0.02, 13.9) | 1.73 (k = 8) |
| 0.02 | 1.77 | 1.86 | 1.80 | 1.57 | 1.20 | 0.81 | 0.50 | 8 | **1.86** | 1.88 (θ = 0.05, 6.4) | 1.64 (k = 4) |
| 0.05 | 1.59 | 1.55 | 1.33 | 1.00 | 0.66 | 0.39 | 0.22 | 4 | **1.59** | 1.63 (θ = 0.07, 4.8) | 1.49 (k = 3) |
| 0.1 (CPU range) | 1.37 | 1.21 | 0.92 | 0.62 | 0.37 | 0.21 | 0.11 | 3 | 1.39 | 1.47 (θ = 0.2, 1.9) | 1.35 (k = 2) |
| 0.2 (CPU range) | 1.07 | 0.84 | 0.57 | 0.35 | 0.20 | 0.11 | 0.06 | 1 | 1.20 | 1.29 (θ = 0.3, 1.3) | 1.20 (k = 1) |

(The chain column uses k ∈ {1, 2, 3, 4, 8, 16, 32, 64, 128, 256}.)

- **The N that maximises the predicted ratio: 24, 16, 8, 6 (135M) and 24, 16, 8, 4 (360M) for α = 0.005, 0.01, 0.02, 0.05.** The optimum is flat: at α = 0.01 every N from 8 to 32 is within 5% of the best.
- The best N is small. A tree of 64 nodes or more is not the best choice at any α ≥ 0.005; at α = 0.02 a 64-node tree is predicted at 1.33×, below the 4-token chain (1.75×).
- **Rule for the threshold [PROVEN under the M7 cost model, given calibrated path probabilities]:** adding a node with path probability p adds p expected tokens and α passes of cost, so it raises tokens ÷ cost exactly when p > α · S, S being the ratio achieved. The measured optima agree: α = 0.01, S = 2.23 → θ = 0.022 (best measured θ = 0.02); α = 0.05, S = 1.75 → 0.09 (best 0.1); α = 0.005, S = 2.43 → 0.012 (best 0.01). Variable-size trees are 0.4–3% above the best fixed budget at α ≤ 0.05 and 5–8% above at α ≥ 0.1.
- **Check of the prediction against the one machine where α was measured.** With the α measured in the loop of the same run the formula returns the measured ratio by construction, so the independent check uses the microbenchmark pass times instead: predicted ratio = tokens per pass ÷ (pass time at N ÷ one-token pass time). 1 thread: N = 16: 2.597 ÷ (127.5 ÷ 49.9) = 1.02 predicted, 1.065 measured; N = 64: 3.025 ÷ (225.3 ÷ 49.9) = 0.67 predicted, 0.703 measured. 4 threads: 0.91 predicted vs 1.184 measured at N = 16; 0.69 vs 0.856 at N = 64. The 1-thread check agrees within 5%; at 4 threads the prediction from the microbenchmark is 19–23% below the measurement (its one-token pass, 22.5 ms, is 15% faster than the 26.4 ms per pass of greedy in the loop, and its N = 16 point is noisy).

## Extra: store size (p9e)

`results/p9e_store_scaling_<model>.json`; random subsets of the store prompts, 3 seeds below the full store, tables refitted for every subset, all 300 prompts cross-fitted. Tokens per pass:

| Store tokens (135M) | rank 1 | ≤ 16 | M15 chain k=16 | bf2 N=4 | bf2 N=16 | bf2 N=64 | bf2 N=256 |
|---|---|---|---|---|---|---|---|
| 3.5 k | 42.5% | 54.4% | 1.636 | 1.639 | 1.866 | 1.987 | 2.063 |
| 14 k | 45.2% | 60.1% | 1.714 | 1.720 | 1.987 | 2.159 | 2.273 |
| 58 k | 47.9% | 66.2% | 1.808 | 1.812 | 2.156 | 2.385 | 2.548 |
| 232 k | 50.6% | 72.3% | 1.902 | 1.905 | 2.332 | 2.648 | 2.886 |
| 465 k | 52.6% | 75.4% | 1.980 | 1.972 | 2.452 | 2.822 | 3.104 |
| 931 k (full) | 54.5% | 78.1% | 2.056 | 2.032 | 2.563 | 2.992 | 3.310 |
| slope per decade of store tokens (linear fit) | | | 0.164 | 0.158 | 0.281 | 0.402 | 0.501 |
| power-law exponent of (tokens/pass − 1) | | | 0.088 | 0.085 | 0.106 | 0.126 | 0.140 |

360M (1.7 k → 492 k tokens): slopes per decade 0.154 (chain), 0.149 (N = 4), 0.261 (N = 16), 0.355 (N = 64), 0.429 (N = 256); exponents 0.099, 0.093, 0.116, 0.134, 0.147. Full table in `results/p9_tables.md`.

- **Trees steepen the store-size law [MEASURED over 2.4 decades]:** a decade of store adds 0.16 tokens per pass to the chain (M15: 0.161) but 0.28 at 16 nodes, 0.40 at 64 and 0.50 at 256 (135M). The reason is in the rank columns: a decade of store raises rank-1 precision by about 5 points but the share of positions inside the 16-candidate list by about 10 points, and only a tree can use the second number.
- Extrapolations, not measurements: with the logarithmic fit, 10 tokens per pass at N = 256 needs 10^19.5 store tokens (never); with the power-law fit of the accepted length, (9 ÷ 2.31)^(1/0.140) ≈ 16,000 times the present store, about 1.5 × 10^10 tokens, and at N = 256 the pass itself then costs 1 + 256α, so even at α = 0.005 the wall-clock ratio would be 10 ÷ 2.28 ≈ 4.4. The conclusion of M15 stands with trees: a larger self-generated store does not reach 10×. For planning (extrapolation of the linear fits, 2 decades beyond the data): a 100 M-token store would give about 3.1 (N = 16), 3.7 (N = 64) and 4.2 (N = 256) tokens per pass on the 135M.

## Extra: the smaller model's answers as the larger model's store (p9g)

`results/p9g_cross_model_store.json`. Test model SmolLM2-360M (same 300 test prompts; the two models share the tokenizer; every store prompt is disjoint from the test prompts). bf2 trees cross-fitted, all 300 prompts.

| Store | store tokens | rank 1 | ≤ 16 | M19 chain k=16 | bf2 N=16 | bf2 N=64 | bf2 N=256 |
|---|---|---|---|---|---|---|---|
| 360M's own answers (4,999 prompts) | 492 k | 50.7% | 73.7% | 1.903 | 2.358 | 2.683 | 2.932 |
| 135M's answers to the same prompts (4,830 of the 4,999; the 135M run skipped the longest prompts) | 582 k | 47.3% | 71.7% | 1.798 | 2.246 | 2.546 | 2.769 |
| 135M's answers to all its 7,712 store prompts | 931 k | 48.1% | 73.6% | 1.826 | 2.293 | 2.627 | 2.876 |
| own + all 135M answers pooled | 1,423 k | 51.9% | 76.8% | 1.962 | 2.467 | 2.832 | 3.125 |
| human answers to the 4,999 prompts (p9f) | 381 k | 41.2% | 64.0% | – | 2.022 | 2.238 | 2.388 |

- **Another model's answers are a usable store [MEASURED, one pair of models].** On the same prompts the 135M's answers give 0.11–0.16 tokens per pass less than the 360M's own answers (95% of the value), and far more than human answers. Pooled with the own store they add +0.11 / +0.15 / +0.19 at N = 16 / 64 / 256 for 0.46 decade more store, which is what the store-size law of p9e predicts for the same amount of the model's own text (0.261, 0.355, 0.429 per decade × 0.46 = +0.12, +0.16, +0.20). So a store can be grown with the cheaper model without measurable loss when it is added to the model's own answers. In the two generation files the 135M wrote its store at 167 tok/s on 3 threads and the 360M at 85 tok/s on 4 threads (cloud CPU, different thread counts, so only roughly a factor of two).

## Suspicious, or worth a second look

1. **Accepted-length mismatch for the legacy chain in the 1-thread file** (`prompts_with_accept_lengths_unequal_replay = 5` for `legacy_chain16`; passes, drafted nodes and outputs all equal). Cause: the end-of-sequence token of these models is `<|im_end|>`, which also occurs inside every prompt, so a chain copied from the prompt or the store can continue past it ("`<|im_end|>` newline `<|im_start|>` assistant …"). In the last pass the model agreed with those tokens, the loop counted them as accepted nodes and then cut the output at the end token; the replay stops counting at the end of the reference. I changed the loop to count only accepted nodes whose tokens are emitted (`tree_spec.py`), and the 4-thread run, made after the change, shows 0. My own trees never draft below an end token, which is why they showed 0 from the start. No pass count or output was affected.
2. **α on this CPU is strongly non-linear** (see the α(N) table): 0.2–0.4 for the first position, about 0.05 beyond 32. w5 saw the same step between k = 2 and k = 4. The M7 predictions with a single α therefore should not be read as predictions for this CPU; they are for hardware where a pass is bandwidth-bound and extra positions cost a small constant each.
3. **Run-to-run drift.** One full 100-prompt run per thread count and model; ratios within a run are interleaved per prompt. The three-repeat run on 20 prompts puts the spread of a ratio at up to 5%.
4. **The 4-thread microbenchmark is noisy** (pass time at N = 16 above N = 32; one-token pass 15% faster than in the loop). Its α values are good to perhaps ±30% at small N.
5. **The successor tables are large** (459 MB for 931 k store tokens, 490 bytes per token, against 244 MB for the M15 `SuffixStore`): sixteen separate orders are stored. A suffix array with longest-common-prefix intervals would give the same lists in a tenth of the space; not done.
6. **Selection effects and dependence in the tables.** The rank tables are fitted on teacher-forced positions of all kinds, but a tree's root is always a position right after a miss, where the list is worse than average (item 4 of step 2). I tested whether this costs anything by adding to the key how the previous token ranked in its own candidate list (bf4: the root of a pass then gets its own rows). It does not help: bf4 is 0.00–0.03 tokens per pass below bf2 on both models. The match-length buckets already carry that information (after a miss the match is short), and the extra rows only thin the counts. The same holds for the run of consecutive first-candidate hits (bf5): in teacher-forced statistics it separates the hit rate strongly at a fixed match length (135M, match 5–8: 43% after a miss, 81% after 5–8 hits in a row), yet inside a tree a run of hits is already visible as a growing match length, and bf5 is no better than bf2. The measured under-prediction of low-probability nodes (calibration paragraph) is therefore still unexplained; variation between prompts (copy-heavy against open-ended) is my guess, untested.
7. **Same distribution.** Store prompts, fit half and evaluation half are all Dolly-15k prompts. Rank tables fitted on one kind of prompt and used on another were not tested.
8. **Candidate lists are cut at 16** as the brief says. The w = 16 limit (4.39 / 3.65) is a property of that cut and of these two drafters, not of tree speculation in general.

## Things tried that did not help, or helped little

- Conditioning the rank table on the agreement of the top level (bf3): within ±0.03 of bf2, worse at large N.
- Conditioning it on how the previous token ranked (bf4): 0.00–0.03 below bf2. On the run of consecutive first-candidate hits (bf5): 0.00–0.04 below.
- Adding the human answers to the store (`results/p9f_human_store_<model>.json`; bf2, cross-fitted, N = 16 / 64 / 256): 135M own answers 2.563 / 2.992 / 3.310, own + human pooled 2.560 / 2.983 / 3.317 (nothing, as in M15); 360M 2.358 / 2.683 / 2.932 → 2.377 / 2.710 / 2.973 (+0.02 to +0.04; its own-answer store is half the size). Human answers alone, with the context: 2.137 / 2.397 / 2.586 (135M) and 2.022 / 2.238 / 2.388 (360M), against 1.694 and 1.625 for the M15 chain k = 16 with the same human store and the context (`human+context` in the exp03b files): without any self-generated text a 64-node tree still gives 2.2–2.4 tokens per pass.
- A lookup that tolerates one substituted token (`experiments/p9h_skip_lookup_diag.py`, a diagnostic only; not added to the drafter): after a miss the model may have swapped one token and then go on as the stored text does, so the tokens two positions after the previous match are candidates. Measured teacher-forced: of the positions the regular 16-candidate list misses, this lookup's first candidate is right 2.6% of the time and its first four contain the token 6.2% (135M) / 6.5% (360M); after a miss its first candidate is right 10% / 9% of the time, but in two thirds of those cases the regular first candidate is right as well. It would move the 22% / 26% of missed positions by about one point. Not pursued.
- Ordering levels by fitted precision: +0.02 to +0.04 tokens per pass on the 135M, −0.02 to +0.01 on the 360M.
- Fixed tree shapes: every one is below the fitted trees; `full(w,D)` trees are below even the comb.
- Static "N most probable rank paths" as a fixed trie: 0.01–0.03 below the per-pass best-first tree with the same independence model (the fixed trie wastes nodes on candidates that do not exist).

## Honest reading

The question was how many tokens per pass tree-shaped drafts from free drafters give. The answer is 2.5 at 16 nodes and 3.0 at 64 on the 135M (2.4 and 2.7 on the 360M), against 2.06 (1.90) for the chain: a real, tightly measured gain of 1.25× at 16 nodes and 1.4–1.5× at 64, at the price of 6.5 verified positions per emitted token at 16 nodes and 21 at 64 on the 135M (plain greedy: 1; the 16-token chain: 7.5). The gain comes from lower-ranked candidates at short match lengths, where the first candidate is right less than half the time: 18–26% of the accepted tokens were not the first candidate (9–10% the second, 4–5% the third). It grows by about 0.2 tokens per pass per doubling of the tree, slows down, and is capped near 4 by the 22–26% of positions where none of the 16 candidates is the model's token. Those positions are where the model makes a decision that no lookup anticipates; a tree cannot help there, and every pass ends at one.

For wall-clock the tree matters less than the token counts suggest, because every node is paid for. At α = 0.01 the best tree is 16 nodes and 2.2× (chain: 1.86×); at α = 0.05 it is 4–6 nodes and 1.6–1.7× (chain: 1.5–1.6× at 3 tokens). On this CPU, where α is 0.04–0.4, the measured gains are 1.07–1.18× for 16 nodes and 1.12–1.34× for variable trees of 4.4 nodes per pass (M15 measured 1.02× for the 16-token store chain and 1.22× for the context-only chain at 4 threads; the same chain measured here: 0.85× at 1 thread, 0.99× at 4). Whether the GPU of the target laptop sits at α = 0.01 or 0.05 decides between 2.2× and 1.7×; that measurement is still missing (laptop task), and the tree loop here runs unchanged on a GPU.

What the tree does change is the value of a bigger store: 0.28–0.50 tokens per pass per decade of store instead of 0.16. That is still logarithmic. Free-drafter speculation on open chat answers remains a 2–3× technique in passes and a 2× technique in time; the 10× of the grand challenge is not reachable this way, with or without trees.

Level earned: none claimed. All speed ratios above are either token-count ratios (upper bounds on speed-up), predictions from M7, or cloud-CPU timings (0.70–1.34× of plain greedy).

## Files

- Code: `implementations/tree_draft.py`, `implementations/tree_spec.py`; tests `tests/test_tree_draft.py` (10), `tests/test_tree_spec.py` (3); experiments `experiments/p9_common.py`, `p9a_rank_stats.py`, `p9b_tree_replay.py`, `p9c_tree_loop.py`, `p9d_summary.py`, `p9e_store_scaling.py`, `p9f_human_store.py`, `p9g_cross_model_store.py`, `p9h_skip_lookup_diag.py`.
- Results: `results/p9a_rank_stats_<model>.json`, `results/p9b_tree_replay_<model>.json` (includes passes and drafted nodes per prompt for every configuration), `results/p9c_tree_loop_SmolLM2-135M-Instruct_t1.json`, `..._t4.json`, `..._t1_rep3.json`, `results/p9c_tree_loop_SmolLM2-360M-Instruct_t4.json`, `results/p9e_store_scaling_<model>.json`, `results/p9f_human_store_<model>.json`, `results/p9g_cross_model_store.json`, `results/p9h_skip_lookup_diag_<model>.json`, `results/p9_tables.md`.
- No existing code, results file or anything under `research/` was changed. `experiments/setup_cloud.sh` was run unchanged.
