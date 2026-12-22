# Worker p9 notes — multi-draft ("tree") lossless speculation with free index drafts

Branch `main-io9rgj-p9`. Run 2026-12-22 02:24 UTC → 09:00 UTC. Task brief: `experiments/tasks/p9.md`. All four steps are complete for both models.

**Every timing below is "cloud CPU child container, not target hardware"** (4 vCPU, 15 GB RAM, no GPU, torch 2.16.0+cu132 CPU path, transformers 5.27.1, numba 0.68.1). Token and pass counts are hardware-independent and are the primary result. Numbers are read from the result files named beside them; the full tables are in `results/p9_tables.md` (de-duplicated store, the headline) and `results/p9_tables_origstore.md` (the store of M15/M19), both printed from the result files by `experiments/p9d_summary.py`. Predictions and extrapolations are labelled as such.

Prior art treated as known and not claimed: SpecTr (2310.15141), Sequoia (2402.12374), The N-Grammys (2411.03786), SuffixDecoding. What is new here is only the measurement: tokens per weight pass of tree-shaped drafts from this project's free drafters on these two models, as a function of the number of tree nodes.

## Correction applied during the run: test prompts that are also in the store

The parent session reported (by a cross-session message, twice; I acted on it at 06:02 UTC after checking the generation files myself) that some test prompts have a token-identical prompt in the store. Confirmed: Dolly-15k contains some questions more than once under different row ids, so although the test and store rows are disjoint,

- in `results/exp03_gen_SmolLM2-135M-Instruct.json.gz` **8 store entries** have a prompt token-identical to one of **7 test prompts** (test indices 75, 77, 82, 121, 185, 189, 263), and all 8 carry the identical answer;
- in the 360M file **7 store entries** match **6 test prompts** (75, 77, 121, 185, 189, 263), again with identical answers.

For those prompts a "draft" is a replay of the stored answer (the M15 chain needs 8 passes for 128 tokens on test prompt 75 with the original store, 81 without the duplicate). All p9 code now removes every store entry whose prompt token sequence equals a test prompt's (`p9_common.load`, default `P9_STORE=dedup`; `P9_STORE=orig` gives the store exactly as in M15/M19). **Everything below is on the de-duplicated store unless it says "original store".** Every experiment was run on both versions; original-store results are in the files ending `_origstore.json` and in `results/p9_tables_origstore.md`.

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

Reading: the duplicates were worth 0.055 tokens per pass to the M15 chain on the 135M (2.056 → 2.001) and 0.036 on the 360M (1.903 → 1.867), entirely through the 7 / 6 affected prompts (the other 293 prompts of the 135M: 14,419 → 14,422 passes). The trees lose the same proportion, so **the tree ÷ chain ratios are unchanged** (1.25 at 16 nodes, 1.45 / 1.41 at 64, 1.61 / 1.54 at 256). M15 and M19 as published contain this leak; their headline 2.06 and 1.90 become 2.00 and 1.87. The reproduction check of the brief is made on the original store (exact) and repeated on the de-duplicated one (step 2).

Not checked: near-duplicates (the same question with different whitespace or wording). Only token-identical prompts were removed, as instructed.

## Answer in brief

| Tokens per weight pass (all 300 test prompts; fitted trees are cross-fitted between the two halves) | 135M, de-duplicated store (930 k tokens) | 135M, original store | 360M, de-duplicated store (491 k tokens) | 360M, original store |
|---|---|---|---|---|
| plain greedy | 1.00 | 1.00 | 1.00 | 1.00 |
| M15/M19 single chain, 16 drafted tokens | 2.001 | 2.056 (= M15, reproduced exactly) | 1.867 | 1.903 (= M19, reproduced exactly) |
| tree, N = 4 nodes | 1.995 | 2.032 | 1.880 | 1.905 |
| tree, N = 8 | 2.269 | 2.323 | 2.113 | 2.149 |
| tree, N = 16 | **2.503** (95% 2.41–2.62) | 2.563 | **2.315** (2.21–2.45) | 2.358 |
| tree, N = 32 | 2.724 | 2.790 | 2.490 | 2.538 |
| tree, N = 64 | **2.910** (2.79–3.06) | 2.992 | **2.632** (2.49–2.79) | 2.683 |
| tree, N = 128 | 3.075 | 3.162 | 2.764 | 2.817 |
| tree, N = 256 | 3.221 (3.07–3.40) | 3.310 | 2.873 (2.72–3.06) | 2.932 |
| limit of unlimited nodes with these 16-candidate lists | 4.27 | 4.39 | 3.58 | 3.65 |

- A tree of 16 nodes yields 1.25× the tokens per pass of the 16-token chain on the same prompts (paired 95% interval 1.24–1.26 on the 135M, 1.23–1.25 on the 360M); 64 nodes 1.45× / 1.41×; 256 nodes 1.61× / 1.54×. A 4-node tree equals the 16-token chain.
- Each doubling of N adds about 0.2 tokens per pass, and the increment shrinks (135M: +0.27 from 4 to 8 nodes, +0.15 from 128 to 256). It cannot pass 4.3 (135M) or 3.6 (360M), because at 22.6% / 26.8% of positions the model's token is not among the drafter's 16 candidates at all.
- Predicted wall-clock ratio to plain greedy (M7 with N nodes; a prediction, α not measured on the target GPU), 135M: α = 0.005 → 2.36× at N = 24; α = 0.01 → 2.16× at N = 16; α = 0.02 → 1.96× at N = 8; α = 0.05 → 1.67× at N = 4. The chain's own best at the same α: 1.88, 1.82, 1.72, 1.56. So the tree is worth +26%, +19%, +14%, +7% over the chain; it does not change the order of magnitude.
- The real loop with a tree attention mask is exact: on 100 prompts, for both models and both store versions, in every configuration, the output equals plain greedy token for token and the pass counts equal the replay. On this CPU a 16-node tree runs at 1.05× (1 thread) and 1.13× (4 threads) of plain greedy and a 64-node tree at 0.69× / 0.80× (135M); on the 360M at 4 threads 1.03× and 0.69×.
- **Plain statement.** Free-drafter tree speculation takes lossless decoding of these models on chat answers from about 2 tokens per pass (2.00 / 1.87 with the single chain) to 2.5–2.9 tokens per pass at 16–64 nodes (2.3–2.6 on the 360M), with a hard ceiling near 4 for these drafters. In wall-clock terms it is a 2× technique where an extra verified position costs 1–2% of a pass and a 1.6–1.7× technique where it costs 5%. It does not open a route to 10×.

## What was built

`implementations/tree_draft.py` (numba; 10 unit tests in `tests/test_tree_draft.py`):

- **`RankedStore`**: for n = 1..16, every n-gram of the store (same 64-bit hash and same store layout as `suffix_store.SuffixStore`: per store prompt the last 16 prompt tokens, the model's answer, a separator) → its successors by count, ties to the most recent occurrence, top 16. One binary search per n. 458 MB for the 135M store (930 k tokens), 250 MB for the 360M store; not optimised for memory.
- **`candidates()`**: for a context (prompt + output so far, or that plus a hypothetical continuation) the ordered list of up to 16 distinct candidate next tokens. A *level* is (source, n): the running context (successors of earlier occurrences whose preceding n tokens equal the current last n tokens; within a level by count, ties to the most recent) or the store. Levels are visited longest n first, context before store at equal n (the rule of M15); a priority table can replace that order. The list is a pure function of the tokens before the position, so trees are drafted for hypothetical continuations exactly as for real ones, and the offline replay and the real loop share the code. A lookup costs 2–4 µs on this machine (store + context; `microseconds_per_lookup_this_machine` in the p9a files).
- **Trees** (`TreeDrafter`), one per weight pass:
  - `static`: a fixed prefix-closed set of rank paths as a trie (chains, `full(w,D)`, `comb(w,D)`, "the N most probable rank paths"). Rank paths whose candidate does not exist are simply missing.
  - `bestfirst`: the N candidate nodes with the highest path score ∏ P[key, rank], built per pass with a heap over the candidates that exist. `key` is a feature of the context a candidate list belongs to: none (bf0, independence), the longest match length (bf1), the pair of context-match and store-match buckets, 8 × 8 (bf2), that plus the agreement of the top level's successors (bf3), bf2 plus how the previous token ranked in its own list (first, lower, absent; bf4), or bf2 plus the number of tokens in a row before the context's end that were first-candidate hits (bf5). P is a table of rank frequencies fitted by counting on teacher-forced positions (`fit_tables`; additive smoothing towards the unconditional table, for bf3–bf5 towards the bf2 table). Under such a model the expected number of accepted tokens is the sum of the node probabilities, so the N most probable nodes are the optimal N-node tree; this is the same objective as Sequoia's dynamic programme and is not claimed.
  - `bestfirst` with a score threshold θ instead of a budget: variable-size trees (large when the context is predictable, small when it is not).
  - `legacy`: the M15 chain (calls `suffix_store` unchanged), used for the reproduction check.
  - No node is drafted below an end-of-sequence token or beyond the remaining token budget.
- **`replay()`**: a pass at position t accepts the longest root path equal to the known greedy output y[t:], and emits that many tokens plus one.

`implementations/tree_spec.py` (3 tests in `tests/test_tree_spec.py`, on a tiny randomly initialised Llama, no downloaded weights): the real loop. Input of a pass = [tokens not yet in the cache] + [all tree nodes]; a node sits at position prefix length + depth − 1 and attends to the cache, the uncached tail and its own ancestors (4-D boolean attention mask, which transformers 5.27 passes through unchanged; the rotary positions come from `position_ids`). After the pass the cache entries of the accepted path are gathered out of the tree block (`index_select` on every layer's keys and values; a plain crop when the path is a contiguous prefix), the rest are dropped. No recomputation of accepted entries was needed; the recompute fallback of the brief exists as `recompute_path=True` and is tested but was not used. Tests: a tree pass gives the same logits as separate sequential passes over every root path; changing one node changes the outputs of exactly that node and its descendants; the gathered cache equals a sequential cache; the loop reproduces plain greedy and the replay's passes, drafted nodes and accepted lengths in six configurations (no drafts, two best-first trees, a comb, the legacy chain, the recompute fallback).

Experiments: `experiments/p9a_rank_stats.py` (step 1), `p9b_tree_replay.py` (step 2), `p9c_tree_loop.py` (step 3), `p9d_summary.py` (tables), `p9e_store_scaling.py`, `p9f_human_store.py`, `p9g_cross_model_store.py` and `p9h_skip_lookup_diag.py` (extras), `p9_common.py` (shared loading with the de-duplication, bootstrap).

Fit / evaluation split: test prompts [150:300] are half A, [0:150] half B. Everything fitted (rank tables, the choice of the best fixed shape, level priorities) is fitted on one half and evaluated on the other; both directions were run and their pass counts added give the "cross-fitted, all 300 prompts" rows. Fixed shapes and chains need no fitting. Intervals are bootstrap 95% over prompts (1,000 resamples).

## Commands and wall-clock

All scripts take the store version from the environment: nothing or `P9_STORE=dedup` for the de-duplicated store (output files without suffix), `P9_STORE=orig` for the original store (files ending `_origstore.json`).

| Step | Command (from the repository root) | Wall-clock |
|---|---|---|
| Setup | `bash experiments/setup_cloud.sh` | 02:24 → 02:29 UTC, 94 tests passed |
| 1 | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/p9a_rank_stats.py SmolLM2-135M-Instruct` (and `SmolLM2-360M-Instruct`) | 10 s, 6 s |
| 2 | `... experiments/p9b_tree_replay.py <model>` | 407 s, 326 s (four runs in parallel) |
| 3a | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 nohup .venv/bin/python experiments/p9c_tree_loop.py models/SmolLM2-135M-Instruct 100 1 "cloud CPU child container (4 vCPU), 1 thread, not target hardware" t1 greedy,bf2_N16,bf2_N64,legacy_chain16,bf2_thr0.1` | 3,511 s (original store: 3,184 s) |
| 3b | same with `OMP_NUM_THREADS=4`, third argument `4`, tag `t4` | 1,480 s (original store: 1,299 s) |
| 3c | same for `models/SmolLM2-360M-Instruct`, 4 threads, tag `t4` | 2,392 s (original store: 2,456 s) |
| 3d | 135M, 1 thread, first 20 prompts decoded 3 times: `... p9c_tree_loop.py models/SmolLM2-135M-Instruct 20 1 "<label>" t1_rep3 greedy,bf2_N16,bf2_N64,bf2_thr0.1 3` | 1,560 s (original store: 1,744 s) |
| extra | `... experiments/p9e_store_scaling.py <model>` | 236 s, 177 s |
| extra | `... experiments/p9f_human_store.py <model>`, `p9h_skip_lookup_diag.py <model>` | about 1 min each |
| extra | `... experiments/p9g_cross_model_store.py` | 81 s |
| tables | `.venv/bin/python experiments/p9d_summary.py > results/p9_tables.md`; `... p9d_summary.py _origstore > results/p9_tables_origstore.md` | 1 s each |
| tests | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m pytest tests -q` | 107 passed (94 existing + 13 new) |

The timed runs (3a–3d, on either store) ran alone on the machine, one at a time (apart from git commands and the one-second table script). Within a run the configurations are interleaved prompt by prompt, so drift of the shared machine affects all of them alike.

## Step 1. Rank of the model's token in the candidate list

Teacher-forced along the greedy outputs, all 300 prompts (`results/p9a_rank_stats_<model>.json`).

**SmolLM2-135M**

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

**SmolLM2-360M**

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

What a tree can exploit: the second to sixteenth candidates hold 24.4% (135M) / 23.6% (360M) of the positions, about as many as are absent (22.6% / 26.8%). Rank 2 alone holds 8.2% / 7.6%. The mass beyond rank 1 sits at short matches: at match length 1–4 the list contains the token 60–75% of the time on the 135M (54–73% on the 360M) but its first entry is right only 26–48% of the time; at match length 16 the first entry is right 94–95% of the time and width adds nothing.

Other observations from the same files:

- At the same match length a context match is about twice as precise as a store match (first candidate correct, 135M: n = 2: 50% vs 26%; n = 4: 70% vs 37%; n = 8: 87% vs 44%; n = 16: 97% vs 89%). The M15 rule "longest match wins" therefore undervalues short context matches. (With the original store the n = 16 store value was 95%: the replayed answers sat there.)
- Ordering the levels by their measured precision instead (fitted on one half, measured on the other) raises rank 1 by 0.2–1.0 points and leaves ≤ 16 unchanged within ±1 point. Small.
- Agreement of the top level (135M): a single match 48.6% of positions, first candidate right 66.1%; several matches all with the same successor 12.8%, 81.8%; a majority successor 16.8%, 39.7%; no majority 21.8%, 17.2%.

## Step 2. Tokens per weight pass versus tree size (offline replay)

`results/p9b_tree_replay_<model>.json` (de-duplicated store), `..._origstore.json` (original store).

**Check against M15 / M19.** On the original store the legacy chain through the new harness gives exactly the pass counts of `results/exp03b_replay_*.json` for all 15 combinations checked per model (sources self+context, context, self; k = 4, 8, 16, 32, 64): 135M, self+context: 15,776 / 14,883 / 14,470 / 14,313 / 14,251 passes = 1.886 / 1.999 / 2.056 / 2.079 / 2.088 tokens per pass; 360M: 13,624 / 12,914 / 12,608 / 12,482 / 12,428 = 1.761 / 1.858 / 1.903 / 1.922 / 1.930 (`m15_check.all_identical = true` in both `_origstore` files). On the de-duplicated store the same chains give:

- 135M: M15/M19 check (legacy chain through the tree harness, all 300 prompts; exp03b used the original store): all pass counts identical to exp03b = False; k=4: 16081 passes here, 15776 in exp03b (1.8504 vs 1.8862); k=8: 15244 passes here, 14883 in exp03b (1.9520 vs 1.9994); k=16: 14871 passes here, 14470 in exp03b (2.0010 vs 2.0565); k=32: 14737 passes here, 14313 in exp03b (2.0192 vs 2.0790); k=64: 14687 passes here, 14251 in exp03b (2.0261 vs 2.0881).
- 360M: M15/M19 check (legacy chain through the tree harness, all 300 prompts; exp03b used the original store): all pass counts identical to exp03b = False; k=4: 13814 passes here, 13624 in exp03b (1.7368 vs 1.7610); k=8: 13141 passes here, 12914 in exp03b (1.8257 vs 1.8578); k=16: 12851 passes here, 12608 in exp03b (1.8669 vs 1.9029); k=32: 12742 passes here, 12482 in exp03b (1.8829 vs 1.9221); k=64: 12695 passes here, 12428 in exp03b (1.8899 vs 1.9305).

**All 300 prompts, cross-fitted, SmolLM2-135M** (29,757 tokens; in the full/comb rows the shape is the best one on these same prompts):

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

Evaluation half B alone (fitted on A; this is the split the brief asks for), bf2: 1.967 / 2.236 / 2.462 (2.32–2.62) / 2.668 / 2.849 (2.67–3.06) / 3.009 / 3.159 (2.96–3.41); M15 chain on B: 1.814 / 1.908 / 1.951 / 1.966 / 1.971 / 1.973 / 1.973. Half A fitted on B, bf2: 2.023 / 2.301 / 2.543 / 2.778 / 2.971 / 3.140 / 3.282. The half-B and half-A tables with every tree are in `results/p9_tables.md`.

**All 300 prompts, cross-fitted, SmolLM2-360M** (23,992 tokens):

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

Evaluation half B alone (fitted on A), bf2: 1.918 / 2.161 / 2.369 (2.21–2.56) / 2.550 / 2.701 (2.51–2.95) / 2.846 / 2.960 (2.73–3.25); half A fitted on B: 1.843 / 2.067 / 2.264 / 2.433 / 2.567 / 2.688 / 2.792.

Readings:

1. **Fitted trees beat every fixed shape at every size.** At 16 nodes on half B (135M, shapes picked on half A): re-queried chain 2.03, best full tree 2.05, best comb 2.22, most probable paths under independence 2.34, bf2 2.46. The fixed shapes waste nodes on candidates that are rarely right at that depth; the comb is the best of them and its best width grows with N (2, 2, 4, 4, 8, 8, 16).
2. **Conditioning on match length is worth about +0.1 tokens per pass** over independence (bf1 over bf0: +0.04 to +0.12, growing with N). The second match length adds 0.02–0.05 (bf2 over bf1). The agreement feature adds nothing (bf3 within ±0.03 of bf2, below it at large N on both models), and neither do the two features aimed at dependence along the path (bf4, bf5: equal to bf2 at small N, 0.01–0.03 below at N ≥ 32). The fitted level order adds 0.02–0.04 on the 135M and nothing on the 360M (−0.01 to +0.01).
3. **Shape of the bf2 trees** (135M, half B): N = 16: 5.4 nodes at depth 1, mean greatest depth 6.3; N = 64: 11.0 and 13.4; N = 256: 12.6 and 23.3. Of the accepted tokens 80% (N = 16) to 73% (N = 256) were rank-1 candidates, 9–10% rank 2, 5% rank 3.
4. **Passes that accept nothing** fall from 64% (M15 chain) to 39% (N = 16), 34% (N = 64) and 33–34% (N = 256) on the 135M; 68% → 44–46% → 40–41% → 40–41% on the 360M. They stop falling well above the 22.6% / 26.8% of positions where the list misses the token: a pass starts right after a miss, and those positions are harder than average (after a token that was not a first-candidate hit, the first candidate is right 36% / 32% of the time, against 53% / 50% over all positions; `results/p9h_skip_lookup_diag_<model>.json`). Passes per token (the "decision fraction" of M15): 50.0% → 40.0% → 34.4% → 31.0% on the 135M; 53.6% → 43.2% → 38.0% → 34.8% on the 360M.
5. **Limit of large N.** A full tree of width w and unlimited depth (a pass ends only when the token is not among the first w candidates): w = 1: 2.11, w = 2: 2.54, w = 4: 3.08, w = 8: 3.68, w = 16: 4.27 on the 135M; 1.96, 2.29, 2.71, 3.16, 3.58 on the 360M. With 256 nodes the trees reach 75% (135M) and 80% (360M) of the w = 16 limit.
6. **Both drafters are needed.** Context-only trees saturate at 1.7 (135M) and store-only trees reach 2.14 at 256 nodes; together 3.22.
7. **By task** (all 300 prompts, tokens per pass). The relative gain is similar on every task (about 1.2–1.3× at 16 nodes, 1.4–1.5× at 64); copy-heavy tasks stay the best in absolute terms. The de-duplication lowered general QA, open QA and creative writing (the affected prompts are of those kinds) and left the copy-heavy tasks unchanged.

   135M:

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

   360M:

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

8. **A drafter side result.** Re-querying the drafter after every drafted token instead of copying the continuation of one match is worth +0.07 on its own (16-node chain: 2.075 vs 2.001 on the 135M, 1.932 vs 1.867 on the 360M).

**Calibration of the fitted path probabilities** (bf2, half B, tables from half A; `tree_shape_bf2_fit_A_eval_B.*.calibration`). Expected accepted tokens per pass under the table against measured: 135M: 1.44 vs 1.47 (N = 16), 1.73 vs 1.86 (N = 64), 1.91 vs 2.17 (N = 256); 360M: 1.29 vs 1.38, 1.48 vs 1.72, 1.58 vs 1.98. Nodes with a path probability above 0.1 are accepted as often as the table says (within about 6%); nodes below 0.05 are accepted more often than it says, by 5–12% in the 16-node trees and by 15–45% (135M) or 25–65% (360M) in the 256-node trees (135M, N = 256: mean score 0.0031 → accepted 0.0044; 0.031 → 0.037). So acceptance along a path is positively dependent beyond what the match lengths carry, and the product model is conservative for deep and low-ranked nodes. Three attempts to capture that dependence in the key (bf3, bf4, bf5) recovered nothing. A monotone recalibration would not change a fixed-budget tree (the N best nodes stay the same); it shifts the meaning of θ for threshold trees.

**Variable-size trees** (bf2, every node whose path probability is at least θ; 135M, cross-fitted): θ = 0.1 → 2.04 tokens per pass at 3.9 nodes per pass; 0.05 → 2.25 at 7.2; 0.02 → 2.50 at 15.3; 0.01 → 2.70 at 28.4; 0.005 → 2.86 at 49.3; 0.002 → 3.04 at 102; 0.001 → 3.15 at 177. At equal mean size they are 0.01–0.05 tokens per pass above the fixed budget (2.04 at 3.9 nodes against 1.995 for N = 4).

## Step 3. The real loop

`results/p9c_tree_loop_<model>_<tag>.json` (de-duplicated store) and `..._origstore.json` (original store). First 100 test prompts (all in half B; rank tables fitted on half A): 9,607 tokens for the 135M, 8,100 for the 360M. Configurations: plain greedy through the same code path; bf2 with 16 and 64 nodes (the best tree of step 2 with the default level order; the fitted level order is 0.02–0.03 higher on the 135M at these sizes and not higher on the 360M, bf3–bf5 are not higher); the M15 chain k = 16 through the tree-mask path; bf2 with threshold θ = 0.1 (about 4 nodes per pass, the size the CPU's α favours).

The loop was run twice: first on the original store (before the correction), then again in full on the de-duplicated store. Both are reported; the de-duplicated runs are the headline.

**De-duplicated store** (tables printed by `p9d_summary.py`; "≠ reference" = prompts whose output differs from the 03a greedy reference, "≠ greedy this run" = from the plain greedy output of the same run, "passes ≠ replay" = prompts whose passes or drafted nodes differ from the offline replay, "accept lengths ≠ replay" = prompts where the accepted length of any single pass differs):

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

Readings:

- **Exact in all three runs.** 0 of 100 prompts differ from the 03a reference or from the run's own plain greedy output, in every configuration; passes, drafted nodes and the accepted length of every single pass equal the offline replay (135M: 3,820 / 3,298 / 4,824 / 4,659 passes for N = 16 / N = 64 / chain / θ = 0.1; 360M: 3,282 / 2,860 / 4,061 / 4,069). On these 100 prompts the trees give 2.515 and 2.913 tokens per pass on the 135M (chain 1.992) and 2.468 and 2.832 on the 360M (chain 1.995).
- The accepted path was non-contiguous in the tree block (so the cache gather was needed) in 1,340 of 3,820 passes at N = 16 and 1,577 of 3,298 at N = 64 on the 135M; 1,044 of 3,282 and 1,251 of 2,860 on the 360M.
- **Wall-clock on this CPU, ratio to plain greedy of the same run** (N = 16 / N = 64 / chain k = 16 / θ = 0.1): 135M, 1 thread: 1.054 / 0.685 / 0.827 / 1.093; 135M, 4 threads: 1.128 / 0.802 / 0.925 / 1.247; 360M, 4 threads: 1.030 / 0.693 / 0.876 / 1.265. The original-store runs gave 1.065 / 0.703 / 0.847 / 1.123, 1.184 / 0.856 / 0.985 / 1.339 and 1.048 / 0.705 / 0.860 / 1.277: the same picture, 1–7% higher (replayed answers on the affected prompts among these 100, plus drift between runs). With the store, the 16-token chain is slower than plain greedy on this machine (0.83–0.93×); the 16-node tree is not (1.03–1.13×), and the small variable trees are the best (1.09–1.27×).
- Overheads per pass (135M, 1 thread): drafting the tree 0.13 ms at N = 16 and 0.34 ms at N = 64, building inputs and mask 0.26 / 0.35 ms, cache gather or crop 0.82 / 1.12 ms; together 0.8% and 0.7% of the model time of a pass.
- **α(N)**: (a) the tree mask costs the same as a plain chain of the same number of positions, so a tree is free relative to a chain of equal size; (b) α is not a constant: the first drafted position costs 0.2–0.3 of a pass, sixteen add about 1.5–1.6 passes of cost in total, and beyond 32 positions the cost is roughly linear at 0.03–0.06 of a pass per position. In the loop α is 0.08–0.09 at 16 nodes and 0.04–0.05 at 64 on both models; (c) the microbenchmark of the 360M de-duplicated run has an unreliable baseline: its one-token pass (56.6 ms, best of four round medians 67.3 / 59.5 / 56.6 / 69.5) is above the 55.7 ms it measured for two positions and above the 50.3 ms per greedy pass in the loop, so its α(1) is negative and all its α are too low. The original-store run of the 360M (baseline 52.4 ms) gave α = 0.193, 0.120, 0.189, 0.143, 0.082, 0.054, 0.054, 0.044, 0.043 for N = 1, 2, 4, …, 256; use those.
- **Check of the M7 prediction on the one machine where α was measured**, using the microbenchmark pass times (independent of the loop): predicted ratio = tokens per pass ÷ (pass time at N ÷ one-token pass time). 135M, 1 thread: N = 16: 2.515 ÷ (126.9 ÷ 48.5) = 0.96 predicted, 1.054 measured; N = 64: 2.913 ÷ (221.3 ÷ 48.5) = 0.64 predicted, 0.685 measured. 4 threads: 1.01 predicted vs 1.128 measured at N = 16; 0.65 vs 0.802 at N = 64. The predictions are 7–20% low: the microbenchmark's one-token pass (48.5 ms, 22.6 ms) is faster than a greedy pass in the loop (61.3 ms, 28.7 ms). The in-loop α is the better number for this machine.
- **Repeat (best-of-3 protocol)**, 135M, 1 thread, first 20 prompts (1,919 tokens) decoded three times (table `..._t1_rep3.json` above; outputs and pass counts again identical to the reference and the replay in all three repeats): plain greedy 18.65 / 17.86 / 18.27 tok/s; ratio to the greedy of the same repeat 0.958 / 0.962 / 0.961 at N = 16, 0.632 / 0.640 / 0.635 at N = 64, 1.022 / 1.049 / 1.013 for θ = 0.1. A ratio repeats to ±2% here (±3% in the original-store repeat). These 20 prompts accept less than the 100-prompt average (2.35 against 2.52 tokens per pass at N = 16), which is why their ratios are below the 100-prompt ones; the 100-prompt ratios are single runs, good to a few percent.

**Original store** (run before the correction; same code, same prompts, same machine):

| Run | configuration | passes in the loop = replay | tokens/pass | prompts ≠ reference / ≠ greedy / passes ≠ replay | tok/s | ratio to greedy | model ms per pass | α in the loop |
|---|---|---|---|---|---|---|---|---|
| 135M, 1 thread | greedy | 9,607 | 1.000 | 0 / 0 / 0 | 17.03 | 1 | 56.6 | – |
| | bf2, N = 16 | 3,699 | 2.597 | 0 / 0 / 0 | 18.14 | 1.065 | 137.6 | 0.091 |
| | bf2, N = 64 | 3,176 | 3.025 | 0 / 0 / 0 | 11.98 | 0.703 | 245.5 | 0.053 |
| | M15 chain k = 16 | 4,655 (= M15's loop count) | 2.064 | 0 / 0 / 0 | 14.43 | 0.847 | 138.6 | 0.104 |
| | bf2, θ = 0.1 (4.4 nodes/pass) | 4,487 | 2.141 | 0 / 0 / 0 | 19.12 | 1.123 | 107.6 | 0.206 |
| 135M, 4 threads | greedy | 9,607 | 1.000 | 0 / 0 / 0 | 36.76 | 1 | 26.4 | – |
| | bf2, N = 16 | 3,699 | 2.597 | 0 / 0 / 0 | 43.51 | 1.184 | 57.2 | 0.074 |
| | bf2, N = 64 | 3,176 | 3.025 | 0 / 0 / 0 | 31.47 | 0.856 | 92.9 | 0.040 |
| | M15 chain k = 16 | 4,655 | 2.064 | 0 / 0 / 0 | 36.21 | 0.985 | 55.0 | 0.078 |
| | bf2, θ = 0.1 | 4,487 | 2.141 | 0 / 0 / 0 | 49.23 | 1.339 | 41.6 | 0.131 |
| 360M, 4 threads | greedy | 8,100 | 1.000 | 0 / 0 / 0 | 18.39 | 1 | 51.8 | – |
| | bf2, N = 16 | 3,218 | 2.517 | 0 / 0 / 0 | 19.27 | 1.048 | 124.4 | 0.090 |
| | bf2, N = 64 | 2,800 | 2.893 | 0 / 0 / 0 | 12.96 | 0.705 | 216.1 | 0.051 |
| | M19 chain k = 16 | 3,981 (= M19's loop count) | 2.035 | 0 / 0 / 0 | 15.82 | 0.860 | 123.8 | 0.103 |
| | bf2, θ = 0.1 (3.6 nodes/pass) | 3,979 | 2.036 | 0 / 0 / 0 | 23.48 | 1.277 | 81.5 | 0.157 |

On the original store the chain through the tree-mask path reproduces the loop pass counts of M15 (4,655) and M19 (3,981) exactly, and M19's wall-clock roughly (0.86× here, 0.88× there). The repeat run on the original store (20 prompts decoded three times, 1 thread; `..._t1_rep3_origstore.json`) gave ratios to greedy of 0.981 / 0.980 / 0.952 (N = 16), 0.609 / 0.644 / 0.656 (N = 64), 1.034 / 0.987 / 1.021 (θ = 0.1) in the three repeats, plain greedy 16.50 / 16.06 / 16.40 tok/s: a ratio repeats to about ±3%.

"α in the loop" = (model seconds per pass after the prompt pass ÷ the same for greedy − 1) ÷ nodes per pass. "Per-node cost α(N)" in the tables = (time of one pass over 1 + N positions ÷ time of a one-token pass − 1) ÷ N, on a 99-token cache, best of 4 round medians of 7 passes; "plain chain" is a causal chain of N tokens without a custom mask.

## Step 4. Predicted wall-clock ratio for per-node costs α

**A prediction for hardware where α was not measured (the laptop GPU), not a timing.** Formula of M7 with the drafted nodes in place of k: ratio = tokens ÷ (passes + α · nodes drafted), i.e. every pass costs c₀(1 + α · its nodes); draft cost c_d taken as 0 (measured on this CPU: 5–8 µs per node, 0.1–0.3 ms per pass). bf2 trees, all 300 prompts, cross-fitted, de-duplicated store. The chain column uses k ∈ {1, 2, 3, 4, 8, 16, 32, 64, 128, 256}.

SmolLM2-135M, the best choice for each α:

| α | bf2, best fixed N | predicted ratio | tok/pass there | bf2 by threshold, best θ | predicted ratio | nodes/pass there | M15 chain, best k | predicted ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | N=24 | 2.36 | 2.63 | θ=0.01 | 2.37 | 28.4 | k=8 | 1.88 |
| 0.01 | N=16 | 2.16 | 2.50 | θ=0.02 | 2.17 | 15.3 | k=8 | 1.82 |
| 0.02 | N=8 | 1.96 | 2.27 | θ=0.03 | 1.97 | 11.1 | k=4 | 1.72 |
| 0.05 | N=4 | 1.67 | 2.00 | θ=0.1 | 1.71 | 3.9 | k=3 | 1.56 |
| 0.1 | N=3 | 1.45 | 1.88 | θ=0.2 | 1.52 | 2.1 | k=2 | 1.41 |
| 0.2 | N=1 | 1.23 | 1.47 | θ=0.3 | 1.32 | 1.4 | k=1 | 1.23 |

SmolLM2-135M, predicted ratio for every N:

| α | N=1 | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=24 | N=32 | N=48 | N=64 | N=96 | N=128 | N=192 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (tokens/pass) | 1.47 | 1.71 | 1.88 | 2.00 | 2.15 | 2.27 | 2.40 | 2.50 | 2.63 | 2.72 | 2.83 | 2.91 | 3.01 | 3.08 | 3.17 | 3.22 |
| 0.005 | 1.47 | 1.69 | 1.85 | 1.96 | 2.09 | 2.18 | 2.27 | 2.32 | 2.36 | 2.36 | 2.30 | 2.22 | 2.05 | 1.90 | 1.64 | 1.44 |
| 0.01 | 1.46 | 1.68 | 1.82 | 1.92 | 2.03 | 2.10 | 2.15 | 2.16 | 2.13 | 2.07 | 1.93 | 1.79 | 1.56 | 1.37 | 1.11 | 0.92 |
| 0.02 | 1.45 | 1.64 | 1.77 | 1.85 | 1.93 | 1.96 | 1.94 | 1.91 | 1.79 | 1.68 | 1.46 | 1.30 | 1.05 | 0.88 | 0.67 | 0.54 |
| 0.05 | 1.40 | 1.56 | 1.63 | 1.67 | 1.66 | 1.63 | 1.51 | 1.40 | 1.21 | 1.06 | 0.85 | 0.71 | 0.53 | 0.43 | 0.31 | 0.24 |
| 0.1 | 1.34 | 1.43 | 1.45 | 1.43 | 1.36 | 1.27 | 1.10 | 0.97 | 0.79 | 0.66 | 0.50 | 0.40 | 0.29 | 0.23 | 0.16 | 0.12 |
| 0.2 | 1.23 | 1.23 | 1.18 | 1.12 | 0.99 | 0.88 | 0.72 | 0.61 | 0.46 | 0.38 | 0.27 | 0.22 | 0.15 | 0.12 | 0.08 | 0.06 |

SmolLM2-360M, the best choice for each α:

| α | bf2, best fixed N | predicted ratio | tok/pass there | bf2 by threshold, best θ | predicted ratio | nodes/pass there | M15 chain, best k | predicted ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | N=24 | 2.17 | 2.42 | θ=0.01 | 2.18 | 24.3 | k=8 | 1.76 |
| 0.01 | N=12 | 2.01 | 2.24 | θ=0.02 | 2.02 | 13.7 | k=8 | 1.70 |
| 0.02 | N=8 | 1.83 | 2.11 | θ=0.05 | 1.84 | 6.2 | k=4 | 1.61 |
| 0.05 | N=4 | 1.57 | 1.88 | θ=0.07 | 1.61 | 4.7 | k=3 | 1.47 |
| 0.1 | N=3 | 1.38 | 1.78 | θ=0.2 | 1.45 | 1.9 | k=2 | 1.34 |
| 0.2 | N=1 | 1.20 | 1.43 | θ=0.3 | 1.27 | 1.2 | k=1 | 1.19 |

SmolLM2-360M, predicted ratio for every N:

| α | N=1 | N=2 | N=3 | N=4 | N=6 | N=8 | N=12 | N=16 | N=24 | N=32 | N=48 | N=64 | N=96 | N=128 | N=192 | N=256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (tokens/pass) | 1.43 | 1.64 | 1.78 | 1.88 | 2.02 | 2.11 | 2.24 | 2.32 | 2.42 | 2.49 | 2.57 | 2.63 | 2.71 | 2.76 | 2.83 | 2.87 |
| 0.005 | 1.42 | 1.63 | 1.76 | 1.84 | 1.97 | 2.03 | 2.12 | 2.15 | 2.17 | 2.16 | 2.09 | 2.01 | 1.85 | 1.71 | 1.47 | 1.29 |
| 0.01 | 1.42 | 1.61 | 1.73 | 1.81 | 1.91 | 1.96 | 2.01 | 2.00 | 1.96 | 1.90 | 1.76 | 1.63 | 1.41 | 1.24 | 0.99 | 0.83 |
| 0.02 | 1.40 | 1.58 | 1.68 | 1.74 | 1.81 | 1.83 | 1.82 | 1.77 | 1.65 | 1.54 | 1.33 | 1.18 | 0.95 | 0.80 | 0.60 | 0.49 |
| 0.05 | 1.36 | 1.50 | 1.55 | 1.57 | 1.57 | 1.52 | 1.41 | 1.30 | 1.12 | 0.98 | 0.77 | 0.64 | 0.48 | 0.39 | 0.28 | 0.22 |
| 0.1 | 1.30 | 1.37 | 1.38 | 1.35 | 1.28 | 1.19 | 1.03 | 0.91 | 0.73 | 0.61 | 0.46 | 0.37 | 0.26 | 0.21 | 0.15 | 0.11 |
| 0.2 | 1.20 | 1.18 | 1.12 | 1.05 | 0.93 | 0.83 | 0.67 | 0.56 | 0.43 | 0.35 | 0.25 | 0.20 | 0.14 | 0.11 | 0.07 | 0.06 |

- **The N that maximises the predicted ratio: 24, 16, 8, 4 (135M) and 24, 12, 8, 4 (360M) for α = 0.005, 0.01, 0.02, 0.05**, giving 2.36 / 2.16 / 1.96 / 1.67 (135M) and 2.17 / 2.01 / 1.83 / 1.57 (360M). The optimum is flat: at α = 0.01 every N from 8 to 32 is within 5% of the best. (With the original store the same table read 2.42 / 2.22 / 2.01 / 1.70 and 2.21 / 2.04 / 1.86 / 1.59.)
- The best N is small. A tree of 64 nodes or more is not the best choice at any α ≥ 0.005; at α = 0.02 a 64-node tree is predicted at 1.30× on the 135M, below the 4-token chain (1.72×).
- **Rule for the threshold [PROVEN under the M7 cost model, given calibrated path probabilities]:** adding a node with path probability p adds p expected tokens and α passes of cost, so it raises tokens ÷ cost exactly when p > α · S, S being the ratio achieved. The measured optima agree: α = 0.01, S = 2.17 → θ = 0.022 (best measured θ = 0.02); α = 0.05, S = 1.71 → 0.086 (best 0.1); α = 0.005, S = 2.37 → 0.012 (best 0.01). Variable-size trees are 0.4–3% above the best fixed budget at α ≤ 0.05 and 5–8% above at α ≥ 0.1.
- These single-α predictions should not be read as predictions for this CPU, where the cost of a pass is far from linear in the number of positions (step 3).

## Extra: store size (p9e)

`results/p9e_store_scaling_<model>.json`; random subsets of the (de-duplicated) store prompts, 3 seeds below the full store, tables refitted for every subset, all 300 prompts cross-fitted.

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

- **Trees steepen the store-size law [MEASURED over 2.4 decades]:** a decade of store adds 0.15 tokens per pass to the chain (M15 reported 0.161 with the duplicated prompts in the store; on the original store I measure 0.164) but 0.27 at 16 nodes, 0.38 at 64 and 0.47 at 256 (135M); 0.14 → 0.25 / 0.34 / 0.41 on the 360M. The reason is in the rank columns: a decade of store raises rank-1 precision by about 4 points but the share of positions inside the 16-candidate list by about 9 points, and only a tree can use the second number.
- Extrapolations, not measurements: with the logarithmic fit, 10 tokens per pass at N = 256 needs 10^20 store tokens on the 135M (never); with the power-law fit of the accepted length, (9 ÷ 2.22)^(1/0.133) ≈ 37,000 times the present store, about 3.4 × 10^10 tokens, and at N = 256 the pass itself then costs 1 + 256α, so even at α = 0.005 the wall-clock ratio would be 10 ÷ 2.28 ≈ 4.4. The conclusion of M15 stands with trees: a larger self-generated store does not reach 10×. For planning (extrapolation of the linear fits, 2 decades beyond the data): a 100 M-token store would give about 3.0 (N = 16), 3.65 (N = 64) and 4.1 (N = 256) tokens per pass on the 135M.

## Extra: the smaller model's answers as the larger model's store (p9g)

`results/p9g_cross_model_store.json`. Test model SmolLM2-360M (same 300 test prompts; the two models share the tokenizer; no store prompt equals a test prompt). bf2 trees cross-fitted, all 300 prompts.

| Store | store tokens | rank 1 | ≤ 16 | M19 chain k=16 | bf2 N=16 | bf2 N=64 | bf2 N=256 |
|---|---|---|---|---|---|---|---|
| 360M's own answers (4,992 prompts) | 491 k | 49.6% | 73.2% | 1.867 | 2.315 | 2.632 | 2.873 |
| 135M's answers to the same prompts (4,823 of them; the 135M run skipped the longest prompts) | 581 k | 47.2% | 71.6% | 1.793 | 2.241 | 2.540 | 2.761 |
| 135M's answers to all its 7,704 store prompts | 930 k | 48.0% | 73.5% | 1.820 | 2.290 | 2.619 | 2.871 |
| own + all 135M answers pooled | 1,421 k | 50.8% | 76.3% | 1.924 | 2.421 | 2.779 | 3.066 |
| human answers to the 4,992 prompts (p9f) | 380 k | 41.1% | 63.9% | – | 2.021 | 2.238 | 2.383 |

- **Another model's answers are a usable store [MEASURED, one pair of models].** On the same prompts the 135M's answers give 0.07–0.11 tokens per pass less than the 360M's own answers (96–97% of the value), and far more than human answers. Pooled with the own store they add +0.11 / +0.15 / +0.19 at N = 16 / 64 / 256 for 0.46 decade more store, which is what the store-size law of p9e predicts for the same amount of the model's own text (0.247, 0.339, 0.413 per decade × 0.46 = +0.11, +0.16, +0.19). So a store can be grown with the cheaper model without measurable loss when it is added to the model's own answers. In the two generation files the 135M wrote its store at 167 tok/s on 3 threads and the 360M at 85 tok/s on 4 threads (cloud CPU, different thread counts, so only roughly a factor of two).

## Suspicious, or worth a second look

1. **The leak found by the parent's audit** (first section) was in the data I was given and I did not look for it; the brief of M15 calls the store prompts "disjoint", which is true of row ids only. Only token-identical prompts are removed now. Near-duplicates were not searched for.
2. **Accepted-length mismatch for the legacy chain in the first original-store file** (`p9c_tree_loop_SmolLM2-135M-Instruct_t1_origstore.json`: `prompts_with_accept_lengths_unequal_replay = 5` for `legacy_chain16`; passes, drafted nodes and outputs all equal). Cause: the end-of-sequence token of these models is `<|im_end|>`, which also occurs inside every prompt, so a chain copied from the prompt or the store can continue past it ("`<|im_end|>` newline `<|im_start|>` assistant …"). In the last pass the model agreed with those tokens, the loop counted them as accepted nodes and then cut the output at the end token; the replay stops counting at the end of the reference. I changed the loop to count only accepted nodes whose tokens are emitted (`tree_spec.py`), and every later run shows 0. My own trees never draft below an end token, which is why they showed 0 from the start. No pass count or output was affected.
3. **α on this CPU is strongly non-linear** (α(N) tables in step 3): 0.2–0.4 for the first position, about 0.05 beyond 32. w5 saw the same step between k = 2 and k = 4. The M7 predictions with a single α are for hardware where a pass is bandwidth-bound and extra positions cost a small constant each.
4. **Run-to-run drift.** One full 100-prompt run per thread count, model and store version; ratios within a run are interleaved per prompt. The three-repeat runs on 20 prompts put the spread of a ratio at a few percent; the two store versions give a second, independent look at every ratio.
5. **The microbenchmark is noisy at 4 threads** (in the original-store run the pass time at N = 16 was above N = 32 and the one-token pass 15% faster than in the loop). Its α values are good to perhaps ±30% at small N.
6. **The successor tables are large** (458 MB for 930 k store tokens, 490 bytes per token, against 244 MB for the M15 `SuffixStore` on the original store): sixteen separate orders are stored. A suffix array with longest-common-prefix intervals would give the same lists in a tenth of the space; not done.
7. **Selection effects and dependence in the tables.** The rank tables are fitted on teacher-forced positions of all kinds, but a tree's root is always a position right after a miss, where the list is worse than average (item 4 of step 2). I tested whether this costs anything by adding to the key how the previous token ranked in its own candidate list (bf4: the root of a pass then gets its own rows). It does not help: bf4 is 0.00–0.02 tokens per pass below bf2 on both models. The match-length buckets already carry that information (after a miss the match is short), and the extra rows only thin the counts. The same holds for the run of consecutive first-candidate hits (bf5): in teacher-forced statistics it separates the hit rate strongly at a fixed match length, yet inside a tree a run of hits is already visible as a growing match length, and bf5 is no better than bf2. The measured under-prediction of low-probability nodes (calibration paragraph) is therefore still unexplained; variation between prompts (copy-heavy against open-ended) is my guess, untested.
8. **Same distribution.** Store prompts, fit half and evaluation half are all Dolly-15k prompts. Rank tables fitted on one kind of prompt and used on another were not tested.
9. **Candidate lists are cut at 16** as the brief says. The w = 16 limit (4.27 / 3.58) is a property of that cut and of these two drafters, not of tree speculation in general.

## Things tried that did not help, or helped little

- Conditioning the rank table on the agreement of the top level (bf3): within ±0.03 of bf2, worse at large N.
- Conditioning it on how the previous token ranked (bf4): 0.00–0.02 below bf2. On the run of consecutive first-candidate hits (bf5): 0.00–0.03 below.
- Adding the human answers to the store (`results/p9f_human_store_<model>.json`; bf2, cross-fitted, N = 16 / 64 / 256): 135M own answers 2.503 / 2.910 / 3.221, own + human pooled 2.495 / 2.911 / 3.231 (nothing, as in M15); 360M 2.315 / 2.632 / 2.873 → 2.335 / 2.658 / 2.915 (+0.02 to +0.04; its own-answer store is half the size). Human answers alone, with the context: 2.135 / 2.396 / 2.584 (135M) and 2.021 / 2.238 / 2.383 (360M); the M15 chain k = 16 with the human store and the context gave 1.69 and 1.63 (`human+context` in the exp03b files, original store). Without any self-generated text a 64-node tree still gives 2.2–2.4 tokens per pass.
- A lookup that tolerates one substituted token (`experiments/p9h_skip_lookup_diag.py`, a diagnostic only; not added to the drafter): after a miss the model may have swapped one token and then go on as the stored text does, so the tokens two positions after the previous match are candidates. Measured teacher-forced: of the positions the regular 16-candidate list misses, this lookup's first candidate is right 2.6% of the time and its first four contain the token 6.1% (135M) / 6.4% (360M); after a miss its first candidate is right 10% / 9% of the time, but in two thirds of those cases the regular first candidate is right as well. It would move the 22.6% / 26.8% of missed positions by about one point. Not pursued.
- Ordering levels by fitted precision: +0.02 to +0.04 tokens per pass on the 135M, −0.01 to +0.01 on the 360M.
- Fixed tree shapes: every one is below the fitted trees; `full(w,D)` trees are below even the comb.
- Static "N most probable rank paths" as a fixed trie: 0.01–0.03 below the per-pass best-first tree with the same independence model (the fixed trie wastes nodes on candidates that do not exist).
- The smoothing constant of the tables: τ = 16 instead of 4 changed bf2 by at most 0.007 tokens per pass (checked on the original store only; not in a results file).

## Honest reading

The question was how many tokens per pass tree-shaped drafts from free drafters give. With the leaked prompts removed from the store the answer is 2.5 at 16 nodes and 2.9 at 64 on the 135M (2.3 and 2.6 on the 360M), against 2.00 (1.87) for the chain: a real, tightly measured gain of 1.25× at 16 nodes and 1.4–1.5× at 64, at the price of 6.7 verified positions per emitted token at 16 nodes and 22 at 64 on the 135M (plain greedy: 1; the 16-token chain: 7.4). The gain comes from lower-ranked candidates at short match lengths, where the first candidate is right less than half the time: 20–27% of the accepted tokens were not the first candidate (9–10% the second, 5% the third). It grows by about 0.2 tokens per pass per doubling of the tree, slows down, and is capped near 4 by the 23–27% of positions where none of the 16 candidates is the model's token. Those positions are where the model makes a decision that no lookup anticipates; a tree cannot help there, and every pass ends at one.

For wall-clock the tree matters less than the token counts suggest, because every node is paid for. At α = 0.01 the best tree is 16 nodes and 2.2× (chain: 1.8×); at α = 0.05 it is 4 nodes and 1.6–1.7× (chain: 1.5–1.6× at 3 tokens). On this CPU, where α is 0.04–0.3, the measured gains are 1.03–1.13× for 16 nodes and 1.09–1.27× for variable trees of about 4 nodes per pass; the 16-token chain is slower than plain greedy here (0.83–0.93×; M15 measured 1.02× for it on the 135M and M19 0.88× on the 360M, both on the original store). Whether the GPU of the target laptop sits at α = 0.01 or 0.05 decides between 2.2× and 1.7×; that measurement is still missing (laptop task), and the tree loop here runs unchanged on a GPU.

What the tree does change is the value of a bigger store: 0.27–0.47 tokens per pass per decade of store instead of 0.15, and the answers of a smaller model serve as store text almost as well as the model's own. That is still logarithmic. Free-drafter speculation on open chat answers remains a 2–3× technique in passes and a 2× technique in time; the 10× of the grand challenge is not reachable this way, with or without trees.

Level earned: none claimed. All speed ratios above are either token-count ratios (upper bounds on speed-up), predictions from M7, or cloud-CPU timings.

## Files

- Code: `implementations/tree_draft.py`, `implementations/tree_spec.py`; tests `tests/test_tree_draft.py` (10), `tests/test_tree_spec.py` (3); experiments `experiments/p9_common.py`, `p9a_rank_stats.py`, `p9b_tree_replay.py`, `p9c_tree_loop.py`, `p9d_summary.py`, `p9e_store_scaling.py`, `p9f_human_store.py`, `p9g_cross_model_store.py`, `p9h_skip_lookup_diag.py`.
- Results, de-duplicated store (headline): `results/p9a_rank_stats_<model>.json`, `results/p9b_tree_replay_<model>.json` (includes passes and drafted nodes per prompt for every configuration), `results/p9c_tree_loop_SmolLM2-135M-Instruct_t1.json`, `..._t4.json`, `..._t1_rep3.json`, `results/p9c_tree_loop_SmolLM2-360M-Instruct_t4.json`, `results/p9e_store_scaling_<model>.json`, `results/p9f_human_store_<model>.json`, `results/p9g_cross_model_store.json`, `results/p9h_skip_lookup_diag_<model>.json`, `results/p9_tables.md`.
- Results, original store of M15/M19: the same names with `_origstore` before `.json`, and `results/p9_tables_origstore.md`.
- No existing code, results file or anything under `research/` was changed. `experiments/setup_cloud.sh` was run unchanged.
