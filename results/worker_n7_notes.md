# Worker n7 — context-mixing head with no matrix product (IDEAS_ROUND3 N7, form A) — IN PROGRESS

Branch `main-io9rgj-n7`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.
Setup: `bash experiments/setup_cloud.sh` → 94 tests passed; `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69…` (matches); train split 134,705,784 tokens.

**Status 05:40 UTC, 2026-12-22.** Code, tests (76) and the two-level baselines L0 and d=64 L=1 are done and pushed; the d=128 L=1
baseline and the final 20M-token WikiText runs of the mixer are training; TinyStories set-up is running. No final number yet:
everything below marked "pilot" is a 2M-token run and is superseded by the final runs. This file is replaced when they finish.

## What was built (form A)

| File | Content |
|---|---|
| `implementations/cm_index.py` | Nested successor index, orders 2..5, built from the interpolated Kneser-Ney model of `ngram.py` on the index part of the stream. Per context: successors in order of decreasing level probability; next to each successor its quantised log probability at every lower level and its EXACT counts at every level, so one sequential scan gives complete multi-order statistics and exact tail arithmetic. Memory-lean build (levels written to disk as they finish). |
| `implementations/cm_skip.py` | Three truncated skip-context successor lists (64 successors each). |
| `implementations/cm_head.py` | Candidate scan and mixer inputs (numba), dense reference tail distribution, PyTorch reference model `CMHead`. |
| `implementations/cm_train.py` | One-pass online trainer and evaluator in compiled code (Adagrad step after every scored position; no autograd). |
| `implementations/cm_infer.py`, `cm_infer_fast.py` | Reference decoder and the fast decoder (same tokens, checked). |
| `experiments/n7a_cm_index.py`, `n7a2_cm_skip.py`, `n7b_cm_train.py`, `n7c_cm_timing.py`, `n7d_two_level_eval.py` | index build + count baseline, skip lists, training/evaluation, same-session timing, per-token evaluation of the two-level baselines on the same token subsets. |
| `tests/test_cm.py` | 76 tests, see below. |

Model. Candidates S(c): up to 8 cache candidates (tokens that followed the current token earlier in the 128-token window), then the
successors of the 4-token context, then of each shorter suffix (each list complete before the next), then frequent unigrams; 64 in all.
Head = softmax over S(c) + ESCAPE of a log-linear mixture whose weight set is the SUM of weight sets selected by small contexts
(current token; per order the bucketed total/distinct counts of the context; the candidate's own discovery order and count bucket;
optionally a 16-bit hash of the last two tokens): the softmax analogue of PAQ's logistic mixing with selected weight sets. Inputs per
candidate: log p_k(w) for k = 1..5 (the Kneser-Ney level distributions), three cache statistics, three skip-context statistics; plus
bias tables indexed by small codes (token, count buckets, discovery order, cache distance, slot). About 1,000 multiply-adds per token,
no matrix product.
Tail: P(w) = P(ESC) · p_5(w | context) / Z for w outside S(c), with p_5 the order-5 Kneser-Ney model of the index and Z its mass
outside S(c), computed exactly from the candidates' exact counts (non-negative terms only). Where a cache candidate's higher-order
counts are unknown (a list of order ≥ 3 was not read to its end) the level-2 distribution is used instead; either way the model is a
proper distribution over the 8,192 tokens. The untrained mixer IS the Kneser-Ney model (the leak check uses this).
Exact greedy decoding: the best tail token is the best of the first non-candidate entry of each list from the one that filled S(c)
downwards plus the first non-candidate unigram (lists are in order of their own level's probability; proof sketch in the code);
it is only looked for when ESCAPE beats the best candidate and a cheap proven bound cannot exclude it.

## Tests (`tests/test_cm.py`, all pass)

Index = Kneser-Ney (level values, candidate statistics, dense tail = `KneserNey.logprob` for every token); the tail mass, tail target
term and best tail token of the fast path equal the dense reference; causality (tokens after t changed → nothing at ≤ t changes);
probabilities sum to 1 over the vocabulary within 1e-9 (count-only, cache, skip, both tail types, tiny candidate sets); compiled
evaluation = PyTorch reference to 1e-9 and one compiled update step = autograd gradient; reference decoder = PyTorch greedy;
fast decoder = reference decoder token for token; lean-build index = in-memory index; context lookup with crowded buckets.

## A bug found and fixed on the way (affects every pilot number before 04:55 UTC)

`cm_head._find` skipped the last candidate of its binary search: with more than 8 keys per directory bucket an existing context
could be reported as unseen (8.8% of the order-5 and 3.6% of the order-4 contexts of the full index; none in the unit tests, whose
buckets were small). The model was still a proper distribution (training, evaluation, tail and decoder used the same lookups) but
lost count information. Found because the fast decoder, which has its own lookup tables, disagreed with the reference decoder on
real data. Fixed, regression test added; all earlier pilot results (`results/n7_cm_pilot_*`, `q_*`, `v2p_*`, `f_*`, `a_*`) are
superseded and kept only for the record.

**Second half of the same bug (05:33 UTC): a stale compiled cache.** After the fix the first "final" runs (results of 05:16 UTC:
5.564 orders 1-5, 5.331 +cache, 5.312 +cache+skip, lean variants) were still trained and scored with the old lookup: numba's on-disk
cache is keyed on the source file of the compiled function only, so the cached trainer in `cm_train.py` kept the old `cm_head._find`
compiled in. Found because the untrained mixer scored 5.636 bits/token where it must equal Kneser-Ney (5.606). Those results are moved
to `results/superseded_lookup_bug/`. Now: `implementations/cm_cache_guard.py` deletes a module's cache when a dependency is newer,
and every training run asserts on real data that (1) the compiled evaluator equals the PyTorch reference and (2) the untrained
count-only mixer equals Kneser-Ney on the same tokens (5.4589 vs 5.4586 bits on the check windows).

## Pilot findings (2M gradient tokens, with the bug; direction only)

- Orders 1–5 only: the gated mixer gains ~0.03 bit over Kneser-Ney order 5 on the same index; the count statistics alone carry
  little that Kneser-Ney smoothing does not already use.
- Window cache (statistics + follower candidates): −0.21 bit. This is where the head beats the two-level models.
- Order-5 tail instead of a bigram tail: −0.04 to −0.06 bit. Skip contexts: −0.016. Second mixing layer: −0.004. Hashed
  trigram weight sets: worse. The n_tr weight family: nothing (dropped).
