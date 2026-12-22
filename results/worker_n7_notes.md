# Worker n7 — context-mixing head with no matrix product (IDEAS_ROUND3 N7, form A)

Branch `main-io9rgj-n7`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**; decoding on one thread.
Setup: `bash experiments/setup_cloud.sh` → 94 tests passed; `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69…`; train split 134,705,784 tokens.
TinyStories: the steps of `experiments/setup_tinystories.sh` printed `TinyStories CLEAN data identical to the reference`.
Every number below was produced by the runs listed; tables are generated from the result files by `experiments/n7e_tables.py` → `results/n7_tables.md`.

**Status 07:00 UTC, 2026-12-22: WikiText-103 complete except the repeat timing session (B, with the d=128 L=2 baseline); TinyStories runs in progress. Sections marked PENDING are filled in when those finish.**

## Answer in five lines

1. **Falsifier of N7 ("no configuration beats 5.60 bits at ≥ 160k tok/s"): not triggered.** On WikiText-103 the head with a window cache scores **5.301 bits/token** and decodes exact greedy at **326k tok/s best / 196k median** of 7 interleaved rounds; its lean variant **5.320 bits at 506k / 326k**; without any cache 5.532 bits at 379k / 351k (session A; one thread; cloud CPU).
2. **Target of N7 (≤ 5.50 bits at ≥ 300k tok/s): met by the lean cache head (5.320 bits; 506k best, 326k median)**, met only by the best round for the full cache head (326k best, 196k median). Round-to-round noise on this shared machine is ±40%, so "met" rests on one configuration's median.
3. **Fair baselines, same vocabulary (8,192), same 20M gradient tokens, same index tokens, same session:** two-level d=64 L=1: 5.603 bits, 34k exact / 131k head-only (approximate) tok/s; d=128 L=1: 5.508 bits, 16k exact / 56k head-only. The cache head is 0.19–0.30 bit better than both and, by the median of per-round ratios, 2.2× (d=64) and 4.4× (d=128) faster than their approximate head-only decoding, 8× and 18× faster than their exact decoding.
4. **Where the gain comes from, honestly:** not from "mixing many count statistics". With the same information as Kneser-Ney order 5, the gated mixer gains 0.074 bit over it (5.532 vs 5.606) and is still 0.024 bit WORSE than the d=128 L=1 two-level model (0.085 worse outside the verbatim-overlap spans). The 0.23 bit that puts it ahead is the window cache: information the two-level models were not given explicitly (worker w6 measured 5.30–5.32 for a two-level d=128 L=2 model WITH a cache head, no decoder timed). And it uses an order-5 index of 4.97 GB against 1.49 GB; on an order-4 index (2.24 GB) the same head scores 5.414 with cache and skip, 5.665 without.
5. **For the project's goal:** this is the fast baseline the project lacked at tiny-model quality (≈1.32–1.38 bits/byte): any neural core in this quality range must now beat ~5.3 bits at ~200–300k tok/s on one cloud thread to justify itself. It does not move the capability frontier: it is counts + cache + a ~10⁵-parameter log-linear mixer, far from the quality of a useful model, and RAM-heavy.

## What was built (form A)

| File | Content |
|---|---|
| `implementations/cm_index.py` | Nested successor index, orders 2..N (N = 5 or 4), built from the interpolated Kneser-Ney model of `ngram.py` on the INDEX part of the stream. Per context: successors in order of decreasing exact level probability; next to each successor its quantised log probability at every lower level (steps of 1/2048 nat) and its EXACT count at every level. One sequential scan of the current contexts' lists, longest first, gives complete multi-order statistics for every candidate (no second lookup per candidate) and exact tail arithmetic. Memory-lean build (levels go to disk as they finish). |
| `implementations/cm_skip.py` | Three truncated skip-context successor lists (64 most frequent successors each): contexts (x_{t-1}), (x_{t-2}, x_t), (x_{t-2}, x_{t-1}). |
| `implementations/cm_head.py` | Candidate scan and mixer inputs (numba), dense reference tail distribution, the PyTorch reference model `CMHead`, `reference_check`. |
| `implementations/cm_train.py` | One-pass online trainer and evaluator in compiled code: an Adagrad step after every scored position, no autograd (~30k positions/s on one thread). |
| `implementations/cm_infer.py`, `cm_infer_fast.py` | Reference decoder and the fast decoder (same tokens; the fast one is what is timed). |
| `implementations/cm_cache_guard.py`, `cm_data.py`, `cm_ts.py` | guard against stale compiled caches (see "Bugs"); data splits; TinyStories evaluation groups. |
| `experiments/n7a_cm_index.py`, `n7a2_cm_skip.py`, `n7b_cm_train.py`, `n7c_cm_timing.py`, `n7d_two_level_eval.py`, `n7d_ts_two_level_eval.py`, `n7e_tables.py` | index build + count-only baseline on that index; skip lists; training/evaluation; same-session timing; per-token evaluation of the two-level baselines on the same token subsets; tables. |
| `tests/test_cm.py` | 76 tests (below). `implementations/overlap_mask.py` + its test are worker a1's files, taken unchanged from `main-io9rgj-a1`. |

Nothing under `research/` was edited; no existing results file or existing function was changed.

**Model.** Context c = the window so far (at most 128 tokens, as the two-level models). Candidate set S(c), 64 distinct tokens: up to 8 cache candidates (tokens that followed the current token earlier in the window, most recent first), then all successors of the 4-token context, then of each shorter suffix (each list read completely, in order of its level's probability, before the next), then frequent unigrams. The head is a softmax over S(c) ∪ {ESCAPE} of

  z(w) = Σ_j (W_pos[j] + W_c[state(w)][j]) · f_j(w) + bias tables,   e = Σ_j U_pos[j] · g_j + bias,
  W_pos = w0 + W_tok[x_t] + Σ_k W_tu,k[state of the order-k context]   (U_pos alike),

i.e. a log-linear ("geometric") mixture whose weight set is the SUM of weight sets selected by small contexts: the softmax analogue of PAQ's logistic mixing with context-selected weight sets (the normalisers of a first mixing layer cancel in a softmax, so a "second layer" is a context-selected rescaling of each weight-set family). Inputs f_j per candidate: log p_k(w | k−1 tokens) for k = 1..5 (the Kneser-Ney level distributions of the index); log(1 + occurrences of w in the window), log(1 + times w followed x_t), log(1 + times w followed (x_{t−1}, x_t)); the three skip-context log shares. Bias tables are indexed by small integer codes: the token, per order (bucketed total and distinct counts of the context) × (count bucket of w), discovery order × count bucket, cache distance bucket × candidate source, skip rank bucket, slot. Selector "state" of an order = 10 buckets of the context's total count × 7 of its number of distinct successors. ESCAPE inputs g: log of the count model's mass outside S(c) (from the quantised inputs), the log backoff weight of every order, log(1 + window length), log(1 + number of cache candidates). 94k–209k trained parameters (44k in the smallest variant); scoring costs 64 × (inputs per candidate) + 8 multiply-adds per token: 328 (count-only), 520 (cache), 712 (cache + skip), 72–264 for the lean variants. No matrix product.
**Tail (a proper distribution, no vocabulary-sized product anywhere).** For w outside S(c): P(w) = P(ESC) · p_5(w | context) / Z, with p_5 the order-5 Kneser-Ney model of the index and Z its mass outside S(c). Z is computed from the candidates' exact counts with non-negative terms only (per level: [(T − Σ counts of the candidates) − D·(U − number of candidates with a count)]/T + backoff · the lower level's mass), so the sum over the vocabulary is 1 up to float64 rounding. Where a cache candidate's counts above level 2 are unknown (it was injected and a list of order ≥ 3 was not read to its end: 19% of positions with the cache) the level-2 distribution is used for that position's tail instead; the choice is a function of the context only, so the model stays proper. Without cache candidates the untrained mixer IS the Kneser-Ney model (checked in every run: 5.4589 vs 5.4586 bits on the check windows).
**Exact greedy decoding.** A tail token can only be the argmax when ESCAPE beats the best candidate. Then (a) a proven bound is tried first: every tail token has p_5 ≤ max over levels k of (product of the backoff weights above k) × (largest level-k probability of the context), and Z ≥ 1 − 1.0051·(sum of the candidates' quantised p_5); the rounding allowances are in the code; (b) otherwise the exact best tail token is the best of the first non-candidate entry of each list from the one that filled S(c) downwards and the first non-candidate unigram (each list is sorted by its own level's exact probability; proof in `cm_head.tail_best`'s docstring and below), with exact probabilities from the exact counts. On the model's own greedy text ESCAPE beats the best candidate on 18–23% of tokens and a tail token is emitted on 0.03%; on real text (stage profile) ESCAPE beats the best candidate on 40–44% of tokens and the bound leaves 5–9% for the exact tail computation.
*Why the best tail token is among those few:* a tail token w with highest non-zero level d has p_5(w) = B_d·p_d(w) (B_d = product of backoffs above d). For each level k let e_k be the first non-candidate entry of list k. Then p_5(e_d) ≥ B_d·p_d(e_d) ≥ B_d·p_d(w) = p_5(w); and the value computed for e_d from its row (counts above d taken as 0) equals B_d·p_d(e_d), a lower bound of its true value that is ≥ the maximum, hence equal to it.

**Decisions where the section was vague.** (1) "Statistics pre-trained offline": the Kneser-Ney level distributions and exact counts of the index, not learned tables. (2) "Mixer weight sets selected by small hashed contexts": current token (exact, 8,192 sets), per-order context state, the candidate's own state; a 16-bit hash of the last two tokens and an 18-bit hash of the last three were tried: +0.000–0.002 bit and worse, not used. (3) Count tail: the full order-5 model outside S(c) instead of the bigram tail of `escape_tail_lm.py` (0.035 bit better in a pilot on a 20% index; an offline estimate on the full index gave 0.055). (4) Training "in one pass on the gradient split": 20.0M targets (the two-level models' budget), each gradient token at most once, windows of 128 with stride 64 and the second half scored, exactly the evaluation's conditioning; online Adagrad, lr 0.005 (count-only) / 0.01 (with cache), chosen on 2M-token pilots by validation. (5) Cache window = the model's 128-token window (what the two-level models see), not a longer history. (6) "Topic contexts" and form B (bitwise over a code tree) were not built: the time went into exactness, two bugs and decoding speed of form A (see the end).

## Tests (`tests/test_cm.py`, 76, all pass; `python -m pytest tests -q`: all pass)

- index: level values = `KneserNey.logprob` at every order (1e-12); candidates distinct; a target inside S(c) has inputs equal to the Kneser-Ney level log probabilities (within the quantisation); nested level-2 counts = dense table; lean build = in-memory build; context lookup with crowded buckets (regression test of the bug below);
- tail: the dense reference tail (an independent dense recursion over the vocabulary) = `KneserNey.logprob` for every token (1e-10); the fast path's tail mass, tail target term and best tail token agree with it, for both tail types and tiny candidate sets;
- **causality:** tokens after position t changed → candidates, inputs, codes, selectors, logits at positions ≤ t bit-identical (and the test sees a change after t), with and without cache / skip;
- **probabilities sum to 1 over the vocabulary** within 1e-9 for count-only, cache (3 candidate policies), skip, level-2 tail, 4 candidates;
- compiled evaluation = PyTorch reference (1e-9) and one compiled update step = the autograd gradient of the same loss for every parameter group; compiled training reduces held-out loss;
- **compiled decoding = PyTorch greedy tokens** (reference decoder vs `CMHead` + brute-force tail argmax over the dense reference tail, 12 configurations × 2 orders, both tail branches exercised), fast decoder = reference decoder token for token and counter for counter, replay mode = one-step generations.
- At every timing run on the real index: reference decoder = PyTorch reference on 2,240 generated tokens per model (exact and head-only), fast decoder = reference decoder on all 200 prompts in both modes. All passed for the 8 timed models.

## Commands (exact) and wall-clock

```
bash experiments/setup_cloud.sh
M="machine=cloud CPU child container (4 vCPU), 4 threads, not target hardware"       # L1 was run with 3 threads
python experiments/04g_escape_softmax.py n7_esc64_prior_L0 L=0 "$M"                  # 1,912 s
python experiments/04g_escape_softmax.py n7_esc64_prior_d64L1 d=64 L=1 "$M"          # 2,133 s
python experiments/04g_escape_softmax.py n7_esc64_prior_L1 L=1 "$M"                  # 3,558 s (3 threads, shared with other jobs)
python experiments/n7a_cm_index.py data=wt103 N=5 index_frac=0.8                     # 605 s, peak 11.9 GB, index 4.97 GB
python experiments/n7a_cm_index.py data=wt103 N=4 index_frac=0.8                     # 321 s, peak 7.3 GB, index 2.24 GB
python experiments/n7a2_cm_skip.py data=wt103 index_frac=0.8                         # 32 s, 0.37 GB
C="data=wt103 tokens=2e7 valid_every=40"                                              # one thread each, 300-810 s each
python experiments/n7b_cm_train.py w_base  $C use=tok,tu,candw lr=0.005
python experiments/n7b_cm_train.py w_bases $C use=tok,tu,candw lr=0.005 skip=1
python experiments/n7b_cm_train.py w_c8    $C use=tok,tu,candw lr=0.01 cache=1 cc1=8
python experiments/n7b_cm_train.py w_c8s   $C use=tok,tu,candw lr=0.01 cache=1 cc1=8 skip=1
#   variants: lean=1 (w_*_lean), use=tok,h2,tu,candw (w_*_h2), layers=2 (w_c8s_l2), use=tu (w_c8_min), N=4 (w4_base, w4_c8s)
python experiments/n7d_two_level_eval.py n7_esc64_prior_L0 n7_esc64_prior_d64L1 n7_esc64_prior_L1
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python experiments/n7c_cm_timing.py wt103_sessionA "cloud CPU child container, 1 thread, nothing else running; not target hardware" rounds=7 \
    cm=w_base,w_bases,w_base_lean,w_c8,w_c8_lean,w_c8s,w_c8s_lean,w_c8_min two=n7_esc64_prior_L0,n7_esc64_prior_d64L1,n7_esc64_prior_L1
python experiments/n7e_tables.py
```
The three two-level baselines reproduce the parent's numbers exactly: 6.0564, 5.6032, 5.5076 bits/token.

## WikiText-103 results

Test split, 321,472 scored tokens = the tokens 04g scores (windows of 128, stride 64, second half scored). 6.37% of them lie inside spans of ≥ 32 tokens that occur verbatim in train (`implementations/overlap_mask.py`, n = 32, mask over the whole train split); "outside" = the other 93.63%. One seed (window order) per row.

| Model | index | trained params | bits/token, all | outside the overlap spans | inside | top-1 exact greedy |
|---|---|---|---|---|---|---|
| Count model alone: Kneser-Ney order 5 on the index | (4.33 GB table) | 0 | 5.606 | 5.813 | 2.566 | — |
| Two-level, L=0 (d=128) | 1.49 GB | 1.07M | 6.056 | 6.216 | 3.703 | 31.5% |
| Two-level, d=64, 1 layer | 1.49 GB | 0.58M | 5.603 | 5.751 | 3.433 | 33.6% |
| Two-level, d=128, 1 layer | 1.49 GB | 1.26M | 5.508 | 5.652 | 3.383 | 34.1% |
| Two-level, d=128, 2 layers (parent's run, M17; not re-run yet) | 1.49 GB | 1.46M | 5.477 | — | — | 34.2% |
| Two-level d=128 L=2 with a cache head (worker w6's runs; no decoder exists) | 1.49 GB | 1.46M | 5.304–5.321 | — | — | 35.7–35.8% |
| **Context mixing, orders 1–5 only** (`w_base`) | 4.97 GB | 133k | **5.532** | 5.737 | 2.508 | 34.5% |
| + skip contexts, no cache (`w_bases`) | 4.97 + 0.37 GB | 159k | 5.514 | 5.719 | 2.509 | 34.7% |
| **+ window cache** (`w_c8`) | 4.97 GB | 184k | **5.301** | 5.496 | 2.429 | 37.4% |
| + cache, lean: one count input per candidate (`w_c8_lean`) | 4.97 GB | 144k | 5.320 | 5.515 | 2.442 | 37.2% |
| + cache, weight sets by per-order state only (`w_c8_min`) | 4.97 GB | 44k | 5.330 | 5.527 | 2.438 | 37.1% |
| **+ cache + skip contexts** (`w_c8s`) | 4.97 + 0.37 GB | 209k | **5.286** | 5.481 | 2.429 | 37.6% |
| + cache + skip, lean (`w_c8s_lean`) | 4.97 + 0.37 GB | 170k | 5.302 | 5.495 | 2.462 | 37.4% |
| + cache + skip, hashed 2-token weight sets (`w_c8s_h2`) | same | 1.52M | 5.285 | 5.479 | 2.427 | 37.6% |
| + cache + skip, second mixing layer (`w_c8s_l2`) | same | 217k | 5.286 | 5.480 | 2.429 | 37.6% |
| Context mixing on an ORDER-4 index, orders 1–4 only (`w4_base`) | 2.24 GB | 114k | 5.665 | 5.808 | 3.557 | 32.3% |
| ORDER-4 index + cache + skip (`w4_c8s`) | 2.24 + 0.37 GB | 189k | 5.414 | 5.548 | 3.451 | 35.6% |

(Full table with validation, halves, step-0 numbers, tail statistics: `results/n7_tables.md`.)

Reading the quality table:
- **Multi-order mixing alone is worth little.** Same information as Kneser-Ney order 5: −0.074 bit (5.532 vs 5.606). The L=0 two-level model's 6.056 was a weak count model, not evidence that mixing was missing: fixing the count model fixes it. The 5.35–5.55 the section expected is reached only with the cache.
- **The cache is worth 0.23 bit**, more than everything else together (statistics about the candidates: 0.12 in a 20%-index pilot; follower candidates: the rest). Skip contexts: 0.015–0.018. A second mixing layer, hashed 2- and 3-token weight sets, more cache candidates, rare / recent / frequent window tokens as candidates: nothing (≤ 0.003) or worse.
- **Outside the verbatim-overlap spans every model is 0.14–0.21 bit worse, the order-5 count models most** (inside the spans they pay 2.4–2.6 bits/token, the two-level models 3.4–3.7): about half of the order-5 index's advantage over the order-4 index on the whole test set comes from those 6% of tokens (0.128 bit on all tokens, 0.067 outside). The orderings in this table hold on both subsets, with one change of margin worth stating: without cache the mixer is 0.024 bit behind the d=128 L=1 two-level model on all tokens and 0.085 behind outside the spans.
- Leak check (M17): step 0, gradient windows vs first 40k validation tokens: 5.695 / 5.600 (count-only), 5.745 / 5.651 (cache); training loss is not below held-out loss. The mixer has so few parameters that train and held-out track each other throughout.

### Decoding speed, session A (`results/n7_timing_wt103_sessionA.json`)

One process, one thread, nothing else running; greedy; 200 prompts of 16 test tokens, 112 new tokens; every configuration decodes all prompts once per round, 7 rounds interleaved. Two-level models: `tiny_infer_fast.py` (worker w8). New tokens per second.

| Configuration | bits/token | exact for its model | best | median | µs/token (best) |
|---|---|---|---|---|---|
| Two-level L=0, exact greedy | 6.056 | yes | 19,777 | 15,081 | 50.6 |
| Two-level L=0, head only | 6.056 | no | 518,830 | 355,843 | 1.93 |
| Two-level d=64 L=1, exact greedy | 5.603 | yes | 34,234 | 29,542 | 29.2 |
| Two-level d=64 L=1, head only | 5.603 | no | 131,377 | 121,489 | 7.61 |
| Two-level d=128 L=1, exact greedy | 5.508 | yes | 15,782 | 14,155 | 63.4 |
| Two-level d=128 L=1, head only | 5.508 | no | 56,154 | 50,851 | 17.8 |
| Context mixing, orders 1–5 (`w_base`), exact greedy | 5.532 | yes | 378,864 | 351,334 | 2.64 |
| — lean (`w_base_lean`) | 5.553 | yes | 686,375 | 416,625 | 1.46 |
| — + skip (`w_bases`) | 5.514 | yes | 295,207 | 161,062 | 3.39 |
| **Context mixing + cache (`w_c8`), exact greedy** | **5.301** | yes | **326,061** | **195,723** | 3.07 |
| **— lean (`w_c8_lean`)** | **5.320** | yes | **506,131** | **326,499** | 1.98 |
| — per-order weight sets only (`w_c8_min`) | 5.330 | yes | 371,480 | 226,201 | 2.69 |
| Context mixing + cache + skip (`w_c8s`), exact greedy | 5.286 | yes | 242,852 | 150,755 | 4.12 |
| — lean (`w_c8s_lean`) | 5.302 | yes | 312,633 | 211,103 | 3.20 |
| `w_c8`, head only (never a tail token) | 5.301 | no | 351,837 | 339,664 | 2.84 |
| `w_c8`, reference decoder (`cm_infer.py`), exact | 5.301 | yes | 102,873 | 90,784 | 9.72 |
| `w_c8`, replay of the real test text (exact; top-1 38.4%) | 5.301 | yes | 271,964 | 176,760 | 3.68 |

Median of the per-round ratios, context mixing exact greedy ÷ two-level (range over the 7 rounds in brackets):

| | d=64 L=1 exact | d=64 L=1 head only | d=128 L=1 exact | d=128 L=1 head only |
|---|---|---|---|---|
| `w_base` (5.532) | 11.4× [5.9–14.6] | 2.9× [1.5–3.8] | 23.5× [13.8–34.5] | 6.6× [5.4–9.6] |
| `w_c8` (5.301) | 8.3× [5.6–11.4] | 2.2× [1.5–2.6] | 17.9× [11.3–23.8] | 4.4× [3.6–8.8] |
| `w_c8_lean` (5.320) | 13.8× [9.3–16.3] | 3.6× [2.6–4.1] | 29.2× [19.9–34.6] | 7.7× [5.9–13.2] |
| `w_c8s` (5.286) | 6.4× [4.3–7.1] | 1.6× [1.1–1.8] | 12.5× [9.7–17.2] | 3.6× [2.8–6.5] |

- **Timing noise is large on this machine.** Single rounds of the same configuration differ by up to 1.9× (e.g. `w_base` 202k–379k; the two-level L=0 head-only 335k–519k), which is why best, median and per-round ratios are all given. Read the ratios as "about 2–4× over the d=64 L=1 head-only point and 4–8× over the d=128 L=1 head-only point", not to two digits. A repeat session (B) is PENDING.
- The two-level "head only" numbers are approximate decoding (never the tail); their exact greedy decoding pays the 8,192 × d tail product on 43–61% of generated tokens. The context-mixing numbers are exact greedy of its model; its head-only mode gives the same sequence on 96–99% of prompts.
- The head with no transformer layer (two-level L=0, head only) is as fast as the leanest mixer (1.9 vs 1.5–2.0 µs/token) and 0.5–0.7 bit worse: at this speed the mixer is simply the better model.
- On real text (replay) the decoder is 15–25% slower than on its own greedy continuations (3.7 vs 3.1 µs/token for `w_c8`): greedy text is repetitive and has shorter lists to read.
- Where the time goes. Differences between the timed variants (best rounds): cache 0.4 µs/token (3.07 vs 2.64), skip lists 1.0–1.2 µs (4.12 vs 3.07; 3.20 vs 1.98), the per-level inputs and count-bucket biases that the lean variant drops 1.1–1.2 µs (3.07 vs 1.98; 2.64 vs 1.46). A stage profile of the full count-only and cache models on real text (taken while other jobs ran, so proportions only): context lookups ≈ 0.5–0.7 µs (4 orders, two dependent cache misses each), candidate scan ≈ 1.2–1.6 µs (about 100 list rows per token, 64 of them new candidates), scoring ≈ 0.6–0.9 µs, ESCAPE and tail ≈ 0.2–0.5 µs. Skip contexts cost a quarter to a third of the decoding time of `w_c8s` for 0.015 bit.
- Memory actually held by the timed process: index 4.97 GB + 1.93 GB of packed context rows and fine directories for the fast decoder (which make the 1.9 GB of sorted keys / meta rows / coarse directories of the reference layout redundant except for the 0.37 GB of exact context totals: a deployment layout would be ≈ 5.4 GB, estimated from array sizes, not built) + 0.27 GB dense level-2 count table (inside the 4.97) + 0.37 GB skip lists where used.

## TinyStories (clean data) — PENDING

Index: first 200M tokens of the clean stream (order 5: 3.51 GB, built in 492 s, peak 9.2 GB; Kneser-Ney order 5 on it: 3.728 bits/token over all evaluation targets); gradient tokens from 200M–260M; skip lists 0.17 GB. Mixer runs and the two-level baselines (L=0, d=64 L=1, d=128 L=1, `06d`) are running; both evaluation subsets (all 1,888 clean stories; the 1,641 strict ones) will be reported with the conventions of `results/reference_table_clean.md` (worker p0).

## Bugs found on the way (both affected numbers; both fixed; superseded results are kept)

1. **Context lookup (`cm_head._find`).** The binary search inside a directory bucket skipped its last candidate: with more than 8 keys per bucket an existing context could be reported as unseen (8.8% of the order-5 and 3.6% of the order-4 contexts of the full index; never in the unit tests, whose buckets were small). The model stayed a proper distribution (training, evaluation, tail and reference decoder shared the lookup) but lost 0.03 bit. Found because the fast decoder, which has its own context tables, disagreed with the reference decoder on real data. Regression test added.
2. **Stale compiled cache.** numba's on-disk cache is keyed on the source file of the compiled function only. After fix 1 in `cm_head.py` the cached trainer of `cm_train.py` and reference decoder of `cm_infer.py` still contained the old lookup. The first "final" runs (05:16 UTC: 5.564 / 5.331 / 5.312 bits) were therefore trained and scored with bug 1. Found because the untrained mixer scored 5.636 where it must equal Kneser-Ney (5.606). Now `cm_cache_guard.py` deletes a module's cache when a dependency is newer, and every training run asserts on real data that the compiled evaluator equals the PyTorch reference and that the untrained count-only mixer equals Kneser-Ney on the same tokens. **The same pitfall exists elsewhere in the repository** (`tiny_infer_fast.py` and `tiny_infer_tail.py` compile calls into `tiny_infer.py` with `cache=True`): anyone editing `tiny_infer.py` should delete `implementations/__pycache__/*.nb*`.
All results produced before the fixes are in `results/superseded_lookup_bug/` or carry the names `pilot_*`, `q_*`, `v2p_*`, `f_*`, `a_*` (2M-token pilots; direction only).
3. Smaller: the first timing attempts were killed for memory (the script loaded the index once per model variant); fixed, memory is now reported during loading (10.5 GB peak).

## Caveats, every one

1. **Cloud CPU, one thread, noisy.** Not the laptop. Rounds of one configuration differ by up to 1.9×; only same-session numbers are compared; ratios are good to about ±40%.
2. **The quality advantage over the two-level models is the cache, not the mixing.** Equal information (same index tokens, no cache): mixer 5.532 vs two-level 5.603 (d=64 L=1), 5.508 (d=128 L=1), 5.477 (d=128 L=2). A two-level model with a cache head reaches 5.30–5.32 (w6), i.e. the same quality; it has no decoder and at best the speed of the two-level L=2 model (≈ 10k exact / 25k head-only tok/s on the parent's container), so at that quality the mixer's speed advantage is about an order of magnitude, measured only for the mixer.
3. **Index size.** 4.97 GB (order 5) against 1.49 GB for the two-level models' order-4 index: 3.3× more RAM (4.6× as timed). On an order-4 index (2.24 GB) the mixer scores 5.665 (no cache) and 5.414 (cache + skip): without cache it is then worse than every two-level model with a transformer layer. The order-4 variants were not timed.
4. **Verbatim overlap** helps the order-5 count model most (see the table); outside the spans the cache heads still beat every two-level model here (5.48–5.52 vs 5.65–5.75), the count-only mixer does not beat d=128 L=1.
5. **Quality regime.** 5.29–5.53 bits/token = 1.32–1.38 bits/byte; SmolLM2-135M is at 0.98 on this text (M14). Nothing here addresses capability.
6. **One seed** (window order) per configuration; differences below ~0.005 bit are not resolved (the three no-effect variants differ by 0.001–0.002). All variant choices (learning rate, which weight-set families, cache size) were made on validation or on 2M-token pilots of the earlier buggy code; the test split was looked at for every pilot (as in the rest of the project), so the 0.001–0.02 differences between variants carry a selection risk; the 0.23-bit cache effect does not.
7. **Greedy text.** Speed is measured on greedy continuations (the project's protocol); the replay rows give the cost on real text. Sampling was not implemented (it needs one head softmax and, with probability P(ESC) ≈ 0.2, one draw from the tail distribution, which is not a table walk yet).
8. **Equal training tokens:** 20.0M targets each; the two-level models sample windows with replacement from the 26.9M-token gradient split, the mixer uses each target at most once. The mixer's training takes 5–14 minutes on one thread against 32–59 minutes on 3–4 threads for the two-level models.
9. The level-2 tail is used on 19% of positions of the cache models (unknown higher-order counts of injected candidates); an exact fix would cost a lookup per such candidate and is worth about 0.01 bit by my estimate (not measured).
10. Context = 128 tokens for every model; the mixer's cache never sees more than the window.
11. `n7c` timing uses the float32-rounded weights the model is defined with; the evaluation numbers were computed with those weights.

## What it means for the project's goal

- **A real and honest gain exists at this quality level, of the size the section hoped for at its low end:** at 5.3 bits/token, exact greedy decoding at 200–330k tok/s on one cloud thread, 4–8× the head-only speed of the d=128 L=1 two-level model which is 0.19–0.21 bit worse, with 0.2M trained parameters and 10 minutes of training. Against the stated target of ≥ 10× the L=2 point it is PENDING on session B (the L=2 model is being trained here for a same-session number); against the parent's L=2 head-only figure from another container (24.8k tok/s, 5.477 bits) the cache head would be 8–13× faster and 0.18 bit better, not a same-session statement.
- **It restates the earlier results rather than extends them.** M17/M18 said a tiny transformer core adds 0.13–0.25 bit to counts at 20M tokens. A cache adds as much for a few table reads, and a gated mixer of the counts themselves adds a third of it. So D9/D11-style claims about what the tiny neural core buys must be made against "counts + cache + mixer", not against Kneser-Ney alone, and at ≥ 200k tok/s the neural core currently buys nothing.
- **It does not approach useful quality and does not scale by itself.** The model is the index: its bits come from 108M tokens of in-domain text (4.97 GB) and a 128-token cache. M13/M18(d) already measured how slowly counts improve with data. The mixer is a cheap, exact, fast HEAD: the natural next use is under a larger core (replace the two-level head's "E_w·h + a·log share" by "E_w·h + mixer score"), where it would supply the count and cache evidence at ~2 µs and let the core spend its capacity elsewhere. That combination was not built.
- For the 50,000 tok/s target: form A alone exceeds it ~4–6× on one cloud thread at tiny-model quality. That says the lookup/mixing budget of M21 (a few hundred table reads in 2–4 µs) is real and measured; it says nothing about reaching useful quality within the remaining 16 µs.

## Prior art (nothing here is claimed as new)

Log-linear / maximum-entropy n-gram models with count features (Rosenfeld 1996), cache language models (Kuhn & De Mori 1990) and neural caches (Grave et al. 2017), skip-gram count models (the SNM line cited in the section), PAQ-style context mixing and gated linear networks (the section's references, unverified by me), short lists with a count model outside the list (Bengio et al. 2000, PRIOR_ART 10b), RNNME-style direct n-gram connections. The construction here is a re-combination: Kneser-Ney level probabilities as mixer inputs, weight sets selected by count-state, an exact Kneser-Ney tail from nested exact counts. I did not search the literature beyond what the repository already cites.

## Not done

Form B (bitwise over a code tree); topic contexts; a longer cache than the 128-token window; sampling; the mixer as the head of a larger core; a second seed; timing of the order-4 variants; laptop timing.
