# Worker n7 — context-mixing heads with no matrix product (IDEAS_ROUND3 N7, forms A and B)

Branch `main-io9rgj-n7`. All timings: **cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware**; decoding on one thread.
Setup: `bash experiments/setup_cloud.sh` → 94 tests passed; `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69…`; train split 134,705,784 tokens.
TinyStories: the steps of `experiments/setup_tinystories.sh` printed `TinyStories CLEAN data identical to the reference`.
Every number below was produced by the runs listed and copied from `results/n7_tables.md`, which `experiments/n7e_tables.py` generates from the result files.

## State at stop (10:32 UTC, 2026-12-22; stopped on the coordinator's wrap-up message; everything is committed and pushed)

- **Finished and checked:** form A and form B on WikiText-103 (order-5 and order-4 indexes) and on TinyStories (clean data, all / strict), every run listed in the tables below; the two-level baselines trained here (WikiText-103: L=0, d=64 L=1, d=128 L=1, d=128 L=2; TinyStories: L=0, d=64 L=1, d=128 L=1) and their per-token evaluation; seven same-session timing sessions (WikiText-103 A, B, C and order-4; TinyStories A, B, C), all checks passed in each; the interpolation diagnostic; `results/n7_tables.md`; `python -m pytest tests -q`: 246 passed (10:28 UTC, with the code as pushed).
- **Partial, not a result:** a tiny transformer core under form B (`experiments/n7l_core_bit.py cb_d64L1 mixer=bs_c d=64 L=1`, code and test finished) was stopped at about step 1,250 of 2,441. `results/n7_corebit_cb_d64L1_PARTIAL.json` holds only its progress curve on the first 40,000 validation tokens: 5.063 bits at step 0 (= the frozen mixer), 4.996 after 4.1M gradient tokens, 4.943 after 8.2M. No test number exists; nothing in these notes relies on it.
- **Stopped before producing anything:** the same experiment with d=128 L=1, d=128 L=2 and on the order-4 index (never started); an order-4 TinyStories index for an equal-RAM form B comparison there (killed seconds after its start; nothing written); a second seed for form A (not run).
- Not in git by design: indexes, token-sorted lists, checkpoints and per-token arrays under `data/`.

## Answer in seven lines

1. **Falsifier of N7 ("no configuration beats 5.60 bits at ≥ 160k tok/s"): not triggered.** Form A (mixing over 64 candidates) with a window cache: **5.301 bits/token at 293–344k tok/s best / 190–203k median** over three sessions, its lean variant **5.320 bits at 317–506k best / 302–326k median**, exact greedy, one thread.
2. **Target of N7 (≤ 5.50 bits at ≥ 300k tok/s, "about 5× the L1 point and more than 10× the L2 point"): met by the lean cache head of form A** (median ≥ 302k in all three sessions; by the median of per-round ratios 8× the d=128 L=1 and 18–19× the d=128 L=2 two-level model's head-only decoding, at 0.19 and 0.16 bit better). The full cache head meets the 300k only in its best rounds (5× and 12×).
3. **Form B (bitwise over a code tree) was built after form A worked and is the better model:** **5.085 bits/token** with the cache, **5.449** with orders 1–5 only (the same information as Kneser-Ney order 5, which scores 5.606), on a 2.96 GB index; **5.212** on a 1.25 GB order-4 index. A second seed gives 5.086. It decodes exact greedy at **75–79k tok/s best / 60–63k median** (sessions B, C), 3–5 times slower than form A, and at 97k / 74k on the order-4 index.
4. **Fair baselines (same vocabulary 8,192, same 20M gradient tokens, same index tokens, trained and timed here):** two-level d=64 L=1 5.603; d=128 L=1 5.508; d=128 L=2 5.477 (index 1.49 GB each). Form B without any cache beats all of them; form B on the smaller order-4 index with the cache is 0.27 bit better than the best of them.
5. **Where the gain comes from, honestly:** (a) the window cache (0.23 bit in form A, 0.36 in form B); (b) in form B, a code tree in which distributionally similar tokens share subtrees (0.11 bit over frequency-ordered codes: weights, count states and the cache are then shared by class); (c) the mixing itself is the smallest part (form A, orders only: 0.074 bit over Kneser-Ney).
6. **TinyStories (clean data; all stories / strict subset):** form A with cache 0.817 / 0.840 bits/byte, form B with cache **0.789 / 0.810**; two-level models trained here: d=64 L=1 0.806 / 0.828, d=128 L=1 0.771 / 0.792. So there form B is between the two neural baselines and form A is behind both: the count-and-cache models win on WikiText-103 and do not win on TinyStories.
7. **For the project:** these are the fast, exact baselines the project lacked in the tiny-quality regime (1.27–1.38 bits/byte on WikiText-103): any neural core in this regime must now beat 5.09 bits at ~100k tok/s or 5.30 bits at 200–300k tok/s on one cloud thread. They do not move the capability frontier: they are counts, a 128-token cache and a 0.2–0.4M-parameter mixer; the bits come from the index.

## What was built

| File | Content |
|---|---|
| `implementations/cm_index.py` | Nested successor index, orders 2..N (N = 5 or 4), built from the interpolated Kneser-Ney model of `ngram.py` on the INDEX part of the stream. Per context: successors in order of decreasing exact level probability; next to each successor its quantised log probability at every lower level and its EXACT count at every level. |
| `implementations/cm_skip.py` | Three truncated skip-context successor lists (form A only). |
| `implementations/cm_head.py`, `cm_train.py`, `cm_infer.py`, `cm_infer_fast.py` | **Form A**: candidate scan and mixer inputs, PyTorch reference model, compiled one-pass trainer, reference decoder, fast decoder. |
| `implementations/cm_bit.py`, `cm_bit_fast.py` | **Form B**: token-sorted lists with cumulative counts derived from the same index, the bitwise model, compiled one-pass trainer / evaluator, dense PyTorch reference, exact best-first decoder, fast decoder. |
| `implementations/cm_cache_guard.py`, `cm_data.py`, `cm_ts.py`, `cm_core.py` | guard against stale compiled caches (see "Bugs"); data splits; TinyStories evaluation groups; a tiny transformer core under the frozen form A mixer (tested, not run on real data). |
| `experiments/n7a_cm_index.py`, `n7a2_cm_skip.py`, `n7b_cm_train.py` | form A: index build + count-only baseline on that index; skip lists; training / evaluation. |
| `experiments/n7h_bit_index.py`, `n7j_code_tree.py`, `n7i_bit_train.py` | form B: token-sorted lists; token codes from distributional similarity; training / evaluation. |
| `experiments/n7c_cm_timing.py`, `n7d_two_level_eval.py`, `n7d_ts_two_level_eval.py`, `n7e_tables.py`, `n7g_real_data_checks.py` | same-session timing of everything; per-token evaluation of the two-level baselines on the same token subsets; tables; real-data properness checks of form A. |
| `tests/test_cm.py` (78 tests), `tests/test_cm_bit.py` (34 tests) | below. `implementations/overlap_mask.py` + its test are worker a1's files, taken unchanged from `main-io9rgj-a1`. |

Nothing under `research/` was edited; no existing results file or existing function was changed (`experiments/06d_tinystories_escape.py` rewrites `results/exp06_index_200000000.json` as a side effect; I restored the committed file and kept my copy as `results/n7_ts_exp06_index_200000000.json`).

### Form A (mix over the head's 64 candidates + ESCAPE, count-model tail)

Context c = the window so far (at most 128 tokens, as the two-level models). Candidate set S(c), 64 distinct tokens: up to 8 cache candidates (tokens that followed the current token earlier in the window), then all successors of the 4-token context, then of each shorter suffix, then frequent unigrams. The head is a softmax over S(c) ∪ {ESCAPE} of

  z(w) = Σ_j (W_pos[j] + W_c[state(w)][j]) · f_j(w) + bias tables,   e = Σ_j U_pos[j] · g_j + bias,
  W_pos = w0 + W_tok[x_t] + Σ_k W_tu,k[state of the order-k context]   (U_pos alike),

a log-linear ("geometric") mixture whose weight set is the SUM of weight sets selected by small contexts. Inputs per candidate: log p_k(w | k−1 tokens), k = 1..5 (the Kneser-Ney level distributions of the index); three window statistics (occurrences of w, times w followed x_t, times w followed (x_{t−1}, x_t)); three skip-context log shares. 94k–209k trained parameters (44k in the smallest variant). Outside S(c): P(w) = P(ESC) · p_5(w | context) / Z with Z from the candidates' exact counts (non-negative terms only), so the sum over the vocabulary is 1 up to float64 rounding; where an injected cache candidate's higher-order counts are unknown (19% of positions) the level-2 distribution is the tail. Exact greedy: the tail can only win when ESCAPE beats the best candidate; then a proven bound, then the exact best tail token (the first non-candidate entry of each list; proof in `cm_head.tail_best`). Details, decisions and the proof are unchanged from the first version of these notes and are in the module docstrings.

### Form B (bitwise over a code tree)

Every token has a 13-bit code (8,192 = 2^13); the next token is predicted by 13 binary decisions down the balanced code tree. At the node with code prefix p the model outputs q = sigmoid(Σ_j W[j]·a_j + bias) for "next bit = 1"; P(token | context) is the product of the 13 branch probabilities: **a proper distribution by construction: no candidate set, no ESCAPE, no tail.** Inputs of a node (L, R = the token sets under its two children):

- a_1..a_5: log(P_k(R) / P_k(L)) with P_k(S) the mass of the level-k Kneser-Ney distribution on S. From successor lists sorted by code with cumulative counts, P_k(S) = (n_k(S) − D_k·u_k(S))/T_k + backoff_k·P_{k−1}(S) costs one binary search per order and node (n = count mass inside S, u = distinct successors inside S). **With weight 1 on a_5 and 0 elsewhere (the initial weights) the model is exactly the order-5 Kneser-Ney model** (checked on real data in every run: max |Δ log P| ≤ 5e-7 nat, the precision of the stored reference).
- three cache inputs: the change of the node's log odds when the count model is linearly interpolated with (i) the window's unigram distribution, (ii) the distribution of the tokens that followed the current token earlier in the window, (iii) the same for the current two tokens (constants 1, 3, 6 divided by the respective counts).
- Weight sets, summed as in form A, selected by: the node itself (8,191 rows); per order the node's state (bucket of its count mass, which side is empty) × depth class; per order the context's state (bucketed total and distinct counts) × depth class; highest order with a successor inside the node × depth; three cache states; the current token × depth class; the class (top 6 code bits) of the current token and of the token before it × node (depth < 6). 255k–387k trained numbers.
- **Codes.** `n7j_code_tree.py`: every token gets an embedding from a rank-256 SVD of log(1 + level-2 counts of the index) (how it continues, what precedes it); the vocabulary is split recursively into halves of equal size along the first principal direction, refined by 8 rounds of balanced 2-means. Tokens that share a subtree are then distributionally similar, so node weights, node count states and the window statistics act on classes: the window's unigram count inside a node is a "topic / class cache". Only index statistics are used.
- **Exact greedy:** best-first search over the tree (a max-heap of open nodes by path log probability; the first leaf popped is the argmax; exact ties go to the lowest token id). On the model's own text it evaluates 14–15 nodes per token (13 is the minimum), on real text 20.
- Memory: the lists (1.05 GB) + the context tables of the index (keys, per-context totals, directories: 1.91 GB) = 2.96 GB; the 4.7 GB of candidate rows of form A are not needed. Order-4 index: 0.56 + 0.69 = 1.25 GB.

**Decisions where the section was vague.** (1) "Statistics pre-trained offline": the Kneser-Ney level distributions and exact counts of the index, not learned tables. (2) "Mixer weight sets selected by small hashed contexts": exact small contexts (current token, per-order states, node, classes); hashed 2- and 3-token weight sets were tried in form A: +0.000–0.002 bit, not used. (3) Count tail of form A: the full order-5 model outside S(c). (4) Training "in one pass on the gradient split": 20.0M targets (the two-level models' budget), each gradient token at most once, windows of 128 with stride 64 and the second half scored, online Adagrad after every scored position; learning rate chosen on validation (form A 0.005 / 0.01, form B 0.02). (5) Cache window = the model's 128-token window. (6) "Bitwise over a code tree": a balanced tree of depth 13 with the mixer inputs taken from exact subtree masses instead of hashed bit histories (PAQ's state machines), so that the untrained model is the count model and the index of form A is reused. (7) "Topic contexts": not a separate arm; the class cache of form B's similarity tree is the closest thing built. (8) "Second mixing layer": tried in form A (context-selected rescaling of each weight-set family): no effect; not built for form B.

## Tests (`tests/test_cm.py` 78, `tests/test_cm_bit.py` 34; `python -m pytest tests -q`: 246 passed at 10:28 UTC = 94 that existed + 40 of worker a1's overlap mask + these 112)

Form A: index = `KneserNey.logprob` at every order; tail = independent dense reference = Kneser-Ney; causality; probabilities sum to 1 (1e-9) in every configuration; compiled evaluation = PyTorch reference; one compiled update = autograd gradient; compiled decoding = PyTorch greedy tokens (12 configurations × 2 orders); fast decoder = reference decoder; lookup regression test.
Form B: list structure (sorted, counts add up to the context total); **untrained model = `KneserNey.logprob` for every token of the vocabulary (1e-10) and sums to 1 (1e-12)**, also with a vocabulary that is not a power of two and with permuted codes; compiled log probabilities of ALL tokens = dense PyTorch reference (1e-9) with random weights, cache on and off, every family on and off; **causality** (tokens after t changed → bit-identical outputs at ≤ t, and a change after t is seen); one compiled Adagrad step = autograd gradient of the dense reference for every weight (also with all families); **best-first search = argmax of the dense reference; decoder = reference greedy loop token for token**; exact ties → lowest token id; fast decoder = reference decoder (several table settings, workspace reuse), replay = one-step predictions; training reduces held-out loss; with a core added to the node logits (`cm_bit_core.py`) the model starts exactly at the mixer, sums to 1 and is causal.
At every training run on real data: untrained model = Kneser-Ney on the same tokens; compiled = dense reference at three positions with random weights; |Σp − 1| ≤ 2e-15. At every timing run: reference decoders = PyTorch references on every generated token of the first 20 prompts; fast decoders = reference decoders on all 200 prompts.

## Commands (exact) and wall-clock

```
bash experiments/setup_cloud.sh
M="machine=cloud CPU child container (4 vCPU), 4 threads, not target hardware"
python experiments/04g_escape_softmax.py n7_esc64_prior_L0 L=0 "$M"                  # 1,912 s
python experiments/04g_escape_softmax.py n7_esc64_prior_d64L1 d=64 L=1 "$M"          # 2,133 s
python experiments/04g_escape_softmax.py n7_esc64_prior_L1 L=1 "$M"                  # 3,558 s (3 threads, shared with other jobs)
python experiments/04g_escape_softmax.py n7_esc64_prior L=2 "$M"                     # 3,189 s (shared with 4-5 other jobs)
python experiments/n7a_cm_index.py data=wt103 N=5 index_frac=0.8                     # 605 s, peak 11.9 GB, index 4.97 GB
python experiments/n7a_cm_index.py data=wt103 N=4 index_frac=0.8                     # 321 s, peak 7.3 GB, index 2.24 GB
python experiments/n7a2_cm_skip.py data=wt103 index_frac=0.8                         # 32 s, 0.37 GB
C="data=wt103 tokens=2e7 valid_every=40"                                              # form A, one thread each, 300-810 s each
python experiments/n7b_cm_train.py w_base  $C use=tok,tu,candw lr=0.005
python experiments/n7b_cm_train.py w_c8    $C use=tok,tu,candw lr=0.01 cache=1 cc1=8
python experiments/n7b_cm_train.py w_c8s   $C use=tok,tu,candw lr=0.01 cache=1 cc1=8 skip=1
#   variants: skip=1 without cache (w_bases), lean=1 (w_*_lean), use=tok,h2,tu,candw (w_*_h2), layers=2 (w_c8s_l2), use=tu (w_c8_min), N=4 (w4_base, w4_c8s)
python experiments/n7j_code_tree.py data=wt103 kind=sem refine=8 rank=256 name=semk256   # 8 s
python experiments/n7h_bit_index.py data=wt103 N=5 code=semk256                      # 19 s (N=4: the same with N=4)
U="use=node,st,tu,top,cu,cf,cf2,tok,cls,cls1"; C="tokens=2e7 valid_every=40 lr=0.02 code=semk256"   # form B, one thread each, 390-490 s each
python experiments/n7i_bit_train.py bs_base $C $U cache=0
python experiments/n7i_bit_train.py bs_c    $C $U cache=1                            # bs_c_s1: seed=1; bs4_*: N=4; bs_c_nocls: without cls,cls1
python experiments/n7i_bit_train.py b_c_lr2 tokens=2e7 valid_every=40 lr=0.02 code=freq cache=1   # frequency-ordered codes (b_base_lr2: cache=0; b_c_id: code=id)
python experiments/n7d_two_level_eval.py n7_esc64_prior_L0 n7_esc64_prior_d64L1 n7_esc64_prior_L1 n7_esc64_prior
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python experiments/n7c_cm_timing.py wt103_sessionB "cloud CPU child container, 1 thread, nothing else running; not target hardware" rounds=9 \
    cm=w_base,w_bases,w_base_lean,w_c8,w_c8_lean,w_c8s,w_c8s_lean,w_c8_min bit=bs_base,bs_c two=n7_esc64_prior_L0,n7_esc64_prior_d64L1,n7_esc64_prior_L1,n7_esc64_prior
python experiments/n7e_tables.py
# TinyStories: the same scripts with data=ts (index: first 200M tokens; gradient tokens 200M-260M); two-level baselines: experiments/06d_tinystories_escape.py
```
The four two-level baselines reproduce the parent's numbers: 6.0564, 5.6032, 5.5076, 5.4766 bits/token. The exact sequence of sessions is in `logs/n7_timing_lane.sh` (not in git; reproduced in the session files' `args`).

## WikiText-103 results

Test split, 321,472 scored tokens = the tokens 04g scores (windows of 128, stride 64, second half scored). 6.37% of them lie inside spans of ≥ 32 tokens that occur verbatim in train (`implementations/overlap_mask.py`, n = 32, mask over the whole train split); "outside" = the other 93.63%. One seed (window order) per row unless stated.

| Model | index | trained params | bits/token, all | outside the overlap spans | inside | top-1 exact greedy |
|---|---|---|---|---|---|---|
| Count model alone: Kneser-Ney order 5 on the index | (4.33 GB table) | 0 | 5.606 | 5.813 | 2.566 | — |
| Two-level, L=0 (d=128) | 1.49 GB | 1.07M | 6.056 | 6.216 | 3.703 | 31.5% |
| Two-level, d=64, 1 layer | 1.49 GB | 0.58M | 5.603 | 5.751 | 3.433 | 33.6% |
| Two-level, d=128, 1 layer | 1.49 GB | 1.26M | 5.508 | 5.652 | 3.383 | 34.1% |
| Two-level, d=128, 2 layers | 1.49 GB | 1.46M | 5.477 | 5.618 | 3.391 | 34.2% |
| Two-level d=128 L=2 with a cache head (worker w6's runs; no decoder exists; not re-run) | 1.49 GB | 1.46M | 5.304–5.321 | — | — | 35.7–35.8% |
| **Form A, orders 1–5 only** (`w_base`) | 4.97 GB | 133k | **5.532** | 5.737 | 2.508 | 34.5% |
| Form A + skip contexts, no cache (`w_bases`) | 4.97 + 0.37 GB | 159k | 5.514 | 5.719 | 2.509 | 34.7% |
| **Form A + window cache** (`w_c8`) | 4.97 GB | 184k | **5.301** | 5.496 | 2.429 | 37.4% |
| Form A + cache, lean: one count input per candidate (`w_c8_lean`) | 4.97 GB | 144k | 5.320 | 5.515 | 2.442 | 37.2% |
| Form A + cache, weight sets by per-order state only (`w_c8_min`) | 4.97 GB | 44k | 5.330 | 5.527 | 2.438 | 37.1% |
| **Form A + cache + skip contexts** (`w_c8s`) | 4.97 + 0.37 GB | 209k | **5.286** | 5.481 | 2.429 | 37.6% |
| Form A + cache + skip, lean (`w_c8s_lean`) | 4.97 + 0.37 GB | 170k | 5.302 | 5.495 | 2.462 | 37.4% |
| Form A on an ORDER-4 index, orders 1–4 only (`w4_base`) | 2.24 GB | 114k | 5.665 | 5.808 | 3.557 | 32.3% |
| Form A, ORDER-4 index + cache + skip (`w4_c8s`) | 2.24 + 0.37 GB | 189k | 5.414 | 5.548 | 3.451 | 35.6% |
| Form B, orders 1–5 only, frequency-ordered codes (`b_base_lr2`) | 2.96 GB | 206k | 5.517 | 5.719 | 2.540 | 34.4% |
| Form B + window cache, frequency-ordered codes (`b_c_lr2`) | 2.96 GB | 313k | 5.197 | 5.382 | 2.469 | 37.2% |
| Form B + cache, token-id codes (`b_c_id`) | 2.96 GB | 313k | 5.207 | 5.393 | 2.470 | 37.2% |
| Form B + cache, frequency codes, no current-token weight sets (`b_c_notok`) | 2.96 GB | 92k | 5.219 | 5.406 | 2.473 | 37.0% |
| **Form B, orders 1–5 only, similarity codes** (`bs_base`) | 2.96 GB | 255k | **5.449** | 5.646 | 2.556 | 34.4% |
| **Form B + window cache, similarity codes** (`bs_c`) | 2.96 GB | 387k | **5.085** | 5.264 | 2.458 | 37.4% |
| — second seed (`bs_c_s1`) | 2.96 GB | 387k | 5.086 | 5.264 | 2.462 | 37.4% |
| — without the class-context weight sets (`bs_c_nocls`) | 2.96 GB | 313k | 5.093 | 5.272 | 2.459 | 37.4% |
| Form B, ORDER-4 index, orders 1–4 only, similarity codes (`bs4_base`) | 1.25 GB | 211k | 5.587 | 5.721 | 3.614 | 32.2% |
| **Form B, ORDER-4 index + cache, similarity codes** (`bs4_c`) | 1.25 GB | 341k | **5.212** | 5.332 | 3.451 | 35.4% |

(Full tables with validation, halves, step-0 numbers, tail and search statistics, more variants: `results/n7_tables.md`. 2M-token pilots of form B: `results/n7_bit_pilots/`.)

Reading the quality table:
- **Form B with similarity codes is the best model of this branch at every index size**: 5.085 (2.96 GB), 5.212 (1.25 GB) against 5.286 for form A's best (5.34 GB) and 5.477 for the best two-level model trained here (1.49 GB). The second seed differs by 0.001.
- **The cache is worth 0.23 bit in form A and 0.36 bit in form B** (5.449 → 5.085); the two-level models were not given this information explicitly (worker w6 measured 5.30–5.32 for a two-level d=128 L=2 model WITH a cache head).
- **Without any cache**, i.e. with exactly the information of Kneser-Ney order 5 (5.606): form A 5.532, form B with frequency codes 5.517, form B with similarity codes 5.449. The last one is below all four two-level models (5.477–6.056), on all tokens; **outside the verbatim-overlap spans it is not** (5.646 against 5.618 for the L=2 and 5.652 for the d=128 L=1 two-level model).
- **The code tree matters more than anything else in form B**: token ids 5.207, frequency order 5.197, distributional similarity 5.085 (the three trees give identical untrained models). Smaller pieces: current-token weight sets 0.022, class-context weight sets 0.008.
- **Outside the verbatim-overlap spans every model is 0.12–0.21 bit worse, the order-5 count models most** (inside the spans they pay 2.4–2.6 bits/token, the two-level models and the order-4 count models 3.4–3.7). The ordering "form B + cache < form A + cache < two-level" holds on both subsets.
- Top-1 does not follow the bits: form B's best model has 37.4%, form A's best 37.6%.
- Leak check (M17): step 0, gradient windows vs first 40k validation tokens: 5.695 / 5.600 (form A, orders only), 5.745 / 5.651 (form A, cache), 5.693 / 5.600 (form B: the untrained model is Kneser-Ney with and without cache inputs). Training loss is not below held-out loss at step 0. The codes of form B are computed from index statistics only.

### Decoding speed

One process, one thread, nothing else running; greedy; 200 prompts of 16 test tokens, 112 new tokens; every configuration decodes all prompts once per round, rounds interleaved. Two-level models: `tiny_infer_fast.py` (worker w8). New tokens per second, best / median over the rounds of each session.

Session A: form A + three two-level models (7 rounds). Session B: everything (9 rounds). Session C: repeat with a subset of form A and form B (9 rounds). Order-4 session: the order-4 index variants (9 rounds). "-": not in that session. In every session ALL checks passed (two-level fast engine = reference engine on 20 prompts; reference decoders = PyTorch references on every generated token of the first 20 prompts; fast decoders = reference decoders on all 200 prompts).

| Configuration | bits/token | exact for its model | session A | session B | session C |
|---|---|---|---|---|---|
| Two-level L=0, exact greedy | 6.056 | yes | 19,777 / 15,081 | 17,166 / 12,706 | 17,462 / 13,370 |
| Two-level L=0, head only | 6.056 | no | 518,830 / 355,843 | 496,220 / 329,495 | 484,632 / 353,239 |
| Two-level d=64 L=1, exact greedy | 5.603 | yes | 34,234 / 29,542 | 33,311 / 22,018 | 30,230 / 24,228 |
| Two-level d=64 L=1, head only | 5.603 | no | 131,377 / 121,489 | 120,077 / 88,700 | 125,976 / 90,876 |
| Two-level d=128 L=1, exact greedy | 5.508 | yes | 15,782 / 14,155 | 11,768 / 11,060 | 12,781 / 11,599 |
| Two-level d=128 L=1, head only | 5.508 | no | 56,154 / 50,851 | 51,729 / 37,537 | 43,250 / 37,834 |
| Two-level d=128 L=2, exact greedy | 5.477 | yes | - | 8,374 / 7,921 | 8,837 / 7,969 |
| Two-level d=128 L=2, head only | 5.477 | no | - | 22,730 / 16,514 | 20,278 / 16,934 |
| Form A, orders 1–5 (`w_base`), exact greedy | 5.532 | yes | 378,864 / 351,334 | 347,561 / 203,117 | 383,922 / 211,459 |
| — lean (`w_base_lean`) | 5.553 | yes | 686,375 / 416,625 | 574,908 / 403,800 | - |
| — + skip (`w_bases`) | 5.514 | yes | 295,207 / 161,062 | 167,396 / 157,607 | - |
| **Form A + cache (`w_c8`), exact greedy** | **5.301** | yes | 326,061 / 195,723 | 293,349 / 189,579 | 344,110 / 203,200 |
| **— lean (`w_c8_lean`)** | **5.320** | yes | 506,131 / 326,499 | 316,952 / 302,435 | 432,877 / 321,577 |
| — per-order weight sets only (`w_c8_min`) | 5.330 | yes | 371,480 / 226,201 | 223,683 / 213,295 | - |
| Form A + cache + skip (`w_c8s`), exact greedy | 5.286 | yes | 242,852 / 150,755 | 157,606 / 140,689 | - |
| — lean (`w_c8s_lean`) | 5.302 | yes | 312,633 / 211,103 | 210,289 / 197,975 | - |
| `w_c8`, reference decoder (`cm_infer.py`), exact | 5.301 | yes | 102,873 / 90,784 | 68,488 / 67,647 | 87,809 / 70,644 |
| `w_c8`, replay of the real test text (exact) | 5.301 | yes | 271,964 / 176,760 | 208,292 / 165,135 | 246,768 / 176,815 |
| Form B, orders 1–5 (`bs_base`), exact greedy | 5.449 | yes | - | 52,490 / 49,888 | 67,005 / 52,347 |
| **Form B + cache (`bs_c`), exact greedy** | **5.085** | yes | - | **79,329 / 60,416** | **75,055 / 62,815** |
| `bs_c`, descent (the likelier branch at every node) | 5.085 | no | - | 109,038 / 68,805 | 87,062 / 74,350 |
| `bs_c`, reference decoder (`cm_bit.py`), exact | 5.085 | yes | - | 51,763 / 43,704 | 52,909 / 45,019 |
| `bs_c`, replay of the real test text (exact) | 5.085 | yes | - | 61,880 / 43,653 | 57,130 / 44,451 |
| Form B + cache, frequency-ordered codes (`b_c_lr2`), exact greedy | 5.197 | yes | - | - | 69,701 / 64,337 |

Order-4 session (index 1.25 GB for form B, 2.24 + 0.37 GB for form A, 1.49 GB for the two-level models):

| Configuration | bits/token | exact for its model | best / median |
|---|---|---|---|
| Two-level d=64 L=1, exact greedy / head only | 5.603 | yes / no | 30,993 / 22,370 and 120,912 / 88,826 |
| Two-level d=128 L=1, exact greedy / head only | 5.508 | yes / no | 14,741 / 11,455 and 45,106 / 36,826 |
| Two-level d=128 L=2, exact greedy / head only | 5.477 | yes / no | 9,211 / 8,427 and 23,016 / 19,192 |
| Form A, order-4 index (`w4_base`), exact greedy | 5.665 | yes | 461,037 / 258,521 |
| Form A, order-4 index + cache + skip (`w4_c8s`), exact greedy | 5.414 | yes | 269,054 / 208,611 |
| Form B, order-4 index (`bs4_base`), exact greedy | 5.587 | yes | 66,541 / 59,466 |
| **Form B, order-4 index + cache (`bs4_c`), exact greedy** | **5.212** | yes | **96,518 / 74,034** |

Median of the per-round ratios, context mixing exact greedy ÷ two-level (sessions B / C; the order-4 rows from the order-4 session):

| | d=64 L=1 head only | d=128 L=1 head only | d=128 L=2 head only | d=128 L=2 exact |
|---|---|---|---|---|
| `w_c8_lean` (5.320) | 3.3× / 3.5× | 8.1× / 8.2× | 17.7× / 19.0× | 39.3× / 40.4× |
| `w_c8` (5.301) | 2.0× / 2.2× | 5.0× / 5.3× | 11.5× / 12.2× | 24.4× / 25.9× |
| `bs_c` (5.085) | 0.7× / 0.7× | 1.6× / 1.6× | 3.7× / 3.7× | 7.6× / 7.4× |
| `bs_base` (5.449) | 0.5× / 0.6× | 1.3× / 1.3× | 3.0× / 3.0× | 6.4× / 6.6× |
| `w4_c8s` (5.414), order-4 index | 2.2× | 5.2× | 11.0× | 25.3× |
| `bs4_c` (5.212), order-4 index | 0.9× | 2.0× | 4.0× | 8.7× |

(Ranges over the rounds and every other pair: `results/n7_tables.md`.)

- **Timing noise is large on this machine.** Single rounds of the same configuration differ by up to 1.9×; the medians of sessions B and C are 25–42% below session A's for the same code (`w_base` 351k → 203k / 211k, two-level d=64 L=1 head only 121k → 89k / 91k). Best, median and per-round ratios are therefore all given, and only same-session ratios are compared: read them as "form A with cache ≈ 5–8× the d=128 L=1 and 12–19× the d=128 L=2 head-only point; form B with cache ≈ 1.6× and 3.7×", not to two digits.
- The two-level "head only" numbers are approximate decoding (never the tail); their exact greedy decoding pays the 8,192 × d tail product on 42–61% of generated tokens. Form A's and form B's numbers are exact greedy of their models.
- **Form B is 3–5 times slower than form A.** It evaluates 15.0 tree nodes per generated token with the cache (13 is the minimum) and 19.9 without, 19.9 / 21.3 on real text; a node costs about 0.5 µs of arithmetic with everything in cache (five subtree-mass updates and logarithms, three cache inputs, about twelve weight rows of nine numbers), and the per-position set-up (four context lookups, follower lists) 1–2 µs. Its "descent" mode (the likelier branch at every node, 13 nodes) is NOT a usable approximation: it reproduces the exact greedy sequence on 0–2% of prompts and is only 15–50% faster.
- On real text (replay) form A is 15–25% slower than on its own greedy continuations, form B with the cache 20–30% (more search).
- Where form A's time goes (differences between timed variants, session A best rounds): cache 0.4 µs/token, skip lists 1.0–1.2 µs, the per-level inputs and count-bucket biases that the lean variant drops 1.1–1.2 µs.
- Memory actually held by the timed process: form A: index 4.97 GB + 1.93 GB of packed context rows and fine directories for its fast decoder + 0.37 GB skip lists where used; form B: 2.96 GB (order 5) or 1.25 GB (order 4) + 0.08 GB of split-point tables for long lists; two-level models: 1.49 GB.

## TinyStories (clean data)

Index: first 200M tokens of the clean stream (form A: 3.51 GB order 5 + 0.17 GB skip lists; form B: 0.75 GB lists + 1.11 GB context tables); gradient tokens from 200M–260M, 20.0M targets used; evaluation: all 1,888 clean stories (1,500,161 bytes) and the 1,641 strict ones (1,305,076 bytes), conventions of `results/reference_table_clean.md` (worker p0): bits of story tokens 2.. divided by the bytes of all text of the group. **No TinyStories validation split exists in this pipeline, so nothing was tuned on TinyStories: every setting (learning rates, constants, families, the recipe for the codes) was fixed on WikiText-103 validation and transferred.**

| Model | index | bits/byte, all | bits/byte, strict | top-1 all / strict |
|---|---|---|---|---|
| Kneser-Ney order 5 on the same 200M tokens (worker p0's table, not re-run) | 2.78 GB | 0.886 | 0.912 | — |
| Two-level, no transformer layer (d=128, L=0), trained here | 0.85 GB | 0.965 | 0.989 | 40.5% / 39.6% |
| Two-level, d=64, 1 layer, trained here | 0.85 GB | 0.806 | 0.828 | 47.0% / 45.9% |
| Two-level, d=128, 1 layer, trained here | 0.85 GB | 0.771 | 0.792 | 48.5% / 47.4% |
| Two-level, d=128, 2 layers (worker p0's table, not re-run) | 0.85 GB | 0.761 | 0.783 | 49.0% / 47.9% |
| Published TinyStories-1M / -3M (worker p0's table, not re-run; other tokenizer) | 0 | 0.773 / 0.617 | 0.789 / 0.633 | 49.8% / 56.9% (all) |
| Form A, orders 1–5 only (`ts_base`) | 3.51 GB | 0.875 | 0.899 | 43.5% / 42.4% |
| Form A + window cache (`ts_c8`) | 3.51 GB | 0.820 | 0.843 | 46.2% / 45.1% |
| Form A + cache, lean (`ts_c8_lean`) | 3.51 GB | 0.824 | 0.847 | 46.0% / 45.0% |
| Form A + cache + skip contexts (`ts_c8s`) | 3.51 + 0.17 GB | 0.817 | 0.840 | 46.3% / 45.2% |
| Form B, orders 1–5 only, frequency-ordered codes (`ts_b_base`) | 1.86 GB | 0.873 | 0.897 | 43.5% / 42.4% |
| Form B + cache, frequency-ordered codes (`ts_b_c`) | 1.86 GB | 0.814 | 0.836 | 45.2% / 44.2% |
| Form B, orders 1–5 only, similarity codes (`ts_bs_base`) | 1.86 GB | 0.866 | 0.890 | 43.5% / 42.4% |
| **Form B + cache, similarity codes** (`ts_bs_c`) | 1.86 GB | **0.789** | **0.810** | 45.8% / 44.8% |

- **On TinyStories the count-and-cache models do not beat the tiny transformers.** Form A with cache (0.817–0.824) is behind the d=64 L=1 two-level model (0.806); form B with cache (0.789) is ahead of it by 0.017 and behind the d=128 L=1 model (0.771) by 0.018, the d=128 L=2 model (0.761) by 0.028 and the published 1M model (0.773) by 0.016. Both conclusions hold on the strict subset.
- The same two effects as on WikiText-103, smaller: cache 0.055–0.077 bits/byte, similarity codes 0.025 with the cache and 0.007 without.
- Top-1 is 1.2–2.7 points lower than the two-level models' although the bits are close: TinyStories rewards a model of the story so far more than WikiText rewards it, and a 128-token cache is not that.

TinyStories decoding speed (same protocol; new tokens per second, best / median; three sessions, ALL checks passed in each):

| Configuration | bits/byte, all | exact for its model | session A | session B | session C |
|---|---|---|---|---|---|
| Two-level L=0, exact greedy / head only | 0.965 | yes / no | 66,232 / 54,900 and 505,009 / 452,675 | 64,035 / 45,702 and 491,361 / 358,381 | 68,613 / 56,867 and 523,469 / 482,156 |
| Two-level d=64 L=1, exact greedy | 0.806 | yes | 95,216 / 90,933 | 104,846 / 90,886 | 104,464 / 88,347 |
| Two-level d=64 L=1, head only | 0.806 | no | 120,902 / 106,647 | 138,049 / 115,626 | 138,961 / 119,790 |
| Two-level d=128 L=1, exact greedy | 0.771 | yes | 38,293 / 36,169 | 38,151 / 29,345 | 41,919 / 35,668 |
| Two-level d=128 L=1, head only | 0.771 | no | 51,978 / 48,817 | 53,859 / 42,582 | 55,929 / 51,686 |
| Form A, orders 1–5 (`ts_base`), exact greedy | 0.875 | yes | 434,306 / 404,795 | 447,765 / 256,205 | - |
| Form A + cache (`ts_c8`), exact greedy | 0.820 | yes | 363,992 / 352,797 | 354,683 / 221,892 | 371,580 / 316,876 |
| — lean (`ts_c8_lean`) | 0.824 | yes | 568,605 / 468,361 | 574,831 / 367,798 | 591,139 / 505,086 |
| Form A + cache + skip (`ts_c8s`), exact greedy | 0.817 | yes | 251,773 / 198,839 | 241,923 / 196,670 | - |
| Form B, orders 1–5 (`ts_bs_base`), exact greedy | 0.866 | yes | - | 103,082 / 81,475 | 100,894 / 86,908 |
| **Form B + cache (`ts_bs_c`), exact greedy** | **0.789** | yes | - | 99,194 / 62,796 | 95,062 / 76,794 |
| Form B + cache, frequency-ordered codes (`ts_b_c`), exact greedy | 0.814 | yes | - | - | 104,257 / 84,664 |

- On TinyStories the two-level models need the tail on only 4–16% of generated tokens, so their exact decoding is nearly as fast as head-only, and the d=64 L=1 model (0.806) decodes exactly at 88–91k tok/s median.
- Form A: 0.82 bits/byte at 220–350k (cache) or 370–505k (lean) tok/s median: 2.5–4.4× the head-only speed of the d=64 L=1 model at 0.014–0.018 bits/byte worse, 6–10× that of the d=128 L=1 model at 0.05 worse.
- Form B with cache: 0.789 at 63–77k tok/s median: by the median of per-round ratios 0.7–0.8× the d=64 L=1 model's head-only speed (0.8–0.9× its exact speed) at 0.017 bits/byte better, 1.5–1.7× the d=128 L=1 model's head-only speed at 0.018 worse. **No gain at matched quality on TinyStories:** form B sits on the line between the two transformer points.

## Bugs found on the way (both affected numbers; both fixed; superseded results are kept)

1. **Context lookup (`cm_head._find`).** The binary search inside a directory bucket skipped its last candidate: with more than 8 keys per bucket an existing context could be reported as unseen (8.8% of the order-5 and 3.6% of the order-4 contexts of the full index; never in the unit tests, whose buckets were small). The model stayed a proper distribution but lost 0.03 bit. Found because the fast decoder, which has its own context tables, disagreed with the reference decoder on real data. Regression test added.
2. **Stale compiled cache.** numba's on-disk cache is keyed on the source file of the compiled function only. After fix 1 in `cm_head.py` the cached trainer of `cm_train.py` and reference decoder of `cm_infer.py` still contained the old lookup. The first "final" runs of form A (05:16 UTC: 5.564 / 5.331 / 5.312 bits) were therefore trained and scored with bug 1. Found because the untrained mixer scored 5.636 where it must equal Kneser-Ney (5.606). Now `cm_cache_guard.py` deletes a module's cache when a dependency is newer, and every training run asserts on real data that the untrained model equals Kneser-Ney on the same tokens and that the compiled code equals the reference. **The same pitfall exists elsewhere in the repository** (`tiny_infer_fast.py` and `tiny_infer_tail.py` compile calls into `tiny_infer.py` with `cache=True`): anyone editing `tiny_infer.py` should delete `implementations/__pycache__/*.nb*`.
All results produced before the fixes are in `results/superseded_lookup_bug/` or carry the names `pilot_*`, `q_*`, `v2p_*`, `f_*`, `a_*` (2M-token pilots; direction only).
3. Smaller: the first timing attempts were killed for memory (the script loaded the index once per model variant); two list builds started side by side at 09:26 UTC got one of them killed for memory (rerun alone; no result was affected). The first form B decoder spent most of its time on reference counting of array views in compiled code (found by timing a search with all data in cache: 0.65 µs per node, of which the arithmetic explained a third); the fast decoder now creates none in its inner loop.

## Caveats, every one

1. **Cloud CPU, one thread, noisy.** Not the laptop. Rounds of one configuration differ by up to 1.9×; only same-session numbers are compared; ratios are good to about ±40%.
2. **The quality advantage over the two-level models is largely the cache.** Equal information (same index tokens, no cache): form A 5.532, form B 5.449–5.517 vs two-level 5.603 (d=64 L=1), 5.508 (d=128 L=1), 5.477 (d=128 L=2); outside the verbatim-overlap spans form B without cache (5.646) is level with the d=128 two-level models (5.618–5.652), not ahead. A two-level model with a cache head reaches 5.30–5.32 (w6; no decoder).
3. **Index size.** Form A: 4.97 GB (order 5) against 1.49 GB for the two-level models' order-4 index; as timed, 6.9 GB with the fast decoder's tables. Form B: 2.96 GB (order 5), 1.25 GB (order 4); the 1.25 GB variant is the like-for-like one and scores 5.212 with the cache, 5.587 without (then worse than every two-level model with a transformer layer).
4. **Verbatim overlap** helps the order-5 count models most (see the table); conclusions are stated on both subsets.
5. **Quality regime.** 5.09–5.53 bits/token = 1.27–1.38 bits/byte; SmolLM2-135M is at 0.98 on this text (M14). Nothing here addresses capability.
6. **Selection.** One seed (window order) per configuration; form B's main model has a second seed (Δ 0.001). Variant choices were made on validation (form A) or on the first 40,000 validation tokens after 2M–5M gradient tokens (form B: code order among six candidates, cache constants among six settings, learning rate, families). The pilot scripts also printed test numbers on the first 60,000 test tokens; I did not select on them, but I saw them. The 0.001–0.02 differences between variants carry a selection risk; the cache effect (0.23–0.36) and the code-tree effect (0.11) do not.
7. **Greedy text.** Speed is measured on greedy continuations (the project's protocol); the replay rows give the cost on real text (form B: 20 search nodes per token instead of 14–15). Sampling was not implemented (form B: one descent of 13 nodes per token; form A: one head softmax and, with probability P(ESC) ≈ 0.2, one draw from the tail).
8. **Equal training tokens:** 20.0M targets each; the two-level models sample windows with replacement from the 26.9M-token gradient split, the mixers use each target at most once. Training takes 5–17 minutes on one thread against 32–59 minutes on 3–4 threads for the two-level models.
9. Form A uses the level-2 tail on 19% of positions of the cache models. Form B has no such approximation.
10. Context = 128 tokens for every model; the caches never see more than the window.
11. Form A is defined with float32 weights (evaluated and decoded as such). Form B uses float64 weights; its fast decoder adds the same products in a different order, so logits can differ in the last bits; token identity with the reference decoder is checked on all 200 prompts of every timing session.
12. TinyStories: nothing tuned there (no validation split); the reference rows of worker p0 were not re-run by me.

## What it means for the project's goal

- **On WikiText-103 there is a real, honestly measured gain in the tiny-quality regime, on both axes**, against two-level models with the same vocabulary, the same index tokens and the same 20M gradient tokens, trained and timed in the same container:
  - *speed at better bits:* form A's lean cache head, 5.320 bits at a median of 302–326k tok/s, exact greedy: 8× the head-only (approximate) speed of the d=128 L=1 model (5.508) and 18–19× that of the d=128 L=2 model (5.477), 27× and 39–40× their exact speed. It is the section's target ("about 5× the L1 point and more than 10× the L2 point") with 0.16–0.19 bit to spare.
  - *bits at equal or better speed:* form B with the cache, 5.085 bits at a median of 60–63k tok/s, exact greedy: 0.39 bit better than the d=128 L=2 model and 3.7× faster than its head-only decoding (7.5× its exact decoding); 0.42 bit better than the d=128 L=1 model at 1.6× its head-only speed; against the d=64 L=1 model 0.52 bit better at 0.7× its head-only speed. With the index cut to 1.25 GB (below the two-level models' 1.49 GB): 5.212 bits at 74k median.
- **The gain is the cache, the code tree and exactness, in that order; it is not "a neural core is unnecessary".** With equal information (no cache) form B is 0.03–0.15 bit ahead of the two-level models on all test tokens and level with the d=128 ones outside the verbatim-overlap spans; the two-level models were never given a cache or a class structure. The interpolation diagnostic (`experiments/n7k_interpolation.py`, `results/n7_interpolation_diagnostic_v2.json`: weight fitted on the first half of the scored test tokens, bits on the second half; not a model) says the tiny transformers still know things form B does not: form B with cache alone 5.262 on that half; mixed with the d=64 L=1 / d=128 L=1 / d=128 L=2 two-level model 5.197 / 5.164 / 5.150 (0.07–0.11 bit; with form A in place of form B the same mixtures gain 0.12–0.20). Mixing form A into form B gains 0.011: form A adds nothing to form B.
- **It does not carry over to TinyStories.** There form A is behind the d=64 L=1 two-level model and form B lies between the d=64 and the d=128 one-layer models in both bits and speed. A corpus of simple stories gives a 128-token cache and 200M tokens of counts less to exploit than an encyclopedia gives them, and a tiny transformer more.
- **It does not approach useful quality and does not scale by itself.** 1.27 bits/byte against 0.98 for SmolLM2-135M on this text (M14). The model is the index: its bits come from 108M tokens of in-domain text held in 1.25–5 GB of RAM and from a 128-token cache; M13 / M18(d) measured how slowly counts improve with data.
- **What the project can take from it.** (1) Baselines: Level-1 claims in the tiny regime (D9, D11) have to be restated against "counts + cache + mixer": on WikiText-103 no two-level model of this project (≤ 1.5M parameters, ≤ 2 layers, 20M gradient tokens) reaches form B's bits, and none reaches form A's speed at form A's bits. (2) Two measured budgets for exact, product-free prediction on one cloud thread: 2–4 µs per token for form A's 64 candidates, 10–16 µs for form B's 13 binary decisions (15–20 node evaluations). (3) The similarity code tree: it turned count states, per-node weights and a window cache into class-level statistics and was worth 0.11 bit on WikiText-103 and 0.025 bits/byte on TinyStories for a 8-second computation on index statistics; a neural core could be put under the same tree (a hierarchical softmax whose node logits start from the mixer): code and test exist (`cm_bit_core.py`, `n7l_core_bit.py`), the run was cut off half-way (see "State at stop"), so whether it pays is NOT measured.
- For the 50,000 tok/s target: form A exceeds it 4–6× and form B 1.2–1.6× on one cloud thread, both with exact greedy decoding, at tiny-model quality. That says nothing about reaching useful quality within that budget.

## Prior art (nothing here is claimed as new)

Log-linear / maximum-entropy n-gram models with count features (Rosenfeld 1996), cache language models (Kuhn & De Mori 1990) and neural caches (Grave et al. 2017), class-based n-gram models and hierarchical clustering of words into a binary tree (Brown et al. 1992), hierarchical softmax over a word tree with learned trees (Morin & Bengio 2005; Mnih & Hinton 2008), skip-gram count models (the SNM line cited in the section), PAQ-style context mixing and gated linear networks (the section's references, unverified by me), short lists with a count model outside the list (Bengio et al. 2000, PRIOR_ART 10b), RNNME-style direct n-gram connections. The constructions here are re-combinations: Kneser-Ney level probabilities (form A) and exact Kneser-Ney subtree masses (form B) as mixer inputs, weight sets selected by count states, an exact Kneser-Ney tail from nested exact counts (form A), a balanced similarity tree as the code (form B). I did not search the literature beyond what the repository already cites; the references in this paragraph other than the repository's are from memory.

## Not done

Skip contexts and a second mixing layer in form B; a separate "topic context" arm; a longer cache than the 128-token window; sampling; the mixer as the head of a larger core (form A: `cm_core.py`, `n7f_core_plus_mixer.py`, tested, not run on real data; form B: `cm_bit_core.py`, `n7l_core_bit.py`, tested, one run stopped half-way); an equal-RAM (order-4) form B run on TinyStories; a second seed for form A; laptop timing.
