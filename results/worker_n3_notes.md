# Worker n3 notes — EXP-N3: neural-key successor index (counts filed under a learned code of the context)

Branch `main-io9rgj-n3`. All timings: **cloud CPU child container, not target hardware** (4 vCPU, 15 GB, no GPU).
Every number below was produced by the runs listed and is written into this file by `experiments/n3_write_notes.py` from the result files; nothing is estimated. **Status: STOPPED at 10:32 UTC on 2026-12-22 at the coordinating session's request (project wrap-up); see State at stop.**

## State at stop (2026-12-22, 10:32 UTC)

Stopped on a message from the coordinating session (project wrap-up asked for by the repository owner). All jobs were killed, nothing is running, everything is committed and pushed to `main-io9rgj-n3`.

**Finished and checked** (result JSON + per-token log-probabilities exist; every number in this file is generated from those files; 127 tests pass, 94 old + 33 new):
- Setup with data identical to the reference; verbatim-overlap mask (reproduces the audit's percentages); baselines retrained here on identical positions (two-level 5.4766, full softmax 6.5158, count tiers, mixtures).
- Pilot (validation only) of key models, code books, level templates, lagged keys and of every control pattern.
- **Main comparison at the 80% index, 2e7 tokens: neural keys seeds 0 and 1 (5.4931, 5.4890), class-context control seeds 0 and 1 (5.4027, 5.4128), skip-gram control seed 0 (5.4192), two-cores-without-index control (5.5454). The falsifier is triggered on both seeds.**
- Frozen-core (one-core and two-core) variants with refitted head scalars: frozen dense core (with and without the logit scale), frozen two-level core with its own codes, with the dense model's codes, with the class control, and the combinations. Decompositions, paired bootstrap intervals, tail-prior probe, key consistency check.

**Partial:**
- Index-size sweep: only the 80% index is complete for both arms. At the 40% index the neural arm finished (5.6595; w4's baseline 5.6412) and the control was stopped at step ~2,000 of 2,441; at the 20% index the neural arm was stopped at step ~1,500. Their files (`results/n3_ctl_class_i0.4.json`, `results/n3_nk_i0.2.json`) hold the training curve only and carry a `"partial"` field. The 10% index was not started.

**Not done (queued, never started):**
- **Decoding speed (tok/s): NOT MEASURED.** The compiled decoding path exists and is tested against PyTorch, the timing script (`experiments/n3_timing.py`) and its driver were smoke-tested, but the measurement was scheduled for the first moment both job queues were idle (about 10:50 UTC) and never ran. No tok/s number of this task may be quoted; the only cost statement below is arithmetic (multiply-adds per token).
- Feature-only / candidate-only decomposition by retraining, equal-gradient-token baseline (4e7 tokens), frozen core with retrained output embeddings, the stronger mixed non-neural control, warm-start runs, third seeds, and baselines of seed 1 / 2 with per-token files. Rows for these say "not run".

**Was running when stopped:** `ctl_class_i0.4` (queue A), `nk_i0.2` (queue B), and the timing driver waiting for an idle machine.

**What can be relied on:** the falsifier verdict at the full index (two seeds, plus every frozen-core variant) and the by-product about class-context features. What is NOT established: the behaviour at smaller index sizes (one neural point only), any decode speed, and the equal-token baseline.

## Answer in six lines (seed 0 unless a second seed is shown; test bits/token, all tokens / outside the verbatim-overlap spans)

- Baseline two-level head (04g, retrained here): 5.4766 / 5.6184.
- **Neural-key arm as specified (48 literal + 16 code-keyed slots, prior features, 2 × 4,096 codes of the frozen d128 L2 state, head retrained from scratch for 2e7 tokens): 5.4931 / 5.6349, i.e. +0.0165 / +0.0165 against the baseline.** Coverage does rise (76.49% → 77.82%), the loss does not fall.
- Non-neural controls with the same 16 slots, levels and features: class contexts 5.4027 / 5.5573 (-0.0740 / -0.0611), skip-grams 5.4192 / 5.5634 (-0.0574 / -0.0550).
- **Falsifier ("less than 0.08 bit over the non-neural control"): TRIGGERED.** Neural keys minus the better control: +0.0904 / +0.0776 bit: the neural arm is not 0.08 better, it is worse. Details, seeds, index sizes and the frozen-core (one-core) reading are below.
- What does help is non-neural: count features under class or skip-gram contexts are worth 0.06–0.07 bit at zero multiply-adds (and 0.6–2.3 GB of extra lists).
- Nothing here is claimed as new; the controls are class-based and skip n-gram statistics, the neural arm is a quantised relative of kNN-LM / RetoMaton-style retrieval (references in IDEAS_ROUND3 are unverified search snippets).

## Setup

- `bash experiments/setup_cloud.sh` was run by hand, line by line, because its `pip install` stalled for an earlier worker: `python3 -m venv .venv`, `uv pip install` of the script's package list (torch 2.16.0, numba 0.68.1, numpy 2.5.5, tokenizers 0.23.3), WikiText-103 only from `Salesforce/wikitext` (the SmolLM2 models and Dolly are not needed by this task and were not downloaded), `experiments/04d_bpe8k.py`, then the tests. `results/downloads.json` and `results/exp04a_tokenize_bpe8k.json` are unchanged.
- Data identical to the reference: `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69…`, train split 134,705,784 tokens, test 321,519, validation 281,272. The 94 existing tests passed before any change.
- M17 split: index = first 80% of train (107,764,627 tokens), gradient = last 20% (26,941,157 tokens).

## Verbatim-overlap mask (COMMON.md, audit finding 5)

`implementations/overlap_mask.py` of worker a1 was not on `main-io9rgj` when this work was done, so the mask was written here (`implementations/n3_overlap.py`, `experiments/n3_overlap_report.py`, `results/n3_overlap.json`): every 32-token window of train is hashed, test positions covered by a matching window are marked.

| span length | test tokens covered | first / second half of test | validation covered |
|---|---|---|---|
| 16 | 8.83% | 12.09% / 5.57% | 6.76% |
| 32 | 6.38% | 8.72% / 4.04% | 3.85% |
| 64 | 4.77% | 6.24% / 3.30% | 2.16% |

The audit's figures (6.4% of test, 8.7% / 4.0% by half, 3.9% of validation) are reproduced. 5.59% of test tokens are covered by spans found in the index part alone, 1.60% by spans in the gradient part alone. Every evaluation below is reported on all 321,472 scored test tokens and on the 301,006 (93.6%) outside the 32-token spans.

## The design as built

**Keyed successor lists** (`implementations/keyed_index.py`). A source is a set of levels; each level is a sorted table `key -> successors by count` (key < 2^50, successor, log share, log(1+count)), counted in one pass over the index split: position i files token i+1 under the key of position i. The head (`implementations/escape_keyed_lm.py`, `KeyedHead`) takes the first m−c candidates of the literal index (the 04g order), then up to c tokens from the keyed lists (level 0 first, by count) that are not among those, then literal candidates again until it has m distinct tokens. Every candidate, literal or keyed, gets three features per keyed level (found among the first R = 64 rows of the level's list; its log share there; its log(1+count) there) with learned scalar weights, plus a learned constant for "not a literal candidate":

  logit(w) = E_w·h + a·(literal log share) + off[literal order, or "not literal"] + Σ_levels wx·(found, log share, log(1+count))

ESC unit, tail softmax and exact-greedy rule are those of `escape_lm.Head`; with no keyed source the model IS that head (test: identical log-probabilities; and the evaluation of the 04g checkpoint through the new script reproduces its test loss to all 16 digits). New trained scalars: 1 + 3 per level = 10 for three levels (w6's cache head: 9).

**The only difference between the arms is the key function:**

- *Neural key* (`implementations/neural_key.py`). A frozen key model gives the state h_t of position t (reads tokens ≤ t of the window). It is rounded to int8 per dimension, q = round((h − μ)·24/σ) (μ, σ from gradient-split states; the same rounding everywhere), cut into two halves of 64 dimensions, and each half is assigned to one of 4,096 k-means centroids: codes (c0, c1). Levels: the joint code J = (c0, c1), then c0, then c1.
- *Non-neural controls*: the key is a hash of a pattern of the last tokens with gaps (skip-grams) or of word classes of the last tokens (class contexts). Word classes: exchange algorithm on bigram counts (`implementations/word_classes.py`; 256 classes; a sweep is tested against a brute-force sweep).

**Leak safety, as required.** Key model, its normaliser (μ, σ), the code books and the word classes are fitted on gradient-split text only (train[0.8n:]; `n3_codes.py` asserts it); every list (literal or keyed) is counted on the index split only (train[:n_index]); the head is trained on the gradient split. Tests: changing every token after position t changes no key, candidate, feature or log-probability at positions ≤ t (pattern keys and neural keys); the model sums to 1 over the vocabulary; the compiled decoding path reproduces the PyTorch model's exact-greedy tokens for pattern keys, neural keys with one or two cores, flat and tree quantisers, residual codes, untied heads (`tests/test_n3_*.py`).

### Decisions where the section was vague (and why)

1. **Which "d128 L2 model" is frozen as key model: the full-softmax model for the main arm, the two-level model for the one-core variant.** Both were trained here (gradient split only, 2e7 tokens, seed 0) and piloted at the 10% index on validation: codes of the dense model's state raise shortlist coverage by +1.71 points with 16 slots, codes of the two-level model's state by +1.16; the dense-keyed lists alone (64 slots, no literal index) cover 68.1% of validation targets against 56.3% (literal index: 70.7%). The dense model also never sees the index, so the same frozen key model serves every index size. Price: the main arm runs two cores per token (key core + retrained core). The reading "the frozen model is the model itself" (one core, zero extra multiply-adds) is run separately with the two-level model's own codes.
2. **Tree-structured k-means (64 top centroids × 64 children per sub-quantiser) instead of flat 4,096-way k-means.** Flat assignment costs 2 × 4,096 × 64 = 524k multiply-adds per token, more than the whole core (393k); the tree costs 16k. Code-book size hardly matters on the pilot (2 × 1,024: +1.58; 2 × 4,096: +1.71; 2 × 16,384: +1.65 points at c = 16). Code books: 1,000,000 gradient-split states, 12 Lloyd iterations.
3. **Levels J; c0; c1** (the plain product code and its sub-codes). Adding the current token to the key ("t,J; t,c0; t,c1") was worse on the pilot (+1.38), residual codes (per-token mean state removed first) much worse (+0.15 plain, +0.96 with the token in the key).
4. **Slots: 48 literal + 16 keyed, R = 64 rows read per list**, as the section says, for every arm.
5. **Controls.** Both named kinds are run with the same 16 slots, three levels and the same features: skip-grams "(x[t−2],·,x[t]); (x[t−3],·,x[t−1],x[t]); (x[t−3],x[t−2],·,x[t])" (rows seen once are not stored, to keep the lists at 0.6 GB) and class contexts "(C(x[t−1]),x[t]); (C(x[t−2]),C(x[t−1]),x[t]); (C(x[t−3]),C(x[t−2]),C(x[t−1]),x[t])" (all rows, 2.31 GB). The falsifier is evaluated against the better of the two.
6. **Protocol of the head training (decided before any result):** the w6 protocol, i.e. a fresh d128 L2 core + head trained from scratch for 2e7 tokens with the extra source in place (same optimiser and sampling as 04g/04h), because the baselines it is compared with (5.477, cache 5.304) were produced that way. The frozen-core reading of "freeze the model, retrain the head" is run as well (scalars only, and with retrained output embeddings).

## Pilot (model-free, validation only): does a source add candidates?

Shortlist coverage = the true next token is among the 64 candidates. The table gives the change in coverage, in points, when c of the 64 slots are taken from the keyed source instead of literal ranks 65−c…64 (windows of 128, stride 64, second half scored; `results/n3_coverage.json`). "Keyed list alone" = all 64 slots offered to the keyed source first. Last column: the same gain measured on gradient-split text, which the key model was trained on (leak check: it should not be larger than on validation). kd = the dense key model, k2 = the two-level model as key model; t64 = 2 × (64 × 64) tree code book, t32 / t128 = 2 × 1,024 / 2 × 16,384, t64r = residual codes; "lag3" = the code of the state three tokens back.

| source (levels) | index | list bytes | c=8 | c=16 | c=32 | keyed list alone, 64 slots | c=16 on gradient-split text |
|---|---|---|---|---|---|---|---|
| t-1 | 0.8 | 0.01 GB | -0.70 | -1.54 | -3.71 | 49.5% | -1.50 |
| t-2,t-1 | 0.8 | 0.53 GB | -0.54 | -1.21 | -2.90 | 50.7% | -1.23 |
| t-2,t0 | 0.8 | 0.71 GB | +0.07 | -0.05 | -0.45 | 58.9% | -0.10 |
| k2/t64: J | 0.1 | 0.11 GB | +0.96 | +1.08 | +0.79 | 48.1% | +0.94 |
| k2/t64: J;c0;c1 | 0.1 | 0.12 GB | +1.00 | +1.16 | +0.82 | 56.3% | +1.00 |
| kd/t128: J;c0;c1 | 0.1 | 0.15 GB | +1.26 | +1.65 | +1.78 | 68.5% | +1.46 |
| kd/t32: J;c0;c1 | 0.1 | 0.04 GB | +1.10 | +1.58 | +1.81 | 67.0% | +1.37 |
| kd/t64: J;c0;c1 | 0.1 | 0.07 GB | +1.26 | +1.71 | +1.92 | 68.1% | +1.61 |
| kd/t64: J;c0;c1 (lag3) | 0.1 | 0.09 GB | -0.58 | -1.37 | -3.67 | 38.2% | -1.35 |
| kd/t64: p,t,c0;p,t,c1 (lag3) | 0.1 | 0.48 GB | +0.04 | +0.03 | -0.00 | 16.0% | +0.04 |
| kd/t64: t,J;t,c0;t,c1 | 0.1 | 0.19 GB | +1.06 | +1.38 | +1.61 | 67.7% | +1.32 |
| kd/t64: t,J;t,c0;t,c1 (lag3) | 0.1 | 0.64 GB | +0.05 | -0.08 | -0.41 | 31.1% | -0.04 |
| kd/t64r: J;c0;c1 | 0.1 | 0.17 GB | +0.36 | +0.15 | -0.94 | 50.3% | +0.07 |
| kd/t64r: t,J;t,c0;t,c1 | 0.1 | 0.51 GB | +0.79 | +0.96 | +1.08 | 51.8% | +0.99 |
| c-1,t0 [C256] | 0.1 | 0.07 GB | +0.12 | +0.14 | +0.04 | 60.9% | +0.20 |
| c-2,c-1,c0 [C256] | 0.1 | 0.12 GB | +0.04 | -0.13 | -0.66 | 47.5% | -0.14 |
| c-2,c-1,t0 [C256] | 0.1 | 0.15 GB | +0.03 | -0.04 | -0.20 | 40.6% | +0.01 |
| c-2,t-1,t0 [C256] | 0.1 | 0.17 GB | -0.02 | -0.05 | -0.11 | 35.0% | -0.01 |
| c-3,c-2,c-1,c0 [C256] | 0.1 | 0.20 GB | +0.11 | +0.07 | -0.10 | 26.6% | +0.06 |
| c-3,c-2,c-1,t0 [C256] | 0.1 | 0.21 GB | +0.06 | +0.04 | -0.02 | 21.5% | +0.06 |
| c-3,c-2,t-1,t0 [C256] | 0.1 | 0.22 GB | +0.01 | -0.00 | -0.03 | 18.2% | +0.02 |
| t-1 | 0.1 | 0.01 GB | -0.66 | -1.44 | -3.56 | 47.7% | -1.44 |
| t-2,t-1 | 0.1 | 0.13 GB | -0.39 | -0.92 | -2.26 | 36.8% | -0.97 |
| t-2,t0 | 0.1 | 0.15 GB | +0.04 | -0.08 | -0.36 | 40.7% | -0.04 |
| t-3,t-1,t0 | 0.1 | 0.22 GB | +0.01 | -0.03 | -0.06 | 18.2% | +0.01 |
| t-3,t-2,t-1,t0 | 0.1 | 0.23 GB | +0.02 | +0.02 | +0.02 | 13.4% | +0.03 |
| t-3,t-2,t0 | 0.1 | 0.22 GB | +0.09 | +0.06 | +0.02 | 17.5% | +0.08 |
| t-3,t0 | 0.1 | 0.17 GB | +0.02 | -0.11 | -0.40 | 33.0% | -0.06 |

literal index alone, m=64, index 0.8: 76.44% of validation targets

- **Neural codes do add candidates; the non-neural patterns do not.** At the 10% index, 16 code-keyed slots raise coverage by 1.7 points; no skip-gram or class-context pattern gains more than 0.14 points at either index size tried: their successors are already in the literal list.
- The gain on gradient-split text (+1.61) is not larger than on validation (+1.71): no sign that the codes are sharper on text the key model was trained on.
- The code-keyed lists are small: 0.19 GB at the full index (857,014 distinct joint codes over 107.8 M positions), against 1.49 GB for the literal index and 2.31 GB for the class-context control's lists.
- Codes of an older state carry no candidates: keyed by the state three tokens back (with or without the current token in the key) the gain is −1.37 to +0.03 points. What the dense state adds as a key is a soft version of the recent context, not long-range context.

## Results

### 1. Baselines reproduced in this container, on identical positions (test; `results/n3_baselines_0.8.json`, `results/n3_base_s0.json`)

| Model | bits/token, all (321,472) | outside overlap spans (301,006) | inside (20,466) | first / second half of test |
|---|---|---|---|---|
| Full softmax, same core (gradient on the last 20% only, 2e7 tokens) | 6.5158 | 6.5382 | 6.187 | 6.454 / 6.578 |
| Count tier, Kneser-Ney order 4, same 80% index | 5.7231 | 5.8796 | 3.421 | 5.552 / 5.894 |
| Count tier, order 5 | 5.6063 | 5.8130 | 2.566 | 5.410 / 5.803 |
| Mixture full softmax + order-4 tier (weight 0.66, fitted on validation) | 5.4623 | 5.5870 | 3.629 | 5.305 / 5.620 |
| Mixture full softmax + order-5 tier (weight 0.67, fitted on validation) | 5.3606 | 5.5312 | 2.850 | 5.182 / 5.539 |
| Two-level head, m = 64 (04g, retrained here, seed 0) | 5.4766 | 5.6184 | 3.391 | 5.304 / 5.649 |

The 04g baseline retrained here gives 5.4766 on test (M17: 5.477; `experiments/n3_train.py` evaluating that checkpoint returns the same 16 digits as the 04g script). The plain mixture of the full-softmax model with a count tier of the same index beats the two-level head on identical positions, by 0.1161 bit for the order-5 tier: the audit's finding 4, reproduced with the weight fitted on validation.

### 2. Main comparison: 80% index, 2e7 training tokens, two-level head trained from scratch with the source in place

| run | keyed source | slots | seed | test bits/token | Δ baseline | outside overlap | Δ baseline | inside overlap | coverage | top-1 | needs tail | extra lists |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_s0 | none (the 04g model) | 0 | 0 | 5.4766 | +0.0000 | 5.6184 | +0.0000 | 3.391 | 76.49% | 34.25% | 37.87% | 0.00 GB |
| nk_s0 | neural: codes of the frozen dense model's state, J; c0; c1 | 16 | 0 | 5.4931 | +0.0165 | 5.6349 | +0.0165 | 3.408 | 77.82% | 34.30% | 36.47% | 0.19 GB |
| nk_s1 | neural, second seed | 16 | 1 | 5.4890 | +0.0124 | 5.6307 | +0.0123 | 3.404 | 77.82% | 34.35% | 37.43% | 0.19 GB |
| ctl_class_s0 | control: class contexts (256 classes) | 16 | 0 | 5.4027 | -0.0740 | 5.5573 | -0.0611 | 3.128 | 76.61% | 35.19% | 38.37% | 2.31 GB |
| ctl_class_s1 | control: class contexts, second seed | 16 | 1 | 5.4128 | -0.0638 | 5.5679 | -0.0505 | 3.132 | 76.61% | 35.18% | 39.59% | 2.31 GB |
| ctl_skip_s0 | control: skip-grams | 16 | 0 | 5.4192 | -0.0574 | 5.5634 | -0.0550 | 3.299 | 76.56% | 35.01% | 39.03% | 0.60 GB |
| ctl_mixed_s0 | stronger non-neural source: order-5 literal context + class contexts | | | not run | | | | | | | | |
| ens_s0 | two cores, no extra index: candidate logits of the frozen dense model as a feature | 0 | 0 | 5.5454 | +0.0688 | 5.6829 | +0.0645 | 3.523 | 76.49% | 34.07% | 38.61% | 0.00 GB |
| nk_featonly_s0 | neural, features only (no slot taken from the literal list) | | | not run | | | | | | | | |
| nk_candonly_s0 | neural, candidates only (keyed features off) | | | not run | | | | | | | | |
| ctl_class_featonly_s0 | control: class contexts, features only | | | not run | | | | | | | | |
| base40_s0 | none, 4e7 training tokens (equal total gradient tokens to key model + head) | | | not run | | | | | | | | |

Seed 1 of the baseline is w4's / w6's 5.4823 (all tokens; no per-token file exists for it). Paired differences on identical test tokens (block bootstrap over 2,048-token blocks, 95% interval; this is evaluation noise only; seed-to-seed spread of the baseline is 0.004-0.006):
- neural keys − baseline: +0.0165 [+0.0119, +0.0208] all tokens; +0.0165 [+0.0119, +0.0212] outside overlap
- class-context control − baseline: -0.0740 [-0.0803, -0.0659] all tokens; -0.0611 [-0.0654, -0.0567] outside overlap
- neural keys − class-context control: +0.0904 [+0.0817, +0.0969] all tokens; +0.0776 [+0.0725, +0.0827] outside overlap

Where the differences come from (`experiments/n3_decompose.py`: test positions split by whether the true token is in the baseline's 64 candidates and in the run's 64 candidates).

Neural keys vs baseline:

| group of test positions | share | bits, baseline | bits, run | contribution to the difference |
|---|---|---|---|---|
| kept (in both lists) | 75.18% | 3.432 | 3.411 | -0.0160 |
| gained (only in the run's list) | 2.64% | 9.712 | 8.279 | -0.0379 |
| lost (only in the baseline's list) | 1.32% | 9.028 | 11.752 | +0.0358 |
| in neither list | 20.87% | 12.081 | 12.247 | +0.0345 |

Class-context control vs baseline:

| group of test positions | share | bits, baseline | bits, run | contribution to the difference |
|---|---|---|---|---|
| kept (in both lists) | 75.31% | 3.446 | 3.354 | -0.0696 |
| gained (only in the run's list) | 1.29% | 10.268 | 8.647 | -0.0210 |
| lost (only in the baseline's list) | 1.18% | 8.785 | 11.019 | +0.0263 |
| in neither list | 22.21% | 11.905 | 11.862 | -0.0097 |

Two cores without an index (frozen dense model's candidate logits as a feature) vs baseline:

| group of test positions | share | bits, baseline | bits, run | contribution to the difference |
|---|---|---|---|---|
| kept (in both lists) | 76.49% | 3.528 | 3.555 | +0.0201 |
| in neither list | 23.51% | 11.815 | 12.022 | +0.0486 |

### 3. Index-size sweep (seed 0, 2e7 tokens, gradient data = last 20% at every size; the key model, code books and word classes never change)

| index tokens | baseline (w4 / M17, all tokens) | neural keys: all / outside overlap (Δ baseline, all) | control: all / outside overlap (Δ baseline, all) | neural − control: all / outside | coverage: baseline / neural / control |
|---|---|---|---|---|---|
| 13.5 M (0.1) | 5.9214 | not run (not run) | not run (not run) | not run | 70.62% / not run / not run |
| 26.9 M (0.2) | 5.7774 | not run (not run) | not run (not run) | not run | 72.69% / not run / not run |
| 53.9 M (0.4) | 5.6412 | 5.6595 / 5.7434 (+0.0183) | not run (not run) | not run | 74.46% / 75.99% / not run |
| 107.8 M (0.8) | 5.4766 | 5.4931 / 5.6349 (+0.0165) | 5.4027 / 5.5573 (-0.0740) | +0.0904 / +0.0776 | 76.49% / 77.82% / 76.61% |

Baseline column: w4's runs (M18 d) and M17, all tokens only (no per-token files exist for them). In the 40% control cell and the 20% neural cell, 'not run' means stopped before the final evaluation (partial files with the training curve only, see State at stop); the other empty cells were never started. With one neural point below the full index and no control there, nothing can be concluded about index size beyond this: the neural arm is also 0.018 bit behind the baseline at 40%.

### 4. One core per token: the frozen-core reading ("freeze the model, retrain the head")

| run | keyed source | slots | seed | test bits/token | Δ baseline | outside overlap | Δ baseline | inside overlap | coverage | top-1 | needs tail | extra lists |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_s0 | jointly trained two-level model (reference) | 0 | 0 | 5.4766 | +0.0000 | 5.6184 | +0.0000 | 3.391 | 76.49% | 34.25% | 37.87% | 0.00 GB |
| fr_base | frozen two-level core; scalars + ESC + logit scale refitted (3e6 tokens) | 0 | 0 | 5.4701 | -0.0065 | 5.6145 | -0.0039 | 3.346 | 76.49% | 34.30% | 38.74% | 0.00 GB |
| fr_nk2 | same + neural keys from the core's OWN state (k2 codes) | 16 | 0 | 5.4813 | +0.0047 | 5.6259 | +0.0075 | 3.354 | 77.55% | 34.48% | 37.92% | 0.34 GB |
| fr_nk2_c0 | same, features only | 0 | 0 | 5.4549 | -0.0217 | 5.5990 | -0.0194 | 3.337 | 76.49% | 34.50% | 38.79% | 0.34 GB |
| fr_ctl | same + class-context control | 16 | 0 | 5.3985 | -0.0782 | 5.5548 | -0.0636 | 3.100 | 76.61% | 35.37% | 38.50% | 2.31 GB |
| fr_ctl_c0 | same, features only | 0 | 0 | 5.3916 | -0.0850 | 5.5488 | -0.0696 | 3.080 | 76.49% | 35.37% | 38.64% | 2.31 GB |
| fr_nkd | frozen two-level core + neural keys of the DENSE model (two cores per token) | 16 | 0 | 5.4328 | -0.0439 | 5.5726 | -0.0459 | 3.377 | 77.82% | 34.65% | 37.50% | 0.19 GB |
| fr_nkd_c0 | same, features only (two cores) | 0 | 0 | 5.4287 | -0.0479 | 5.5690 | -0.0494 | 3.365 | 76.49% | 34.64% | 39.01% | 0.19 GB |
| fr_ens | frozen two-level core + candidate logits of the dense model as a feature (two cores, no extra index) | 0 | 0 | 5.4508 | -0.0259 | 5.5890 | -0.0294 | 3.418 | 76.49% | 34.41% | 38.79% | 0.00 GB |
| fr_nkd_ctl | frozen two-level core + dense-model keys + class-context control (two cores) | 16 | 0 | 5.3696 | -0.1070 | 5.5256 | -0.0928 | 3.076 | 77.82% | 35.56% | 37.95% | 2.50 GB |
| fr_nk2_ctl | frozen two-level core + its own codes + class-context control (one core) | 16 | 0 | 5.4053 | -0.0713 | 5.5631 | -0.0553 | 3.085 | 77.55% | 35.43% | 38.59% | 2.65 GB |
| fr1_base | frozen two-level core; OUTPUT EMBEDDINGS + scalars retrained for 2e7 tokens | | | not run | | | | | | | | |
| fr1_nk2 | same + neural keys from the core's own state | | | not run | | | | | | | | |
| fr1_ctl | same + class-context control | | | not run | | | | | | | | |
| fzt_dense_base | frozen DENSE core + two-level head (scalars, ESC, logit scale; 3e6 tokens) | 0 | 0 | 5.5492 | +0.0725 | 5.6878 | +0.0694 | 3.510 | 76.49% | 33.16% | 39.21% | 0.00 GB |
| fzt_dense_nk | same + neural keys from that core's own state | 16 | 0 | 5.5260 | +0.0493 | 5.6652 | +0.0468 | 3.478 | 77.82% | 33.44% | 38.69% | 0.19 GB |
| fzt_dense_ctl | same + class-context control | 16 | 0 | 5.4915 | +0.0149 | 5.6508 | +0.0324 | 3.149 | 76.61% | 34.19% | 39.43% | 2.31 GB |
| fz_dense_base | frozen dense core, logit scale fixed at 1 | 0 | 0 | 6.0530 | +0.5764 | 6.1466 | +0.5282 | 4.676 | 76.49% | 29.91% | 30.67% | 0.00 GB |
| fz_dense_nk | same + neural keys | 16 | 0 | 5.7490 | +0.2724 | 5.8772 | +0.2587 | 3.864 | 77.82% | 31.74% | 36.10% | 0.19 GB |
| fz_dense_ctl | same + class-context control | 16 | 0 | 5.8773 | +0.4007 | 6.0248 | +0.4064 | 3.707 | 76.61% | 31.24% | 33.77% | 2.31 GB |

Reading of section 4 (paired intervals in `results/n3_paired.json`):
- **Frozen two-level core, keys from its own state, only 145 head scalars refitted (the literal "zero extra multiply-adds" form):** no keyed source 5.4701; neural keys 5.4813 (+0.0112); neural features without taking slots 5.4549 (-0.0151); class-context control 5.3985 (-0.0716), features only 5.3916 (-0.0785). Neural minus control: +0.0828 with slots, +0.0633 features only. The neural keys are worth at most 0.015 bit and only as features; as candidates they cost.
- The same with retrained output embeddings (2e7 tokens, core frozen): no source not run, neural not run, control not run.
- **Keys from a second, independently trained network do carry something, at the price of a second core per token.** On the frozen two-level core the dense model's codes give -0.0373 with 16 slots and -0.0414 as features only; the same second network used directly (its logits for the 64 candidates as one more feature, no index) gives -0.0193; on top of the class-context features the dense-keyed lists add -0.0220 (5.3916 → 5.3696). This is an ensemble effect read through an index: the gain is in the ranking of tokens that were in the list anyway, not in the candidates (decomposition in `results/n3_decompose.json`). It is still 0.03-0.04 bit short of the non-neural control alone, which needs no second core. When the head's core is trained from scratch together with the same source (section 2) even this disappears (+0.0165): the tail softmax degrades as the head leans on the borrowed belief.
- **Frozen dense core** (the key model itself as the core): with the network's logit scale fixed at 1 the neural keys look large (6.053 → 5.749, the control 5.877), but that is a calibration artefact: the code features are a quantised copy of the network's own belief and the head uses them to turn that belief down (their weights on the coarse levels are negative). Once the head may rescale the network's logits (one more scalar, fitted to 0.35-0.39), the baseline is 5.5492, the neural keys add -0.0232 and the control -0.0577.
- A by-product worth noting: the class-context features can be bolted onto an existing two-level model by fitting 145 scalars for 3e6 tokens (about 4 minutes on this CPU): 5.4766 → 5.3916, as much as retraining the whole model with them (5.4027).

### 5. Probe: is the code a better address for a TAIL prior? (frozen 04g model, validation only; `experiments/n3_tail_check.py`, `results/n3_tail_check.json`)

Half of the baseline's loss is the 23.51% of tokens outside the list, at 11.82 bits each. A dense table row of smoothed next-token counts (index split), chosen by a key and added to the tail logits with one fitted scale, lowers the tail softmax's cost (10.234 bits per tail token on the held-out half of the validation tail positions) by: current token as key 0.253; sub-code c0 0.237; sub-code c1 0.246; previous token 0.000; current token + c0 together 0.253 (the search keeps the token table and gives the code table weight 0). The neural code is no better an address than the current token and adds nothing to it. (A tail prior of about 0.25 bit per tail token, 0.06 bit per token, is available to the plain model from the bigram table; not pursued here: it is not a neural-key effect. The grid of scales is coarse: 0, 0.2, ... 1.)

### 6. Decoding speed: NOT MEASURED (stopped before the timing session)

`experiments/n3_timing.py` (one process, interleaved rounds, one thread, best and median, CPU/wall check) and `experiments/n3_timing_driver.sh` exist and were smoke-tested; the compiled path of the keyed head (`implementations/tiny_infer_keyed.py`) emits the PyTorch model's exact-greedy tokens for every key kind (tests). No measurement was taken. What can be said without a clock is arithmetic, per token before any tail product: baseline 393,216 (core) + 8,320 (head) multiply-adds; the neural-key arm as specified adds a second core (393,216) and the tree assignment (16,384), i.e. about 2.0 times the baseline's arithmetic, plus 3 more list lookups; the one-core form adds the assignment (16,384, +4%) and 3 lookups; the non-neural controls add 3 lookups and 576 multiply-adds for the feature weights. With flat 4,096-way k-means the assignment alone would be 524,288 multiply-adds.

## Fair-baseline comparison (equal vocabulary 8,192; same index split; same session for the timings)

The speed columns are empty: the same-session timing was not run before the stop.

| System | cores per token | gradient tokens | extra RAM beyond the 1.49 GB literal index | test bits/token: all / outside overlap | exact greedy tok/s | × baseline |
|---|---|---|---|---|---|---|
| Full softmax, same core (equal-vocabulary dense baseline) | 1 | 2e7 | none (no index at all) | 6.5158 / 6.5382 | not run | not run |
| Full softmax + order-5 count tier, mixture (needs the full softmax) | 1 | 2e7 | count tables | 5.3606 / 5.5312 | not timed | - |
| Two-level head (04g), reference engine | 1 | 2e7 | none | 5.4766 / 5.6184 | not run | 1.00× |
| Two-level head, 4e7 tokens (equal total gradient tokens to key model + head) | 1 | 4e7 | none | not run / not run | as above | 1.00× |
| **Neural keys as specified (key core + retrained core)** | 2 | 2e7 + 2e7 | 0.19 GB | 5.4931 / 5.6349 | not run | not run |
| Neural keys, one core (frozen two-level core, own codes, head scalars refitted) | 1 | 2e7 + 3e6 | 0.34 GB | 5.4813 / 5.6259 | not run | not run |
| Class-context control (retrained) | 1 | 2e7 | 2.31 GB | 5.4027 / 5.5573 | not run | not run |
| Class-context features on the frozen two-level model (145 scalars refitted) | 1 | 2e7 + 3e6 | 2.31 GB | 5.3916 / 5.5488 | not run | not run |
| Skip-gram control (retrained) | 1 | 2e7 | 0.60 GB | 5.4192 / 5.5634 | not run | not run |

- Against the equal-vocabulary dense baseline every two-level variant is about one bit better; that is M17's result and has nothing to do with neural keys.
- **Against its fair baseline, the two-level model without the neural-key index, the neural-key arm is worse in loss (+0.0165 with 2e7 head tokens on top of a 2e7-token key model) and needs about twice the arithmetic per token (two cores).** The equal-gradient-token baseline (4e7 tokens) was not run; w1 measured 5.258 for the two-level model at 6e7 tokens on this split (M18 b), so more training of the plain model is worth far more than the key model's 2e7 tokens bought here. The one-core form (+0.0112 with slots, -0.0151 features only) costs the assignment and three lookups.
- **No timing exists** (see "State at stop"): the speed columns are empty and no speed ratio is claimed.

## The falsifier

From IDEAS_ROUND3, N3: *"Falsifier: less than 0.08 bit over the non-neural control. That would be the M16 absorption again."* Expected by the section: coverage 80-83%, −0.15 to −0.35 bit against M17's 5.477.

**Triggered, in every form measured.** Test bits/token, neural keys minus the better non-neural control (class contexts), same slots, levels and features:

| Protocol | neural | control | neural − control, all tokens | outside overlap spans |
|---|---|---|---|---|
| Head and core trained from scratch with the source, seed 0 (two cores) | 5.4931 | 5.4027 | +0.0904 | +0.0776 |
| same, seed 1 | 5.4890 | 5.4128 | +0.0761 | +0.0628 |
| Frozen two-level core, keys from its own state, head scalars refitted (one core) | 5.4813 | 5.3985 | +0.0828 | +0.0712 |
| same, features only (no slot taken from the literal list) | 5.4549 | 5.3916 | +0.0633 | +0.0502 |
| Frozen two-level core, keys from the DENSE model's state, head scalars refitted (two cores) | 5.4328 | 5.3985 | +0.0343 | +0.0178 |
| same, features only (two cores) | 5.4287 | 5.3916 | +0.0371 | +0.0203 |
| Frozen two-level core, output embeddings retrained for 2e7 tokens (one core) | not run | not run | not run | not run |
| Frozen dense core with learned logit scale (one core) | 5.5260 | 5.4915 | +0.0345 | +0.0144 |

The neural arm had to be 0.08 bit BETTER than the control; it is worse in every row, on all tokens and on the tokens outside the verbatim-overlap spans. Against its own no-source baseline it ranges from +0.0165 (worse; trained from scratch, two cores) over -0.0151 (one core, own codes, features only) to -0.0414 (frozen core, a second network's codes, two cores), against −0.15 to −0.35 expected. Coverage reached 77.82%, not 80-83%. The section named the risk itself ("the code comes from a state that already sees the context, so the counts may restate what the core knows"); the decomposition in section 2 is that risk, measured: the tokens the code proposes are the ones the core's own tail already rated likely.

## What the result means for the project's goal (large, honestly measured gains at matched quality on a laptop)

1. **N3 is closed as stated: it gives no gain, large or small.** Counts filed under a learned code of a tiny core's state restate what that core knows. Keyed by the model's own state (the only form with zero extra multiply-adds) they are worth -0.0151 bit as features and cost +0.0112 when they take 16 of the 64 slots; trained from scratch with a second core's codes they cost +0.0165 and a second core per token. This is the M16 absorption again, as the section's own falsifier anticipated, now measured on the output side.
2. **Coverage is not the lever it looked like.** The code-keyed slots raised coverage by 1.3 points and the loss did not move: the tokens a network's state proposes are the ones its tail softmax already rated likely (9.7 bits in the baseline's tail against 12.1 for the rest), and moving them into the head makes the remaining tail dearer. "0.07 bit per point of coverage" holds only for candidates carrying information the core lacks.
3. **Learned addressing only pays when the addressing network knows more than the network that consumes the lookups.** A second, independently trained core of the same size as key model gives 0.04 bit on a frozen core (an ensemble effect read through an index, and more than that second core's own logits give: -0.0193), for double the core arithmetic. For the 20-microsecond budget (M21) that is the wrong direction; the place where it could pay is a much stronger key network off the per-token critical path, which is N1 / N4, not N3.
4. **What helped is count statistics under non-neural keys, and only a little.** Class-context or skip-gram count features lower the loss by 0.06-0.08 bit at zero multiply-adds, can be added to an existing two-level model by fitting 145 scalars (5.4766 → 5.3916), and cost 0.6-2.3 GB of RAM and three more lookups per token (decode speed not measured). That is the size of the other head refinements (smoothed prior 0.04, window cache 0.17; whether they add up was not tested) and it does not change the picture of M18: the best two-level variant here (5.3696 with two cores, 5.3916 with one) is still not better than simply mixing the full-softmax model with an order-5 count tier (5.3606), whose only drawback is speed.
5. For Path D (quality per byte of a memory touched at 1e-5 per token): at this scale the informative keys are literal. The 0.19 GB of code-keyed lists bought nothing; 2.3 GB of class-context lists bought 0.07 bit; a decade of literal index buys 0.44 bit (M18 d). No sign of a large gain from changing the key.

## Caveats, every one

- One corpus (WikiText-103, 8k BPE), one core size (d = 128, 2 layers, 0.40 M parameters), 2e7 training tokens. Nothing here says what a learned key does for a larger or longer-trained model, or with a key network stronger than the core.
- Two seeds for the main neural arm and the class control; one seed for everything else. Seed-to-seed spread of the baseline is 0.004-0.006 bit (w4, w6); the paired intervals quoted are evaluation noise only. Differences below about 0.02 bit between single-seed runs should not be read.
- The weights of `nk_s0` and `ens_s0` start from a different random draw than the baseline's seed 0 (building the key model consumed random numbers before the model was built; fixed for all later runs, which re-seed first). Batches are identical. Effect: inside seed noise.
- The pilot choices (key model, code-book form and size, level templates) were made on validation coverage; the frozen-core variants, the feature-only / candidate-only runs and the two-core controls were added after the first test results and are explorations, not pre-registered arms. The specified arm and the two named controls were fixed before any test number was seen.
- The controls' lists are larger than the neural lists (2.31 GB class contexts, 0.60 GB skip-grams with singleton rows dropped, against 0.19 GB). The comparison is at equal slots, levels and features, not at equal bytes; a byte-matched control was not run. Since the control's gain is all in its features and the neural arm gains nothing, byte-matching cannot rescue the neural arm, but the control's 0.07 bit is not free.
- Word classes: 256 classes by the exchange algorithm on gradient-split bigrams (12 sweeps, a local optimum). Other class counts were piloted for coverage only.
- Code books: tree-structured k-means, not flat; fitted on 1e6 states with 12 Lloyd iterations. Flat 4,096-way k-means was not run (its assignment alone would cost more multiply-adds than the core); code-book sizes from 2 × 1,024 to 2 × 16,384 gave the same pilot coverage within 0.13 point.
- The key of a training position with fewer than 64 tokens of context comes from a short-context state, while the index was filed from states with 64-127 tokens of context (the evaluation layout). Evaluation positions always have 64-127.
- The baseline at the smaller index sizes is w4's (another container, all tokens only): the neural-minus-control difference at those sizes is measured here on identical tokens, the differences to the baseline are across containers.
- No timing was taken (stopped first). The compiled decoding path is a reference-style engine with binary-search lookups (not w8's faster engine); lagged keys and the two-core logit control have no compiled path.
- The section asks for four index sizes; that is NOT covered: both arms exist only at the 80% index, at 40% only the neural arm.
- The verbatim-overlap mask is my implementation (worker a1's file was not on the main branch); it reproduces the audit's percentages.
- The tail-prior probe uses a coarse grid of scales and a frozen model; it is a probe, not a trained model.
- Prior art was not checked beyond what IDEAS_ROUND3 lists (search snippets, unverified). Nothing here is claimed as new: class-based and skip n-gram features are textbook, and quantised-state retrieval is the kNN-LM / RetoMaton family.
