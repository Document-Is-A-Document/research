# Worker n3 notes — EXP-N3: neural-key successor index (counts filed under a learned code of the context)

Branch `main-io9rgj-n3`. All timings: **cloud CPU child container, not target hardware** (4 vCPU, 15 GB, no GPU).
Every number below was produced by the runs listed; nothing is estimated. **Status: IN PROGRESS** (this file is rewritten after every finished step; the section "Results" says what is final).

## Setup

- `bash experiments/setup_cloud.sh` was run by hand, line by line, because its `pip install` stalled for an earlier worker: `python3 -m venv .venv`, `uv pip install` of the script's package list (torch 2.16.0, numba 0.68.1, numpy 2.5.5, tokenizers 0.23.3), WikiText-103 only from `Salesforce/wikitext` (the SmolLM2 models and Dolly are not needed by this task and were not downloaded), `experiments/04d_bpe8k.py`, then the tests. `results/downloads.json` and `results/exp04a_tokenize_bpe8k.json` are unchanged.
- Data identical to the reference: `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69…`, train split 134,705,784 tokens, test 321,519, validation 281,272. 94 existing tests passed before any change.
- M17 split: index = first 80% of train (107,764,627 tokens), gradient = last 20% (26,941,157 tokens).

## Verbatim-overlap mask (COMMON.md, audit finding 5)

`implementations/overlap_mask.py` of worker a1 was not on `main-io9rgj` when this work started, so the mask was written here (`implementations/n3_overlap.py`, `experiments/n3_overlap_report.py`, `results/n3_overlap.json`): every 32-token window of train is hashed, test positions covered by a matching window are marked.

| span length | test tokens covered | first / second half of test | validation covered |
|---|---|---|---|
| 16 | 8.83% | 12.09% / 5.57% | 6.76% |
| 32 | **6.38%** | 8.72% / 4.04% | 3.85% |
| 64 | 4.77% | 6.24% / 3.30% | 2.16% |

The audit's figures (6.4% of test, 8.7% / 4.0% by half, 3.9% of validation) are reproduced. 5.59% of test tokens are covered by spans found in the index part alone, 1.60% by spans in the gradient part alone. Every evaluation below is reported on all scored test tokens and on the 93.6% outside the 32-token spans.

## The design as built

**Keyed successor lists** (`implementations/keyed_index.py`). A source is a set of levels; each level is a sorted table `key -> successors by count` (key < 2^50, successor, log share, log(1+count)), counted in one pass over the index split: position i files token i+1 under the key of position i. The head (`implementations/escape_keyed_lm.py`, `KeyedHead`) takes the first m−c candidates of the literal index (the 04g order), then up to c tokens from the keyed lists (level 0 first, by count) that are not among those, then literal candidates again until it has m distinct tokens. Every candidate, literal or keyed, gets three features per keyed level (found among the first R = 64 rows of the level's list; its log share there; its log(1+count) there) with learned scalar weights, plus a learned constant for "not a literal candidate":

  logit(w) = E_w·h + a·(literal log share) + off[literal order, or "not literal"] + Σ_levels wx·(found, log share, log(1+count))

ESC unit, tail softmax and exact-greedy rule are those of `escape_lm.Head`; with no keyed source the model IS that head (test: identical log-probabilities; and the evaluation of the 04g checkpoint through the new script reproduces its test loss to all 16 digits). New trained scalars: 1 + 3 per level = 10 for three levels (w6's cache head: 9).

**The only difference between the arms is the key function:**

- *Neural key* (`implementations/neural_key.py`). A frozen key model gives the state h_t of position t (reads tokens ≤ t of the window). It is rounded to int8 per dimension, q = round((h − μ)·24/σ) (μ, σ from gradient-split states; the same rounding everywhere), cut into two halves of 64 dimensions, and each half is assigned to one of 4,096 k-means centroids: codes (c0, c1). Levels: the joint code J = (c0, c1), then c0, then c1.
- *Non-neural controls*: the key is a hash of a pattern of the last tokens with gaps (skip-grams) or of word classes of the last tokens (class contexts). Word classes: exchange algorithm on bigram counts (`implementations/word_classes.py`; 256 classes; a sweep is tested against a brute-force sweep).

**Leak safety, as required.** Key model, its normaliser (μ, σ), the code books and the word classes are fitted on gradient-split text only (train[0.8n:]; `n3_codes.py` asserts it); every list (literal or keyed) is counted on the index split only (train[:n_index]); the head is trained on the gradient split. Tests: changing every token after position t changes no key, candidate, feature or log-probability at positions ≤ t (pattern keys and neural keys); the model sums to 1 over the vocabulary; the compiled decoding path reproduces the PyTorch model's exact-greedy tokens for pattern keys, neural keys with one or two cores, flat and tree quantisers (`tests/test_n3_*.py`, 37 tests).

### Decisions where the section was vague (and why)

1. **Which "d128 L2 model" is frozen as key model: the full-softmax model, not the two-level one.** Both were trained here (gradient split only, 2e7 tokens, seed 0) and piloted at the 10% index on validation: codes of the dense model's state raise shortlist coverage by +1.71 points with 16 slots, codes of the two-level model's state by +1.16; the dense-keyed lists alone (64 slots, no literal index) cover 68.1% of validation targets against 56.3% (literal index: 70.7%). The dense model also never sees the index, so the same frozen key model serves every index size. Price: the system runs two cores per token (key core + retrained core); a one-core variant is reported separately.
2. **Tree-structured k-means (64 top centroids × 64 children per sub-quantiser) instead of flat 4,096-way k-means.** Flat assignment costs 2 × 4,096 × 64 = 524k multiply-adds per token, more than the whole core (393k); the tree costs 16k. Code-book size hardly matters on the pilot (2 × 1,024: +1.58; 2 × 4,096: +1.71; 2 × 16,384: +1.65 points at c = 16).
3. **Levels J; c0; c1** (the plain product code and its sub-codes). Adding the current token to the key ("t,J; t,c0; t,c1") was worse on the pilot (+1.38), residual codes (per-token mean state removed first) much worse (+0.15 plain, +0.96 with the token in the key).
4. **Slots: 48 literal + 16 keyed, R = 64 rows read per list**, as the section says, for every arm.
5. **Controls.** Both named kinds are run with the same 16 slots, three levels and the same features: skip-grams "(x[t−2],·,x[t]); (x[t−3],·,x[t−1],x[t]); (x[t−3],x[t−2],·,x[t])" and class contexts "(C(x[t−1]),x[t]); (C(x[t−2]),C(x[t−1]),x[t]); (C(x[t−3]),C(x[t−2]),C(x[t−1]),x[t])". The falsifier is evaluated against the better of the two.
6. **Protocol of the head training:** the w6 protocol (a fresh d128 L2 core + head trained from scratch for 2e7 tokens with the extra source in place; same seed, optimiser and sampling as 04g/04h), because the baselines it is compared with (5.477, cache 5.304) were produced that way. The frozen-core reading of "freeze the model, retrain the head" is run as a separate, cheap variant.

## Pilot (model-free, validation only): does a source add candidates?

Shortlist coverage = the true next token is among the 64 candidates. The table gives the change in coverage, in points, when c of the 64 slots are taken from the keyed source instead of literal ranks 65−c…64 (windows of 128, stride 64, second half scored; `results/n3_coverage.json`). "Keyed list alone" = all 64 slots offered to the keyed source first. Last column: the same gain measured on gradient-split text, which the key model was trained on (leak check: it should not be larger than on validation).

| source (levels) | index | list bytes | c=8 | c=16 | c=32 | keyed list alone, 64 slots | c=16 on gradient-split text |
|---|---|---|---|---|---|---|---|
| t-2,t0 | 0.8 | 0.71 GB | +0.07 | -0.05 | -0.45 | 58.9% | -0.10 |
| t-1 | 0.8 | 0.01 GB | -0.70 | -1.54 | -3.71 | 49.5% | -1.50 |
| t-2,t-1 | 0.8 | 0.53 GB | -0.54 | -1.21 | -2.90 | 50.7% | -1.23 |
| kd/t64: J;c0;c1 | 0.1 | 0.07 GB | +1.26 | +1.71 | +1.92 | 68.1% | +1.61 |
| kd/t64: t,J;t,c0;t,c1 | 0.1 | 0.19 GB | +1.06 | +1.38 | +1.61 | 67.7% | +1.32 |
| kd/t64r: J;c0;c1 | 0.1 | 0.17 GB | +0.36 | +0.15 | -0.94 | 50.3% | +0.07 |
| kd/t64r: t,J;t,c0;t,c1 | 0.1 | 0.51 GB | +0.79 | +0.96 | +1.08 | 51.8% | +0.99 |
| c-2,c-1,t0 [C256] | 0.1 | 0.15 GB | +0.03 | -0.04 | -0.20 | 40.6% | +0.01 |
| k2/t64: J;c0;c1 | 0.1 | 0.12 GB | +1.00 | +1.16 | +0.82 | 56.3% | +1.00 |
| c-3,c-2,c-1,t0 [C256] | 0.1 | 0.21 GB | +0.06 | +0.04 | -0.02 | 21.5% | +0.06 |
| k2/t64: J | 0.1 | 0.11 GB | +0.96 | +1.08 | +0.79 | 48.1% | +0.94 |
| c-1,t0 [C256] | 0.1 | 0.07 GB | +0.12 | +0.14 | +0.04 | 60.9% | +0.20 |
| c-2,c-1,c0 [C256] | 0.1 | 0.12 GB | +0.04 | -0.13 | -0.66 | 47.5% | -0.14 |
| c-3,c-2,c-1,c0 [C256] | 0.1 | 0.20 GB | +0.11 | +0.07 | -0.10 | 26.6% | +0.06 |
| c-2,t-1,t0 [C256] | 0.1 | 0.17 GB | -0.02 | -0.05 | -0.11 | 35.0% | -0.01 |
| c-3,c-2,t-1,t0 [C256] | 0.1 | 0.22 GB | +0.01 | -0.00 | -0.03 | 18.2% | +0.02 |
| t-2,t0 | 0.1 | 0.15 GB | +0.04 | -0.08 | -0.36 | 40.7% | -0.04 |
| t-1 | 0.1 | 0.01 GB | -0.66 | -1.44 | -3.56 | 47.7% | -1.44 |
| t-2,t-1 | 0.1 | 0.13 GB | -0.39 | -0.92 | -2.26 | 36.8% | -0.97 |
| t-3,t-2,t0 | 0.1 | 0.22 GB | +0.09 | +0.06 | +0.02 | 17.5% | +0.08 |
| t-3,t-1,t0 | 0.1 | 0.22 GB | +0.01 | -0.03 | -0.06 | 18.2% | +0.01 |
| t-3,t0 | 0.1 | 0.17 GB | +0.02 | -0.11 | -0.40 | 33.0% | -0.06 |
| t-3,t-2,t-1,t0 | 0.1 | 0.23 GB | +0.02 | +0.02 | +0.02 | 13.4% | +0.03 |
| kd/t32: J;c0;c1 | 0.1 | 0.04 GB | +1.10 | +1.58 | +1.81 | 67.0% | +1.37 |
| kd/t128: J;c0;c1 | 0.1 | 0.15 GB | +1.26 | +1.65 | +1.78 | 68.5% | +1.46 |

literal index alone, m=64, index 0.8: 76.44% of validation targets

- **Neural codes do add candidates; the non-neural patterns do not.** At the 10% index, 16 code-keyed slots raise coverage by 1.7 points; no skip-gram or class-context pattern gains more than 0.14 points, at either index size tried: their successors are already in the literal list.
- The gain on gradient-split text (+1.61) is not larger than on validation (+1.71): no sign that the codes are sharper on text the key model was trained on.
- The code-keyed lists are small: 0.19 GB at the full index (857,014 distinct joint codes over 107.8 M positions), against 1.49 GB for the literal index and 2.31 GB for the class-context control's lists.

## Results so far (IN PROGRESS: seed 1, the skip-gram control, the other index sizes, frozen-core variants and timing are still running)

### Baselines reproduced in this container, on identical positions (test, 321,472 scored tokens; `results/n3_baselines_0.8.json`, `results/n3_base_s0.json`)

| Model | bits/token, all | outside overlap spans (301,006 tokens) | inside (20,466) | first / second half of test |
|---|---|---|---|---|
| Full softmax, same core (gradient split only, 2e7 tokens) | 6.5158 | 6.5382 | 6.187 | 6.454 / 6.578 |
| Count tier, Kneser-Ney order 4, same 80% index | 5.7231 | 5.8796 | 3.421 | 5.552 / 5.894 |
| Count tier, order 5 | 5.6063 | 5.8130 | 2.566 | 5.410 / 5.803 |
| Mixture full softmax + order-4 tier (weight 0.66, fitted on validation) | 5.4623 | 5.5870 | 3.629 | 5.305 / 5.620 |
| Mixture full softmax + order-5 tier (weight 0.67) | 5.3606 | 5.5312 | 2.850 | 5.182 / 5.539 |
| Two-level head, m = 64 (04g, reproduced here: seed 0) | 5.4766 | 5.6184 | 3.391 | 5.304 / 5.649 |

The 04g baseline retrained here gives 5.4766 on test (M17: 5.477). The plain mixture of the full-softmax model with the order-5 count tier of the same index is 0.116 bit better than the two-level head (0.031 for the order-4 tier on clean tokens): the audit's point 4, reproduced with the weight fitted on validation.

### Main comparison, 80% index, seed 0, 2e7 training tokens (two-level head trained from scratch with the source in place)

| run | keyed source | slots c | seed | index | test bits/token | Δ vs baseline | outside overlap | Δ | inside overlap | coverage | top-1 | exact greedy needs tail | keyed lists |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_s0 | (none) | 0 | 0 | 0.8 | 5.4766 | +0.0000 | 5.6184 | +0.0000 | 3.391 | 76.49% | 34.25% | 37.9% | 0.00 GB |
| nk_s0 | codes kd/t64: J;c0;c1 | 16 | 0 | 0.8 | 5.4931 | +0.0165 | 5.6349 | +0.0165 | 3.408 | 77.82% | 34.30% | 36.5% | 0.19 GB |
| ctl_class_s0 | c-1,t0;c-2,c-1,t0;c-3,c-2,c-1,t0 [C256] | 16 | 0 | 0.8 | 5.4027 | -0.0740 | 5.5573 | -0.0611 | 3.128 | 76.61% | 35.19% | 38.4% | 2.31 GB |

Paired differences on identical test tokens (block bootstrap over 2,048-token blocks, 95% interval; evaluation noise only, not seed noise):
- neural keys − baseline: +0.0165 [+0.0119, +0.0208] on all tokens, +0.0165 [+0.0119, +0.0212] outside the overlap spans
- class-context control − baseline: -0.0740 [-0.0803, -0.0659] on all tokens, -0.0611 [-0.0654, -0.0567] outside the overlap spans
- neural keys − class-context control: +0.0904 [+0.0817, +0.0969] on all tokens, +0.0776 [+0.0725, +0.0827] outside the overlap spans

**The neural-key arm is slightly worse than the baseline and 0.09 bit worse than the non-neural control, although it does what the hypothesis asked of it mechanically: coverage rises from 76.49% to 77.82%.** Where the difference comes from (`experiments/n3_decompose.py`, test):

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

- The 2.64% of positions the code-keyed slots newly cover were the cheap part of the tail already (9.7 bits in the baseline against 12.1 for the rest of the tail) and still cost 8.3 bits as candidates; the positions that lose their literal candidate (1.32%) and the remaining tail (20.9%, 12.08 → 12.25 bits) pay it back. "Each point of coverage is worth 0.07 bit" does not hold for points gained this way: the tokens the key model's state proposes are the ones the core's own tail softmax already ranked high.
- The control gains nothing from its candidates either (gained and lost cancel); its whole gain is better ranking of tokens that were in the list anyway (3.446 → 3.354 bits), i.e. its features.

(Sections below are filled in as the runs finish.)
