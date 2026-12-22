# Worker a1 notes: audit-driven corrections on WikiText-103, Dolly and the timing claims

Branch `main-io9rgj-a1`. Container: cloud CPU child container, 4 vCPU (Intel Xeon 2.1 GHz), 15 GB RAM, no GPU.
**Every timing below is "cloud CPU child container, not target hardware".** Bits/token, token counts and
tokens per pass are hardware-independent. All times UTC, 2026-12-22.

Status of the five items: see the table at the end ("Corrected number next to the number it replaces").
Sections are added as items finish; a section that is not there yet has not been run.

## Setup

`bash experiments/setup_cloud.sh` (02:41-02:46): 134 tests passed. Tokenisation identical to the reference
(`results/exp04a_tokenize_bpe8k.json`): train 134,705,784 / validation 281,272 / test 321,519 tokens, 8,192-token
byte-level BPE, 4.0049 bytes per test token.

## Item 1. Overlap mask and what the WikiText-103 overlap is

**Code.** `implementations/overlap_mask.py`, `tests/test_overlap_mask.py` (41 tests, brute-force reference).

```python
from overlap_mask import overlap_mask, load_masks
mask = overlap_mask(train, test, n=32)      # bool, len(test); True = token inside an n-token window that occurs verbatim in train
# 04e / 04g score lp[i] = log P(test[i+1]); the flag of that token is mask[1:1 + len(lp)]
masks = load_masks("results/a1_overlap_masks_wt103_bpe8k.npz")   # ready-made: test_n16/32/64, validation_n16/32/64
```

- Every n-token window is hashed to 64 bits (random word per token id, polynomial mod 2^64, computed with prefix
  sums so the cost does not depend on n). Default `overlap_mask`: the distinct test window hashes are a sorted
  uint64 array, train is hashed in chunks of 4 M windows and looked up with `searchsorted`; memory is
  O(test + chunk), about 0.3 GB, 13 s per call on one thread for WikiText-103. Every match is then verified token by
  token against the train window, so the mask has no false positives (0 hash collisions found in all six runs).
- `TrainWindowIndex(train, n).mask(tokens)`: the variant of the brief (all train window hashes as one sorted uint64
  array, 1.1 GB), for masking many streams against one train stream. Same answers (tested).
- `spans(mask)`, `save_masks`, `load_masks`. Command-line report: `python implementations/overlap_mask.py n=16,32,64`.

**Numbers** (`python experiments/a1_overlap_report.py` → `results/a1_overlap_wt103.json`; 8k BPE; against the whole
train split; halves = token positions below / from len/2):

| Split | n | Tokens covered | Share | First half | Second half | Spans | Median / longest span |
|---|---|---|---|---|---|---|---|
| test (321,519 tokens) | 16 | 28,383 | 8.83% | 12.09% | 5.57% | 526 | 24 / 4,583 |
| test | **32** | **20,512** | **6.38%** | 8.72% | 4.04% | 179 | 49 / 4,583 |
| test | 64 | 15,327 | 4.77% | 6.24% | 3.30% | 72 | 106 / 4,583 |
| validation (281,272 tokens) | 16 | 19,016 | 6.76% | 6.50% | 7.02% | 501 | 24 / 338 |
| validation | 32 | 10,830 | 3.85% | 3.37% | 4.33% | 154 | 48 / 338 |
| validation | 64 | 6,064 | 2.16% | 1.40% | 2.91% | 49 | 110 / 297 |

The audit's figures (6.4% of test at n = 32; 8.7% / 4.0% by half; validation 3.9%) are reproduced exactly.

**What the passages are** (n = 32, test; every span is listed with its article and the article of its train copy
in `results/a1_overlap_wt103.json`, key `n32_all_spans`; decoded examples under `n32_examples_longest_then_random`):

1. **One whole test article is also a train article.** The last article of the test split, *The Hustler (film)*
   (4,583 tokens, 1.43% of test, 22% of the covered tokens), occurs token for token, from heading to last line,
   in the train split (train token 17,781,036, between the articles *New Zealand* and *Brittany Pierce*). This is
   a duplicate in the published split, not a pipeline effect: the heading ` = The Hustler ( film ) = ` occurs once
   in each file.
2. **The rest (15,929 tokens, 78%) is text shared between sibling Wikipedia articles**, the copy sitting in a
   train article with a different title: a battle article and the articles on the same campaign (*Second Battle of
   Naktong Bulge* shares 3,647 tokens with *The Great Naktong Offensive*, 2,071 with *Battle of Yongsan*, 389 with
   *Ernest R. Kouma*: background sections and whole paragraphs of narrative); a season summary and the articles on
   the individual storms (*2003 Pacific typhoon season*: 3,899 tokens spread over *Typhoon Kujira*, *Krovanh*,
   *Tropical Storm Linfa*, *Morakot*, ...: each storm's lead paragraph); ship-class articles (*Ise-class battleship* /
   *Fusō-class battleship*, 737); *Operation Eastern Exit* / *Embassy of the United States, Mogadishu* (635);
   *Nerva* / *Domitian* (458); and short pieces: repeated quotations and standard section-heading sequences.
3. It is concentrated: 32 of the 60 test articles contain a span, and five articles hold 82% of the covered
   tokens. The first half of test has more of it (8.7% against 4.0%) because *Naktong Bulge* and the typhoon
   season are there; *The Hustler* is the very end of the second half.
4. Validation has no duplicated article; all 10,830 covered tokens are of kind 2 (*Military history of Australia*
   2,975 tokens, *Japanese battleship Asahi* 1,048, *Tikal* 993, ...), with no span longer than 338 tokens.

(Article titles come from a regular expression on heading lines and are approximate: it counts 62 "articles" in
test because two formula lines look like headings.)

What this means for the project's numbers is measured in item 2 (bits/token inside and outside the spans for every
model).

## Item 2. Headline WikiText numbers on identical positions and on clean tokens

**Runs** (8k BPE, the M17 split: count index = first 80% of train = 107,764,627 tokens; gradient data = last 20% =
26,941,157 tokens; seed 0; 2e7 gradient tokens; d = 128, 2 layers, 395,776 core parameters; both trained side by
side with 2 threads each):

```
python experiments/04g_escape_softmax.py a1_esc64_prior d=128 L=2 m=64 prior=1 tokens=2e7 seed=0 index_frac=0.8 dump=1
python experiments/04e_core_memory.py a1_d128L2_dense_g80 d=128 L=2 mem_in=0 mem_out=0 tokens=2e7 seed=0 kn=1 sl=1 train_from=0.8 dump=1
python experiments/a1_clean_tokens.py        # count tiers of order 4 and 5 on the same 80% index, mixtures, subsets, margins
```

- **New options (backward compatible, defaults unchanged):** `dump=1` in 04e and 04g writes the per-position
  log-probabilities of the final validation and test evaluation to `data/dump/` (04g also: token in list, P(ESC),
  tail needed, top-1 flags); `eval_only=1` in 04g re-evaluates a saved checkpoint. All four models' per-position
  log-probabilities on validation and test are committed in `results/a1_clean_tokens_lp.npz` (float32; element i
  belongs to token `split[i+1]`), so any other subset can be scored without retraining.
- **Two-level model:** test 5.4766 bits/token (validation 5.4760), 3,238 s. This is the reference run again, to
  eight digits (`exp04g_esc64_prior`: 5.47662170; here 5.47662164; every diagnostic identical): training is
  deterministic across containers, so the retrained checkpoint IS the M17 model.
- **Full softmax, same core:** test 6.5158 (validation 6.5256), 2,278 s. Trained on the SAME gradient data as the
  two-level model (`train_from=0.8`), which is the like-for-like baseline. M16/M17's 6.46 was trained on the whole
  corpus; see "whole-corpus baseline" below for that run in this container.
- Leak check at step 0: two-level training 6.90 vs validation 6.69 bits; full softmax 13.03 vs 13.02.
- A first attempt at the `kn=1` tail of the 04e run (Kneser-Ney order 5 on the WHOLE corpus) was killed by the
  kernel: this container's limit is 14.3 GB for all processes together and that build needs about 10 GB by itself;
  the two-level training (3.2 GB) was still running. The model, its test numbers and its dump were already saved;
  the `kn=1` / `sl=1` part was redone alone with `eval_only=1` (numbers below).

**All six models on the SAME 321,472 test tokens** (every token the neural evaluation scores; count tiers =
interpolated Kneser-Ney of order 4 / 5 on exactly the 80% index; mixture = w·count + (1−w)·full softmax with w
fitted on validation only: 0.66 for order 4, 0.67 for order 5). Bits/token; "clean" = outside the n = 32 overlap
spans of item 1:

| Test tokens | Count | Two-level | Full softmax | Count tier 4 | Count tier 5 | Full softmax + tier 4 | Full softmax + tier 5 |
|---|---|---|---|---|---|---|---|
| all scored | 321,472 | **5.477** | 6.516 | 5.723 | 5.606 | 5.462 | 5.361 |
| **clean (outside the spans)** | 301,006 | **5.618** | 6.538 | 5.880 | 5.813 | 5.587 | 5.531 |
| inside the spans | 20,466 | 3.391 | 6.187 | 3.421 | 2.566 | 3.629 | 2.850 |
| first half | 160,736 | 5.304 | 6.454 | 5.552 | 5.410 | 5.305 | 5.182 |
| second half | 160,736 | 5.649 | 6.578 | 5.894 | 5.803 | 5.620 | 5.539 |
| first half, clean | 146,716 | 5.487 | 6.496 | 5.754 | 5.674 | 5.467 | 5.401 |
| second half, clean | 154,290 | 5.744 | 6.578 | 5.999 | 5.945 | 5.701 | 5.655 |
| clean at n = 16 | 293,135 | 5.686 | 6.564 | 5.954 | 5.901 | 5.650 | 5.606 |
| clean at n = 64 | 306,191 | 5.579 | 6.528 | 5.836 | 5.758 | 5.551 | 5.485 |

Bits/byte on all / clean tokens (bytes counted per token; a clean token is 3.997 bytes, a covered one 4.116):
two-level 1.367 / 1.405; full softmax 1.627 / 1.636; count tier 4 1.429 / 1.471; tier 5 1.400 / 1.454; mixtures
1.364 / 1.398 and 1.339 / 1.384.

**Margin of the two-level model** (bits/token, positive = two-level better; in brackets a 95% interval from a
paired bootstrap over blocks of 2,000 consecutive test tokens: test-sampling uncertainty only, each model is one
training seed, seed-to-seed spread of the two-level model 0.004 per M18(a)):

| Against | All tokens | **Clean tokens** | Inside the spans |
|---|---|---|---|
| full softmax, same core, same gradient data | +1.039 [0.98, 1.11] | **+0.920 [0.88, 0.96]** | +2.80 |
| count tier, order 4 | +0.246 [0.229, 0.264] | +0.261 [0.244, 0.278] | +0.03 |
| count tier, order 5 | +0.130 [0.095, 0.161] | +0.195 [0.177, 0.212] | −0.83 |
| full softmax + count tier 4 (mixture) | −0.014 [−0.028, −0.000] | **−0.031 [−0.041, −0.021]** | +0.24 |
| full softmax + count tier 5 (mixture) | −0.116 [−0.133, −0.101] | **−0.087 [−0.097, −0.078]** | −0.54 |

Reading:

1. **The copied passages are worth 0.14 bit to the two-level model** (5.477 on all tokens, 5.618 on clean ones)
   and 0.21 bit to the order-5 count tier (5.606 → 5.813), against 0.02 for the plain network (6.516 → 6.538).
   Inside the spans the index-based models score 2.6-3.4 bits/token and the network 6.2: the audit's point that
   the overlap favours an index over a 0.4 M-parameter core is confirmed and now has a size.
2. **No conclusion of M17 / M18 changes sign on clean tokens.** The two-level model is still about 0.9 bit better
   than the same core with a full softmax (0.92 clean, 1.04 all), still better than the count tiers alone (and by
   MORE on clean tokens against order 5: 0.195 instead of 0.130, because order 5 profits most from verbatim
   copies), and still slightly BEHIND a plain mixture of the full-softmax model with a count tier of the same
   index: 0.03 bit behind the order-4 mixture and 0.09 behind the order-5 mixture on clean tokens (0.01 and 0.12
   on all tokens). All four intervals exclude zero. The corrected M17 sentence stands: mixture quality or slightly
   worse, not better.
3. **The "first half is easier" anomaly is only partly the overlap.** On all tokens the first half is easier by
   0.35 bit for the two-level model, 0.39 for the order-5 tier and 0.12 for the network; on clean tokens by 0.26,
   0.27 and 0.08. So a quarter to a third of the index-based models' half-to-half gap was the copied passages; the
   rest is the text.
4. Validation fits change nothing: fitting the weight on clean validation tokens gives 0.64 / 0.65 and 5.586 /
   5.530 on clean test tokens; the weight that would be best on test itself is 0.65 / 0.67 (5.462 / 5.361).
   Under the OLD protocol (positions 5.., weight from the first half of test, reported on the second half) the
   same models give: mixture with tier 4 5.619, with tier 5 5.542, two-level 5.649, full softmax 6.578.
5. On clean tokens the list covers the true token slightly less often (75.3% against 76.5%) and exact greedy
   decoding needs the tail slightly more often (38.5% against 37.9%); top-1 accuracy is 33.0% against 34.2%
   (52.7% inside the spans).

Validation (281,216 scored tokens; 3.85% inside spans) shows the same picture: two-level 5.476 all / 5.571 clean;
full softmax 6.526 / 6.543; tiers 5.694 / 5.803 and 5.594 / 5.732; mixtures 5.448 / 5.537 and 5.359 / 5.475.

## Item 4. Dolly prompt duplicates (M15 / M19, audit finding 7)

```
python experiments/03b_replay.py SmolLM2-135M-Instruct dedup_prompts=1    # -> results/exp03b_replay_<model>_dedup.json   (446 s)
python experiments/03b_replay.py SmolLM2-360M-Instruct dedup_prompts=1    #                                            (394 s)
python experiments/03b_replay.py <model> dedup_prompts=2                  # stricter, -> ..._dedup2.json
```

New option of `experiments/03b_replay.py` (default 0 = unchanged behaviour and output file):
`dedup_prompts=1` removes from every store the entries whose prompt token sequence equals a test prompt's;
`dedup_prompts=2` additionally removes store entries whose Dolly row has the same non-empty context passage as a
test row (same passage, another question). The output lists every removed pair.

**What was found** (audit confirmed exactly): 135M run: 7 of 300 test prompts (791 of 29,757 generated tokens,
2.7%) have a token-identical prompt in the store, held by 8 store entries (919 answer tokens); in all 7 the store
holds the model's identical answer (greedy decoding is deterministic), while the human answers differ (they are
different Dolly rows asking the same question: "What is the meaning of life?", "What is a credit card?",
"Why are cats better than dogs?", ...). 360M run: 6 prompts (510 of 23,992 tokens, 2.1%), 7 store entries.
Level 2: 4 more test prompts share their context passage with 10 (135M) / 9 (360M) store entries.

**Tokens per weight pass, draft length 16** (95% interval over prompts in brackets):

| Draft source | 135M as published (M15) | 135M, duplicate prompts removed | also same-passage entries removed | 360M (M19) | 360M, removed | 360M, level 2 |
|---|---|---|---|---|---|---|
| context only (no store) | 1.449 | 1.449 | 1.449 | 1.393 | 1.393 | 1.393 |
| human answers | 1.230 | 1.229 | 1.229 | 1.219 | 1.217 | 1.217 |
| own answers | 1.476 | 1.444 | 1.431 | 1.392 | 1.371 | 1.370 |
| **own answers + context** | **2.056** [1.96, 2.15] | **2.001** [1.93, 2.09] | 1.997 [1.92, 2.09] | **1.903** [1.80, 2.02] | **1.867** [1.78, 1.98] | 1.865 [1.78, 1.98] |
| own + human + context | 2.050 | 1.995 | 1.991 | 1.900 | 1.864 | 1.862 |
| mean accepted length, own + context | 1.065 | 1.009 | 1.006 | 0.913 | 0.877 | 0.875 |
| mean accepted length, own answers / human answers | 0.480 / 0.233 | 0.448 / 0.232 | 0.435 / 0.232 | 0.398 / 0.224 | 0.377 / 0.221 | 0.376 / 0.221 |
| passes that accept nothing; tokens needing a pass (own + context) | 63.2%; 48.6% | 63.5%; 50.0% | | 68.2%; 52.6% | 68.2%; 53.6% | |
| fit tokens/pass = a + b·log10(store tokens), own + context | 1.05 + 0.161 | 1.08 + 0.152 | 1.12 + 0.144 | 1.03 + 0.150 | 1.03 + 0.146 | 1.08 + 0.138 |
| power-law exponent of accepted length, own answers | 0.221 | 0.217 | 0.205 | 0.248 | 0.238 | 0.227 |

- **The corrected headline is 2.00 tokens per pass (135M) and 1.87 (360M)**, in place of 2.06 and 1.90. The
  audit's arithmetic estimate (about 2.01) is confirmed by the rerun. Both corrected values lie inside the
  intervals stated before; the stricter level-2 removal moves them by a further 0.004 / 0.002 only.
- By task the loss is where the duplicate prompts are (short open questions): general QA 1.80 → 1.67, creative
  writing 1.73 → 1.63, open QA 1.69 → 1.65 (135M); extraction 3.70, closed QA 3.24, summarisation 2.43 unchanged.
- **One M15 statement changes materially: unverified emission.** "Match order ≥ 16 and unanimous successors covers
  4.5% of tokens at 97.1% precision" was mostly the duplicated prompts replaying their stored answers: with them
  removed it is 2.0% of tokens at 93.0% (598 positions instead of 1,343; 1.3% at 90.8% at level 2; 360M: 4.6% at
  96.0% → 2.8% at 93.0%). "Order ≥ 12 with ≥ 8 unanimous
  matches: 116/116 correct, 0.39% of tokens" is unchanged. The conclusion (no threshold with useful coverage is
  exact) gets stronger.
- Everything else of M15 / M19 stands: own answers still accept 1.9× (135M) and 1.7× (360M) what human answers do;
  the growth with store size is logarithmic and slightly SLOWER than stated (0.152 instead of 0.161 tokens per
  pass per decade; part of that difference is that the random store subsets of the scaling runs are drawn
  afresh when the store changes); adding the human store still adds nothing; the best draft policies at
  α = 0.05-0.1 are the same (k = 2-4) with predicted speed 1.40-1.55× instead of 1.42-1.58×. The real-loop
  wall-clock numbers of M15 were measured with the duplicates in the store and were not rerun here (models are
  downloaded but a rerun of `03c` was not part of this task).
- Not caught by a token-identical test (reported, not removed at level 1): 7 further test answers of the 135M run
  equal some store answer although the prompts differ: six are one-line answers to "Identify which instrument is
  string or percussion: ..." questions with different instruments, one (91 tokens) is a different question about
  the same Twitter passage (removed at level 2).
