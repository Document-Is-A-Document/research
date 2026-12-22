# Worker a1 notes: audit-driven corrections on WikiText-103, Dolly and the timing claims

Branch `main-io9rgj-a1`. Container: cloud CPU child container, 4 vCPU (Intel Xeon 2.1 GHz), 15 GB RAM, no GPU.
**Every timing below is "cloud CPU child container, not target hardware".** Bits/token, token counts and
tokens per pass are hardware-independent. All times UTC, 2026-12-22.

Per-item sections follow the summary; the table "Corrected number next to the number it replaces" is near the end.

## Summary (read this first)

All five items of `experiments/tasks/a1.md` are done and pushed (item 5 included). Finished 08:00 UTC.

1. **Overlap mask** (`implementations/overlap_mask.py`, pushed 02:47 UTC; ready-made masks in
   `results/a1_overlap_masks_wt103_bpe8k.npz`). 6.38% of WikiText-103 test tokens (8k BPE) lie inside 32-token
   windows that occur verbatim in train (n = 16: 8.83%, n = 64: 4.77%; validation 6.76 / 3.85 / 2.16%). The spans
   are (a) one complete test article that is also a train article (*The Hustler (film)*, 4,583 tokens) and (b)
   passages shared between sibling Wikipedia articles.
2. **Clean-token headline** (identical positions for every model). Two-level 5.477 bits/token on all test tokens,
   **5.618 on clean tokens**; full softmax of the same core 6.516 / 6.538; count tiers 5.723 / 5.880 (order 4) and
   5.606 / 5.813 (order 5); mixtures of the full softmax with a count tier (weight from validation) 5.462 / 5.587
   and 5.361 / 5.531. On clean tokens, averaged over training seeds, the two-level model is **0.85 bit better than
   the full softmax and 0.06 / 0.12 bit BEHIND the order-4 / order-5 mixtures**. No conclusion of M17 / M18(b)
   changes sign; the margins shrink. New: the full-softmax baseline varies by 0.11 bit across four seeds
   (s.d. 0.048), and seed 0, used for every earlier headline, is its worst seed.
3. **One-session timing** (one process, 15 interleaved rounds, one pinned thread, thread count and idleness
   verified in-process, two sessions; cloud CPU child container, not target hardware). Exact two-level decoding
   is **1.3-1.6× the full softmax of the same core** (median/median 1.28-1.58), never 2×. Head-only: 2.6-3.3×,
   approximate. Post-hoc shortlist: 2.7-3.4×, not a distribution. Exact two-level decoding with the faster
   engine: medians 6,800-9,200 tok/s; 10,000 tok/s is touched only by the best rounds of the better session.
4. **Dolly duplicates.** 7 (135M) and 6 (360M) test prompts have a token-identical prompt and answer in the
   store. Removing them: **2.06 → 2.00 and 1.90 → 1.87 tokens per pass**; conclusions unchanged; "unverified
   emission at order ≥ 16" halves in coverage (4.5% → 2.0%) and loses precision (97.1% → 93.0%).
5. **Fixed-mass ablation done properly.** With the list mass taken from the order-4 count model that supplies
   the list, **the learned escape is worth 0.015 bit over Bengio's fixed mass at equal tail, not 0.30 (or 0.51)**.
   Bengio's original short-list model on this index scores 5.605 bits/token (two-level 5.477, order-4 counts alone
   5.723). This is the one place where a scientific conclusion of M15-M19 is overturned (M18(f)); sizes and
   labels change in several other places (table "Corrected number next to the number it replaces").
6. **Two things found on the way.** (a) The reference engine's full-softmax decoder runs on all 4 cores when no
   thread limit is set, which is how `05_cpu_inference.py` runs by itself; M16's "3,688 tok/s, one thread"
   baseline is therefore not a verified one-thread number (item 3). (b) On this shared machine the same decoder
   varies by up to a factor 2 between rounds of one idle session and by up to 39% between sessions: quote medians
   and within-round ratios, not best-of-N.

Every training run reproduced the earlier results files to 8 or more digits (training is deterministic across
containers), so the corrections above apply to the very models of M16-M18, not to look-alikes.

## Setup

`bash experiments/setup_cloud.sh` (02:41-02:46): all tests passed (94 existing ones; with the tests added by this
worker the suite has 152 tests, all passing at the end: `pytest tests -q`). Tokenisation identical to the reference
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
  uint64 array, train is hashed in chunks of 4 M windows and looked up with `searchsorted`; nothing of the size
  of train is kept. Measured for WikiText-103 on one thread: 15 s per call, peak resident memory 0.45 GB of which
  0.29 GB are the token arrays themselves. Every match is then verified token by token against the train window,
  so the mask has no false positives (0 hash collisions found in all six runs).
- `TrainWindowIndex(train, n).mask(tokens)`: the variant of the brief (all train window hashes as one sorted uint64
  array, 1.08 GB), for masking many streams against one train stream: 6 s to build, 0.1 s per query, peak 1.45 GB.
  Same answers (tested, and equal on WikiText-103: 20,512 / 10,830 covered tokens). Hash-only: a false positive
  needs a 64-bit collision (about 2e-6 expected for WikiText-103).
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
3. It is concentrated: about half of the 60 test articles contain a span (32 heading-delimited sections), and
   five articles hold 82% of the covered tokens. The first half of test has more of it (8.7% against 4.0%) because *Naktong Bulge* and the typhoon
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
paired bootstrap over blocks of 2,000 consecutive test tokens: test-sampling uncertainty only; this table is the
seed-0 pair, the seed dependence is in "Training seeds" below and is NOT negligible for the full softmax):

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
   than the same core with a full softmax (0.92 clean, 1.04 all; 0.85 / 0.97 averaged over seeds), still better
   than the count tiers alone (and by
   MORE on clean tokens against order 5: 0.195 instead of 0.130, because order 5 profits most from verbatim
   copies), and still slightly BEHIND a plain mixture of the full-softmax model with a count tier of the same
   index: 0.03 bit behind the order-4 mixture and 0.09 behind the order-5 mixture on clean tokens (0.01 and 0.12
   on all tokens). The intervals exclude zero (the order-4 one on all tokens only just), and seed 0 is the most
   favourable seed for the two-level model: averaged over seeds the deficits are 0.06 and 0.12 bit on clean tokens
   ("Training seeds" below). The corrected M17 sentence stands: slightly worse than the mixture, not better.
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

**Whole-corpus baseline (the full-softmax model M16 / M17 actually quote).**
`python experiments/04e_core_memory.py a1_d128L2_dense_all d=128 L=2 tokens=2e7 seed=0 kn=0 sl=0 train_from=0.0 dump=1`
gives test 6.459657432897618 bits/token: bit-identical to `results/exp04e_d128L2_dense.json` (M16's 6.46), so this
too is the reference model itself. It is 0.056 bit better than the seed-0 model trained on the last 20% only (6.460
against 6.516), a difference that is inside the seed spread measured below. With this model in place of the
same-gradient-data one
(`python experiments/a1_clean_tokens.py full=a1_d128L2_dense_all out=a1_clean_tokens_denseall` →
`results/a1_clean_tokens_denseall.json`; mixture weights from validation 0.65 / 0.66):

| Test tokens | Two-level | Full softmax (whole corpus) | Count tier 4 | Count tier 5 | Full softmax + tier 4 | Full softmax + tier 5 |
|---|---|---|---|---|---|---|
| all scored | 5.477 | 6.460 | 5.723 | 5.606 | 5.452 | 5.350 |
| clean | 5.618 | 6.480 | 5.880 | 5.813 | 5.575 | 5.520 |
| inside the spans | 3.391 | 6.154 | 3.421 | 2.566 | 3.636 | 2.861 |
| first half | 5.304 | 6.400 | 5.552 | 5.410 | 5.299 | 5.176 |
| second half | 5.649 | 6.519 | 5.894 | 5.803 | 5.605 | 5.525 |

Margins of the two-level model against this baseline: full softmax +0.983 [0.919, 1.055] on all tokens (M17's
"0.98 bit", reproduced on identical positions) and +0.862 [0.822, 0.902] on clean tokens; mixture with
tier 4 -0.025 [-0.039, -0.009] all / -0.043 [-0.054, -0.032] clean; mixture with tier 5 -0.126 [-0.143, -0.111] all /
-0.099 [-0.110, -0.088] clean. (This baseline's network has seen the index data as gradient data; the two-level
model's network has not. Both are legitimate uses of the train split; the like-for-like table is the one above.)

Whole-corpus order-5 tier, old protocol (the `kn=1` output of 04e, weight from the first half of test, second
half reported): the same-gradient-data model gives 5.501 for the mixture (count tier alone 5.749, model alone
6.578 on that half); M16's figure for the whole-corpus model is 5.487.

**Training seeds (audit finding 10).** `python experiments/a1_seed_check.py` → `results/a1_seed_check.json`. One
more two-level run (seed 1) and three more full-softmax runs (seeds 1, 2, 3), same commands otherwise (run names
`a1_esc64_prior_seed1`, `a1_d128L2_dense_g80_seed1|2|3`, with `kn=0 sl=0`), all on the same gradient data, scored on
the same test positions, mixture weights from validation (0.63-0.67):

| Run | Seed | All tokens | Clean tokens | + count tier 4, all / clean | + count tier 5, all / clean |
|---|---|---|---|---|---|
| Two-level | 0 | 5.4766 | 5.6184 | | |
| Two-level | 1 | 5.4823 | 5.6237 | | |
| Full softmax | 0 | 6.5158 | 6.5382 | 5.4623 / 5.5870 | 5.3606 / 5.5312 |
| Full softmax | 1 | 6.4056 | 6.4291 | 5.4173 / 5.5388 | 5.3178 / 5.4853 |
| Full softmax | 2 | 6.4568 | 6.4813 | 5.4366 / 5.5595 | 5.3358 / 5.5049 |
| Full softmax | 3 | 6.4265 | 6.4494 | 5.4319 / 5.5546 | 5.3317 / 5.4999 |
| Full softmax, mean ± s.d. of 4 seeds | | 6.451 ± 0.048 | 6.474 ± 0.048 | 5.437 ± 0.019 / 5.560 ± 0.020 | 5.336 ± 0.018 / 5.505 ± 0.019 |

Two-level margin over all 8 (two-level seed, full-softmax seed) pairs, mean [min, max], positive = two-level better:

| Against | All tokens | Clean tokens |
|---|---|---|
| full softmax | +0.972 [0.923, 1.039] | **+0.853 [0.805, 0.920]** |
| full softmax + count tier 4 | −0.042 [−0.065, −0.014] | **−0.061 [−0.085, −0.031]** |
| full softmax + count tier 5 | −0.143 [−0.165, −0.116] | **−0.116 [−0.138, −0.087]** |

- **The plain full-softmax model is far more seed-dependent than the two-level model:** its four seeds span
  0.110 bit (s.d. 0.048), the two-level model's two seeds 0.006 (w4: s.d. 0.004 over three seeds). M18(a)'s
  "differences ≥ 0.03 bit are real at this scale" therefore holds for comparisons BETWEEN two-level models only;
  a comparison against one full-softmax run carries about ±0.05 bit (one s.d.) of seed noise, and against a
  mixture about ±0.02.
- **Seed 0, the seed of every earlier headline, is the WORST of the four full-softmax runs.** The seed-0 tables
  above are therefore the most favourable case for the two-level model. Averaged over seeds, on clean tokens:
  **0.85 bit better than the full softmax, 0.06 bit behind the order-4 mixture, 0.12 bit behind the order-5
  mixture.** The sign of every comparison is the same for all 8 pairs.
- The whole-corpus baseline (6.460, seed 0) lies inside the seed range of the same-gradient-data runs, so the
  "0.056 bit for whole-corpus gradient data" above is not resolved from seed noise.

## Item 3. One-session timing, like for like (audit finding 3)

```
python experiments/a1_timing_one_session.py "<machine label>" rounds=15                                       # session 1, 04:00-04:31 -> results/a1_timing_one_session.json
python experiments/a1_timing_one_session.py "<machine label>" rounds=15 out=a1_timing_one_session_repeat      # session 2, 05:40-06:08 -> results/a1_timing_one_session_repeat.json
```

**Machine: cloud CPU child container (4 vCPU, Intel Xeon 2.1 GHz), NOT the target hardware.** Each session is ONE
process with 15 interleaved rounds (a round times all 26 decoder/protocol combinations once; the order is rotated
by one every round), one thread, nothing else running. Checkpoints of item 2 (`a1_d128L2_dense_g80`,
`a1_esc64_prior`: same core shape, 395,776 parameters, 8,192-token vocabulary). Every candidate list comes from the
same index (order-4 successor lists of the first 107.8 M train tokens: 1.49 GB; 1.54 GB with the faster engine's
directories). The session was run twice, 70 minutes apart (COMMON.md: "and a repeat").

**Thread count and idleness, verified from inside the process** (session 1 / session 2): BLAS / OpenMP / numba
limits set to 1 before any import (`numba.get_num_threads() = 1`, `torch.get_num_threads() = 1`); process pinned to
one CPU (affinity `[3]`); the process had exactly 1 OS thread; CPU time of the whole process / wall time over the
timed section = 0.996 / 0.994 (1,611 s / 1,384 s); CPU time of all threads other than the busiest = 0.0 s.
System-wide busy CPU time over the timed section = 1.007 / 1.008 CPUs of 4 (only this thread); 1-minute load
average 0.99-1.14 in every round.

Two protocols, in the same rounds:
- **free**: the protocol of EXP-05 / 05b / 05e (greedy, KV cache, 200 prompts of 16 test tokens, 112 new tokens =
  22,400 new tokens per timing). Each decoder continues its own output.
- **forced** (new: `implementations/tiny_infer_forced.py`, `tests/test_tiny_infer_forced.py`, 10 tests): the same
  200 windows, teacher-forced: the identical per-token work (one cached core step, then the output-layer decision)
  but the next input is the next token of the text. Every decoder processes the SAME 22,400 token positions
  (89,876 bytes), so tokens/s ratios are bytes/s ratios on identical bytes, and the tail of the two-level model
  fires as often as on real text (37.5% of tokens; on its own free-running text 42.3%).

**Free-running (each decoder's own continuation).** bytes/s = UTF-8 bytes of the tokens the decoder generated per
second:

| Decoder | Engine | Session 1 tok/s best / median | Session 2 tok/s best / median | bytes/s at the median, session 1 / 2 | Label |
|---|---|---|---|---|---|
| Full softmax, dense core | reference | 3,348 / 3,007 | 3,605 / 3,121 | 12,650 / 13,129 | exact; 6.516 bits/token |
| Full softmax | faster, int8 screen | 6,075 / 4,875 | 6,987 / 6,033 | 20,508 / 25,377 | exact (same tokens) |
| Full softmax | faster, no screen | 4,468 / 4,022 | 4,996 / 4,223 | 16,918 / 17,763 | exact (same tokens) |
| Two-level, exact greedy | reference | 4,492 / 3,856 | 5,215 / 4,721 | 16,034 / 19,628 | exact; 5.477 bits/token |
| **Two-level, exact greedy** | faster, int8 screen | 8,650 / 6,810 | 9,969 / 8,731 | 28,313 / 36,303 | exact (same tokens) |
| Two-level, exact greedy | faster, no screen | 7,236 / 5,967 | 7,862 / 7,097 | 24,811 / 29,507 | exact (same tokens) |
| Two-level, tail at every token | reference | 2,714 / 2,478 | 3,084 / 2,683 | 10,303 / 11,154 | exact (same tokens) |
| Two-level, tail at every token | faster, int8 screen | 5,856 / 4,697 | 6,778 / 5,272 | 19,528 / 21,920 | exact (same tokens) |
| Two-level, head-only | reference | 9,607 / 8,218 | 11,988 / 10,371 | 34,087 / 43,018 | **APPROXIMATE** |
| Two-level, head-only | faster | 20,856 / 13,947 | 21,437 / 18,111 | 57,848 / 75,121 | **APPROXIMATE** |
| Post-hoc 64-candidate shortlist on the full-softmax model | reference | 11,567 / 8,214 | 12,988 / 10,615 | 33,895 / 43,801 | **NOT A DISTRIBUTION** |
| Post-hoc 64-candidate shortlist | faster | 19,468 / 13,514 | 22,374 / 18,776 | 55,761 / 77,473 | **NOT A DISTRIBUTION** |
| Count-only greedy (no network) | lookup | 2,241,758 / 1,841,647 | 2,559,052 / 2,104,901 | 7,064,606 / 8,074,458 | no network; order-4 tier 5.72 bits |

**Teacher-forced over the same text (identical 22,400 positions, 89,876 bytes for every decoder):**

| Decoder | Engine | Session 1 tok/s best / median | Session 2 tok/s best / median | bytes/s at the median, session 1 / 2 | Label |
|---|---|---|---|---|---|
| Full softmax, dense core | reference | 3,094 / 2,820 | 3,573 / 3,265 | 11,314 / 13,102 | exact; top-1 24.7% here |
| Full softmax | faster, int8 screen | 5,878 / 4,910 | 7,605 / 5,791 | 19,702 / 23,236 | exact (same decisions) |
| Full softmax | faster, no screen | 4,233 / 3,837 | 4,753 / 4,419 | 15,393 / 17,731 | exact (same decisions) |
| Two-level, exact greedy | reference | 4,509 / 4,046 | 5,897 / 4,872 | 16,236 / 19,550 | exact; top-1 35.3% here |
| **Two-level, exact greedy** | faster, int8 screen | 8,718 / 7,127 | 11,332 / 9,167 | 28,594 / 36,780 | exact (same decisions) |
| Two-level, exact greedy | faster, no screen | 7,084 / 6,239 | 8,647 / 7,385 | 25,032 / 29,629 | exact (same decisions) |
| Two-level, tail at every token | reference | 2,536 / 2,362 | 3,126 / 2,748 | 9,476 / 11,027 | exact (same decisions) |
| Two-level, tail at every token | faster, int8 screen | 5,265 / 4,617 | 6,322 / 5,261 | 18,526 / 21,110 | exact (same decisions) |
| Two-level, head-only | reference | 10,681 / 7,206 | 11,648 / 9,398 | 28,912 / 37,709 | **APPROXIMATE** (99.8% of exact decisions) |
| Two-level, head-only | faster | 20,324 / 14,188 | 22,140 / 17,222 | 56,929 / 69,101 | **APPROXIMATE** |
| Post-hoc 64-candidate shortlist on the full-softmax model | reference | 10,036 / 7,639 | 12,021 / 9,357 | 30,649 / 37,545 | **NOT A DISTRIBUTION** (91.1% of full-softmax decisions) |
| Post-hoc 64-candidate shortlist | faster | 17,281 / 13,395 | 25,857 / 16,037 | 53,746 / 64,347 | **NOT A DISTRIBUTION** |
| Count-only greedy (no network) | lookup | 644,484 / 595,358 | 716,340 / 611,176 | 2,388,768 / 2,452,234 | no network; top-1 32.7% here |

(The count-only timing is 8-40 ms per round including 200 Python calls: an order of magnitude, not a precise
figure. Its free-running text loops through cached contexts, hence 3× the forced rate.)

**Speed ratios, same engine on both sides** (each cell: best/best, median/median, and the median [min, max] of the
15 per-round ratios):

| Ratio | free, session 1 | free, session 2 | forced, session 1 | forced, session 2 |
|---|---|---|---|---|
| two-level exact / full softmax, reference engine | 1.34 / 1.28 / 1.34 [1.15, 1.53] | 1.45 / 1.51 / 1.45 [1.31, 1.65] | 1.46 / 1.43 / 1.41 [1.24, 1.67] | 1.65 / 1.49 / 1.55 [1.22, 1.71] |
| two-level exact / full softmax, faster engine, int8 screen on both | 1.42 / 1.40 / 1.42 [1.12, 1.79] | 1.43 / 1.45 / 1.44 [1.14, 1.84] | 1.48 / 1.45 / 1.41 [1.07, 1.82] | 1.49 / 1.58 / 1.52 [1.37, 1.86] |
| two-level exact / full softmax, faster engine, no screen | 1.62 / 1.48 / 1.52 [1.09, 1.82] | 1.57 / 1.68 / 1.60 [1.34, 1.86] | 1.67 / 1.63 / 1.63 [1.26, 1.89] | 1.82 / 1.67 / 1.67 [1.52, 1.90] |
| two-level head-only (APPROXIMATE) / full softmax, reference | 2.87 / 2.73 / 2.83 [2.35, 3.19] | 3.33 / 3.32 / 3.34 [2.11, 3.81] | 3.45 / 2.56 / 2.57 [2.29, 3.71] | 3.26 / 2.88 / 3.03 [2.23, 3.43] |
| two-level head-only (APPROXIMATE) / full softmax, faster, int8 screen | 3.43 / 2.86 / 2.94 [2.08, 4.31] | 3.07 / 3.00 / 2.96 [2.12, 3.40] | 3.46 / 2.89 / 2.92 [1.85, 4.14] | 2.91 / 2.97 / 2.93 [2.11, 4.35] |
| post-hoc shortlist (NOT A DISTRIBUTION) / full softmax, reference | 3.46 / 2.73 / 2.72 [2.35, 3.82] | 3.60 / 3.40 / 3.37 [2.54, 3.89] | 3.24 / 2.71 / 2.70 [2.38, 3.63] | 3.36 / 2.87 / 2.98 [2.19, 3.46] |
| post-hoc shortlist (NOT A DISTRIBUTION) / full softmax, faster, int8 | 3.20 / 2.77 / 2.84 [2.03, 4.24] | 3.20 / 3.11 / 3.25 [2.12, 3.67] | 2.94 / 2.73 / 2.74 [2.13, 3.20] | 3.40 / 2.77 / 2.99 [2.08, 3.76] |
| two-level exact / same model with the tail at every token, reference | 1.65 / 1.56 / 1.56 [1.33, 1.91] | 1.69 / 1.76 / 1.67 [1.48, 1.92] | 1.78 / 1.71 / 1.76 [1.41, 1.95] | 1.89 / 1.77 / 1.83 [1.31, 1.99] |
| two-level exact / same model with the tail at every token, faster | 1.48 / 1.45 / 1.46 [0.96, 1.82] | 1.47 / 1.66 / 1.60 [1.32, 1.99] | 1.66 / 1.54 / 1.61 [1.08, 2.71] | 1.79 / 1.74 / 1.80 [1.22, 2.13] |
| faster engine / reference engine, full softmax (int8 screen) | 1.81 / 1.62 / 1.71 [1.32, 1.97] | 1.94 / 1.93 / 1.83 [1.68, 2.12] | 1.90 / 1.74 / 1.78 [1.52, 2.13] | 2.13 / 1.77 / 1.86 [1.40, 2.14] |
| faster engine / reference engine, two-level exact | 1.93 / 1.77 / 1.81 [1.38, 2.24] | 1.91 / 1.85 / 1.87 [1.68, 2.10] | 1.93 / 1.76 / 1.73 [1.54, 2.44] | 1.92 / 1.88 / 1.88 [1.56, 2.43] |
| int8 screen / no screen, full softmax | 1.36 / 1.21 / 1.27 [0.89, 1.55] | 1.40 / 1.43 / 1.37 [1.17, 1.55] | 1.39 / 1.28 / 1.29 [1.18, 1.65] | 1.60 / 1.31 / 1.33 [1.09, 1.60] |

In bytes/s of each decoder's own continuation the free-running exact ratios are 1-3% lower than in tokens/s (the
two-level model's greedy text is 4.16 bytes/token, the full-softmax model's 4.21): 1.27 / 1.49, 1.38 / 1.43 and
1.47 / 1.66 (median/median, session 1 / session 2) for the three exact rows.

Checks made in the same runs (hardware-independent, identical in both sessions): the faster engine emits the same
tokens as the reference engine for every decoder in both protocols (8 of 8 comparisons each, with and without the
int8 screen); two-level exact = the same model with the tail at every token; head-only reproduces 73% of the
112-token free continuations of exact greedy (first difference after 92 tokens on average) and 99.8% of the
teacher-forced decisions; the post-hoc shortlist reproduces 2% of the full-softmax model's free continuations
(first difference after 13 tokens) and 91.1% of its teacher-forced decisions (91.5% over the first 40 k test
tokens, where top-1 is 26.7% against 26.2% for the full softmax).

**Was EXP-05's full-softmax baseline a one-thread number? (audit: "thread count for EXP-05 is unverified")**
`python experiments/a1_blas_thread_check.py nolimit|limit|omp1` → `results/a1_blas_thread_check.json`. The reference
engine computes the vocabulary product with `np.dot` inside numba, which is a BLAS call. Same decoder and protocol
(reference engine, full softmax, 200 prompts × 112 new tokens, 3 repetitions), idle machine, not pinned, runs one
after the other (not interleaved: this is a check of the thread count, the rates are indicative):

| Environment | OS threads that consumed CPU | process CPU time / wall time | tok/s best / median of 3 |
|---|---|---|---|
| no thread limit set (how `05_cpu_inference.py` runs by itself; it sets none) | **4** | **3.97** | 5,443 / 5,066 |
| all limits = 1 | 1 | 0.99 | 3,164 / 3,033 |
| no thread limit set (repeat) | **4** | **3.97** | 5,336 / 5,335 |
| all limits = 1 (repeat) | 1 | 1.00 | 2,904 / 2,788 |
| only `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1` (the later queue scripts) | 1 | 1.00 | 2,970 / 2,827 |

So **without a thread limit the full-softmax decoder of the reference engine runs on all 4 cores** (the BLAS
library threads the 8,192 × 128 product; four threads each burn a full core for a 1.7-1.9× gain), while the
shortlist and head-only paths (128-element dot products) stay on one thread. `05_cpu_inference.py` writes
`"threads": 1` as a constant and sets no limit, and no queue script of the EXP-05 run exists, so M16's "3,688 tok/s,
one thread" for the full softmax cannot be taken as a one-thread figure: if no limit was set in the shell, it was
a four-thread figure measured while a training job held the other three cores. `OMP_NUM_THREADS=1` alone (set by
the later worker runs) does limit it to one thread, so those runs are single-thread as labelled. The denominators
of M16's 3.4× and M17's 1.38× / 3.07× are therefore doubly unsafe (thread count, and the different process and
model of finding 3); the ratios of this section replace them.

Reading (this replaces the mixed-process ratios of M17):

1. **Exact decoding: the two-level model is 1.3-1.6× faster than the full softmax of the same dense core**, in
   one process on one verified thread: median/median 1.28 and 1.51 (free, the two sessions) and 1.43 and 1.49 (same
   text) with the reference engine; 1.40, 1.45, 1.45, 1.58 with the faster engine and the int8 screen on both
   sides; 1.48-1.68 when neither side uses the screen (the screen helps the full softmax more). M17's "1.38×" was
   a ratio across processes and models, but its size was about right; w1's same-container 1.45× is confirmed.
   **It is below 2× in every session, protocol and engine (largest best/best 1.82): no Level 1 for exact decoding.**
2. **Head-only is 2.6-3.3× at the median and it is approximate** (free 2.73 / 3.32 reference, 2.86 / 3.00 faster;
   same text 2.56 / 2.88 and 2.89 / 2.97). M17's 3.07× lies inside this range. The post-hoc shortlist on the
   full-softmax model is as fast (2.7-3.4× at the median) and is not a distribution; M16's 3.4× is the upper end.
3. **"10,000 tok/s exact" holds only for the best rounds of the better session.** Exact two-level decoding with
   the faster engine: medians 6,810 and 8,731 tok/s (free), 7,127 and 9,167 (same text); best of 15 rounds 8,650
   and 9,969 (free), 8,718 and 11,332 (same text). These are 8k-BPE tokens (4.005 bytes); in GPT-2-sized tokens
   (4.545 bytes) the medians are 6,000-8,100 and the best 7,600-10,000. The full softmax with the same engine:
   medians 4,875-6,033. Earlier "10,502 best of 5 / 9,672 median" (M20 item 3) is consistent with a good session
   of this kind, not with a typical one.
4. **Best-of-N flatters, and sessions differ.** With nothing else running in the container, the 15 rounds of one
   decoder differ by a factor 1.2-2.1 (max/min; median over decoders 1.45-1.51; other tenants of the host), and
   the same decoder's median moved by +4% to +39% between the two sessions. Ratios taken within a round are much
   more stable than absolute rates, which is why the per-round ratios are given. Absolute tok/s from this container
   should be quoted as medians with the session spread, never as a single best.
5. The faster engine's advantage over the reference engine on TRAINED weights is 1.6-1.9× at the median for the
   full softmax and for two-level exact; the int8 screen alone is worth 1.2-1.4× on the full softmax.
6. The missing framing of the audit, measured: counts alone decode 60-270× faster than the two-level model
   (faster engine, exact) and score 0.13-0.25 bit worse on all tokens (0.20-0.26 on clean tokens, item 2).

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

## Item 5. Fixed-mass ablation done properly (audit finding 6, M18(f))

```
python experiments/04j_count_tail.py a1_tail_bi64_fixedmass tail=bigram m=64 prior=1 tokens=2e7 index_frac=0.8 grad_from=0.8 seed=0 fixed_mass=1
python experiments/04j_count_tail.py a1_tail_bi64           tail=bigram m=64 prior=1 tokens=2e7 index_frac=0.8 grad_from=0.8 seed=0
python experiments/a1_fixed_mass_kn4.py        # -> results/a1_fixed_mass_kn4.json   (count model + index 130 s, validation 97 s, test 110 s)
```

Code: `implementations/bengio_fixed_mass.py`, `tests/test_bengio_fixed_mass.py` (7 tests: count quantities against
brute force; every form sums to 1 over the vocabulary; the two forms `escape_tail_lm.TailHead` already implements
are reproduced; causality). Nothing in `04j_count_tail.py` or `escape_tail_lm.py` was changed.

**Design.** S(c) = the 64 candidates from the order-4 successor index; the network scores them.
Bengio's form: P(w) = M(c)·softmax over the list for w in the list, (1 − M(c))·tail(w) outside, with the list mass
M(c) NOT learned but taken from a count model. The earlier arm (`04j fixed_mass=1`, w9) took M from a Kneser-Ney
**bigram** although the list comes from 3-token contexts. Here M(c) = Σ over the list of p4(s | c), p4 = the
interpolated Kneser-Ney model of order 4 on the index data, i.e. **the very count model whose successor lists are
the short list**. Learned escape: softmax over list + ESC, P(ESC)·tail(w) outside. The tail is the SAME count
distribution in both arms, renormalised outside the list: the Kneser-Ney bigram (as `04j tail=bigram`) or the
order-4 model itself. With the order-4 mass AND the order-4 tail the fixed-mass arm is Bengio, Ducharme &
Vincent's model exactly: one count model supplies the list, its mass and everything outside it (P(w) = p4(w | c)
outside the list), and the network only redistributes the list's mass inside the list.

**No new training is needed for a new mass or tail, and none was done.** In the fixed-mass form mass and tail are
constants of the position, so the network gets gradient only through log softmax over the list at positions whose
token is in the list; a learned-escape model with a count tail gets gradient only through its head. One trained
network per arm therefore serves every mass / tail, and the variants are exact evaluations of the same two
networks (retrained here: fixed-mass 5.98852, learned escape + bigram tail 5.69214 bits/token, identical to w9's
`exp04j_tail_bi64_fixedmass` / `exp04j_tail_bi64` to 8 digits). Cross-check: `a1_fixed_mass_kn4.py` reproduces both
04j numbers from the checkpoints to 1e-9 bit.

**Test bits/token, same 321,472 positions** (clean = outside the n = 32 overlap spans):

| Model | List mass | Tail | All | Clean | From in-list positions | From tail positions |
|---|---|---|---|---|---|---|
| Fixed mass, the earlier arm (w9, M18(f)) | bigram | bigram | 5.989 | 6.123 | 3.168 | 2.821 |
| **Fixed mass, corrected** | **order-4 model** | bigram | **5.707** | 5.867 | 2.664 | 3.043 |
| Learned escape | learned | bigram | 5.692 | 5.847 | 2.702 | 2.990 |
| **Fixed mass = Bengio's original** | order-4 model | order-4 model | **5.605** | 5.763 | 2.664 | 2.940 |
| Learned escape | learned | order-4 model | 5.589 | 5.743 | 2.702 | 2.887 |
| Learned escape, neural tail (the M17 model, item 2) | learned | neural | 5.477 | 5.618 | 2.699 | 2.778 |
| Order-4 count model alone | — | — | 5.723 | 5.880 | 2.783 | 2.940 |

Mean list mass on test: true token in the list 76.5%; order-4 model 0.803; bigram 0.555; learned (1 − P(ESC)) 0.770.

**What the learned escape is worth over Bengio's fixed list mass, at equal tail** (bits/token, 95% interval from
a paired block bootstrap over test; the value is the same for either tail, because with a common tail the
difference is only lc − log M − r on in-list positions and log P(ESC) − log(1 − M) on tail positions):

| List mass taken from | All tokens | Clean tokens | Validation |
|---|---|---|---|
| **the order-4 model that supplies the list** | **0.015 [0.011, 0.019]** | 0.020 [0.016, 0.023] | 0.013 [0.010, 0.017] |
| a bigram (the earlier arm) | 0.296 [0.282, 0.312] | 0.276 [0.264, 0.288] | 0.301 |

Reading:

1. **M18(f)'s sentence does not survive: the learned escape is worth 0.015 bit, not 0.30 (and not 0.51).** The
   0.30 was almost entirely the mis-specified mass: a bigram gives the list 0.555 on average when the true token
   is in it 76.5% of the time. The order-4 model's own list mass (0.803, slightly over-confident) costs 0.015 bit
   against learning it: it is better on in-list positions (2.664 against 2.702 bits/token) and worse on tail
   positions (3.043 against 2.990). The audit's suspicion that the "Bengio" arm was a strawman is confirmed.
2. **Bengio's original short-list model, built from this index, scores 5.605**: 0.119 bit better than the order-4
   count model alone (the network's re-ranking inside the list), 0.128 bit behind the project's two-level model
   (5.477), and it needs neither an escape unit nor any vocabulary product, in training or decoding.
3. **Where the two-level model's remaining advantage comes from:** not the escape (0.015) but the tail:
   neural tail 5.477, order-4 count tail 5.589, bigram tail 5.692. A count tail of the right order therefore costs
   0.11 bit, half of the 0.216 that M18(f) reports for the bigram tail, and keeps exact decoding free of the
   vocabulary product. (A decoding path for an order-4 tail does not exist; `tiny_infer_tail.py` implements the
   bigram and unigram tails. The best tail token under p4 outside the list is not a table lookup.)
4. Inside the overlap spans the fixed order-4 mass is BETTER than the learned escape (by 0.05 bit): the count
   model knows a copied passage is in its list. On clean tokens the learned escape's gain is 0.020.
5. Scope: one seed, m = 64, d = 128, 2 layers, 2e7 tokens, this index. The count prior (a·log share + offsets) is
   in both arms' candidate logits.

## Corrected number next to the number it replaces

"Changes a conclusion?" refers to M15-M19 as they stand after the M20 corrections.

| # | Where | Number as stated | Corrected / like-for-like number (this worker) | Changes a conclusion of M15-M19? |
|---|---|---|---|---|
| 1 | M20 item 5: WikiText test tokens inside verbatim train spans, n = 32 | 6.4% (8.7% / 4.0% by half; validation 3.9%) | 6.38% (8.72% / 4.04%; validation 3.85%); n = 16: 8.83%; n = 64: 4.77% | No (confirmed). New: one whole test article (*The Hustler (film)*, 1.4% of test) is also a train article; the rest is text shared between sibling articles |
| 2a | M17: two-level model, test bits/token | 5.48 | 5.477 on all tokens (same model, reproduced to 8 digits); **5.618 on clean tokens** | No, but the headline must carry both numbers |
| 2b | M16/M17: full softmax, same core | 6.46 (whole-corpus gradient, seed 0) | 6.460 all / 6.480 clean (whole corpus, bit-identical rerun); on the two-level model's gradient data 6.516 all / 6.538 clean (seed 0), **6.451 ± 0.048 all / 6.474 clean over 4 seeds** | New: this baseline's seed spread (s.d. 0.048, range 0.11 bit) is an order of magnitude larger than the two-level model's (s.d. 0.004) |
| 2c | M17: two-level better than the full softmax by | 0.98 bit (seed 0) | seed 0: all tokens 0.98 (whole-corpus baseline) / 1.04 (same gradient data), clean tokens 0.86 / 0.92. **Mean over 2 × 4 seeds, same gradient data: 0.97 all, 0.85 clean** (range 0.81-0.92) | No: smaller on clean tokens and over seeds, still 0.8-0.9 bit |
| 2d | M17: count tiers on the 80% index, order 4 / 5 | 5.72 / 5.61 | 5.723 / 5.606 all; **5.880 / 5.813 clean** (identical positions) | No. The two-level margin over order 5 GROWS on clean tokens: 0.13 → 0.195 |
| 2e | M17/M18(b): two-level against a mixture of the full softmax with a count tier of the same index | "0.03-0.13 bit behind" (60 M tokens, weight from test's first half) | at 20 M tokens, weight from validation, identical positions, seed 0: 0.014 (tier 4) and 0.116 (tier 5) behind on all tokens, 0.031 and 0.087 behind on clean tokens. **Mean over seeds: 0.04 / 0.14 behind on all tokens, 0.06 / 0.12 behind on clean tokens** (every seed pair behind) | No (confirmed at 20 M tokens, on clean tokens and over seeds): slightly worse than the mixture |
| 2f | M20 item 5: first half of test easier by 0.28-0.44 bit for index models, 0.12 for the network | — | all tokens 0.35 / 0.39 (two-level / tier 5) and 0.12; clean tokens 0.26 / 0.27 and 0.08 | Part of the anomaly (a quarter to a third) is the overlap, most is not |
| 2g | M18(a): "differences ≥ 0.03 bit are real" | two-level seeds, s.d. 0.004 | holds between two-level models; the full softmax has s.d. 0.048 over 4 seeds, its mixtures 0.02 | Qualifies every comparison against a single full-softmax run |
| 3a | M17: exact two-level decoding vs full softmax | 1.38× (different processes and models, contended) | **1.3-1.6×**: median/median 1.28-1.51 (free) and 1.43-1.58 (same text), one process, one verified thread, two sessions; best/best 1.34-1.65 (1.48-1.68 at the median with the int8 screen off on both sides) | No level: below 2× everywhere. The size of M17's ratio was about right |
| 3b | M17: head-only vs full softmax | 3.07× | 2.6-3.3× at the median (best/best 2.9-3.5×); APPROXIMATE (73% of free continuations, 99.8% of forced decisions equal exact) | Head-only exceeds 2× but is not the model whose loss is quoted |
| 3c | M16: post-hoc shortlist vs full softmax | 3.4× | 2.7-3.4× at the median (best/best 2.9-3.6×); NOT A DISTRIBUTION; 91% of forced decisions, 2% of free continuations equal the full softmax | No level (no loss is defined) |
| 3d | M20 item 3: exact two-level tok/s, faster engine | 10,502 best of 5, 9,672 median (partly contended run) | medians 6,810 / 8,731 (free, two sessions), 7,127 / 9,167 (same text); best of 15: 8,650 / 9,969 and 8,718 / 11,332. In GPT-2-sized tokens: medians 6,000-8,100 | "10,000 tok/s exact" is reached only by the best rounds of the better session |
| 3e | M17: exact vs the same model with the tail at every token | 1.64× | 1.56-1.77× median (reference engine), 1.45-1.74× (faster engine) | No |
| 3f | M17: tail needed on 42% of tokens (free) / 37.9% (test) | 42% / 37.9% | 42.3% free-running, 37.5% on the 22,400 forced positions, 37.9% on all test tokens (38.5% on clean tokens) | No |
| 3g | M18(h): faster engine vs reference engine | 2.2× on random weights (full softmax) | trained weights: 1.6-1.9× at the median for full softmax and for two-level exact | Smaller on trained weights |
| 3h | M16: full softmax 3,688 tok/s "one thread" (EXP-05) | thread count written as a constant, none set | with no limit set the reference engine's full softmax uses 4 threads here (CPU/wall 3.97): 5,100-5,300 tok/s at the median; on one verified thread 2,800-3,100 | The EXP-05 baseline is not a verified one-thread number; use the ratios of rows 3a-3c |
| 4a | M15: tokens/pass, own answers + context, 135M | 2.06 (1.96-2.15) | **2.00 (1.93-2.09)** with the 8 duplicate-prompt store entries removed; 1.997 also without same-passage entries | No (inside the stated interval; the audit's estimate 2.01 confirmed) |
| 4b | M19: same, 360M | 1.90 (1.80-2.02) | **1.87 (1.78-1.98)** | No |
| 4c | M15: scaling law | 1.05 + 0.161·log10(store tokens); exponent 0.22 | 1.08 + 0.152·log10; exponent 0.217 | No (slightly slower growth) |
| 4d | M15: unverified emission, order ≥ 16 unanimous | 4.5% of tokens at 97.1% | **2.0% at 93.0%** (more than half of the "confident" positions were replays of duplicated prompts) | Strengthens "not exact at any useful coverage" |
| 5a | M18(f): learned escape worth, over Bengio's fixed list mass at equal tail | 0.30 bit (earlier 0.51) | **0.015 bit [0.011, 0.019]** when the list mass comes from the order-4 model that supplies the list (0.296 reproduced with the bigram mass) | **Yes.** The learned escape is not what separates the model from Bengio's form |
| 5b | M18(f): count tail instead of neural tail costs | 0.216 bit (bigram tail) | 0.216 (bigram, reproduced); **0.113 with the order-4 model as tail** | Adds a better count tail; no decoding path for it yet |
| 5c | — | — | Bengio's original model from this index (order-4 mass and tail, network ranks inside the list): 5.605; order-4 count model alone 5.723; two-level 5.477 | New data point for M18(f) / PRIOR_ART 10b |

## What was added or changed in the repository

New files:
- `implementations/overlap_mask.py`, `tests/test_overlap_mask.py` (41 tests); `experiments/a1_overlap_report.py`;
  `results/a1_overlap_wt103.json`, `results/a1_overlap_masks_wt103_bpe8k.npz` (item 1).
- `experiments/a1_clean_tokens.py`; `results/a1_clean_tokens.json`, `results/a1_clean_tokens_lp.npz` (8.6 MB:
  per-position log-probabilities of the four models on validation and test), `results/a1_clean_tokens_denseall.json`;
  `results/exp04g_a1_esc64_prior.json`, `results/exp04e_a1_d128L2_dense_g80.json`,
  `results/exp04e_a1_d128L2_dense_all.json`; `experiments/a1_seed_check.py`, `results/a1_seed_check.json`,
  `results/exp04g_a1_esc64_prior_seed1.json`, `results/exp04e_a1_d128L2_dense_g80_seed{1,2,3}.json` (item 2).
- `implementations/tiny_infer_forced.py`, `tests/test_tiny_infer_forced.py` (10 tests);
  `experiments/a1_timing_one_session.py`; `results/a1_timing_one_session.json`,
  `results/a1_timing_one_session_repeat.json`; `experiments/a1_blas_thread_check.py`,
  `results/a1_blas_thread_check.json` (item 3).
- `results/exp03b_replay_SmolLM2-{135M,360M}-Instruct_dedup.json`, `..._dedup2.json` (item 4).
- `implementations/bengio_fixed_mass.py`, `tests/test_bengio_fixed_mass.py` (7 tests);
  `experiments/a1_fixed_mass_kn4.py`; `results/a1_fixed_mass_kn4.json`, `results/exp04j_a1_tail_bi64.json`,
  `results/exp04j_a1_tail_bi64_fixedmass.json` (item 5).

Existing files changed (defaults and behaviour unchanged; nothing under `research/` and no existing results
file was touched):
- `experiments/04e_core_memory.py`: option `dump=1`.
- `experiments/04g_escape_softmax.py`: options `dump=1`, `eval_only=1` (two extra keys appear in the recorded args).
- `experiments/03b_replay.py`: option `dedup_prompts=1|2` (writes to a separate output file).

Checkpoints and per-position dumps of the runs are in `data/ckpt/` and `data/dump/` of this container (git-ignored);
every training run is deterministic and reproduced the earlier results files to 8 or more digits, so they can be
regenerated with the commands above.

## Anything suspicious, and limits

- **Memory limit.** All processes of a session share 14.3 GB (cgroup), not 15. The Kneser-Ney order-5 build on the
  whole corpus (04e `kn=1`) needs about 10 GB by itself and was killed once while a training job held 3.2 GB; rerun
  alone it passes. Nothing was lost (checkpoint, test numbers and dump were already written).
- **Timing noise** is the largest uncertainty in item 3: with the container idle (verified), rounds of the same
  decoder differ by up to a factor 2 and sessions by up to 39% at the median. Even the ratios taken within one
  round scatter by roughly ±25% around their median (e.g. 1.42 [1.12, 1.79]); the medians of the per-round ratios
  agree between the two sessions to within 0.02-0.14 for the exact rows. That is the resolution of every speed
  ratio above. All timings: cloud CPU child container, not target hardware.
- **Seeds.** Item 2: two seeds of the two-level model and four of the full softmax (table in item 2); the bracketed
  intervals of the seed-0 tables are test-sampling intervals (block bootstrap), not seed intervals. Item 5 and the
  timing checkpoints: seed 0 only.
- The overlap mask is defined on exact token windows of the 8k BPE; near-copies with one changed token inside a
  32-token window are not covered (n = 16 is the sensitivity check: 8.8% of test, conclusions unchanged).
- The whole-article duplicate (*The Hustler (film)*) and the shared passages are in the published WikiText-103
  split, whatever the tokenizer. Numbers of the project measured on WikiText-103 test with other tokenisations
  (GPT-2 and SmolLM2 tokens; M13, M14) were not re-scored on clean tokens here (`overlap_mask` works on any token
  arrays).
- Item 5 evaluates forms of the output distribution exactly, but no decoding path exists for an order-4 count tail,
  so its speed is not measured.
