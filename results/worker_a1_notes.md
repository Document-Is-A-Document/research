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

## Item 3. One-session timing, like for like (audit finding 3)

```
python experiments/a1_timing_one_session.py "<machine label>" rounds=15     # -> results/a1_timing_one_session.json   (04:00-04:31)
```

**Machine: cloud CPU child container (4 vCPU, Intel Xeon 2.1 GHz), NOT the target hardware.** One process, 15
interleaved rounds (each round times all 26 decoder/protocol combinations once, order rotated by one every round),
one thread, nothing else running. Checkpoints of item 2 (`a1_d128L2_dense_g80`, `a1_esc64_prior`: same core shape,
395,776 parameters, 8,192-token vocabulary). All candidate lists come from the same index (order-4 successor lists
of the first 107.8 M train tokens: 1.49 GB, 1.54 GB with the fast engine's directories).

**Thread count and idleness, verified from inside the process:** BLAS / OpenMP / numba limits set to 1 before any
import (`numba.get_num_threads() = 1`, `torch.get_num_threads() = 1`); process pinned to one CPU (affinity `[3]`);
the process had exactly 1 OS thread; CPU time of the whole process / wall time over the 1,611 s timed section =
0.996; CPU time of all threads other than the busiest = 0.0 s. System-wide busy CPU time over the timed section =
1.007 CPUs of 4 (i.e. only this thread), 1-minute load average 0.99-1.03 in every round.

Two protocols, in the same rounds:
- **free**: the protocol of EXP-05 / 05b / 05e (greedy, KV cache, 200 prompts of 16 test tokens, 112 new tokens =
  22,400 new tokens per timing). Each decoder continues its own output.
- **forced** (new, `implementations/tiny_infer_forced.py`, 10 tests): the same 200 windows, teacher-forced: the
  identical per-token work (one cached core step, then the output-layer decision) but the next input is the next
  token of the text. Every decoder processes the SAME 22,400 token positions (89,876 bytes), so here tokens/s
  ratios are bytes/s ratios on identical bytes, and the tail of the two-level model fires as often as on real text
  (37.5% of tokens; on its own free-running text 42.3%).

Tokens/s, best / median of 15 rounds; bytes/s = bytes of the tokens the decoder generated (free) or of the common
text (forced) per second, at the median:

| Decoder | Engine | free tok/s best / median | free bytes/s (median) | forced tok/s best / median | forced bytes/s (median) | Quality label |
|---|---|---|---|---|---|---|
| Full softmax, dense core | reference | 3,348 / 3,007 | 12,650 | 3,094 / 2,820 | 11,314 | exact; 6.516 bits/token |
| Full softmax | faster, int8 screen | 6,075 / 4,875 | 20,508 | 5,878 / 4,910 | 19,702 | exact (same tokens) |
| Full softmax | faster, no screen | 4,468 / 4,022 | 16,918 | 4,233 / 3,837 | 15,393 | exact (same tokens) |
| Two-level, exact greedy | reference | 4,492 / 3,856 | 16,034 | 4,509 / 4,046 | 16,236 | exact; 5.477 bits/token |
| Two-level, exact greedy | faster, int8 screen | **8,650 / 6,810** | 28,313 | **8,718 / 7,127** | 28,594 | exact (same tokens) |
| Two-level, exact greedy | faster, no screen | 7,236 / 5,967 | 24,811 | 7,084 / 6,239 | 25,032 | exact (same tokens) |
| Two-level, tail at every token | reference | 2,714 / 2,478 | 10,303 | 2,536 / 2,362 | 9,476 | exact (same tokens) |
| Two-level, tail at every token | faster, int8 screen | 5,856 / 4,697 | 19,528 | 5,265 / 4,617 | 18,526 | exact (same tokens) |
| Two-level, head-only | reference | 9,607 / 8,218 | 34,087 | 10,681 / 7,206 | 28,912 | **APPROXIMATE** |
| Two-level, head-only | faster | 20,856 / 13,947 | 57,848 | 20,324 / 14,188 | 56,929 | **APPROXIMATE** |
| Post-hoc 64-candidate shortlist on the full-softmax model | reference | 11,567 / 8,214 | 33,895 | 10,036 / 7,639 | 30,649 | **NOT A DISTRIBUTION** |
| Post-hoc shortlist | faster | 19,468 / 13,514 | 55,761 | 17,281 / 13,395 | 53,746 | **NOT A DISTRIBUTION** |
| Count-only greedy (no network) | lookup | 2,241,758 / 1,841,647 | 7,064,606 | 644,484 / 595,358 | 2,388,768 | 32.7% top-1; order-4 tier 5.72 bits |

(The count-only timing is 8-35 ms per round including 200 Python calls; treat it as an order of magnitude. Its
free-running text loops through cached contexts, hence 3× the forced rate.)

Speed ratios against the full softmax of the same dense core, same engine on both sides
(best/best, median/median, and the median [min, max] of the 15 per-round ratios):

| Ratio | free: best | median | per round | forced (same text): best | median | per round |
|---|---|---|---|---|---|---|
| two-level exact / full softmax, reference engine | 1.34 | 1.28 | 1.34 [1.15, 1.53] | 1.46 | 1.43 | 1.41 [1.24, 1.67] |
| two-level exact / full softmax, faster engine, int8 screen on both | 1.42 | 1.40 | 1.42 [1.12, 1.79] | 1.48 | 1.45 | 1.41 [1.07, 1.82] |
| two-level exact / full softmax, faster engine, no screen | 1.62 | 1.48 | 1.52 [1.09, 1.82] | 1.67 | 1.63 | 1.63 [1.26, 1.89] |
| two-level head-only (approx.) / full softmax, reference | 2.87 | 2.73 | 2.83 [2.35, 3.19] | 3.45 | 2.56 | 2.57 [2.29, 3.71] |
| two-level head-only (approx.) / full softmax, faster, int8 screen | 3.43 | 2.86 | 2.94 [2.08, 4.31] | 3.46 | 2.89 | 2.92 [1.85, 4.14] |
| post-hoc shortlist (no distribution) / full softmax, reference | 3.46 | 2.73 | 2.72 [2.35, 3.82] | 3.24 | 2.71 | 2.70 [2.38, 3.63] |
| post-hoc shortlist (no distribution) / full softmax, faster, int8 | 3.20 | 2.77 | 2.84 [2.03, 4.24] | 2.94 | 2.73 | 2.74 [2.13, 3.20] |
| two-level exact / the same model with the tail at every token, reference | 1.65 | 1.56 | 1.56 [1.33, 1.91] | 1.78 | 1.71 | 1.76 [1.41, 1.95] |
| faster engine / reference engine, full softmax (int8 screen) | 1.81 | 1.62 | 1.71 [1.32, 1.97] | 1.90 | 1.74 | 1.78 [1.52, 2.13] |
| faster engine / reference engine, two-level exact | 1.93 | 1.77 | 1.81 [1.38, 2.24] | 1.93 | 1.76 | 1.73 [1.54, 2.44] |
| int8 screen / no screen, full softmax | 1.36 | 1.21 | 1.27 [0.89, 1.55] | 1.39 | 1.28 | 1.29 [1.18, 1.65] |

In bytes/s of each decoder's own continuation the free ratios are 1-3% lower (the two-level model's greedy text is
4.16 bytes/token, the full-softmax model's 4.21): 1.27, 1.38, 1.47 for the three exact rows.

Checks made in the same run (hardware-independent): the faster engine emits the same tokens as the reference
engine for every decoder in both protocols (8 of 8 comparisons, with and without the int8 screen); two-level exact
= the same model with the tail at every token; head-only reproduces 73% of the 112-token free continuations of exact
greedy (first difference after 92 tokens on average) and 99.8% of the teacher-forced decisions; the post-hoc
shortlist reproduces 2% of the full-softmax model's free continuations (first difference after 13 tokens) and
91.1% of its teacher-forced decisions (91.5% over the first 40 k test tokens; top-1 26.7% against 26.2%).
Top-1 accuracy on the 22,400 forced positions: full softmax 24.7%, two-level 35.3%, post-hoc shortlist 25.3%,
counts alone 32.7%.

Reading (replaces the mixed-process ratios of M17; first session, a repeat follows below when run):

1. **Exact decoding: the two-level model is 1.3-1.45× faster than the full softmax of the same dense core**, in
   one process on one verified thread (median 1.28 free / 1.43 on the same text with the reference engine; 1.40 /
   1.45 with the faster engine and the int8 screen on both sides; up to 1.48-1.63 when neither uses the screen,
   because the screen helps the full softmax more). M17's "1.38×" was a ratio across processes and models, but its
   size was about right; w1's same-container 1.45× is confirmed. **It is not 2×: no Level 1 for exact decoding.**
2. **Head-only is 2.6-2.9× at the median (2.9-3.5× best-of-15) and it is approximate**; M17's 3.07× is at the
   upper end of what the best rounds show and above every median. The post-hoc shortlist on the full-softmax model
   is as fast (2.7-2.8×) and is not a distribution (M16's 3.4×: best-of-15 here 2.9-3.5×, median 2.7-2.8×).
3. **"10,500 tok/s exact" is not reproduced.** Exact two-level decoding with the faster engine: 8,650 best,
   6,810 median (free); 8,718 / 7,127 on the same text. In 8k-BPE tokens; × 4.005 bytes/token ÷ 4.545 gives
   about 7,600 best / 6,000 median GPT-2-sized tokens/s. The full softmax with the same engine: 6,075 / 4,875.
4. **Best-of-N flatters on this machine.** With nothing else running in the container, the 15 rounds of one decoder
   still differ by 27-64% (max/min; other tenants of the host). Best/best ratios are 0.02-0.9 above median/median.
   Medians and per-round ratios are what should be quoted.
5. The faster engine's advantage over the reference engine on TRAINED weights is 1.6-1.8× at the median (1.8-1.9×
   best) for full softmax and two-level exact; the int8 screen alone is worth 1.2-1.3× on the full softmax.
6. The missing framing of the audit, measured: counts alone decode 70-270× faster than the two-level model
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
