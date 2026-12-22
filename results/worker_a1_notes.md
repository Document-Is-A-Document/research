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
