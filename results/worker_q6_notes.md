# Worker q6 — learning by writing to memory instead of by gradient steps

Branch `main-io9rgj-q6`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.
Setup line: `TinyStories data identical to the reference` (the RAW, non-de-duplicated reference).

## State at stop (10:33 UTC, 2026-12-22)

Stopped on the parent session's wrap-up message (read at 10:31 UTC) before the task was complete. **Everything below was
measured on the raw TinyStories files: contaminated data in the sense of the notice in `experiments/tasks/COMMON.md`.**
The parent's two earlier messages (redo on the de-duplicated data) reached me only at 10:31 UTC, because my turn never
yielded; nothing was redone on the clean data and the parent branch was not merged. I found the same contamination
independently at 02:50 UTC (next section) and handled it only partly: the added texts of D1 and D3 are de-duplicated and
the D1 evaluation set is clean, but the base models, the base index (train[:2e8] of the raw file, which holds 502 of the
1,891 evaluation stories verbatim) and the "original evaluation set" column are the raw ones; the D3 evaluation set is
the raw evaluation set renamed. The comparisons between conditions a–e use the same model, index and evaluation text
on every side, so their direction should survive; the absolute bits/byte will move on clean data.

**Finished and checked** (complete results files; tables below are generated from them by `experiments/q6_table.py`):
- Write path `implementations/memwrite.py` + `tests/test_memwrite.py` (18 tests pass): delta index that equals a
  from-scratch rebuild on old + new text in the tests, exact removal, write weight, count tail that is written too,
  mixture of memories. The main index rebuilt with counts is bit-identical to the cached one.
- Domain data and duplicate checks (`results/q6_domains.json`), evaluation-set overlap (`results/q6_eval_overlap.json`).
- Conditions a / b / c (no gradient step) for D1, D2, D3 at 1e5, 1e6, 1e7, 5e7 added tokens; after every removal the
  base outputs came back bit for bit (`results/q6_memory_d{1,2,3}.json`).
- Clean single-thread timings of the write and of the overlay lookup (`results/q6_timing.json`).
- D2 (WikiText) and D3 (invented names): condition d (two-level and full softmax, five budgets each, learning rates
  chosen on a dev slice with the grid extended until the best rate was interior) and condition e (three sizes, all
  weights and 6 scalars) (`results/q6_ft_*.json`).
- Count-tail base model (`q6_tail`, 0.7553 bits/byte on the raw evaluation set against 0.7010 for the neural tail) and
  its a / b / c on D2 and D3 (`results/q6_memory_tail_d{2,3}.json`); write-weight sweep on D3
  (`results/q6_weight_two_d3.json`).

**Partial** (kept, label them partial):
- `results/q6_memory_tail_d1.json`: count-tail model on D1, sizes 1e5–1e7 only (stopped during 5e7).
- `results/q6_ft_d1_dev_two_lr*.json`: three learning-rate dev runs for D1. **No fine-tuning result exists for D1**
  (conditions d and e for D1 were never started).
- Three D2 runs were made on 4 threads and one of them beside another job, so its CPU-seconds are inflated
  (`d2_d_two_N1e5_G1e6`: 914 CPU-s; comparable 2-thread runs cost about 340). Their bits/byte are unaffected. The
  re-runs were queued, not done.

**Not done** (code exists, no result): full-scale check of the delta index against a real rebuild on 2e8 + 1e6 tokens
(`experiments/q6_verify_rebuild.py`; exactness is established only by the small-corpus tests, the bit-identical main
index and the removal checks); count-only Kneser–Ney reference rows (`q6_count_baselines.py`); write + fine-tune for
the count-tail model; mixture of old and new memory on a mixed stream (`q6_switch.py`; only the unit test of the
mixture ran); weight sweeps on D2 and D1; the context-cache base model and its D3 run; the three-updates-in-a-row
comparison (`q6_continual.py`); the deliberately leaky control; the base model retrained on de-duplicated gradient
stories (`q6_clean_split.py`). Fine-tuning at 5e7 added tokens was never planned for lack of time.

**Running when stopped:** `q6_memory.py d1 model=tail` (5e7 step) and `q6_finetune.py d1_dev_full_lr3e-4`; both killed.

**What the finished runs say** (raw data; one seed everywhere; details in the tables):
- Writing costs 0.5–0.65 s for 1e5 tokens, 2.2–2.6 s for 1e6, 7–12 s for 1e7, 17–33 s for 5e7 (one thread; a full
  rebuild of the 2e8 index alone is 100 s and 8.8 GB), and makes the candidate lookup 1.04–1.41× slower (about 2.0 →
  2.1–3.0 µs per position, one thread).
- D3, invented names in familiar stories: base 1.076 bits/byte. Writing gives 0.854 / 0.799 / 0.779 / 0.772 at
  1e5 / 1e6 / 1e7 / 5e7 tokens with the original set unchanged (0.701). Fine-tuning the two-level model on the same
  text gives 0.924 / 0.760 / 0.709 and moves the original set to 0.83–0.90. So writing is better than fine-tuning at
  1e5 tokens and gives 88% and 81% of its gain at 1e6 and 1e7, at 0.2–0.3% of the CPU-seconds. Write + short
  fine-tune (e): 0.839 / 0.757 / 0.737, original set 0.71–0.72. A name still costs 12.7 bits per occurrence after
  1e7 written tokens against 3.6 after fine-tuning and 2.9 for familiar names: the written counts do not let the
  network track a name inside a story.
- D2, WikiText: base 3.468. Writing gives 2.922 / 2.529 / 2.199 / 2.032, original set 0.701–0.704. Fine-tuning gives
  2.567 / 1.990 / 1.768 (full softmax 2.722 / 1.993 / 1.742) and wrecks the original set (1.7–2.4 after those runs). Writing is
  61% / 64% / 75% of the fine-tuning gain at under 0.4% of the cost. Where it fails: the positions whose token is not
  among the 64 candidates cost about 12.4 bits each after any amount of writing, because the network's own softmax
  over the rest of the vocabulary was never trained on this text. With the count tail written too, replacing the
  memory gives 2.667 / 2.185 / 1.911 / 1.786 with no gradient step (but it costs 0.054 bits/byte in domain and does
  not help when the text is merely added at small sizes: 3.002 / 2.508 / 2.081 / 1.872).
- D1, TinyStoriesV2-GPT4: base 0.674; writing 0.673 / 0.672 / 0.663 / 0.646; nothing to compare it with (no D1
  fine-tuning run).
- Fine-tuning first and writing the same text afterwards: after the larger budgets it does not help (D2 at 1e6 tokens
  1.990 → 2.090, D3 0.760 → 0.764; the prior scale and level offsets show the fine-tuned network trusting the index
  less); after one epoch on 1e5 tokens it still does (D3 0.934 → 0.862, D2 2.731 → 2.635).
- Multiplying the written counts by a weight helps D3 a little (0.799 → 0.789 at 1e6 tokens, weight 16) and starts to
  cost the original set above weight 16.

## HEADS-UP FOR THE PARENT (found 02:50 UTC while checking the new domains for leaks; affects every TinyStories number in the project)

**602 of the 1,891 stories of the fixed TinyStories evaluation set are exact copies of a story in `TinyStories-train.txt`**
(30.6% of the evaluation bytes; string identity after stripping whitespace; each has exactly one copy).
Where the copies are, relative to the split every TinyStories run uses (index = train tokens [0, 2e8), gradient data = [2e8, 2.6e8)):

| Copy of the evaluation story is in | stories | evaluation bytes | share of evaluation bytes |
|---|---|---|---|
| the index part (train tokens 0 – 2e8) | 502 | 387,023 | 25.8% |
| the gradient part (2e8 – 2.6e8) | 50 | 35,639 | 2.4% |
| only the part no base model reads | 50 | 35,845 | 2.4% |
| not in the train file | 1,289 | 1,042,199 | 69.4% |

So a quarter of the evaluation text is verbatim inside the 200M-token n-gram index (the copies sit in a few blocks of
consecutive train stories, e.g. train stories 379,374 – 379,614). The published dense models were trained on the same
train file, so they saw these stories too, but an index holds them exactly while a 1M-parameter network cannot. Any
comparison "index model vs published model" on this evaluation set should also be reported on the 1,289 clean stories.
Files: `experiments/q6_eval_overlap.py` → `results/q6_eval_overlap.json`; per-story flags in
`data/q6/ts_eval_story_flag.npy` (rebuilt by the script; 0 = clean, 1 = index part, 2 = gradient part, 3 = unread part).
**Measured consequence (05:33 UTC), my two base models, same core d=128 L=2, 4e7 gradient tokens each, same convention as w7's table (story tokens 2.., all story bytes of the subset):**

| Evaluation stories | stories | two-level (index of train[:2e8]) | same core, full softmax (no index) | gap |
|---|---|---|---|---|
| all 1,891 (the number everybody reports) | 1,891 | 0.7010 | 0.7799 | 0.079 |
| verbatim inside the index part | 502 | 0.6556 | 0.8397 | 0.184 |
| verbatim inside the gradient part | 50 | 0.5929 | 0.6410 | 0.048 |
| verbatim only in the unread part | 50 | 0.6080 | 0.6508 | 0.043 |
| **not in the train file (clean)** | 1,289 | **0.7248** | **0.7669** | **0.042** |

Reading: the 502 stories that are verbatim in the index are the HARDEST ones for the plain network (0.840 against 0.767 on
clean stories) and the EASIEST ones for the index model (0.656 against 0.725). **On the clean stories the two-level model's
advantage over its own same-core full-softmax baseline is 0.042 bits/byte, not the 0.079 measured on the whole set:
about half of the reported advantage is the index holding a quarter of the evaluation text verbatim.** The two-level
model's clean-set figure is 0.725 (0.701 on the whole set). I have NOT scored the published dense models on the clean
subset (their figures on it are needed before any "better than TinyStories-1M" statement is repeated; their training also
included the copies, many epochs over). (`python experiments/q6_eval_overlap.py score`; the base two-level model here
reproduces w7's 40M run to 9 digits, 0.7010382 bits/byte.)

**Second finding of the same kind (06:26 UTC): the train file repeats itself, and the repeats cross the index / gradient split.**
`TinyStories-train.txt` has 2,119,489 stories of which 320,241 (15.1%; 15.6% of the bytes) are exact copies of an
earlier story in the file. With the split every two-level TinyStories model here was trained on (index = train tokens
[0, 2e8) = stories 0 – 921,207; gradient data = [2e8, 2.6e8) = stories 921,208 – 1,200,672), **31,197 of the 279,465
gradient-part stories (11.2%; 11.4% of the gradient bytes) have an exact copy inside the index part.** For those
positions the index contains the very text the network is being trained on: the training-set leak of M17, at an 11%
dose, in every two-level model trained on TinyStories so far (w7's and, as far as they use the same split, the
round-2 runs). It teaches the network to trust long-context matches more than new text warrants. I have not measured
how much it costs on clean text (it needs a base model retrained on de-duplicated gradient stories; queued for the end
of my session if time allows). Recommendation: de-duplicate the train file before splitting it.
(Counts by a 64-bit hash of each stripped story; scratch script, the same computation as `experiments/q6_eval_overlap.py`.)
This also bit my own experiment: 17% of my first "new names" added text (renamed stories from the unread part of the
train file) were renamed copies of stories the base model had read, which made fine-tuning on it leaky (first training
batch 2.99 bits/token against 3.41 on the held-out slice, same memory). The D3 and D1 added texts were rebuilt without
any story that is a copy of a base-read story or of an earlier added story; everything reported below uses the rebuilt
texts (the first versions are kept in `results/q6_superseded/` for the record).

## What was built

**Write path** (`implementations/memwrite.py`; 16 tests in `tests/test_memwrite.py`).
The index of `escape_lm.build_index` is a function of the multiset of 4-grams of its text: raw 4-gram counts under
3-token contexts and, under 2- and 1-token contexts, Kneser–Ney continuation counts (numbers of distinct left
extensions), all derived from the set of 4-gram types. The delta keeps exactly that and nothing else:

- `build_index_counts(train, V)`: the main index (checked bit-identical to the cached one, array by array) plus the
  counts behind its log-shares (203 MB next to the 812 MB index of 2e8 tokens). Built once: 100 s, 8.8 GB peak.
- `DeltaIndex.add(tokens, left_context)` / `.remove(...)`: the state is the sorted list of the distinct 4-grams of all
  written text, each packed in one 64-bit integer, with its count. Adding merges counts; removing subtracts them, an
  exact inverse (removing everything leaves the main index; the model's outputs return bit for bit, checked in every run).
- `DeltaIndex.overlay(weight=1)`: for every context whose successor list changes, the merged list (main + delta), cut to
  the 64 best successors, in the layout of the main index. Shorter contexts change only where the new text brings a
  4-gram, 3-gram or 2-gram TYPE the main index did not have. Ties are broken the way the from-scratch build breaks them.
- `batch_shortlists_ov`: the candidate lookup with one extra binary search per context length (overlay first, main index
  otherwise). `HeadMW` and `TailHeadMW` are the unchanged PyTorch models with a replaceable memory. `materialize()`
  turns main + overlay into one plain index for code that only knows the plain layout (other model classes, the
  compiled decoding engines).
- **Exactness.** For any m ≤ 64 the lookup through main + overlay returns the same candidates, the same count features
  (bit for bit) and the same context lengths as an index rebuilt from scratch on old + new text. Tested on random
  corpora in 5 configurations (including a new text larger than the old one, and one of 5 tokens), for two successive
  writes, and for remove. Full-scale check below.
- **Count tail that is written too** (`bigram_pairs`, `tail_table_from_pairs`, `TailHeadMW`): the Kneser–Ney bigram tail
  of `escape_tail_lm` (w9) is a function of the V×V matrix of bigram counts, which is additive over texts. Writing =
  adding the new text's matrix and recomputing the table (tested equal to `build_tail_table` on the concatenated text).

No decoding engine was added or changed: the written memory can be handed to the existing compiled engines through
`materialize()`; the overlay lookup itself was timed as a compiled single-thread function (below).

**Models.** Base: the two-level model exactly as 06d (`q6_base`: d=128, L=2, m=64, count prior, 4e7 gradient tokens,
index = train[:2e8]; 0.7010 bits/byte, equal to w7's 40M run to 9 digits). Conventional alternative: the same core with
a full softmax and the same budget (`q6_full`, 0.7799). Two more base models from the same recipe
(`experiments/q6_train_base.py`): count tail (`q6_tail`) and context cache in the head (`q6_cache`, 2e7 tokens).

**Domains** (`experiments/q6_domains.py` → `results/q6_domains.json`), all tokenised with the base 8k TinyStories BPE:

| | added text (≥ 5e7 tokens each) | evaluation set | bytes per token (original evaluation set: 4.22) | exact duplicates between added text and evaluation set |
|---|---|---|---|---|
| D1 TinyStoriesV2-GPT4 | V2-train stories that are not in the original train file (153,101 of the first 449,133 V2-train stories WERE in it and were skipped; 1,032 more were in the original valid file) | first 2,158 V2-valid stories that are in neither train file (1,132 skipped because they are in the original train file), 1,500,567 bytes | 4.10 | 0 after the removal above |
| D2 WikiText-103 | train paragraphs in file order | the test split, 1,287,656 bytes, 453,129 tokens | 2.84 (its own 8k BPE: 4.00) | 87 train paragraphs (≥ 100 characters) identical to a test paragraph, removed; 0 left |
| D3 invented names | TinyStories-train stories from the part no base model read (after token 2.6e8), the 400 most frequent character names replaced one-to-one by invented names (Lily → Vuphaem, Tom → Zioskuk, …) that occur nowhere in the TinyStories files; stories that are copies of a story the base model read (54,754) or of an earlier added story (9,151) left out | the original 1,891 evaluation stories, renamed with the same mapping: 9,522 name occurrences in 1,201 stories, 43,374 name tokens (4.6 tokens per invented name against 1.02 per original name), 1,531,668 bytes | 3.94 | 0 |

A dev slice of 100,000 tokens (added-text tokens 4.9e7 …) is used only to choose learning rates.

**Conditions.** a: base model unchanged. b: the first N tokens of the added text written to the index
(`DeltaIndex`, exact merge), no gradient step. c: index replaced by `build_index` of those N tokens. d: AdamW
fine-tuning on windows of those N tokens with the index untouched (two-level model, and the full-softmax model),
schedule as in base training, learning rate chosen on the dev slice at N = 1e6, G = 1e6 gradient tokens (grid extended
until the best rate was not at an edge); "d then write": the same fine-tuned weights with the text written afterwards.
e: the first 80% of the N tokens written, fine-tuning on the last 20%, then the last 20% written too. The 80/20 split
is what makes e leak-safe (M17): no training position is inside the index it reads. Everything is scored on the
domain's evaluation set and on the original TinyStories evaluation set (forgetting; 0.701 before any change).
Bits/byte convention: stories as in w7's table (story tokens 2.. charged, all story bytes); WikiText: all tokens after
the first, all bytes.

## Tables (generated 10:32 UTC from the results files; raw-data caveat above applies to every number)

Conditions: a base, b text written to the index (no gradient step), c index replaced by the new text, d gradient
fine-tuning with the index untouched, e written + fine-tuned. Each cell: bits/byte on the domain's evaluation set, in
brackets bits/byte on the ORIGINAL (raw) TinyStories evaluation set after the change (0.701 before; 0.755 for the
count-tail model). The CPU-seconds header says "4 threads"; from 06:42 UTC on the runs used 2 threads.

### D1 TinyStoriesV2-GPT4 (same genre, GPT-4 only)

Base two-level model (a): **0.674** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 93.2%.
Base full-softmax model, same core: **0.706** on this domain, 0.780 on the original set.

Fine-tuning budgets (gradient tokens): 1e5 added -> 1e5 (1 epoch) / 1e6 (10 epochs); 1e6 -> 1e6 / 4e6; 1e7 -> 1e7 (1 epoch). e: 1e5, 1e6, 1e6 gradient tokens on the last 20% of the text.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (small / large budget) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 0.673 (0.701) | 0.892 (1.117) | - | - | - | - | - / - | - | - |
| 1e6 | 0.672 (0.701) | 0.760 (0.998) | - | - | - | - | - / - | - | - |
| 1e7 | 0.663 (0.701) | 0.678 (0.912) | - | - | - | - | - / - | - | - |
| 5e7 | 0.646 (0.702) | 0.646 (0.871) | - | - | - | - | - / - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.9 | 0.1 | - / - | - / - | - | - |
| 1e6 | 2.9 | 0.6 | - / - | - / - | - | - |
| 1e7 | 8.7 | 5.0 | - / - | - / - | - | - |
| 5e7 | 20.1 | 23.6 | - / - | - / - | - | - |

Count-tail ("memory-ready") model, same core: base **0.741** on this domain, 0.755 on the original set.

| added tokens | b' write (index + tail) | c' replace (index + tail) | write CPU-s incl. tail |
|---|---|---|---|
| 1e5 | 0.740 (0.755) | 1.087 (1.432) | 2.4 |
| 1e6 | 0.738 (0.755) | 0.866 (1.218) | 3.7 |
| 1e7 | 0.726 (0.755) | 0.747 (1.086) | 9.4 |

### D2 WikiText-103 (far out of domain)

Base two-level model (a): **3.468** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 48.1%.
Base full-softmax model, same core: **3.944** on this domain, 0.780 on the original set.

Fine-tuning budgets (gradient tokens): 1e5 added -> 1e5 (1 epoch) / 1e6 (10 epochs); 1e6 -> 1e6 / 4e6; 1e7 -> 1e7 (1 epoch). e: 1e5, 1e6, 1e6 gradient tokens on the last 20% of the text.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (small / large budget) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 2.922 (0.701) | 2.851 (1.555) | 2.731 (1.677) | 2.567 (1.924) | 3.512 (2.948) | 2.722 (2.395) | 2.635 (1.679) / 2.723 (1.929) | 2.565 (0.769) | 2.883 (0.725) |
| 1e6 | 2.529 (0.701) | 2.390 (1.504) | 2.173 (1.475) | 1.990 (1.738) | 2.164 (2.050) | 1.993 (2.299) | 2.187 (1.489) / 2.090 (1.763) | 2.085 (0.888) | 2.511 (0.713) |
| 1e7 | 2.199 (0.702) | 2.125 (1.452) | - | 1.768 (1.796) | - | 1.742 (2.303) | - / 1.817 (1.860) | 1.839 (0.876) | 2.175 (0.710) |
| 5e7 | 2.032 (0.704) | 1.996 (1.416) | - | - | - | - | - / - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.5 | 0.1 | 39 / 914 | 75 / 248 | 30 | 32 |
| 1e6 | 2.5 | 0.8 | 329 / 1282 | 258 / 999 | 347 | 34 |
| 1e7 | 13.0 | 8.7 | - / 3415 | - / 2613 | 326 | 29 |
| 5e7 | 40.4 | 42.2 | - / - | - / - | - | - |

Count-tail ("memory-ready") model, same core: base **3.695** on this domain, 0.755 on the original set.

| added tokens | b' write (index + tail) | c' replace (index + tail) | write CPU-s incl. tail |
|---|---|---|---|
| 1e5 | 3.002 (0.755) | 2.667 (2.720) | 1.8 |
| 1e6 | 2.508 (0.755) | 2.185 (2.632) | 4.3 |
| 1e7 | 2.081 (0.757) | 1.911 (2.533) | 15.4 |
| 5e7 | 1.872 (0.761) | 1.786 (2.496) | 41.3 |

### D3 TinyStories with invented character names

Base two-level model (a): **1.076** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 83.8%.
Base full-softmax model, same core: **1.078** on this domain, 0.780 on the original set.

Fine-tuning budgets (gradient tokens): 1e5 added -> 1e5 (1 epoch) / 1e6 (10 epochs); 1e6 -> 1e6 / 4e6; 1e7 -> 1e7 (1 epoch). e: 1e5, 1e6, 1e6 gradient tokens on the last 20% of the text.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (small / large budget) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 0.854 (0.701) | 1.178 (1.101) | 0.934 (0.782) | 0.924 (0.898) | 0.958 (0.831) | 0.944 (0.916) | 0.862 (0.783) / 0.925 (0.899) | 0.839 (0.711) | 0.853 (0.704) |
| 1e6 | 0.799 (0.701) | 0.981 (0.946) | 0.774 (0.778) | 0.760 (0.828) | 0.840 (0.832) | 0.816 (0.869) | 0.763 (0.780) / 0.764 (0.831) | 0.757 (0.719) | 0.797 (0.701) |
| 1e7 | 0.779 (0.701) | 0.874 (0.846) | - | 0.709 (0.828) | - | 0.778 (0.898) | - / 0.718 (0.834) | 0.737 (0.717) | 0.774 (0.702) |
| 5e7 | 0.772 (0.701) | 0.829 (0.805) | - | - | - | - | - / - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.7 | 0.1 | 34 / 341 | 26 / 263 | 33 | 37 |
| 1e6 | 3.2 | 0.7 | 340 / 1326 | 270 / 1065 | 321 | 31 |
| 1e7 | 12.3 | 6.5 | - / 3248 | - / 2545 | 318 | 31 |
| 5e7 | 28.7 | 31.4 | - / - | - / - | - | - |

Count-tail ("memory-ready") model, same core: base **1.184** on this domain, 0.755 on the original set.

| added tokens | b' write (index + tail) | c' replace (index + tail) | write CPU-s incl. tail |
|---|---|---|---|
| 1e5 | 0.919 (0.755) | 1.402 (1.440) | 2.4 |
| 1e6 | 0.853 (0.755) | 1.084 (1.187) | 5.3 |
| 1e7 | 0.823 (0.755) | 0.930 (1.055) | 13.5 |
| 5e7 | 0.810 (0.756) | 0.871 (1.013) | 26.8 |

Bits per occurrence of a character name (sum over the name's tokens); original names on the original evaluation set for reference:

| added tokens | a base | b write | c replace | d two-level FT large | d full FT large | e write + FT | familiar names, base model, original set |
|---|---|---|---|---|---|---|---|
| 1e5 | 57.2 | 23.5 | 17.2 | 14.0 | 13.5 | 20.5 | 2.9 |
| 1e6 | 57.2 | 15.6 | 11.1 | 5.2 | 5.7 | 8.9 | 2.9 |
| 1e7 | 57.2 | 12.7 | 10.1 | 3.6 | 4.1 | 7.1 | 2.9 |
| 5e7 | 57.2 | 11.2 | 9.8 | - | - | - | 2.9 |

### Writing against fine-tuning: gain and cost

Gain = bits/byte below the unchanged base two-level model (a) on the domain's evaluation set. Fine-tuning = the two-level model fine-tuned on the same text, larger budget (condition d). Cost = CPU-seconds (all threads; write = clean single-thread timing).

| domain | added tokens | gain of writing (b) | gain of fine-tuning (d) | gain of both (e) | b as share of d | write CPU-s | fine-tune CPU-s | cost share | full-softmax FT reaches | b reaches |
|---|---|---|---|---|---|---|---|---|---|---|
| d2 | 1e5 | 0.546 | 0.901 | 0.903 | 61% | 0.5 | 914 | 0.05% | 2.722 | 2.922 |
| d2 | 1e6 | 0.939 | 1.478 | 1.384 | 64% | 2.2 | 1282 | 0.17% | 1.993 | 2.529 |
| d2 | 1e7 | 1.269 | 1.701 | 1.630 | 75% | 11.8 | 3415 | 0.34% | 1.742 | 2.199 |
| d3 | 1e5 | 0.222 | 0.152 | 0.237 | 146% | 0.6 | 341 | 0.18% | 0.944 | 0.854 |
| d3 | 1e6 | 0.277 | 0.317 | 0.319 | 88% | 2.6 | 1326 | 0.20% | 0.816 | 0.799 |
| d3 | 1e7 | 0.297 | 0.367 | 0.339 | 81% | 9.0 | 3248 | 0.28% | 0.778 | 0.779 |

### Cost of the write and of the lookup (one thread, idle machine; cloud CPU, not target hardware)

Rebuilding the main index alone from scratch (2e8 tokens): 100 s, ~8.8 GB peak. Main index 812 MB + 203 MB of counts kept for merging.

| domain | added tokens | write s | tokens/s | delta state MB | overlay MB | lookup ns/position: main index | main + overlay (domain text) | ratio | main + overlay (original text) | ratio | context lookups answered by the overlay (domain / original) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d1 | 1e5 | 0.65 | 153k | 1 | 29 | 1860 | 2131 | 1.15 | 2435 | 1.21 | 30% / 23% |
| d1 | 1e6 | 2.40 | 417k | 8 | 110 | 1963 | 2065 | 1.05 | 2538 | 1.28 | 44% / 37% |
| d1 | 1e7 | 7.15 | 1398k | 47 | 267 | 2132 | 2243 | 1.05 | 2567 | 1.26 | 52% / 47% |
| d1 | 5e7 | 17.24 | 2900k | 148 | 434 | 1919 | 2058 | 1.07 | 2491 | 1.23 | 53% / 51% |
| d2 | 1e5 | 0.46 | 219k | 1 | 14 | 2050 | 2374 | 1.16 | 2867 | 1.30 | 56% / 10% |
| d2 | 1e6 | 2.21 | 452k | 10 | 53 | 2184 | 2635 | 1.21 | 2645 | 1.39 | 69% / 18% |
| d2 | 1e7 | 11.80 | 848k | 78 | 199 | 1997 | 2414 | 1.21 | 2838 | 1.41 | 71% / 26% |
| d2 | 5e7 | 33.21 | 1506k | 297 | 512 | 2119 | 2494 | 1.18 | 2795 | 1.29 | 68% / 31% |
| d3 | 1e5 | 0.61 | 165k | 1 | 28 | 1944 | 2369 | 1.22 | 2404 | 1.20 | 31% / 23% |
| d3 | 1e6 | 2.62 | 382k | 9 | 129 | 2002 | 2508 | 1.25 | 2631 | 1.26 | 47% / 39% |
| d3 | 1e7 | 9.11 | 1098k | 60 | 334 | 2033 | 2359 | 1.16 | 2514 | 1.23 | 56% / 50% |
| d3 | 5e7 | 23.20 | 2155k | 203 | 538 | 2330 | 2426 | 1.04 | 3018 | 1.29 | 58% / 52% |

## Commands
```
bash experiments/setup_tinystories.sh
.venv/bin/python experiments/06d_tinystories_escape.py q6_base d=128 L=2 m=64 prior=1 tokens=4e7 n_index=2e8 n_grad=6e7 threads=4   # 4,917 s beside other jobs
.venv/bin/python experiments/06d_tinystories_escape.py q6_full full=1 d=128 L=2 tokens=4e7 n_index=2e8 n_grad=6e7 threads=4          # 3,187 s
.venv/bin/python experiments/q6_main_index.py ; .venv/bin/python experiments/q6_domains.py ; .venv/bin/python experiments/q6_eval_overlap.py [score]
.venv/bin/python experiments/q6_memory.py {d1,d2,d3} [model=tail] ; .venv/bin/python experiments/q6_timing.py
bash experiments/q6_run_ft2.sh {lr,lrs,d,e} {d2,d3} ; .venv/bin/python experiments/q6_train_base.py q6_tail model=tail   # 3,814 s on 2 threads
.venv/bin/python experiments/q6_weight.py d3 weights=4,16,64,256 ; .venv/bin/python experiments/q6_table.py
```
Job lists as run: `logs/` is not in git; the two queues are described in `experiments/q6_queue2.sh`.
