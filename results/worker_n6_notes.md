# Worker n6 notes — topic-paged index: how small a working set of the index gives nearly all of its benefit

Branch `main-io9rgj-n6`. DRAFT OF THE FINAL VERSION, 2026-12-22 07:45 UTC. Cells marked PENDING are runs still in progress (phase-2 arms at 20% and 1%, the full-softmax baseline, the same-session decode timing, the TinyStories full index); everything else is final.
Every timing is **cloud CPU child container (4 vCPU, ~15 GB, no GPU), not target hardware**. Bits, coverage and token counts are hardware-independent. One seed per trained model (seed spread of this model family: 0.004 bit, M18a).

## Answer

- **Count tier (Kneser-Ney order 5), WikiText-103 test.** Full index (first 80% of train, 107.8 M tokens): 5.606 bits/token. Topic shards selected causally from the preceding 1,024 tokens and re-selected every 64 tokens: **2% of the index tokens: 5.614 (+0.008); 5%: 5.470 (−0.136); 10%: 5.438; 20%: 5.450**; 1%: 5.830; 0.5%: 6.140. Equal-size unselected sets: random shards 7.28–7.40 (5%) and 6.42–6.62 (20%); random articles 6.92–7.01 (5%) and 6.24–6.38 (20%).
- **Falsifier of N6** ("selected-5% more than 0.2 bit worse than full, or no better than random-20%"): **not triggered.** Selected-5% is 0.136 bit BETTER than the full index (95% interval from resampling the 60 test articles: −0.21 … −0.07; better on 43 articles) and 0.77–1.15 bit better than random-20%. On the test tokens outside the verbatim train/test overlap spans: −0.125.
- **In bytes the gain is about half of what the token fractions say.** Per-shard tables do not share n-grams: 5% of the tokens is 9.9% of the bytes of the one-table index, and the shard files total 2.0× the one-table index on disk. RAM at matched bits: about 25× less (2% of tokens = 3.9% of bytes); about 10× less at the 5% point, which is better than the full index.
- **Two-level model trained with the paging in the loop** (d=128, 2 layers, m=64, 20 M gradient tokens, same core and recipe as M17): whole index in RAM (1,304 MB of tables) 5.491 bits/token, top-1 34.1%; **paged working set of 5% (141 MB): 5.399, top-1 35.6%**; fixed random shards 5% (102–135 MB): 6.186; fixed random shards 20% (340 MB): 5.880. Paged 20%, paged 1%, full softmax: PENDING.
- **It is a RAM result, not a speed result.** The paged lookup consults ~51 shard tables per token instead of 1 (timing PENDING), and the working set has to be read from disk: 54 kB per text token at 5% for this 2.8 GB index, an I/O ceiling of about 23,000 tokens/s on the laptop SSD [ESTIMATE]. That traffic grows in proportion to the index: a 1 TB index with a 2% working set would be limited to about 140 tokens/s [ESTIMATE]. Topic paging does not open the road to a terabyte index at 10,000 tok/s.
- **The topical counts add information, they do not only save RAM:** selected-1% mixed with the full index gives 5.256 for the count tier (−0.35 bit); an ensemble of the paged-5% and whole-index two-level models gives 5.243 (−0.25 bit against the whole-index model).
- **TinyStories (the unfriendly case):** selected 1% of a 200 M-token index: 4.26 bits/token; unpaged 1%: 4.71; unpaged 5%: 4.28. About 5× less RAM at matched bits; comparison with the full index PENDING.

## What was built

| File | What |
|---|---|
| `implementations/paged_kn.py` | Kneser-Ney order 5 over a changing set of position ranges: inserting or deleting one 5-gram occurrence updates every table (counts, continuation counts, context totals, counts-of-counts for the discounts) in O(1). Exact: equals `ngram.KneserNey` on the same tokens (tests; and checked at real scale against a dictionary reference on a 1.06 M-token working set, max difference 0.0). This is what makes the working-set curve cheap to measure: ~0.3 µs per loaded or evicted index token. |
| `implementations/topic_shards.py` | Shards (tf-idf → LSA rank 128 → spherical k-means over the articles of the index portion, oversize clusters bisected), the causal context vector of the previous W tokens, and the working-set selection (stateless, sticky, hold-on-empty). |
| `implementations/paged_index.py`, `paged_index_boost.py` | Successor index stored as one table set per shard; the candidate list of a position is the list of the UNION of the loaded shards (raw counts are additive, so with every shard loaded it equals one table on the whole index: tested). |
| `implementations/paged_escape_lm.py`, `paged_infer.py` | The two-level head of M17 fed with paged lists; a compiled single-stream decoder with the selection inside the loop (emits the PyTorch model's greedy tokens: tested). |
| `implementations/cache_lm.py` | Unigram + bigram document cache (the "cache variant" baseline). |
| `implementations/overlap_mask.py`, `tests/test_overlap_mask.py`, `results/a1_overlap_masks_wt103_bpe8k.npz` | Taken unchanged from worker a1's branch (`main-io9rgj-a1`, commit 3e139a1) for the outside-overlap numbers. |
| `experiments/n6a…n6l`, `n6t_*` | Article map, shards, working-set runs, full baseline, training, coverage, byte counts, tables, decode timing, paging arithmetic, lookup timing, TinyStories. |
| `tests/test_paged_kn.py`, `test_paged_index.py`, `test_paged_index_boost.py`, `test_paged_infer.py`, `test_topic_shards.py`, `test_cache_lm.py` | 16 new tests: exactness of the dynamic Kneser-Ney; all-shards = one table; lists of m distinct tokens; **causality** of selection + lookup + network (changing tokens after position t changes nothing at positions ≤ t); **probabilities sum to 1** over the vocabulary; **compiled decoding = PyTorch greedy tokens**. All 151 tests of `tests/` pass. |

No existing file's default behaviour was changed; nothing under `research/` was touched. `experiments/n6d_full_baseline.py` etc. are new.

## Decisions where the brief was vague (and why)

1. **Shard = cluster of whole articles** (268 / 1,135 / 4,923 clusters for requested K = 256 / 1,024 / 4,096, and one-article shards, 22,882). Main K = 1,024 (mean shard 95 k tokens).
2. **RAM fraction f** = tokens of the loaded shards / tokens of the index, the backbone included. Bytes are reported separately because they differ (see "RAM in bytes").
3. **The count tier of a working set** = Kneser-Ney order 5 estimated on exactly the n-grams whose last token lies in a loaded shard (as if rebuilt at every change). With all shards loaded this is the reference model; the full-index number is reproduced to the last digit (5.6058216).
4. **Selection**: cosine in the LSA space between the tf-idf vector of the previous W tokens of the stream and the shard centroids; shards taken in rank order while they fit in the token budget. Nothing after the block start is used (tested). Selector state in RAM: idf + projection + centroids = 4.8 MB.
5. **Policy chosen on the VALIDATION split** (test untouched until then), at f = 1% and 5%: W = 1,024 with the window restarting at article headings (a causal signal: the heading line precedes the text), "sticky" (a loaded shard stays while it is inside the ranking's prefix of twice the budget), re-selection every 64 tokens. Variants are reported on test as sensitivity, not as tuning.
6. **Backbone** = a fixed random set of articles inside the budget (the literal reading of "a small global backbone").
7. **Random baselines**: random shards (as specified) AND random articles. Random shards are a weak baseline (a few clusters cover few topics); random articles is the honest "small unpaged index".
8. **Head lists use raw counts at every context length** (the original index ranks the shorter contexts by Kneser-Ney continuation counts, which do not add up across shards). Cost of that change, measured: 5.491 vs 5.477 bits/token for the whole-index model, coverage 76.57% vs 76.49%.
9. **Phase 2 arms**: whole index (one table), fixed random shards (5%, 20%), paged (5%, 20%, and 1% added by me). No backbone arm: phase 1 showed the backbone neutral or harmful for both the count tier and the head coverage.
10. **TinyStories**: the count tier only (phase 1), index = first 200 M tokens of the clean stream, shards = 1,070 clusters of stories.

## Setup, commands, wall-clock

- `bash experiments/setup_cloud.sh`: 94 tests passed; tokenizer sha256 `64b529b29ca16c69fc7c…`; train stream 134,705,784 tokens (as the reference). Count baseline at index_frac 0.8, order 5: 5.6058216 (the parent's 5.60582).
- TinyStories: the steps of `experiments/setup_tinystories.sh` except the last one (the 200 M-token successor index of 06c, which this task does not use): **"TinyStories CLEAN data identical to the reference"**; clean train stream 386,421,480 tokens.

```
.venv/bin/python experiments/n6a_article_map.py                      # 63 s; streams re-tokenised and found identical; 28,472 train / 60 valid / 60 test articles
.venv/bin/python experiments/n6b_shards.py                           # 11 s
.venv/bin/python experiments/n6d_full_baseline.py                    # 125 s build, ~6 GB: per-position log-probabilities of the full index
bash experiments/n6_run_grid.sh 4 "NAME split=test K=1024 f=0.05 sel=sticky keep=2 W=1024 reset=1" ...   # n6c_working_set.py, 1 thread each
     # selected runs on test: 128 s (0.5%), 256 s (1%), 289 s (2%), 577 s (5%), 854 s (10%), 1,177 s (20%); random sets 1-20 s
.venv/bin/python experiments/n6g_shard_bytes.py                      # 750 s
.venv/bin/python experiments/n6f_head_coverage.py test_K1024 split=test K=1024 fs=0.005,0.01,0.02,0.05,0.1,0.2 bbs=0,0.01 seeds=0,1,2 threads=1   # ~20 min
.venv/bin/python experiments/n6h_phase1_tables.py                    # tables, mixtures, cache
bash experiments/n6_phase2_queue.sh 2 "paged_f05 mode=paged f=0.05 K=1024 W=1024 reset=1 keep=2" "full mode=full" ...   # n6e_paged_two_level.py, 2 threads each
.venv/bin/python experiments/04e_core_memory.py n6_dense_d128L2 d=128 L=2 tokens=2e7 train_from=0.8 kn=0 sl=0
.venv/bin/python experiments/n6j_phase2_tables.py
.venv/bin/python experiments/n6k_paging_arithmetic.py
.venv/bin/python experiments/n6i_decode_timing.py main runs=... dense=n6_dense_d128L2 ; .venv/bin/python experiments/n6l_lookup_timing.py     # idle machine
.venv/bin/python experiments/n6t_shards.py ; .venv/bin/python experiments/n6d_full_baseline.py ts ; n6c runs with corpus=ts ; .venv/bin/python experiments/n6t_tables.py
```

Training wall-clock (2 threads each, two runs side by side plus background jobs, so slower than the 3-thread reference of 2,237 s): whole index 5,101 s (348 s of it in the list lookup), paged 5% 5,267 s (1,165 s lookup), random 5% 5,254 s. PENDING: the others.

## Phase 1 — count tier (WikiText-103 test, 321,514 positions; 301,002 outside the overlap spans)

Full index: 5.6058 on all positions, 5.8130 outside the overlap spans, 2.5656 inside them. K = 1,024 shards, topic selection with W = 1,024, restart at headings, sticky, every 64 tokens. "vs full" columns are differences on identical positions.

| budget f (tokens) | loaded: tokens / table bytes vs the one-table index | selected, bits | vs full | outside overlap, vs full | 95% interval over articles | articles better than full | random shards (3 draws) | random articles (3 draws) | index tokens read per text token |
|---|---|---|---|---|---|---|---|---|---|
| 0.5% | 0.49% / 0.97% | 6.1398 | +0.534 | +0.538 | +0.34 … +0.72 | 13/60 | | | 476 |
| 1% | 0.99% / 1.94% | 5.8298 | +0.224 | +0.231 | +0.07 … +0.37 | 23/60 | 8.297, 8.722, 8.374 | 7.885, 7.837, 7.821 | 709 |
| 2% | 1.98% / 3.92% | 5.6143 | +0.008 | +0.030 | −0.11 … +0.12 | 30/60 | 7.948, 7.900, 7.943 | 7.468, 7.352, 7.378 | 1,055 |
| 5% | 4.95% / 9.90% | **5.4699** | **−0.136** | −0.125 | −0.21 … −0.07 | 43/60 | 7.304, 7.284, 7.400 | 7.010, 6.924, 6.974 | 2,059 |
| 10% | 9.87% / 19.9% | 5.4383 | −0.167 | −0.164 | −0.21 … −0.12 | 50/60 | 6.827, 6.912, 6.919 | 6.707, 6.607, 6.644 | 3,329 |
| 20% | 19.67% / 40.2% | 5.4497 | −0.156 | −0.157 | −0.18 … −0.13 | 55/60 | 6.416, 6.526, 6.622 | 6.380, 6.239, 6.378 | 4,263 |
| 100% | one table | 5.6058 | 0 | 0 | | | | | 0 |

- The curve has a minimum near 10% and the full index is 0.17 bit WORSE than the best working set: unrelated text dilutes the topical statistics of a single count model.
- Where the gain comes from: the selected 5% holds only 79% of the full index's 5-gram hits (24.2% of test positions vs 30.5%), yet scores better: the counts it holds are conditioned on the topic.
- Per-article spread at 5%: from −0.62 to +0.53 bit (median −0.13). The effect is strongest on articles of templated series (state highways, hurricanes, warships); it is not uniform.
- Equivalent size: selected-1% (5.83) is about what a random 60% of the index gives (w4: 5.925 at 50%), selected-2% is the full index.

Sensitivity on test at f = 5% unless stated (full index 5.6058):

| variant | bits | vs full | index tokens read per text token |
|---|---|---|---|
| main (K=1,024, W=1,024, restart at headings, sticky ×2, every 64) | 5.4699 | −0.136 | 2,059 |
| K=256 (14 shards loaded) | 5.5068 | −0.099 | 2,517 |
| K=4,096 (208 shards) | 5.4513 | −0.155 | 2,034 |
| one-article shards (907 loaded) | 5.4299 | −0.176 | 2,057 |
| K=256 / 4,096 / one-article shards at f = 1% (main K: 5.8298) | 6.1025 / 5.7423 / 5.6832 | +0.497 / +0.137 / +0.077 | 896 / 576 / 569 |
| stateless (no stickiness) | 5.4594 | −0.146 | 5,440 |
| sticky ×4 | 5.4813 | −0.125 | 1,406 |
| re-select every 256 tokens | 5.5311 | −0.075 | 1,701 |
| re-select every 1,024 tokens | 5.7417 | +0.136 | 1,322 |
| no heading restart, W=1,024 | 5.6291 | +0.023 | 1,581 |
| no heading restart, W=256 | 5.4907 | −0.115 | 5,030 |
| the selected set arrives 64 / 128 tokens late (I/O latency) | 5.5136 / 5.5505 | −0.092 / −0.055 | 2,059 |
| f = 2%, set arrives 64 tokens late | 5.6686 | +0.063 | 1,055 |
| backbone 1% inside f = 2% / 5%; backbone 2% inside 10% | 5.7745 / 5.4923 / 5.4541 | +0.169 / −0.114 / −0.152 | 715 / 1,714 / 2,852 |
| no heading restart, W=1,024, backbone 1% | 5.6231 | +0.017 | 1,351 |

- Finer shards are better at equal RAM tokens but cost more bytes per token and more tables per lookup (see "RAM in bytes" and the timing).
- The result does not depend on the heading trick: a 256-token sliding window without any knowledge of headings gives −0.115 (at 2.4× the disk traffic).
- **Backbone: neutral or harmful everywhere.** It takes budget from the selected shards and adds nothing they lack (the selected shards already hold general-language statistics). A mixture with a small fixed model instead of a union is no better at equal RAM (selected-5% ⊕ random-1%, weight from validation: 5.462 at 5.9% vs 5.470 at 5%).
- **Cache variant** (unigram + bigram cache over the previous 1,024 tokens, weights fitted on validation, added to every model): full index 5.606 → 5.213; selected-5% 5.470 → 5.177; selected-1% 5.830 → 5.491; random-shards-5% 7.304 → 6.399; random-1% 8.297 → 7.043. A cache does not make a small unselected index competitive, and with a cache on both sides the selected 5% is still ahead of the full index (by 0.04) while the selected 1% is 0.28 behind.
- **Mixture with the full index** (weight of the selected model fitted on validation: 0.50 for selected-1%, 0.65 for selected-5%): 5.256 and 5.277, i.e. 0.33–0.35 bit below the full index alone (same outside the overlap spans: −0.33 / −0.36). This is the classical topic-adaptation gain (the idea file cites Mahajan et al. 1999 from a search snippet; I have not read it and claim nothing new). Consequence for honesty: the plain full index is NOT the best count model one can build from the whole corpus; against the topic-adapted full index (5.26) the paged-only 5% model (5.47) is 0.21 bit worse.

Validation numbers used for the choice of the policy (full index 5.5942): f=1%: W=1,024 with restart 5.829, without restart 6.107, W=256 5.846 (restart) / 5.902, W=4,096 5.880, sticky ×4 5.850, stateless 5.805; f=5%: 5.502 (main), W=512 5.493, W=2,048 5.509, without restart 5.689, stateless 5.486; backbone 1% inside 5%: 5.528, 2.5%: 5.605. (`results/n6h_phase1_tables.md` has every run.)

### Head coverage (true next token inside the 64-candidate list; test)

| budget f | selected: in 64 / in 16 / first candidate is the token | with backbone 1% (in 64) | random shards, 3 draws (in 64) | shard tables consulted | table bytes loaded |
|---|---|---|---|---|---|
| 0.5% | 73.0% / 61.7% / 31.3% | | 52.9–53.9% | 7.5 | 13.7 MB |
| 1% | 75.3% / 63.8% / 32.6% | | 55.8–58.6% | 12.4 | 27.6 MB |
| 2% | 76.8% / 65.2% / 33.5% | 75.6% | 60.8–61.2% | 22.6 | 55.8 MB |
| 5% | 77.8% / 66.1% / 33.6% | 77.6% | 64.7–65.6% | 50.9 | 141 MB |
| 10% | 77.9% / 66.1% / 33.4% | 77.9% | 68.0–68.7% | 98.2 | 285 MB |
| 20% | 77.8% / 65.8% / 33.1% | 77.8% | 69.9–71.4% | 193.6 | 574 MB |
| 100% (= one table) | 76.6% / 64.4% / 31.6% | | | 1 (or 1,135) | 1,304 MB as one table; 2,815 MB as shard tables |

From 2% on, the paged list covers the true token MORE often than the full index's list, and its first candidate is right more often (33.6% vs 31.6%).

### RAM in bytes

- Kneser-Ney tables (12 bytes per n-gram, 24 per context, the layout behind every earlier "table bytes"): the whole index as one table is 4.33 GB (40.2 bytes per index token). Stored per shard the tables total 7.46 GB (K=256), **8.56 GB (K=1,024, 79.5 bytes per token, 1.98×)**, 9.78 GB (K=4,096), 11.4 GB (one-article shards, 2.63×): short n-grams are shared by the whole corpus in one table and repeated in every shard.
- A working set of 5% of the tokens is therefore 424 MB of shard tables = 9.9% of the one-table index; merged into one table in RAM it would be 310 MB = 7.2% (measured on the set loaded at the end of the test stream; merging on every load costs CPU, not done here). At 2%: 3.9% as shard tables, 3.2% merged.
- Successor index of the head (14 bytes per row): one table 1,304 MB; shard tables 2,815 MB (2.16×); 5% working set 141 MB = 10.8% of the one table; 20%: 574 MB = 44%.
- A fixed random set stored as one merged table (the fair unpaged small index): 102 MB at 5% of the tokens, 340 MB at 20%.

## Phase 2 — two-level model reading the paged index (d=128, 2 layers, 0.40 M core parameters, m=64, count prior, 20 M gradient tokens, seed 0)

Index = first 80% of train; gradient windows from the last 20% (26.9 M tokens available); in the paged arms every training position gets the working set a streaming decoder would have at that position of the gradient stream. Evaluation as 04g (windows of 128, stride 64, second half scored): 321,472 test positions, 301,006 outside the overlap spans.

| model | index tokens in RAM | index tables in RAM | test bits/token | outside overlap | top-1 | true token in list | exact greedy needs the tail | shard tables consulted per token |
|---|---|---|---|---|---|---|---|---|
| full softmax, same core, no index | 0 | 0 | PENDING | | | | | 0 |
| two-level, fixed random shards 5% | 4.93% | 102 MB merged (135 MB as shard tables) | 6.1860 | 6.2050 | 27.2% | 65.4% | 57.9% | 1 (52 in the training run) |
| two-level, fixed random shards 20% | 19.6% | 340 MB merged | 5.8797 | PENDING | 30.4% | 71.3% | 48.7% | 1 |
| two-level, whole index | 100% | 1,304 MB | 5.4907 | 5.6338 | 34.1% | 76.6% | 37.9% | 1 |
| two-level, paged 1% | PENDING | 28 MB | PENDING | | | | | 12 |
| **two-level, paged 5%** | 4.95% | **141 MB** | **5.3994** | 5.5740 | **35.6%** | 77.8% | 36.3% | 51 |
| two-level, paged 20% | 19.7% | 574 MB | PENDING | | | | | 194 |
| count tier alone: full / selected 5% / random shards 5% (same positions) | | | 5.606 / 5.470 / 7.303 | 5.813 / 5.688 / 7.304 | | | | |
| M17 reference (whole index, continuation-count lists, another container) | 100% | 1.49 GB (16 bytes per row) | 5.477 | | 34.2% | 76.5% | 37.9% | 1 |

- **Paged 5% beats the whole index by 0.091 bit (0.060 outside the overlap spans) with 9.2× less index RAM, and beats the equal-size unpaged index by 0.79 bit.** Even four times more unpaged index (random 20%, 340 MB) is 0.48 bit worse than the paged 141 MB.
- Leak check (M17) before training, untrained model, bits/token on the first 300 k tokens of the gradient stream / validation / test: paged 5%: 6.52 / 6.61 / 6.63; whole index: 6.73 / 6.76 / 6.83; random 5%: 8.16 / 8.13 / 8.22. No leak (a leak looked like 3.0 vs 6.6 in M17).
- The network adds less on top of the paged counts than on top of the full index (0.07 bit over the selected-5% count tier vs 0.12 over the full count tier): part of what the tiny core learned on top of the full index was topical.
- Ensemble (probabilities of two trained models mixed, weight from validation): paged-5% + whole-index = 5.2425 (5.4002 outside overlap), 0.25 bit below the whole-index model. A single model that reads both the whole index and boosted topical counts is being trained (PENDING).

## Same-session decode timing — PENDING

## Paging arithmetic for the laptop — ESTIMATE

Measured: which shards the policy loads and when (test split). Arithmetic: M0's 1.33 GB/s sequential SSD read and 116 µs per random read at queue depth 1; one sequential read per shard. Nothing was read from a disk and nothing was run on the laptop. Full table: `results/n6k_paging_arithmetic.md`.

| working set (policy) | bits vs full index | RAM held, successor tables / Kneser-Ney tables | shard size, read time | index tokens read per text token (first 576 tokens of an article / later) | bytes read per text token (successor / KN) | text tokens between shard loads | tokens/s ceiling, successor / KN tables | cold start (read a whole working set) |
|---|---|---|---|---|---|---|---|---|
| 1% | +0.224 | 28 MB / 85 MB | 2.3 MB, 1.8 ms | 709 (2,885 / 448) | 18.5 kB / 56 kB | 98 | 66,000 / 23,000 | 21 ms / 64 ms |
| 2% | +0.008 | 56 MB / 170 MB | 2.5 MB, 2.0 ms | 1,055 (5,269 / 548) | 27.5 kB / 84 kB | 80 | 45,000 / 15,500 | 42 ms / 128 ms |
| 5% | −0.136 | 139 MB / 424 MB | 2.7 MB, 2.2 ms | 2,059 (12,093 / 853) | 54 kB / 164 kB | 48 | 23,000 / 8,000 | 105 ms / 319 ms |
| 5%, sticky ×4 | −0.125 | 139 MB / 424 MB | 2.7 MB, 2.1 ms | 1,406 (9,918 / 382) | 37 kB / 112 kB | 68 | 34,000 / 11,700 | 105 ms / 319 ms |
| 20% | −0.156 | 554 MB / 1,685 MB | 2.9 MB, 2.3 ms | 4,263 (28,229 / 1,382) | 111 kB / 339 kB | 23 | 11,300 / 3,900 | 0.42 s / 1.27 s |

- **Shard size**: ~95 k index tokens, 2.5–2.9 MB of successor tables (8 MB of Kneser-Ney tables): one shard is one sequential read of about 2 ms; seeks are negligible (one per 23–98 text tokens).
- **Reload interval**: the working set turns over 1.1–3.6 times per 5,359-token article (2.07 times at 5%); most of the traffic is in the first ~600 tokens after a topic change, later one block in four loads anything.
- **Ceiling**: bandwidth / bytes per text token. For THIS index it is above the project's 10,000 tok/s for the successor tables up to f = 20%, i.e. paging the head's index is affordable here.
- **Latency**: at 10,000 tok/s a 64-token block lasts 6.4 ms; the mean load per block at 5% is 3.4 MB (2.6 ms), at an article start about 20 MB (15 ms, two to three blocks late). Measured cost of lateness: one block late +0.044 bit, two blocks +0.081 (still better than the full index).
- **Scaling to a large index** (same f, same traffic as a fraction of the working set): bytes per text token grow in proportion to the index.

| index on disk | working set (2%) | bytes read per text token | tokens/s ceiling | cold start |
|---|---|---|---|---|
| 2.8 GB (this one) | 56 MB | 27 kB | 48,500 | 0.04 s |
| 30 GB | 0.59 GB | 294 kB | 4,500 | 0.4 s |
| 300 GB | 5.9 GB | 2.9 MB | 450 | 4.5 s |
| 1 TB | 19.8 GB | 9.8 MB | 136 | 15 s |

So paging keeps RAM bounded, but with topics that last a few thousand tokens the disk traffic per token is proportional to the working set. A terabyte index paged this way is a ~100 tok/s system, unless a topic persists for hundreds of thousands of tokens. This is a property of the measured turnover (one to four working sets per article), not of the drive.

## TinyStories — PENDING (first numbers below)

Index = first 200 M tokens of the clean train stream, 923,305 stories in 1,070 shards; evaluation stream 359,055 tokens (1,888 stories). Bits/token of the count tier on all evaluation tokens:

| RAM (tokens) | selected shards (W=1,024, restart at story starts, hold on empty window, sticky, every 64) | unpaged prefix (random stories) | random shards |
|---|---|---|---|
| 0.2% | 4.855 | 5.345 | 5.932 |
| 1% | 4.264 | 4.713 | 5.012–5.049 |
| 5% | (first 60 k tokens only) 3.406 | 4.282 | 4.403 |
| 100% | PENDING | | |

## Caveats — all of them (final list in the final version)

1. WikiText-103 is the friendly case: "Good/Featured" Wikipedia articles come in templated series. Per-article gains range from −0.62 to +0.53 bit at 5%.
2. One seed per trained model; phase-1 numbers are deterministic given the shard seed (one k-means seed).
3. RAM is counted in tokens and in table bytes of two concrete layouts; a leaner layout changes absolute bytes, probably not the ratios. On disk the sharded index is 2.0–2.6× the one-table index.
4. No disk was involved: all shards sat in RAM and "loaded" means "consulted". The I/O numbers are arithmetic on measured traffic.
5. The paged lookup is slower per token than the one-table lookup (timing PENDING); no merge-on-load structure was built.
6. The heading restart uses a WikiText formatting convention; without it a 256-token window gives 0.02 bit less at 2.4× the traffic.
7. Head lists use raw counts instead of continuation counts for the shorter contexts (0.014 bit worse at 100%).
8. The plain full index is not the strongest whole-corpus count model: with topic adaptation it reaches 5.26. "Better than the full index" means better than the UNADAPTED full index.
9. The models are tiny (0.40 M-parameter core, 1.35–1.37 bits/byte); nothing here says how paging behaves for a stronger core, where the index matters less (M18c).
10. Prior art: topic-adapted n-gram models, IR-selected adaptation data, domain/cluster-restricted datastores for kNN-LM are all known (the idea file lists them from search snippets, unread by me). Nothing here is claimed as new.
