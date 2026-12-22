# Worker n6 notes — topic-paged index: how small a working set of the index gives nearly all of its benefit

Branch `main-io9rgj-n6`. Final state, 2026-12-22 10:32 UTC. Every timing is **cloud CPU child container (4 vCPU, ~15 GB, no GPU), not target hardware**. Bits, coverage and token counts are hardware-independent. One seed per trained model (seed spread of this model family: 0.004 bit, M18a).

## State at stop (the parent session asked all workers to stop at about 10:30 UTC; I stopped at 10:31)

- **Finished and checked** (everything the task brief asks for): phase 1 on WikiText-103 (count-tier working-set curve, head coverage, selected vs random shards vs random articles vs full index, with and without backbone, shard-size / policy / latency variants, cache and mixture baselines, bytes, seen/unseen and outside-overlap splits); phase 2 (two-level model trained with the paging in the loop at 1%, 5%, 20%, whole index, fixed random 5% and 20%, full-softmax baseline); same-session decode timing (two passes) and lookup timing by shard size; paging arithmetic (ESTIMATE); TinyStories phase 1 except one row. All tests of `tests/` passed at the last full run (151, before one more test was added; the new test file passes on its own: 2 tests). All results, code and tables are pushed.
- **Partial, labelled as such:** `results/n6e_boost_f05.json` (the optional "whole index + boosted topic shards" arm) holds only the untrained step-0 numbers; the run was stopped before step 500. No trained result exists; the file carries a `status: PARTIAL` field. The boost weight scan on validation that preceded it is complete (`results/n6m_boost_scan_validation.json`).
- **Was still running and is left out:** the full-length TinyStories run at 5% of the index (stopped at block 1,000 of 5,611; no results file was written). The 5% TinyStories row therefore rests on the first 60,000 evaluation tokens only (`ts_sel_f05_60k`).
- Not done: a laptop measurement of anything (not possible from here); a model trained on the coarser 268-shard set; a second seed.

## Answer

- **Count tier (Kneser-Ney order 5), WikiText-103 test.** Full index (first 80% of train, 107.8 M tokens): 5.606 bits/token. Topic shards selected causally from the preceding 1,024 tokens and re-selected every 64 tokens (selected shards only: NO global backbone in any headline number; the backbone was tested and is neutral or harmful): **2% of the index tokens: 5.614 (+0.008); 5%: 5.470 (−0.136); 10%: 5.438; 20%: 5.450**; 1%: 5.830; 0.5%: 6.140. Equal-size unselected sets: random shards 7.28–7.40 (5%) and 6.42–6.62 (20%); random articles 6.92–7.01 (5%) and 6.24–6.38 (20%).
- **Falsifier of N6** ("selected-5% more than 0.2 bit worse than full, or no better than random-20%"): **not triggered.** Selected-5% is 0.136 bit BETTER than the full index (95% interval from resampling the 60 test articles: −0.21 … −0.07; better on 43 articles) and 0.77–1.15 bit better than random-20%. On the test tokens outside the verbatim train/test overlap spans: −0.125. On TinyStories, the unfriendly case, it is not triggered either (selected-5% is 0.10 bit worse than the full index on the first 60 k evaluation tokens, the only part that was run; an unpaged 5% is 0.58 worse on the same tokens).
- **In bytes the gain is about half of what the token fractions say.** Per-shard tables do not share n-grams: 5% of the tokens is 9.9% of the bytes of the one-table index, and the shard files total 2.0× the one-table index on disk. RAM at matched bits: about 25× less (2% of tokens = 3.9% of bytes); about 10× less at the 5% point, which is better than the full index.
- **Two-level model trained with the paging in the loop** (d=128, 2 layers, m=64, 20 M gradient tokens, the core and recipe of M17), test bits/token and index tables in RAM: full softmax without index 6.516 (0); fixed random shards 5% 6.186 (102 MB); fixed random shards 20% 5.880 (340 MB); whole index 5.491 (1,304 MB); **paged 1% 5.534 (28 MB); paged 5% 5.399 (141 MB); paged 20% 5.411 (574 MB)**. The paged 5% model is 0.091 bit better than the whole-index model with 9.2× less index RAM (0.060 better outside the overlap spans); the paged 1% model is 0.043 worse with 47× less.
- **It is a RAM result, not a speed result.** Same session, one thread: exact greedy decoding takes 0.97–1.10× (1%), 1.16–1.23× (5%) and 1.9–2.2× (20%) the time of the whole-index model; head-only decoding 1.25–1.41×, 1.81–1.92× and 3.1–3.4×. The lookup that merges 51 shard tables costs 94 µs per token against 4 µs for one pre-sorted table.
- **Disk traffic [ESTIMATE from measured traffic and M0's laptop constants]:** 54 kB of successor tables per text token at 5% for this 2.8 GB index, an I/O ceiling of about 23,000 tokens/s; the traffic grows in proportion to the index, so a 1 TB index with a 2% working set would be limited to about 140 tokens/s. **Topic paging does not open the road to a terabyte index at 10,000 tok/s.**
- **The topical counts add information, they do not only save RAM:** selected-1% mixed with the full index gives 5.256 for the count tier (−0.35 bit); ensembles of a paged model and the whole-index model give 5.199 (1%) and 5.243 (5%), i.e. −0.29 and −0.25 bit against the whole-index model. One model reading both was started and stopped untrained (see State at stop).
- **TinyStories:** full index (200 M tokens) 3.728 bits/token; selected 1% 4.264 (+0.54), an unpaged 1% 4.713, an unpaged 5% 4.282, an unpaged 20% 3.989. About 5× less RAM at matched bits against an unpaged index, never the "nearly all of the benefit at a few percent" seen on WikiText, and with 20 times more disk traffic per token.

## What was built

| File | What |
|---|---|
| `implementations/paged_kn.py` | Kneser-Ney order 5 over a changing set of position ranges: inserting or deleting one 5-gram occurrence updates every table (counts, continuation counts, context totals, counts-of-counts for the discounts) in O(1). Exact: equals `ngram.KneserNey` on the same tokens (tests; and checked at real scale against a dictionary reference on a 1.06 M-token working set, max difference 0.0). This is what makes the working-set curve cheap to measure: ~0.3 µs per loaded or evicted index token. |
| `implementations/topic_shards.py` | Shards (tf-idf → LSA rank 128 → spherical k-means over the articles of the index portion, oversize clusters bisected), the causal context vector of the previous W tokens, and the working-set selection (stateless, sticky, hold-on-empty). |
| `implementations/paged_index.py`, `paged_index_boost.py` | Successor index stored as one table set per shard; the candidate list of a position is the list of the UNION of the loaded shards (raw counts are additive, so with every shard loaded it equals one table on the whole index: tested). Weighted variant for the topic-boost arm. |
| `implementations/paged_escape_lm.py`, `paged_infer.py` | The two-level head of M17 fed with paged lists; a compiled single-stream decoder with the selection inside the loop (emits the PyTorch model's greedy tokens: tested). |
| `implementations/cache_lm.py` | Unigram + bigram document cache (the "cache variant" baseline). |
| `implementations/overlap_mask.py`, `tests/test_overlap_mask.py`, `results/a1_overlap_masks_wt103_bpe8k.npz` | Taken unchanged from worker a1's branch (`main-io9rgj-a1`, commit 3e139a1) for the outside-overlap numbers. |
| `experiments/n6a…n6m`, `n6t_*`, `n6_run_grid.sh`, `n6_phase2_queue.sh`, `n6_summary.py` | Article map, shards, working-set runs, full baseline, training, coverage, byte counts, tables, decode timing, paging arithmetic, lookup timing, boost scan, TinyStories. |
| `tests/test_paged_kn.py`, `test_paged_index.py`, `test_paged_index_boost.py`, `test_paged_infer.py`, `test_topic_shards.py`, `test_cache_lm.py` | 17 new tests: exactness of the dynamic Kneser-Ney; all-shards = one table; lists of m distinct tokens; **causality** of selection + lookup + network (changing tokens after position t changes nothing at positions ≤ t); **probabilities sum to 1** over the vocabulary; **compiled decoding = PyTorch greedy tokens**. All tests of `tests/` passed at the last full run (151 with a1's; one test added afterwards passes on its own). |

No existing file's default behaviour was changed; nothing under `research/` was touched; no existing results file was modified.

## Decisions where the brief was vague (and why)

1. **Shard = cluster of whole articles** (268 / 1,135 / 4,923 clusters for requested K = 256 / 1,024 / 4,096, and one-article shards, 22,882). Main K = 1,024 (mean shard 95 k tokens).
2. **RAM fraction f** = tokens of the loaded shards / tokens of the index, the backbone included. Bytes are reported separately because they differ (see "RAM in bytes").
3. **The count tier of a working set** = Kneser-Ney order 5 estimated on exactly the n-grams whose last token lies in a loaded shard (as if rebuilt at every change). With all shards loaded this is the reference model; the full-index number is reproduced to the last digit (5.6058216).
4. **Selection**: cosine in the LSA space between the tf-idf vector of the previous W tokens of the stream and the shard centroids; shards taken in rank order while they fit in the token budget. Nothing after the block start is used (tested). Selector state in RAM: idf + projection + centroids = 4.8 MB (not included in the table bytes below; 3% of the 5% working set).
5. **Policy chosen on the VALIDATION split** (test untouched until then), at f = 1% and 5%: W = 1,024 with the window restarting at article headings (a causal signal: the heading line precedes the text), "sticky" (a loaded shard stays while it is inside the ranking's prefix of twice the budget), re-selection every 64 tokens. Variants are reported on test as sensitivity, not as tuning.
6. **Backbone** = a fixed random set of articles inside the budget (the literal reading of "a small global backbone").
7. **Random baselines**: random shards (as specified) AND random articles. Random shards are a weak baseline (a few clusters cover few topics); random articles is the honest "small unpaged index".
8. **Head lists use raw counts at every context length** (the original index ranks the shorter contexts by Kneser-Ney continuation counts, which do not add up across shards). Cost of that change, measured: 5.491 vs 5.477 bits/token for the whole-index model, coverage 76.57% vs 76.49%.
9. **Phase 2 arms**: whole index (one table), fixed random shards (5%, 20%), paged (5%, 20%, and 1% added by me), full softmax. No backbone arm: phase 1 showed the backbone neutral or harmful for both the count tier and the head coverage. A fixed random set is given its best case in RAM and in the timing: one merged table.
10. **TinyStories**: the count tier only (phase 1), index = first 200 M tokens of the clean stream, shards = 1,070 clusters of stories; the window restarts at every story and an empty window keeps the previous set.

## Setup, commands, wall-clock

- `bash experiments/setup_cloud.sh`: 94 tests passed; tokenizer sha256 `64b529b29ca16c69fc7c…`; train stream 134,705,784 tokens (as the reference). Count baseline at index_frac 0.8, order 5: 5.6058216 (the parent's 5.60582).
- TinyStories: the steps of `experiments/setup_tinystories.sh` except the last one (the 200 M-token successor index of 06c, which this task does not use): **"TinyStories CLEAN data identical to the reference"**; clean train stream 386,421,480 tokens; evaluation set 1,888 stories, 359,055 tokens, 247 flagged as near-duplicates.

```
.venv/bin/python experiments/n6a_article_map.py                      # 63 s; streams re-tokenised and found identical; 28,472 train / 60 valid / 60 test articles
.venv/bin/python experiments/n6b_shards.py                           # 11 s
.venv/bin/python experiments/n6d_full_baseline.py                    # 125 s build, ~6 GB: per-position log-probabilities of the full index
bash experiments/n6_run_grid.sh 4 "NAME split=test K=1024 f=0.05 sel=sticky keep=2 W=1024 reset=1" ...   # n6c_working_set.py, 1 thread each
     # selected runs on test: 128 s (0.5%), 256 s (1%), 289 s (2%), 577 s (5%), 854 s (10%), 1,177 s (20%); random sets 1-20 s
.venv/bin/python experiments/n6g_shard_bytes.py                      # 750 s
.venv/bin/python experiments/n6f_head_coverage.py test_K1024 split=test K=1024 fs=0.005,0.01,0.02,0.05,0.1,0.2 bbs=0,0.01 seeds=0,1,2 threads=1   # ~20 min
.venv/bin/python experiments/n6h_phase1_tables.py                    # tables, mixtures, cache
bash experiments/n6_phase2_queue.sh 2 "paged_f05 mode=paged f=0.05 K=1024 W=1024 reset=1 keep=2" "full mode=full" "rand_f20 mode=random f=0.20 K=1024 rseed=0 merge_static=1" ...   # n6e_paged_two_level.py
OMP_NUM_THREADS=2 .venv/bin/python experiments/04e_core_memory.py n6_dense_d128L2 d=128 L=2 tokens=2e7 train_from=0.8 kn=0 sl=0
.venv/bin/python experiments/n6j_phase2_tables.py
.venv/bin/python experiments/n6i_decode_timing.py main runs=full,paged_f01,paged_f05,paged_f20,rand_f05,rand_f20 dense=n6_dense_d128L2   # idle machine; then n6i_timing_table.py
.venv/bin/python experiments/n6l_lookup_timing.py Ks=256,1024 ; .venv/bin/python experiments/n6l_lookup_timing.py Ks=4096 out=n6l_lookup_timing_K4096   # idle machine
.venv/bin/python experiments/n6k_paging_arithmetic.py
.venv/bin/python experiments/n6t_shards.py ; .venv/bin/python experiments/n6d_full_baseline.py ts ; n6c runs with corpus=ts ; .venv/bin/python experiments/n6t_tables.py
```

Training wall-clock (2 threads each, two runs side by side plus background jobs, so slower than the 3-thread reference of 2,237 s; seconds in the list lookup in brackets): whole index 5,101 (348); paged 1% 3,859 (407); paged 5% 5,267 (1,165); paged 20% 6,681 (3,137); random 5% 5,254 (1,043, as 52 shard tables); random 20% 4,802 (326, one merged table); full softmax 2,495.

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
- Per-article spread at 5%: from −0.62 to +0.53 bit (median −0.13). The effect is not uniform. Largest gains: New York State Route 93 (−0.62), Oxaziridine (−0.52), Temnospondyli (−0.50), Typhoon Krosa (−0.43), Constant k filter (−0.43), 2003 Pacific typhoon season (−0.42): members of article series and narrow technical subjects. Largest losses: Operation USA (+0.53), Little Gidding (+0.30), The Portage to San Cristobal of A.H. (+0.29), Military history of Gibraltar during World War II (+0.28): one-off subjects for which 5% of the index is simply less data.
- Equivalent size: selected-1% (5.83) is about what the first 60% of the index gives (w4: 5.925 for the first 50%, 5.606 for all of it), selected-2% is the full index.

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

- Finer shards are better at equal RAM tokens but cost more bytes per token and more tables per lookup (see "RAM in bytes" and the lookup timing).
- The result does not depend on the heading trick: a 256-token sliding window without any knowledge of headings gives −0.115 (at 2.4× the disk traffic).
- **Backbone: neutral or harmful everywhere.** It takes budget from the selected shards and adds nothing they lack (the selected shards already hold general-language statistics). A mixture with a small fixed model instead of a union is no better at equal RAM (selected-5% ⊕ random-1%, weight from validation: 5.462 at 5.9% vs 5.470 at 5%). Not run: the literal "20% with a 10% backbone" (the trend at 2%, 5% and 10% left no reason).
- **Cache variant** (unigram + bigram cache over the previous 1,024 tokens, weights fitted on validation, added to every model): full index 5.606 → 5.213; selected-5% 5.470 → 5.177; selected-1% 5.830 → 5.491; random-shards-5% 7.304 → 6.399; random-1% 8.297 → 7.043. A cache does not make a small unselected index competitive, and with a cache on both sides the selected 5% is still ahead of the full index (by 0.04) while the selected 1% is 0.28 behind.
- **Mixture with the full index** (weight of the selected model fitted on validation: 0.50 for selected-1%, 0.65 for selected-5%): 5.256 and 5.277, i.e. 0.33–0.35 bit below the full index alone (outside the overlap spans: −0.36 / −0.33). This is the classical topic-adaptation gain (the idea file cites Mahajan et al. 1999 from a search snippet; I have not read it and claim nothing new). Consequence for honesty: the plain full index is NOT the best count model one can build from the whole corpus; against the topic-adapted full index (5.26) the paged-only 5% model (5.47) is 0.21 bit worse.

Validation numbers used for the choice of the policy (full index 5.5942): f=1%: W=1,024 with restart 5.829, without restart 6.107, W=256 5.846 (restart) / 5.902, W=4,096 5.880, sticky ×4 5.850, stateless 5.805; f=5%: 5.502 (main), W=512 5.493, W=2,048 5.509, without restart 5.689, stateless 5.486; backbone 1% inside 5%: 5.528, 2.5%: 5.605. (`results/n6h_phase1_tables.md` has every run of both splits.)

### Seen and unseen text

Worker r3's prior-art review asks every index result to be split by whether the text was seen, with the definition of arXiv:2612.08392 (read by r3, not by me): a target is "seen" if it ends a span of 8 tokens that occurs verbatim in the training tokens (here: the whole train split). 11.3% of the test tokens are seen. `results/n6n_seen_unseen.md`:

| model | bits all | seen | unseen | vs reference: all | seen | unseen |
|---|---|---|---|---|---|---|
| count tier, full index (reference) | 5.6058 | 2.1383 | 6.0492 | 0 | 0 | 0 |
| count tier, selected 1% | 5.8298 | 2.3955 | 6.2690 | +0.224 | +0.257 | +0.220 |
| count tier, selected 2% | 5.6143 | 2.0588 | 6.0689 | +0.008 | −0.080 | +0.020 |
| count tier, selected 5% | 5.4699 | 2.0016 | 5.9134 | −0.136 | −0.137 | −0.136 |
| count tier, selected 20% | 5.4497 | 2.0569 | 5.8835 | −0.156 | −0.081 | −0.166 |
| count tier, random articles 5% / 20% | 7.0101 / 6.3801 | 5.7544 / 4.8172 | 7.1706 / 6.5799 | +1.404 / +0.774 | +3.616 / +2.679 | +1.121 / +0.531 |
| two-level, whole index (reference) | 5.4907 | 2.8439 | 5.8287 | 0 | 0 | 0 |
| two-level, paged 1% | 5.5341 | 2.6643 | 5.9005 | +0.043 | −0.180 | +0.072 |
| two-level, paged 5% | 5.3994 | 2.4720 | 5.7732 | −0.091 | −0.372 | −0.056 |
| two-level, paged 20% | 5.4111 | 2.6314 | 5.7661 | −0.080 | −0.213 | −0.063 |
| two-level, fixed random shards 5% / 20% | 6.1860 / 5.8797 | 5.0756 / 4.1563 | 6.3278 / 6.0998 | +0.695 / +0.389 | +2.232 / +1.312 | +0.499 / +0.271 |

For the count tier the gain of the selected 5% is the same on seen and unseen text (−0.14 both): it is not a recall effect. For the trained two-level model the gain on unseen text is 0.056 bit (0.37 on seen text): two thirds of the size of the headline 0.091. A small unselected index loses most on seen text, as it must.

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

From 2% on, the paged list covers the true token MORE often than the full index's list, and its first candidate is right more often (33.6% vs 31.6%). Coarser shards (K=256) lose little: 73.4% (1%), 77.5% (5%, 14 tables), 77.7% (20%, 45 tables).

### RAM in bytes

- Kneser-Ney tables (12 bytes per n-gram, 24 per context, the layout behind every earlier "table bytes"): the whole index as one table is 4.33 GB (40.2 bytes per index token). Stored per shard the tables total 7.46 GB (K=256), **8.56 GB (K=1,024, 79.5 bytes per token, 1.98×)**, 9.78 GB (K=4,096), 11.4 GB (one-article shards, 2.63×): short n-grams are shared by the whole corpus in one table and repeated in every shard.
- A working set of 5% of the tokens is therefore 424 MB of shard tables = 9.9% of the one-table index; merged into one table in RAM it would be 310 MB = 7.2% (measured on the set loaded at the end of the test stream; merging on every load costs CPU, not done here). At 2%: 3.9% as shard tables, 3.2% merged.
- Successor index of the head (14 bytes per row): one table 1,304 MB; shard tables 2,815 MB (2.16×); working sets 28 MB (1%), 141 MB (5%, 10.8% of the one table), 574 MB (20%, 44%).
- A fixed random set stored as one merged table (the fair unpaged small index): 24 MB (1% of the tokens), 102 MB (5%), 340 MB (20%).

## Phase 2 — two-level model reading the paged index (d=128, 2 layers, 0.40 M core parameters, m=64, count prior, 20 M gradient tokens, seed 0)

Index = first 80% of train; gradient windows from the last 20% (26.9 M tokens available); in the paged arms every training position gets the working set a streaming decoder would have at that position of the gradient stream. Evaluation as 04g (windows of 128, stride 64, second half scored): 321,472 test positions, 301,006 outside the overlap spans. Equal vocabulary (8,192), equal gradient tokens, same data split for every row.

| model | index tokens in RAM | index tables in RAM | test bits/token | outside overlap | bits/byte | top-1 | true token in list | exact greedy needs the tail (teacher-forced) |
|---|---|---|---|---|---|---|---|---|
| full softmax, same core, no index | 0 | 0 | 6.5158 | 6.5382 | 1.627 | — | — | — |
| two-level, fixed random shards 5% | 4.93% | 102 MB merged (135 MB as shard tables) | 6.1860 | 6.2050 | 1.545 | 27.2% | 65.4% | 57.9% |
| two-level, fixed random shards 20% | 19.6% | 340 MB merged | 5.8797 | 5.9521 | 1.468 | 30.4% | 71.3% | 48.7% |
| two-level, whole index | 100% | 1,304 MB | 5.4907 | 5.6338 | 1.371 | 34.1% | 76.6% | 37.9% |
| two-level, paged 1% | 0.99% | **28 MB** | 5.5341 | 5.7027 | 1.382 | 34.8% | 75.3% | 39.6% |
| **two-level, paged 5%** | 4.95% | **141 MB** | **5.3994** | 5.5740 | 1.348 | **35.6%** | 77.8% | 36.3% |
| two-level, paged 20% | 19.7% | 574 MB | 5.4111 | 5.5688 | 1.351 | 35.2% | 77.8% | 36.4% |
| count tier alone: full / selected 5% / random shards 5% (same positions) | | | 5.606 / 5.470 / 7.303 | 5.813 / 5.688 / 7.304 | | | | |
| M17 reference (whole index, continuation-count lists, another container) | 100% | 1.49 GB (16 bytes per row) | 5.477 | | 1.367 | 34.2% | 76.5% | 37.9% |

- **Paged 5% beats the whole index by 0.091 bit (0.060 outside the overlap spans) with 9.2× less index RAM, and beats the equal-size unpaged index by 0.79 bit.** Four times more unpaged index (random 20%, 340 MB) is still 0.48 bit worse than the paged 141 MB. Paged 1% (28 MB) is 0.043 bit behind the whole index (0.069 outside overlap) and has higher top-1.
- The paged models gain most inside the overlap spans (2.83 bits/token there against 3.39 for the whole index): text that also exists in train sits in the shards the selector loads. The gain outside those spans is smaller but there (−0.060 at 5%, −0.065 at 20%).
- Leak check (M17) before training, untrained model, bits/token on the first 300 k tokens of the gradient stream / validation / test: paged 1%: 6.73 / 6.83 / 6.86; paged 5%: 6.52 / 6.61 / 6.63; paged 20%: 6.56 / 6.61 / 6.66; whole index: 6.73 / 6.76 / 6.83; random 5%: 8.16 / 8.13 / 8.22; random 20%: 7.51 / 7.47 / 7.48. No leak (a leak looked like 3.0 vs 6.6 in M17).
- The network adds less on top of the paged counts than on top of the full index (0.07 bit over the selected-5% count tier vs 0.12 over the full count tier): part of what the tiny core learned on top of the full index was topical.
- Ensembles (probabilities of two trained models mixed, weight from validation; two cores, so not a fair single model): paged-1% + whole index 5.1986; paged-5% + whole index 5.2425; paged-20% + whole index 5.3390; whole index + full softmax 5.4237; paged-5% + full softmax 5.3321.
- One model reading the whole index with the selected shards' counts multiplied by 20 (weight not tuned for bits: 1/f; on validation these lists have the best first-candidate accuracy, 34.0% against 32.2% for the whole index alone, and 77.8% coverage against 76.5%): NOT TRAINED. The run was stopped at the project wrap-up before its first 500 steps; `results/n6e_boost_f05.json` is partial and holds no trained number.

### Fair-baseline comparison (equal vocabulary, equal training tokens, same-session timing)

Single thread, greedy, 112 new tokens after a 16-token prompt, 200 prompts from the test split, best of 3, whole loop run twice (first / repeat), nothing else running. Cloud CPU child container, not target hardware; the two passes differ by up to 40% for single configurations, so read the ratios, which are to the whole-index model in the unpaged reference engine within the same pass.

| model | index tables in RAM | test bits/token | exact greedy µs/token | tokens/s | time ratio | head-only µs/token | tokens/s | time ratio | tail evaluations per token | head-only continuations identical to exact | shard tables consulted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| whole index, unpaged engine (`tiny_infer.generate_escape`) | 1,304 MB | 5.491 | 239 / 242 | 4,178 / 4,130 | 1.00 | 113 / 125 | 8,836 / 8,003 | 1.00 | 0.453 | 75.0% | 1 |
| whole index, paged engine with 1 table | 1,304 MB | 5.491 | 245 / 280 | 4,080 / 3,566 | 1.02 / 1.16 | 121 / 169 | 8,265 / 5,904 | 1.07 / 1.36 | 0.453 | 75.0% | 1 |
| paged 1% | 28 MB | 5.534 | 233 / 267 | 4,294 / 3,739 | 0.97 / 1.10 | 141 / 176 | 7,069 / 5,694 | 1.25 / 1.41 | 0.324 | 98.5% | 12.4 |
| paged 5% | 141 MB | 5.399 | 279 / 297 | 3,587 / 3,370 | 1.16 / 1.23 | 205 / 239 | 4,887 / 4,175 | 1.81 / 1.92 | 0.321 | 98.5% | 50.9 |
| paged 20% | 574 MB | 5.411 | 459 / 533 | 2,176 / 1,874 | 1.92 / 2.20 | 383 / 389 | 2,612 / 2,571 | 3.38 / 3.11 | 0.496 | 95.0% | 193.6 |
| fixed random shards 5%, one merged table | 102 MB | 6.186 | 279 / 317 | 3,582 / 3,158 | 1.17 / 1.31 | 132 / 153 | 7,570 / 6,541 | 1.17 / 1.22 | 0.551 | 35.5% | 1 |
| fixed random shards 20%, one merged table | 340 MB | 5.880 | 283 / 253 | 3,530 / 3,953 | 1.18 / 1.04 | 140 / 160 | 7,165 / 6,265 | 1.23 / 1.28 | 0.494 | 47.0% | 1 |
| full softmax, same core, no index | 0 | 6.516 | 308 / 348 | 3,249 / 2,872 | 1.29 / 1.44 | | | | | | |

- Checks inside the timing run: exact greedy and always-tail decoding emit identical tokens for every model; the paged engine with one table emits the same tokens as the unpaged reference engine on all 200 prompts.
- **What paging costs in speed.** The lookup alone, µs per candidate list (8,192 teacher-forced positions, same session, first / repeat): one pre-sorted table (the unpaged format) 4.0 / 3.4; one table through the merging code 25.1 / 26.7; paged 1% 32.6 / 33.0; paged 5% 94.1 / 96.6; paged 20% 287 / 282. Two separate costs: (a) the merging lookup must read every successor of a context (979 table rows per list for one table) where the pre-sorted table stops after 64: +20 µs even for one table; (b) one binary search and one partial list per loaded shard: about +1.4 µs per additional shard table at 5% and 20%.
- In exact greedy decoding part of that is paid back: the paged 1% and 5% models need the tail on 32% of generated tokens, the whole-index model on 45%. Net: the paged 5% model is 16–23% slower than the whole-index model in exact greedy decoding and 81–92% slower head-only; the paged 1% model is within ±10% exact and 25–41% slower head-only.
- Head-only decoding of the paged 1% and 5% models reproduces their exact greedy continuation on 98.5% of the prompts (75% for the whole-index model): for them head-only is nearly exact, and at 4,887 / 4,175 tok/s (5%) it is as fast as the whole-index model's exact decoding (4,178 / 4,130).
- The speed in this container is lower than M17's (5,089 exact, 11,308 head-only tok/s for the continuation-count model in another container); only the same-session ratios mean anything.

Lookup cost by shard size (`results/n6i_decode_timing_main.md`, `n6l_lookup_timing*.json`; µs per list, first / repeat, separate sessions each with its own unpaged reference of 3.3–4.1 µs):

| shards | f = 2%: tables, µs | f = 5%: tables, µs | f = 20%: tables, µs | count tier at 5%, bits (vs full) | head coverage at 5% |
|---|---|---|---|---|---|
| 268 (K=256) | 5.4, 25.8 / 28.8 | 10.7, 41.7 / 42.3 | 40.8, 98.6 / 107 | 5.507 (−0.099) | 77.5% |
| 1,135 (K=1,024) | 22.1, 44.9 / 60.7 | 50.9, 84.1 / 89.4 | 192, 265 / 273 | 5.470 (−0.136) | 77.8% |
| 4,923 (K=4,096) | 79.4, 86.6 / 97.8 | 192, 216 / 217 | 779, 764 / 710 | 5.451 (−0.155) | not run |

Coarse shards are the better engineering point: 268 shards halve the lookup cost at 5% for 0.04 bit of the count tier and 0.3 point of coverage. I did not train a model on them.

## Paging arithmetic for the laptop — ESTIMATE

Measured: which shards the policy loads and when (test split). Arithmetic: M0's 1.33 GB/s sequential SSD read and 116 µs per random read at queue depth 1; one sequential read per shard. Nothing was read from a disk and nothing was run on the laptop. Full table: `results/n6k_paging_arithmetic.md`.

| working set (policy) | bits vs full index (count tier) | RAM held, successor tables / Kneser-Ney tables | shard size, read time | index tokens read per text token (first 576 tokens of an article / later) | bytes read per text token (successor / KN) | text tokens between shard loads | tokens/s ceiling, successor / KN tables | cold start (read a whole working set) |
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

## TinyStories (count tier, the unfriendly case)

Index = first 200 M tokens of the clean train stream (923,305 stories, 1,070 shards of ~187 k tokens); evaluation stream of the clean set: 359,050 scored tokens, 1,888 stories, 247 of them flagged as near-duplicates of a train story. Full index: **3.7279 bits/token on all evaluation tokens, 3.8365 on the strict subset** (unflagged stories). Selection: W = 1,024 with restart at every story, an empty window keeps the previous set, sticky, every 64 tokens. Rows on a prefix of the stream are compared with the full index on the same tokens.

| RAM (tokens) | selected shards | vs full, all / strict | unpaged prefix of the index (random stories) | vs full, all / strict | random shards | index tokens read per text token |
|---|---|---|---|---|---|---|
| 0.2% | 4.855 | +1.127 / +1.145 | 5.345 | +1.617 / +1.603 | 5.932 | 3,395 |
| 1% | 4.264 | +0.536 / +0.547 | 4.713 | +0.986 / +0.986 | 5.012, 5.049 | 13,688 |
| 1%, re-selected every 16 tokens (first 100 k tokens; the main policy scores 4.127 on them, the prefix 4.618, the full index 3.591) | 3.944 | +0.353 / +0.376 | | | | 20,044 |
| 1%, no restart at stories, W=256 (first 100 k tokens) | 4.437 | +0.846 / +0.859 | | | | 8,769 |
| 5% (first 60 k tokens; the prefix scores 3.888 on them, the full index 3.303) | 3.406 | +0.103 / +0.118 | | | | 45,328 |
| 5% (all tokens) | not finished (stopped at the wrap-up) | | 4.282 | +0.555 / +0.560 | 4.403 | |
| 20% | not run | | 3.989 | +0.262 / +0.263 | | |

- Selection helps here too, but less: selected-1% equals an unpaged 5% (5× less RAM at matched bits); selected-0.2% is between an unpaged 0.2% and 1%. At 5% the selected set is 0.10 bit from the full index where an unpaged 5% is 0.58 away on the same tokens.
- "Nearly all of the benefit at a few percent" does not hold: at 1% the selected set is 0.54 bit from the full index (WikiText: +0.22), and nothing here beats the full index.
- The first 64 tokens of every ~190-token story are scored with the previous story's shards; re-selecting every 16 tokens buys 0.18 bit at 1%.
- Disk traffic is 20× that of WikiText per text token (13,688 index tokens per text token at 1%): the working set turns over with every story.
- Conclusions are the same on the strict subset (differences within 0.02 bit).
- Cross-check of the full-index number: under the convention of the clean reference table (first token of each story and separators not charged, bits per byte of story text) my full index scores 0.8863 on all stories and 0.9123 on the 1,641 strict ones; worker p0's table has 0.886 / 0.912.

## Caveats — all of them

1. **WikiText-103 is the friendly case**: curated Wikipedia articles, many of them members of a series of similar articles. Per-article differences at 5% range from −0.62 to +0.53 bit. TinyStories gives a 5× RAM saving at matched bits against an unpaged index, not 25×, and never reaches the full index at a few percent.
2. **One seed** per trained model and one k-means seed for the shards. The paged-vs-whole-index gap (0.09 bit) is 20 seed standard deviations of this model family (M18a), but I did not re-measure that spread for the paged models.
3. **RAM is counted in tokens and in table bytes of two concrete layouts.** A leaner layout changes absolute bytes, probably not the ratios. On disk the sharded index is 2.0–2.6× the one-table index. The selector's 4.8 MB are not in the table bytes.
4. **No disk was involved.** All shards sat in RAM and "loaded" means "consulted". The I/O numbers are arithmetic on measured traffic with the laptop's constants; the effect of latency was measured only as "the set arrives one or two blocks late".
5. **The paged lookup is slower** (table above). I built neither a merge-on-load structure nor a threshold merge over per-shard pre-sorted lists; either might change the lookup cost. Reading whole successor lists is intrinsic to adding counts across shards.
6. **The decode timing covers lookup and selection, not shard loading, and is a cloud CPU measurement** with pass-to-pass variation of 10–40%; nothing was timed on the laptop.
7. The heading restart uses a WikiText formatting convention; without it a 256-token window gives 0.02 bit less at 2.4× the traffic.
8. Head lists use raw counts instead of continuation counts for the shorter contexts (0.014 bit worse at 100%).
9. **"Better than the full index" means better than the UNADAPTED full index.** The whole corpus used with topic adaptation reaches 5.26 (count tier, mixture) and ~5.2 (two-level, ensemble); the paged-only models are 0.2 bit behind that.
10. The paged models gain disproportionately on test text that also exists verbatim in train (6.4% of test tokens); outside those spans the gain at 5% shrinks from 0.091 to 0.060 bit.
11. The models are tiny (0.40 M-parameter core, 1.35–1.38 bits/byte); M18(c) showed the index matters less as the core grows, so the RAM question may matter less too. Not tested here.
12. Training ran at 2 threads beside other jobs; training seconds are not comparable with earlier runs.
13. The evaluation stream is one concatenation of articles; the selector is causal on that stream (it sees the previous article's tail at an article start unless the heading restart is on).
14. Prior art (worker r3's review, `results/prior_art_round3.md` section A5, papers read by r3 and not by me): Seymore & Rosenfeld 1997 and Florian & Yarowsky 1999 (topic selection from the history), Moore & Lewis 2010 (a selected 7% of the data beats the whole corpus, random subsets lose), plus the snippets of the idea file. r3's verdict: "published in parts"; "a selected 5% beats the full index is classical topic adaptation, not a discovery". I agree and claim nothing new. What this task adds is a measurement: the working-set curve of this project's index under causal periodic re-selection, in tokens, bytes, lookups and disk traffic.

## What I ran into

- **Three out-of-memory kills** (kernel log; the cgroup kills near 13.6 GB of process memory, below the nominal 15 GB): (1) the first whole-index training run, killed while I started 3.8 GB random-set runs beside a 4-job grid; (2, 3) the first paged training runs during the step-0 evaluation at 6.8 GB. Fixes: evaluation in batches of 32 windows instead of 128, selection arrays trimmed to the used columns, heavy jobs scheduled one at a time; (4) the boost scan, killed at 8.7 GB while a training run held 4.9 GB: the whole-index table is now built separately from the shard tables. Every killed run was restarted from scratch; no partial result is reported.
- The fixed random 20% run was first started with 211 separate shard tables (1.4 s of lookup per training step); I stopped it and restarted it with the set stored as one merged table. The merged run reproduces the first step of the stopped one to the last digit (7.556963770262243 bits), as the all-shards = one-table test promises.
- A wait loop that matched its own command line (`pgrep -f`) would have waited forever; replaced by a PID wait before it cost anything.
- Wall-clock figures come from `time.time()`/`perf_counter()` inside the scripts.
- Suspicious and checked: the first selected-1% number looked too good (5.62 against 8.11 for random on the first 20 k validation tokens). I verified the engine against a dictionary Kneser-Ney on exactly that working set (difference 0.0), looked at what was loaded (a Michigan highway article pulls in the shards of the other Michigan highway articles) and report all numbers also outside the verbatim overlap spans.
- Suspicious and not resolved: the paged 20% model needs the tail more often in free-running decoding (49.6% of tokens) than the paged 5% model (32.1%) although their teacher-forced rates are equal (36.4% / 36.3%).

## What the result means for the project's goal

The goal is large, honestly measured gains at matched quality on a laptop. This task delivers one such gain on a narrow metric and closes one hope:

- **RAM of the index at matched or better bits: about 10× on WikiText-103** for the two-level model (1,304 MB → 141 MB, 0.09 bit better; 47× at 0.04 bit worse), about 25× for the count tier at matched bits. Against an unpaged index of the same size the paged one is 0.8 bit better. On TinyStories the saving is about 5× against an unpaged index and the full index stays out of reach at a few percent. These are counts and probabilities, valid on any hardware; the RAM they would occupy on the laptop is arithmetic, not a measurement.
- **Speed: none, a small loss.** 0.8–1.0× the tokens/s of the whole-index model in exact greedy decoding at 1–5%, 0.5–0.8× head-only, in a cloud container. The project's speed claims are untouched by this result except that the "0.8–1.8 GB index" caveat can be replaced by "about 0.15 GB of working set plus 2.8 GB on disk, at about 20% lower exact-greedy decoding speed" for WikiText-like text, if the laptop confirms the lookup cost.
- **Objective O3 (a terabyte-scale index) is not rescued.** Paging bounds RAM but the disk traffic per token is proportional to the working set; at the measured turnover a 1 TB index gives ~140 tok/s. A terabyte index at 10,000 tok/s needs either topics that last hundreds of thousands of tokens or a working set that is a far smaller fraction than 2%.
- **A by-product worth more than the RAM saving for model quality:** topic-conditional counts are better counts. Mixed with the full index they lower the count tier by 0.35 bit and (as an ensemble) the two-level model by 0.25–0.29 bit, at the price of consulting 12–51 extra shard tables per token. Whether this survives for a larger core is the open question; M18(c) suggests the index's contribution shrinks as the core grows.

What I would do next, in order: (1) time the paged lookup on the laptop and with 268 shards; (2) a threshold merge over per-shard pre-sorted lists to remove the 20 µs floor; (3) the boosted whole-index arm on a d=256 core, to see whether the topical gain shrinks with core size like the index's own gain.
