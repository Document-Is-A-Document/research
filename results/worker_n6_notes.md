# Worker n6 notes — topic-paged index: how small a working set of the index gives nearly all of its benefit

Branch `main-io9rgj-n6`. INTERIM VERSION, 2026-12-22 05:50 UTC. Phase 1 on WikiText-103 is complete; phase 2 has its first run; the other training runs, the same-session decode timing, the paging arithmetic and TinyStories are running or queued (marked PENDING). The final version replaces this file.
Every timing is **cloud CPU child container (4 vCPU, ~15 GB, no GPU), not target hardware**. Bits, coverage and token counts are hardware-independent.

## Results so far (WikiText-103, 8k BPE, index = first 80% of train = 107.8 M tokens, test = 321,514 scored positions)

Count tier (Kneser-Ney order 5 estimated exactly on the n-grams of the shards "in RAM"; shards = 1,135 k-means clusters of articles; the loaded set is re-selected every 64 tokens from the previous 1,024 tokens only):

| index tokens in RAM | selected shards, bits/token | vs full index (5.606) | outside the train/test overlap spans, vs full | random shards (3 draws) | random articles (3 draws) | table bytes in RAM vs the one-table index |
|---|---|---|---|---|---|---|
| 0.5% | 6.140 | +0.534 | +0.538 | | | 1.0% |
| 1% | 5.830 | +0.224 | +0.231 | 8.30–8.72 | 7.82–7.88 | 1.9% |
| 2% | 5.614 | +0.008 | +0.030 | 7.90–7.95 | 7.35–7.47 | 3.9% |
| 5% | 5.470 | −0.136 | −0.125 | 7.28–7.40 | 6.92–7.01 | 9.9% |
| 10% | 5.438 | −0.167 | −0.164 | 6.83–6.92 | 6.61–6.71 | 19.9% |
| 20% | 5.450 | −0.156 | −0.157 | 6.42–6.62 | 6.24–6.38 | 40.2% |

- **Falsifier of N6** ("selected-5% more than 0.2 bit worse than full, or no better than random-20%"): **not triggered.** Selected-5% is 0.136 bit better than the full index (95% interval from resampling test articles: −0.21 … −0.07; better on 43 of 60 articles) and 0.77–1.15 bit better than random-20%.
- Bytes: per-shard tables do not share n-grams, so 5% of the tokens is 9.9% of the bytes of the single-table index (and the on-disk total doubles). In bytes the saving at matched bits is about 25× (2% of tokens), about 10× at the 5% point that beats the full index.
- Head coverage (true token inside the 64-candidate list): full index 76.6%; selected shards 75.3% (1%), 76.8% (2%), 77.8% (5%), 77.8% (20%); random shards 56–59% (1%), 65–66% (5%), 70–71% (20%).
- A small global backbone (random articles inside the budget) is neutral or harmful at every size tried.
- A document cache on top of every model does not change the picture: full + cache 5.213, selected-5% + cache 5.177, random-5% + cache 6.399.
- Mixing the selected-1% model with the full index (weight fitted on validation) gives 5.256, 0.35 bit below the full index alone: the topic-conditional counts add information, they do not only save RAM.

Phase 2, first run (two-level short-list model, d=128, 2 layers, m=64, 20 M gradient tokens, trained with the paging in the loop): **paged working set of 5% of the index tokens (141 MB of tables): 5.399 bits/token, top-1 35.6%**; the published reference of this project with the whole index in RAM (1.49 GB) is 5.477 and 34.2% (M17). The whole-index, random-shard, 20% and 1% arms and the full-softmax baseline of this pipeline are PENDING.

PENDING: remaining phase-2 arms; same-session decode timing (the paged lookup reads ~50 shard tables per token instead of 1 and is expected to cost tens of microseconds per token); paging arithmetic for the laptop; TinyStories (first numbers: random stories 4.71 bits/token at 1% and 4.28 at 5% of a 200 M-token index).

Files so far: `implementations/paged_kn.py` (exact dynamic Kneser-Ney under shard insert/delete), `topic_shards.py`, `paged_index.py`, `paged_escape_lm.py`, `paged_infer.py`, `cache_lm.py`; `experiments/n6a…n6k`, `n6t_*`; tests `tests/test_paged_kn.py`, `test_paged_index.py`, `test_paged_infer.py`, `test_topic_shards.py`, `test_cache_lm.py`; results `results/n6*.json`, tables `results/n6h_phase1_tables.md`.
