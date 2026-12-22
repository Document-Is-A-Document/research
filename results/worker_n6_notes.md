# Worker n6 notes — topic-paged index: how small a working set of the index gives nearly all of its benefit

Branch `main-io9rgj-n6`. INTERIM VERSION, 2026-12-22 07:20 UTC: phase 1 (WikiText-103) is complete; phase 2 has three of its arms; decode timing, the remaining arms and the TinyStories comparison with the full index are running (marked PENDING). The final version replaces this file.
Every timing is **cloud CPU child container (4 vCPU, ~15 GB, no GPU), not target hardware**. Bits, coverage and token counts are hardware-independent. One seed per trained model.

## Answer so far

- **Count tier (Kneser-Ney order 5), WikiText-103 test.** Full index (107.8 M tokens): 5.606 bits/token. Topic shards selected causally from the preceding 1,024 tokens, re-selected every 64 tokens: **2% of the index tokens: 5.614 (+0.008); 5%: 5.470 (−0.136); 10%: 5.438; 20%: 5.450**; 1%: 5.830; 0.5%: 6.140. Random shards of equal size: 7.28–7.40 (5%), 6.42–6.62 (20%); random articles: 6.92–7.01 (5%), 6.24–6.38 (20%).
- **Falsifier of N6** ("selected-5% more than 0.2 bit worse than full, or no better than random-20%"): **not triggered** (selected-5% is 0.136 bit better than full, interval over test articles −0.21 … −0.07, and 0.77–1.15 bit better than random-20%). The same on the test tokens outside the verbatim train/test overlap spans (−0.125).
- **In bytes** the gain is about half of what the token fractions suggest: per-shard tables do not share n-grams, so 5% of the tokens is 9.9% of the bytes of the one-table index (and the shard files on disk total 2.0× the one-table index). RAM at matched bits: about 25× less (2% of tokens = 3.9% of bytes); about 10× less at the 5% point that is better than the full index.
- **Two-level model trained with the paging in the loop** (d=128, 2 layers, m=64, 20 M gradient tokens): whole index in RAM (1,304 MB of tables) 5.491 bits/token, top-1 34.1%; **paged working set of 5% (141 MB) 5.399, top-1 35.6%**; fixed random shards of 5% (135 MB) 6.186, top-1 27.2%. 20%, 1% and the full-softmax baseline: PENDING.
- **Not a speed result.** The paged lookup consults ~51 shard tables per token instead of 1 (decode timing PENDING), and the working set must be read from disk: 54 kB per text token at 5% for this 2.8 GB index, i.e. an I/O ceiling of about 23,000 tokens/s on the laptop SSD [ESTIMATE]; the traffic grows in proportion to the index, so a 1 TB index with a 2% working set would be limited to about 140 tokens/s [ESTIMATE].
- **The topical counts add information, they do not only save RAM:** selected-1% mixed with the full index (weight from validation) gives 5.256 for the count tier (−0.35 bit); an ensemble of the paged-5% and whole-index two-level models gives 5.243 (−0.25).
- TinyStories (the unfriendly case): selected 1% of a 200 M-token index scores 4.26 bits/token, an unpaged 1% 4.71 and an unpaged 5% 4.28: about 5× less RAM at matched bits, far from the full index (comparison PENDING).

(Design as built, exact commands, all tables, caveats and the reading for the project's goal are in the final version.)
