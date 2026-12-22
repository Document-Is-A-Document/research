# Worker n6 notes — topic-paged index: how small a working set of the index gives nearly all of its benefit

Branch `main-io9rgj-n6`. INTERIM VERSION (phase 1 on WikiText-103 complete; phase 2 training, decode timing and TinyStories still running: those sections are marked PENDING).
Every timing is **cloud CPU child container (4 vCPU, ~15 GB, no GPU), not target hardware**. Bits, coverage and token counts are hardware-independent.

## Phase 1 result in four lines (WikiText-103 test, count tier = Kneser-Ney order 5, index = first 80% of train = 107.8 M tokens)

- Full index: **5.606** bits/token. A working set of topic shards selected causally from the preceding text and holding **2% of the index tokens scores 5.614 (+0.008)**; **5% scores 5.470 (−0.136, better than the full index)**; 10% 5.438; 20% 5.450; 1% 5.830 (+0.224); 0.5% 6.140.
- Equal-size unselected sets are far worse: random shards 7.28–7.40 at 5% and 6.42–6.62 at 20%; random articles (the fair "small unpaged index") 6.92–7.01 at 5% and 6.24–6.38 at 20%.
- **Falsifier of N6 ("selected-5% more than 0.2 bit worse than full, or no better than random-20%"): NOT triggered.** Selected-5% is 0.136 bit better than full (95% interval over test articles −0.21 … −0.07) and 0.77–1.15 bit better than random-20%.
- The same holds on the test tokens outside the verbatim train/test overlap spans (−0.125 at 5%, +0.030 at 2%).

(Details, bytes instead of tokens, caveats and the remaining phases follow in the final version of this file.)
