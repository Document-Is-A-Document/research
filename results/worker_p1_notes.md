# Worker p1 — ceiling of the two-level tiny model on TinyStories with much longer training (IN PROGRESS)

Branch `main-io9rgj-p1`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**. One seed per model.
Setup line: `TinyStories data identical to the reference` (index over 200M tokens rebuilt: 0.812 GB, peak RSS 8.86 GB).

Status at 04:30 UTC 2026-12-22: run (a) d=128 L=2 80M tokens finished and timed; run (b) 240M tokens training; (c) L=1 80M and (d) d=192 80M queued in `experiments/06_run_p1.sh`.

## Run (a): d=128 L=2 m=64 prior=1 seed=0, 80M gradient tokens (index train[:2e8], gradient train[2e8:458,320,100])

| | bits/byte tokens 2.. (w7 table convention) | content | incl. end of story | top-1 | tail rate (teacher-forced) |
|---|---|---|---|---|---|
| final, 80M tokens | **0.6723** | 0.6743 | 0.6757 | 52.47% | 9.1% |

Intermediate points of the same run (cosine learning rate over the whole 80M budget, so NOT what shorter runs would give):
10M 0.7805, 20M 0.7407, 30M 0.7199, 40M 0.7046, 50M 0.6912, 60M 0.6820, 70M 0.6752, 80M 0.6723.

End points of separate runs: 20M 0.735 (w7), 40M 0.701 (w7), 80M 0.672 (this run): gain per doubling 0.034 then 0.029.
Published TinyStories-3M: 0.627, so this model is 0.045 bits/byte short of it at 80M tokens.

Decoding, 1 thread, idle machine, two processes x (50 and 200 prompts), best of 3 each: exact greedy 45.9–49.4k bytes/s (reference engine),
86.6–92.9k bytes/s (fast engine, token-identical to the reference engine in every run). Full tables follow when all runs are done
(`experiments/06j_p1_summary.py` -> `results/exp06_p1_summary.json`).
