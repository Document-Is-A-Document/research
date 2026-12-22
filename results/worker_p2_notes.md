# Worker p2 — EXP-06j: best output head for the tiny two-level model on TinyStories (IN PROGRESS)

Branch `main-io9rgj-p2`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.
Setup: "TinyStories data identical to the reference" (raw files; set up before the contamination notice).

**Data contamination (parent notice, verified in experiments/tasks/COMMON.md on main-io9rgj):** 602 of the 1,891 evaluation
stories are verbatim in the train file and therefore in the index. I use the sanctioned re-scoring route: every run is scored on
the CLEAN stories (dup = 0; headline), the STRICT ones, and all stories (contaminated, for the record) from the same checkpoint.
Remaining flaw: 11% of gradient-slice stories also occur in the index slice (works against index models; same for every run here).

Phase 1 (finished 06:37 UTC; 40M gradient tokens each, 1 thread each, four side by side, ~12,100-12,350 s):

| run | clean bits/byte | strict | all (contaminated) | clean bits/token | top-1 | true token in head | tail rate |
|---|---|---|---|---|---|---|---|
| A reference (m=64, T=128, raw-share prior) | 0.7248 | 0.7424 | 0.7010 (w7: 0.701) | 3.0389 | 50.51% | 92.19% | 9.54% |
| B Kneser-Ney prior | 0.7230 | 0.7405 | 0.7019 | 3.0312 | 50.59% | 92.19% | 9.30% |
| C cache c=16 + features + recent source | 0.7168 | 0.7343 | 0.6955 | 3.0056 | 50.98% | 92.74% | 8.71% |
| E m=128 | 0.7228 | 0.7405 | 0.6962 | 3.0305 | 50.59% | 95.01% | 5.35% |

Phase 2 running since 06:42 UTC: T=256 (bs=32) without / with cache, reference seed 1, combination KN + cache + m=128 at T=128.
The container was restarted once at ~03:06 UTC (phase 1 lost 35 minutes and was restarted from scratch; 06j now resumes).
Full notes follow when the runs finish.
