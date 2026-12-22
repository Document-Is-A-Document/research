# Worker p3 — index size and order on TinyStories (INTERIM, runs in progress)

Branch `main-io9rgj-p3`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.
Setup: `bash experiments/setup_tinystories.sh` printed "TinyStories data identical to the reference".

## Finding that changes how every TinyStories number must be read

**602 of the 1,891 evaluation stories (30.1% of the charged evaluation tokens) occur verbatim in the train stream**
(`experiments/08c_p3_stream_check.py`, `results/p3_stream_check.json`): 0 in the first 3e7 tokens, 350 in the first 1e8,
502 in the first 2e8 (the index of worker w7's runs), 602 in the first 4e8, none in the last 5e7 (my gradient slice).
This is a property of the published dataset (validation file vs train file), not of our split. Every result below is
therefore given for all stories and for the 1,289 "clean" stories that occur nowhere in the train stream.

## Lean index builder (done)

`implementations/lean_index.py`, tests `tests/test_lean_index.py` (identical arrays to the existing builders on random
streams; at 2e8 TinyStories tokens identical to the existing builder's cached arrays).

| tokens | builder | order | threads | build s | peak RSS GB | index GB |
|---|---|---|---|---|---|---|
| 2e8 | existing `escape_lm.build_index` | 4 | 1 | 86 | 8.86 | 0.812 |
| 2e8 | lean | 4 | 4 / 1 | 56.5 / 93.5 | 3.19 / 3.10 | 0.812 |
| 4e8 | lean | 4 | 4 / 1 | 105.8 / 185.6 | 4.94 / 4.75 | 1.224 |
| 2e8 | lean | 5 | 4 | 118.7 | 5.64 | 1.910 |
| 4e8 | lean | 5 | 4 | 225.4 | 9.06 | 3.006 |

## Two-level runs finished so far (d=128 L=2 m=64 prior=1 seed=0, 20M gradient tokens from the last 5e7 tokens)

| index tokens | bits/byte, all stories | clean stories |
|---|---|---|
| 2e8 | 0.733 | (per-story split pending) |
| 4e8 | 0.731 | 0.758 |

Remaining runs, tables, fits and the reading follow in the final version of this file.
