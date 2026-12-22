# Worker q6 — learning by writing to memory instead of by gradient steps (IN PROGRESS)

Branch `main-io9rgj-q6`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.
Setup line: `TinyStories data identical to the reference`.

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
The per-subset bits/byte of my two base models (two-level and same-core full softmax) will be added below as soon as
both are trained (`python experiments/q6_eval_overlap.py score`).

(The rest of these notes is written as the runs finish.)
