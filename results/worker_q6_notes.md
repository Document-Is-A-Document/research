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

(The rest of these notes is written as the runs finish.)
