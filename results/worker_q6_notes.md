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

(The rest of these notes is written as the runs finish. Interim tables below are generated by `experiments/q6_table.py`
from the results files; conditions: a base, b text written to the index (no gradient step), c index replaced by the new
text, d gradient fine-tuning with the index untouched, e written + fine-tuned. Each cell: bits/byte on the domain's
evaluation set, in brackets bits/byte on the ORIGINAL TinyStories evaluation set after the change (forgetting; 0.701 before).)

## Interim tables (10:08 UTC; runs still in progress)

### D1 TinyStoriesV2-GPT4 (same genre, GPT-4 only)

Base two-level model (a): **0.674** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 93.2%.
Base full-softmax model, same core: **0.706** on this domain, 0.780 on the original set.

Fine-tuning budgets (gradient tokens): 1e5 added -> 1e5 (1 epoch) / 1e6 (10 epochs); 1e6 -> 1e6 / 4e6; 1e7 -> 1e7 (1 epoch). e: 1e5, 1e6, 1e6 gradient tokens on the last 20% of the text.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (small / large budget) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 0.673 (0.701) | 0.892 (1.117) | - | - | - | - | - / - | - | - |
| 1e6 | 0.672 (0.701) | 0.760 (0.998) | - | - | - | - | - / - | - | - |
| 1e7 | 0.663 (0.701) | 0.678 (0.912) | - | - | - | - | - / - | - | - |
| 5e7 | 0.646 (0.702) | 0.646 (0.871) | - | - | - | - | - / - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.9 | 0.1 | - / - | - / - | - | - |
| 1e6 | 2.9 | 0.6 | - / - | - / - | - | - |
| 1e7 | 8.7 | 5.0 | - / - | - / - | - | - |
| 5e7 | 20.1 | 23.6 | - / - | - / - | - | - |

### D2 WikiText-103 (far out of domain)

Base two-level model (a): **3.468** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 48.1%.
Base full-softmax model, same core: **3.944** on this domain, 0.780 on the original set.

Fine-tuning budgets (gradient tokens): 1e5 added -> 1e5 (1 epoch) / 1e6 (10 epochs); 1e6 -> 1e6 / 4e6; 1e7 -> 1e7 (1 epoch). e: 1e5, 1e6, 1e6 gradient tokens on the last 20% of the text.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (small / large budget) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 2.922 (0.701) | 2.851 (1.555) | 2.731 (1.677) | 2.567 (1.924) | 3.512 (2.948) | 2.722 (2.395) | 2.635 (1.679) / 2.723 (1.929) | 2.565 (0.769) | 2.883 (0.725) |
| 1e6 | 2.529 (0.701) | 2.390 (1.504) | 2.173 (1.475) | 1.990 (1.738) | 2.164 (2.050) | 1.993 (2.299) | 2.187 (1.489) / 2.090 (1.763) | 2.085 (0.888) | 2.511 (0.713) |
| 1e7 | 2.199 (0.702) | 2.125 (1.452) | - | 1.768 (1.796) | - | 1.742 (2.303) | - / 1.817 (1.860) | 1.839 (0.876) | 2.175 (0.710) |
| 5e7 | 2.032 (0.704) | 1.996 (1.416) | - | - | - | - | - / - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.5 | 0.1 | 39 / 914 | 75 / 248 | 30 | 32 |
| 1e6 | 2.5 | 0.8 | 329 / 1282 | 258 / 999 | 347 | 34 |
| 1e7 | 13.0 | 8.7 | - / 3415 | - / 2613 | 326 | 29 |
| 5e7 | 40.4 | 42.2 | - / - | - / - | - | - |

Count-tail ("memory-ready") model, same core: base **3.695** on this domain, 0.755 on the original set.

| added tokens | b' write (index + tail) | c' replace (index + tail) | write CPU-s incl. tail |
|---|---|---|---|
| 1e5 | 3.002 (0.755) | 2.667 (2.720) | 1.8 |
| 1e6 | 2.508 (0.755) | 2.185 (2.632) | 4.3 |
| 1e7 | 2.081 (0.757) | 1.911 (2.533) | 15.4 |

### D3 TinyStories with invented character names

Base two-level model (a): **1.076** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 83.8%.
Base full-softmax model, same core: **1.078** on this domain, 0.780 on the original set.

Fine-tuning budgets (gradient tokens): 1e5 added -> 1e5 (1 epoch) / 1e6 (10 epochs); 1e6 -> 1e6 / 4e6; 1e7 -> 1e7 (1 epoch). e: 1e5, 1e6, 1e6 gradient tokens on the last 20% of the text.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (small / large budget) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 0.854 (0.701) | 1.178 (1.101) | 0.934 (0.782) | 0.924 (0.898) | 0.958 (0.831) | 0.944 (0.916) | 0.862 (0.783) / 0.925 (0.899) | 0.839 (0.711) | 0.853 (0.704) |
| 1e6 | 0.799 (0.701) | 0.981 (0.946) | 0.774 (0.778) | 0.760 (0.828) | 0.840 (0.832) | 0.816 (0.869) | 0.763 (0.780) / 0.764 (0.831) | 0.757 (0.719) | 0.797 (0.701) |
| 1e7 | 0.779 (0.701) | 0.874 (0.846) | - | 0.709 (0.828) | - | 0.778 (0.898) | - / 0.718 (0.834) | 0.737 (0.717) | 0.774 (0.702) |
| 5e7 | 0.772 (0.701) | 0.829 (0.805) | - | - | - | - | - / - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.7 | 0.1 | 34 / 341 | 26 / 263 | 33 | 37 |
| 1e6 | 3.2 | 0.7 | 340 / 1326 | 270 / 1065 | 321 | 31 |
| 1e7 | 12.3 | 6.5 | - / 3248 | - / 2545 | 318 | 31 |
| 5e7 | 28.7 | 31.4 | - / - | - / - | - | - |

Bits per occurrence of a character name (sum over the name's tokens); original names on the original evaluation set for reference:

| added tokens | a base | b write | c replace | d two-level FT large | d full FT large | e write + FT | familiar names, base model, original set |
|---|---|---|---|---|---|---|---|
| 1e5 | 57.2 | 23.5 | 17.2 | 14.0 | 13.5 | 20.5 | 2.9 |
| 1e6 | 57.2 | 15.6 | 11.1 | 5.2 | 5.7 | 8.9 | 2.9 |
| 1e7 | 57.2 | 12.7 | 10.1 | 3.6 | 4.1 | 7.1 | 2.9 |
| 5e7 | 57.2 | 11.2 | 9.8 | - | - | - | 2.9 |

### Writing against fine-tuning: gain and cost

Gain = bits/byte below the unchanged base two-level model (a) on the domain's evaluation set. Fine-tuning = the two-level model fine-tuned on the same text, larger budget (condition d). Cost = CPU-seconds (all threads).

| domain | added tokens | gain of writing (b) | gain of fine-tuning (d) | gain of both (e) | b as share of d | write CPU-s | fine-tune CPU-s | cost share | full-softmax FT reaches | b reaches |
|---|---|---|---|---|---|---|---|---|---|---|
| d2 | 1e5 | 0.546 | 0.901 | 0.903 | 61% | 0.5 | 914 | 0.06% | 2.722 | 2.922 |
| d2 | 1e6 | 0.939 | 1.478 | 1.384 | 64% | 2.5 | 1282 | 0.19% | 1.993 | 2.529 |
| d2 | 1e7 | 1.269 | 1.701 | 1.630 | 75% | 13.0 | 3415 | 0.38% | 1.742 | 2.199 |
| d3 | 1e5 | 0.222 | 0.152 | 0.237 | 146% | 0.7 | 341 | 0.19% | 0.944 | 0.854 |
| d3 | 1e6 | 0.277 | 0.317 | 0.319 | 88% | 3.2 | 1326 | 0.24% | 0.816 | 0.799 |
| d3 | 1e7 | 0.297 | 0.367 | 0.339 | 81% | 12.3 | 3248 | 0.38% | 0.778 | 0.779 |

### Cost of the write and of the lookup (one thread, idle machine; cloud CPU, not target hardware)

Rebuilding the main index alone from scratch (2e8 tokens): 100 s, ~8.8 GB peak. Main index 812 MB + 203 MB of counts kept for merging.

| domain | added tokens | write s | tokens/s | delta state MB | overlay MB | lookup ns/position: main index | main + overlay (domain text) | ratio | main + overlay (original text) | ratio | context lookups answered by the overlay (domain / original) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d1 | 1e5 | 0.65 | 153k | 1 | 29 | 1860 | 2131 | 1.15 | 2435 | 1.21 | 30% / 23% |
| d1 | 1e6 | 2.40 | 417k | 8 | 110 | 1963 | 2065 | 1.05 | 2538 | 1.28 | 44% / 37% |
| d1 | 1e7 | 7.15 | 1398k | 47 | 267 | 2132 | 2243 | 1.05 | 2567 | 1.26 | 52% / 47% |
| d1 | 5e7 | 17.24 | 2900k | 148 | 434 | 1919 | 2058 | 1.07 | 2491 | 1.23 | 53% / 51% |
| d2 | 1e5 | 0.46 | 219k | 1 | 14 | 2050 | 2374 | 1.16 | 2867 | 1.30 | 56% / 10% |
| d2 | 1e6 | 2.21 | 452k | 10 | 53 | 2184 | 2635 | 1.21 | 2645 | 1.39 | 69% / 18% |
| d2 | 1e7 | 11.80 | 848k | 78 | 199 | 1997 | 2414 | 1.21 | 2838 | 1.41 | 71% / 26% |
| d2 | 5e7 | 33.21 | 1506k | 297 | 512 | 2119 | 2494 | 1.18 | 2795 | 1.29 | 68% / 31% |
| d3 | 1e5 | 0.61 | 165k | 1 | 28 | 1944 | 2369 | 1.22 | 2404 | 1.20 | 31% / 23% |
| d3 | 1e6 | 2.62 | 382k | 9 | 129 | 2002 | 2508 | 1.25 | 2631 | 1.26 | 47% / 39% |
| d3 | 1e7 | 9.11 | 1098k | 60 | 334 | 2033 | 2359 | 1.16 | 2514 | 1.23 | 56% / 50% |
| d3 | 5e7 | 23.20 | 2155k | 203 | 538 | 2330 | 2426 | 1.04 | 3018 | 1.29 | 58% / 52% |
