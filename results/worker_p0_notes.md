# Worker p0 — clean re-baseline of the TinyStories comparison, and the size of the contamination

Branch `main-io9rgj-p0`. All timings: **cloud CPU child container (4 vCPU Xeon 2.8 GHz, 15 GB, no GPU), not target hardware**, one thread
for decoding. Setup line: `TinyStories CLEAN data identical to the reference`. Nothing was tuned on the evaluation set.
Deliverables: `results/reference_table_clean.md` (every table, both evaluation variants), `results/exp06_summary_clean.json`.

## State at 10:34 UTC, 2026-12-22

- **Finished, checked and pushed:** clean evaluation sets and story groups; count tier order 4 and 5; all five published models; our five
  training runs (two-level 20M seed 0 and seed 1, two-level 40M, full softmax 20M and 40M), each scored on the clean set, the strict
  subset and the old set by group; the like-for-like leak check; the index-without-copies control for the two seed-0 two-level models
  and both count tiers; decoding-speed session run1 (9 interleaved rounds); `results/reference_table_clean.md`,
  `results/exp06_summary_clean.json`; all 108 tests pass.
- **Still running when this was written:** decoding-speed session run2 (the repeat on the idle machine, with the 40M model added; in
  round 5 of 7), to be followed by a 30-second memory-traffic micro-benchmark and the seed-1 model scored with the index without
  copies. If this section is still here, those three are NOT in the notes below; everything else is final.

## Plain answers

1. **Bits/byte on clean data, two-level tiny model against the published TinyStories-1M model.**

   | | all 1,888 clean stories | strict subset (1,641 stories) |
   |---|---|---|
   | Published TinyStories-1M | 0.773 | 0.789 |
   | Ours two-level, 20M gradient tokens, seed 0 | 0.761 (better by 0.012) | 0.783 (better by 0.007) |
   | Ours two-level, 20M gradient tokens, seed 1 | 0.761 (better by 0.012); to four decimals 0.7609 against 0.7612 for seed 0 | 0.7825 (better by 0.007); seed 0: 0.7826 |
   | Ours two-level, 40M gradient tokens, seed 0 | 0.723 (better by 0.050) | 0.744 (better by 0.045) |
   | Ours, same core, full softmax (no index), 20M gradient tokens | 0.818 (worse by 0.045) | 0.837 (worse by 0.048) |
   | Ours, same core, full softmax (no index), 40M gradient tokens | 0.766 (better by 0.007) | 0.785 (better by 0.004) |
   | Published TinyStories-3M | 0.617 | 0.633 |

   The model of w7's headline (20M tokens) is **not worse** than the published 1M model on clean data, but the margin is
   0.012 bits/byte on all stories and 0.007 on the strict subset, with either seed, not the 0.048 that was reported; the two seeds differ by 0.0003 (all) and 0.0002 (strict), so this small margin is not training noise (what two seeds can say; the evaluation set is the same for both). The 40M-token model is ahead by 0.050 / 0.045, on both variants
   (w7 reported 0.082). Nothing here is near the published 3M model: 0.144 / 0.150 behind at 20M tokens, 0.106 / 0.111 at 40M.
   A plain full softmax on the same core and the same 8,192-token vocabulary, with no index at all, scores 0.766 / 0.785 at 40M tokens (better by 0.007 / better by 0.004 against the published 1M model): the published 1M model is matched by a 0.40M-parameter dense core trained in about four hours on one CPU thread, so being level with it says little about the index. What the two-level head adds over that full softmax is 0.057 bits/byte at 20M tokens and 0.042 at 40M (all; strict 0.055 and 0.041): the gain shrinks as training goes on.
   Conclusions are the same on "all" and on "strict"; the strict numbers are 0.015-0.026 higher for every model and the margins of
   ours over the published 1M model are 0.003-0.005 smaller.

2. **How large was the contamination?** Measured three ways, all on w7's old evaluation set (1,891 stories, 602 of them verbatim in
   the train file, 552 of those with their copy inside the indexed 200M tokens):
   - *Same weights, same stories, index with and without the 552 copies* (the direct measurement): the 20M model goes from 0.671 to
     0.815 bits/byte on those 552 stories (+0.144), and from 0.732 to 0.772 on the whole old set (**+0.040**); every other group is
     unchanged to the fourth decimal. The 40M model: 0.649 -> 0.780 (+0.130), whole set 0.698 -> 0.735 (+0.037). Kneser-Ney order 5:
     0.628 -> 0.939 on the 552 stories, 0.809 -> 0.896 on the whole set (+0.087); order 4: +0.172 and +0.049.
   - *Difference between story groups, relative to the published 1M model* (the definition in the task): our 20M model is 0.129 better
     than the 1M model on the in-train stories and 0.017 better on the others: effect 0.113 on the in-train stories, **0.034** on the
     whole old set. 40M model: 0.098 and 0.030. Kneser-Ney 5: 0.268 and 0.082; order 4: 0.150 and 0.046. Published 3M / 8M: -0.002 /
     -0.008 on the in-train stories (none, as expected); our full-softmax model without an index: -0.016 (none).
   - *w7's headline recomputed*: the clean pipeline's models on the old set give 0.732 against 0.783 for the published 1M model, a
     margin of 0.051 (w7: 0.735 against 0.783, 0.048). Of that, 0.040 was the copies in the index; 0.011 is left when they are
     removed (0.772 against 0.783), which agrees with the 0.012 measured on the clean set.
   So **between two thirds and four fifths of the old headline margin (0.034-0.040 of 0.051) was the leak**, and the count tier's numbers were inflated most: Kneser-Ney order 5
   is 0.886 / 0.912 on clean data, not 0.815.

3. **Speed ratio to the published 1M model, same session** (one process, 9 interleaved rounds, one thread, both in compiled engines;
   this container; exact greedy): **7.2x in bytes/s teacher-forced over the same evaluation bytes in the scored configuration**
   (per-round median; 5.5-9.1 over the rounds; best/best 6.6x, median/median 6.9x), and 11.4x (10.6-14.6) free-running on the
   116-token 06e protocol. With the faster engine for ours: 11.6x and 19.8x. Head-only decoding (an approximation) adds 14% (TF) and
   18% (FR) in the reference engine.

4. **How much of that is the published model's vocabulary.** Analytic multiply-adds per token: published 1M = 393,216 core +
   3,216,448 output (50,257 x 64) = 3,609,664; ours = 393,216 core + 8,320 head + 0.098 x 1,048,576 tail = 503,960. The ratio is
   7.16x = **3.93x from the vocabulary** (the same 1M core with an 8,192-token output would cost 917,504) **x 1.82x from the two-level
   head**. On text longer than 128 tokens in the configuration that was scored, ours needs two core steps per token (897,176): the
   ratio is 4.02x = 3.93x x 1.02x, i.e. **against a 1M-style core with our vocabulary the two-level model would have no arithmetic
   advantage there**, and 1.8x inside one 128-token window. That equal-vocabulary dense model was not trained here (worker p4);
   its quality is unknown. Measured at equal vocabulary against our own same-core full softmax (which is 0.057 bits/byte WORSE):
   1.54x (1.37-1.91) teacher-forced, 1.88x (1.33-2.51) free-running.
   The measured 7.2x is above the arithmetic 4.2x for that workload because on this container the published models are bound by memory
   traffic (their output matrix is read once per token); in w7's container the same engine ran them 3x faster and the wall-clock
   ratio equalled the arithmetic one. **The wall-clock ratio is a property of the machine as much as of the models; no level is earned
   by it.**

5. The index is 0.85 GB, 57 times the published 1M model's 15 MB of weights; context is 128 tokens against the whole story; our
   training budget is 20-40M tokens against many epochs of the corpus. Those caveats of w7 stand unchanged.

## The clean table (copied from `results/reference_table_clean.md`, where the conventions are spelled out)

### Quality (clean data, both evaluation variants)

| Model | core / total params | index | bits/byte, all | bits/byte, strict | top-1 all / strict | bytes/token | multiply-adds per byte (<=128 tokens / long text) |
|---|---|---|---|---|---|---|---|
| Count tier alone, Kneser-Ney order 4 on the first 200M tokens of the clean stream | 0 | 0.99 GB | **0.919** | **0.942** | - | 4.20 | - |
| Count tier alone, Kneser-Ney order 5 on the first 200M tokens of the clean stream | 0 | 2.78 GB | **0.886** | **0.912** | - | 4.20 | - |
| Published TinyStories-1M (GPT-Neo d=64, 8 layers, 50,257-token vocabulary) | 0.40M / 3.75M | 0 | **0.773** | **0.789** | 49.8% / 48.8% | 4.14 | 871k |
| Published TinyStories-3M (GPT-Neo d=128, 8 layers, 50,257-token vocabulary) | 1.58M / 8.28M | 0 | **0.617** | **0.633** | 56.9% / 55.9% | 4.14 | 1,933k |
| Published TinyStories-8M (GPT-Neo d=256, 8 layers, 50,257-token vocabulary) | 6.31M / 19.70M | 0 | **0.516** | **0.531** | 62.0% / 60.9% | 4.14 | 4,624k |
| Published TinyStories-28M (GPT-Neo d=512, 8 layers, 50,257-token vocabulary) | 25.21M / 51.99M | 0 | **0.459** | **0.474** | 65.0% / 63.9% | 4.14 | 12,286k |
| Published TinyStories-33M (GPT-Neo d=768, 4 layers, 50,257-token vocabulary) | 28.34M / 68.51M | 0 | **0.468** | **0.484** | 64.6% / 63.4% | 4.14 | 16,151k |
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | 0.40M / 1.46M | 0.85 GB | **0.761** | **0.783** | 49.0% / 47.9% | 4.20 | 120k / 214k |
| Same, seed 1 | 0.40M / 1.46M | 0.85 GB | **0.761** | **0.782** | 49.0% / 48.0% | 4.20 | 121k / 214k |
| Same, 40M gradient tokens, seed 0 | 0.40M / 1.46M | 0.85 GB | **0.723** | **0.744** | 50.5% / 49.4% | 4.20 | 120k / 214k |
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | 0.40M / 1.46M | 0 | **0.818** | **0.837** | 46.8% / 45.9% | 4.20 | 343k / 437k |
| Same, 40M gradient tokens, seed 0 | 0.40M / 1.46M | 0 | **0.766** | **0.785** | 49.0% / 48.0% | 4.20 | 343k / 437k |

Two-level models, clean set (all / strict): true token among the 64 candidates, positions where exact greedy needs the tail, head-only top-1.

| Model | bits/token (tokens 2..) | true token in the head | exact greedy needs tail | head-only top-1 | everything charged, bits/byte | step 0: train batch / held-out, bits/token |
|---|---|---|---|---|---|---|
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | 3.214 / 3.304 | 92.2% / 91.7% | 9.8% / 10.4% | 48.7% / 47.6% | 0.765 / 0.787 | 5.20 / 4.66 |
| Same, seed 1 | 3.213 / 3.303 | 92.2% / 91.7% | 10.1% / 10.8% | 48.7% / 47.6% | 0.765 / 0.786 | 5.25 / 4.81 |
| Same, 40M gradient tokens, seed 0 | 3.054 / 3.140 | 92.2% / 91.7% | 9.8% / 10.5% | 50.1% / 49.0% | 0.727 / 0.748 | 5.20 / 4.70 |
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | 3.454 / 3.535 | - | - | - | 0.822 / 0.841 | 13.04 / 13.03 |
| Same, 40M gradient tokens, seed 0 | 3.233 / 3.314 | - | - | - | 0.769 / 0.789 | 13.04 / 13.04 |

Step 0 as printed by `06d` (leak check M17: a count prior that had seen the training windows would make the train number much LOWER than the held-out one). The train number is the loss of the first batch before any update (8,192 tokens, windows starting anywhere, so 0-127 tokens of context); the held-out number is the first 40,000 evaluation tokens with >= 64 tokens of context, measured right after that first update (learning rate about 1e-5). The two are not measured alike; the like-for-like check is `experiments/p0_leak_check.py` (`results/exp06clean_leak_check.json`): before any update, same windowing, held-out stream 5.07 bits/token, gradient slice 4.82 / 5.20 / 5.02 in three chunks.

### Ours against the published 1M model (clean data)

Positive = ours is WORSE (more bits per byte).

| Ours | ours - published 1M, all | ours - published 1M, strict | ours - published 3M, all | strict |
|---|---|---|---|---|
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | -0.012 | -0.007 | +0.144 | +0.150 |
| Same, seed 1 | -0.012 | -0.007 | +0.144 | +0.149 |
| Same, 40M gradient tokens, seed 0 | -0.050 | -0.045 | +0.106 | +0.111 |
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | +0.045 | +0.048 | +0.201 | +0.204 |
| Same, 40M gradient tokens, seed 0 | -0.007 | -0.004 | +0.149 | +0.152 |

## The contamination effect, per model

### The contamination effect, measured (old evaluation set of worker w7, scored with the CLEAN pipeline's models)

Old evaluation set = first 1,891 stories of the RAW validation file (1,500,706 bytes). 602 of them occur verbatim in the train file ("in train", 458,507 bytes); 1,289 do not ("not in train"; these are also in the clean set). De-duplication keeps ONE copy of each train story, so an in-train story is still in the clean train stream: for 552 stories the copy lies in the indexed first 200M tokens, for 0 in the gradient slice (200M-260M), for 50 beyond 260M (seen by neither index nor gradient training of ours).

| Model | old set, all (w7's number) | in train | of which copy in the index | copy beyond 260M (unused) | not in train | in train - not in train | advantage over published 1M: in train / not in train | contamination effect vs 1M: on in-train stories / on the whole old set |
|---|---|---|---|---|---|---|---|---|
| Count tier alone, Kneser-Ney order 4 on the first 200M tokens of the clean stream | 0.879 (0.884) | 0.790 | 0.790 | 0.798 | 0.918 | -0.128 | +0.008 / -0.142 | +0.150 / +0.046 |
| Count tier alone, Kneser-Ney order 5 on the first 200M tokens of the clean stream | 0.809 (0.815) | 0.638 | 0.628 | 0.753 | 0.884 | -0.246 | +0.160 / -0.108 | +0.268 / +0.082 |
| Published TinyStories-1M (GPT-Neo d=64, 8 layers, 50,257-token vocabulary) | 0.783 (0.783) | 0.798 | 0.811 | 0.647 | 0.776 | +0.022 | +0.000 / +0.000 | +0.000 / +0.000 |
| Published TinyStories-3M (GPT-Neo d=128, 8 layers, 50,257-token vocabulary) | 0.627 (0.627) | 0.643 | 0.657 | 0.489 | 0.620 | +0.024 | +0.155 / +0.156 | -0.002 / -0.001 |
| Published TinyStories-8M (GPT-Neo d=256, 8 layers, 50,257-token vocabulary) | 0.524 (0.524) | 0.545 | 0.558 | 0.394 | 0.515 | +0.030 | +0.253 / +0.261 | -0.008 / -0.002 |
| Published TinyStories-28M (GPT-Neo d=512, 8 layers, 50,257-token vocabulary) | 0.461 (0.461) | 0.469 | 0.482 | 0.312 | 0.458 | +0.011 | +0.329 / +0.318 | +0.011 / +0.003 |
| Published TinyStories-33M (GPT-Neo d=768, 4 layers, 50,257-token vocabulary) | 0.467 (0.467) | 0.465 | 0.477 | 0.314 | 0.468 | -0.003 | +0.333 / +0.308 | +0.025 / +0.008 |
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | 0.732 (0.735) | 0.669 | 0.671 | 0.641 | 0.759 | -0.091 | +0.129 / +0.017 | +0.113 / +0.034 |
| Same, seed 1 | 0.731 (-) | 0.668 | 0.671 | 0.641 | 0.759 | -0.090 | +0.130 / +0.017 | +0.112 / +0.034 |
| Same, 40M gradient tokens, seed 0 | 0.698 (0.701) | 0.646 | 0.649 | 0.605 | 0.721 | -0.076 | +0.152 / +0.055 | +0.098 / +0.030 |
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | 0.828 (0.831) | 0.854 | 0.868 | 0.698 | 0.816 | +0.039 | -0.056 / -0.040 | -0.016 / -0.005 |
| Same, 40M gradient tokens, seed 0 | 0.776 (-) | 0.805 | 0.819 | 0.643 | 0.763 | +0.042 | -0.007 / +0.013 | -0.020 / -0.006 |

Reading: "advantage over published 1M" = published 1M bits/byte minus the model's (positive = better than the 1M model). The contamination effect is the difference of that advantage between the two groups; the last number is how much the whole-set comparison against the 1M model was shifted by the in-train stories. In brackets: the number in worker w7's contaminated table (its models used the raw-file index and tokenizer; the published models are the same files, so their bracket must agree).

### The verbatim copies, removed: same weights, same stories, index with and without them

`experiments/p0_index_minus.py` removes from the indexed first 200M tokens exactly the 552 token spans (98,911 tokens, each verified token-identical to its evaluation story) that are copies of old-evaluation-set stories, and rebuilds the index / the count tables from the remaining 199,901,089 tokens. The network weights are the same checkpoint; only the index differs. Bits/byte, with copies -> without copies.

| Model | in train, copy in index (552 stories) | change | in train, copy beyond 260M (50) | not in train (1,289) | old set, all | clean set, all | published 1M minus model on the 552 stories: with -> without copies |
|---|---|---|---|---|---|---|---|
| Count tier alone, Kneser-Ney order 4 on the first 200M tokens of the clean stream | 0.790 -> 0.962 | +0.172 | 0.798 -> 0.798 | 0.918 -> 0.918 | 0.879 -> 0.928 | 0.919 -> 0.919 | +0.021 -> -0.151 |
| Count tier alone, Kneser-Ney order 5 on the first 200M tokens of the clean stream | 0.628 -> 0.939 | +0.310 | 0.753 -> 0.753 | 0.884 -> 0.884 | 0.809 -> 0.896 | 0.886 -> 0.886 | +0.182 -> -0.128 |
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | 0.671 -> 0.815 | +0.144 | 0.641 -> 0.641 | 0.759 -> 0.759 | 0.732 -> 0.772 | 0.761 -> 0.761 | +0.140 -> -0.004 |
| Same, 40M gradient tokens, seed 0 | 0.649 -> 0.780 | +0.130 | 0.605 -> 0.605 | 0.721 -> 0.721 | 0.698 -> 0.735 | 0.723 -> 0.723 | +0.162 -> +0.031 |

## Decoding speed in one session (step 6)

`experiments/p0_timing.py`, one process, one thread, every configuration once per round in rotated order, 9 rounds (run1), best and
median; **cloud CPU child container, not target hardware**. Full tables (24 configurations, both workloads, both runs) and the
per-round ratios: `results/reference_table_clean.md`, `results/exp06clean_timing_run1.json`, `..._run2.json`.

Two workloads. **TF** = teacher-forced over the SAME evaluation bytes (run1: the first 100 clean stories, 69,655 bytes): every model emits
its greedy next token at every scored position, fed the true text exactly as its bits/byte was scored. **FR** = free-running greedy on the
06e/06f protocol (100 new tokens after a 16-token prompt, 100 prompts; bytes of each model's own continuation, time includes the prompt).

Run1, bytes/s (best / median of 9 rounds) and tokens/s:

| Model, engine | TF tokens/s | TF bytes/s | FR tokens/s | FR bytes/s | multiply-adds per byte TF / FR |
|---|---|---|---|---|---|
| Published 1M, w7's compiled engine (+ local attention) | 454 / 369 | 1,877 / 1,525 | 441 / 374 | 1,617 / 1,372 | 874k / 1,000k |
| Published 3M, same engine | 184 / 174 | 760 / 719 | 192 / 172 | 710 / 637 | 1,938k / 2,231k |
| Ours two-level, exact greedy, reference engine | 2,961 / 2,547 | 12,299 / 10,581 | 5,181 / 4,204 | 19,880 / 16,131 | 209k / 132k |
| Ours two-level, exact greedy, fast engine, int8 screen | 5,684 / 4,157 | 23,609 / 17,269 | 8,576 / 7,066 | 32,909 / 27,115 | 209k / 132k |
| Ours two-level, exact greedy, fast engine, no screen | 4,592 / 4,045 | 19,076 / 16,803 | 8,657 / 6,718 | 33,218 / 25,776 | 209k / 132k |
| Ours two-level, HEAD ONLY (approximation), reference engine | 3,748 / 2,998 | 15,569 / 12,453 | 5,677 / 4,904 | 21,683 / 18,728 | 191k / 121k |
| Ours two-level, HEAD ONLY (approximation), fast engine | 5,142 / 4,770 | 21,360 / 19,814 | 10,822 / 7,698 | 41,330 / 29,400 | 191k / 121k |
| Ours full softmax (8,192 tokens), reference engine | 1,848 / 1,755 | 7,676 / 7,290 | 3,163 / 2,120 | 12,036 / 8,065 | 442k / 394k |
| Ours full softmax, fast engine, int8 screen | 2,888 / 2,414 | 11,996 / 10,026 | 3,642 / 2,990 | 13,860 / 11,377 | 442k / 394k |
| Ours full softmax, fast engine, no screen | 2,418 / 2,241 | 10,043 / 9,310 | 3,663 / 3,233 | 13,939 / 12,301 | 442k / 394k |

TF for ours is the scored configuration (128 positions, stride 64: every token is read twice, once as re-read context, so 2.00 core
steps per prediction). Without re-reading (stride 128, context 0-127 tokens, NOT what was scored) the two-level model does 5,586 / 4,489
tokens/s in the reference engine and 9,702 / 6,940 in the fast one.

Ratios, each formed inside a round and then summarised over the 9 rounds (median, min-max), next to the analytic multiply-add ratio:

| Ours two-level, exact greedy | against | TF, same bytes (scored configuration) | FR (<= 116 tokens) | multiply-adds TF / FR |
|---|---|---|---|---|
| reference engine | published 1M, compiled engine | **7.2x** (5.5 - 9.1); best/best 6.6x, median/median 6.9x | 11.4x (10.6 - 14.6); 12.3x, 11.8x | 4.2x / 7.6x |
| fast engine, int8 screen | published 1M | 11.6x (8.5 - 16.2) | 19.8x (16.8 - 24.0) | 4.2x / 7.6x |
| reference engine | published 3M | 14.8x (13.9 - 17.9) | 26.3x (22.2 - 33.7) | 9.3x / 16.9x |
| reference engine | ours full softmax, same core, same engine | **1.54x** (1.37 - 1.91) | 1.88x (1.33 - 2.51) | 2.1x / 3.0x |
| fast engine, int8 screen | ours full softmax, fast engine, int8 screen | 1.69x (1.41 - 2.41) | 2.50x (1.92 - 3.29) | 2.1x / 3.0x |
| (ours full softmax, reference engine) | published 1M | 4.7x (3.6 - 5.5) | 5.8x (5.2 - 8.8) | 2.0x / 2.5x |

Checks made in the same process before the rounds (all in the JSON): the three engines of ours emit identical tokens in every
configuration (teacher-forced and free-running, exact and head-only, full softmax); exact greedy = always-tail tokens; the compiled
teacher-forced top-1 equals the PyTorch evaluation's on every one of the 16,769 positions (0 disagreements; 53.8% on these stories);
the GPT-Neo engine against PyTorch: max logit difference 1.8e-4 (1M) and 1.2e-4 (3M) on a 300-token story (longer than the 256-token
local window), 100% argmax agreement, 20 of 20 greedy continuations identical, teacher-forced top-1 54.40% against 54.39% in the
PyTorch evaluation (one token of 16,862). Head-only: 99.1% of teacher-forced tokens equal the exact ones; 75% of the 100-token
free-running continuations are identical.

Session quality: 1.02 cores busy system-wide during the rounds (1.00 = this process alone), 0.011 cores stolen by the hypervisor, no
other process in running state at start or end. Run1 was taken while three training processes were stopped with SIGSTOP (no CPU, their
memory stays resident). Even so one configuration's nine times spread by 1.14-1.70x (max/min), and the published 1M model drifted from
37 s to 52 s per pass during the session; that is why I quote per-round ratios and not only best-of-N.

### What the ratio is made of

Analytic multiply-adds per token (attention over the cache ignored):

| | core | output layer | total | published 1M / this |
|---|---|---|---|---|
| Published TinyStories-1M | 393,216 | 3,216,448 (50,257 x 64) | 3,609,664 | 1.00x |
| The same core with an 8,192-token output (hypothetical; not trained, quality unknown) | 393,216 | 524,288 | 917,504 | 3.93x |
| Ours two-level, one core step per token (generation inside 128 tokens) | 393,216 | 8,320 + 0.098 x 1,048,576 | 503,960 | 7.16x |
| Ours two-level, long text in the scored configuration (two core steps per token) | 786,432 | same | 897,176 | 4.02x |
| Ours full softmax, one core step / long text | 393,216 / 786,432 | 1,048,576 | 1,441,792 / 1,835,008 | 2.50x / 1.97x |

- The published 1M model's core costs exactly what ours costs per step. 89% of its arithmetic is the 50,257-token output product.
- **Of the 7.16x per-token ratio, 3.93x is the vocabulary (50,257 against 8,192 at the same core) and 1.82x is the two-level head against
  a plain 8,192-token output.** On long text in the configuration that was scored, ours needs two core steps per token and the second
  factor is 1.02x: against a 1M-style core with an 8,192-token output the two-level model would then have NO arithmetic advantage.
  (That hypothetical model does not exist here; worker p4 trains the equal-vocabulary dense baselines.)
- Measured at equal vocabulary, same core, same engine, same bytes: the two-level head is 1.54x faster than the full softmax
  (per-round median; 1.37-1.91), and 0.057 bits/byte better (clean, all) at 20M tokens.
- **The measured same-engine ratio to the published model here (7.2x TF, 11.4x FR) is larger than the arithmetic ratio (4.2x, 7.6x), and
  the excess is this machine, not the models.** The published models read their whole output matrix once per token (12.9 MB for 1M,
  25.7 MB for 3M); at 454 and 184 tokens/s that is 5.8 and 4.7 GB/s, i.e. they run at the memory traffic one core of this container
  gets, and reach 1.6 G multiply-adds/s where ours reaches 2.6 G (reference engine, TF). In w7's container the same engine ran the 1M
  model at 1,300 tokens/s (16.7 GB/s, 4.7 G multiply-adds/s) and the same-engine ratio equalled the arithmetic ratio (7.6-8.5x against
  7.3x). So the wall-clock ratio moves by a factor of 1.5-1.7 between two cloud containers; only the multiply-add ratio is
  hardware-independent, and the laptop number is unknown until it is measured there.
- TF text is the first 100 clean stories, which are easier than the set (tail needed on 6.9% of their positions, 9.8% on the whole clean
  set). At 9.8% ours costs 3.5% more multiply-adds per token than in this timing.

## My honest reading

- **The quality claim survives in direction and shrinks in size.** On clean data the 20M-token two-level model is level with the
  published 1M model (ahead by about 0.01 bits/byte, two seeds: 0.7612 and 0.7609 against 0.7729); the 40M-token model is ahead by 0.05. Neither is close to the
  published 3M model. And the published 1M model is a weak yardstick: our index-free full softmax reaches it at 40M tokens. Two thirds to four fifths of the margin w7 reported was verbatim copies of evaluation stories in the index.
- **The index-based models were the ones the leak flattered, in proportion to how much they rely on counts.** Removing the copies costs
  Kneser-Ney order 5 0.31 bits/byte on the affected stories, order 4 0.17, the two-level model 0.14 (20M) and 0.13 (40M), and a model
  without an index nothing. The longer-trained network leans on the index a little less.
- **What the network adds over counts is larger on clean data than it looked.** Two-level 0.761 against Kneser-Ney order 5 0.886 on the
  same 200M tokens: 0.125 bits/byte (w7's contaminated table: 0.080). The two-level head against the same core with a full softmax:
  0.057 at 20M tokens, 0.042 at 40M (w7: 0.096).
- **The speed claim does not survive as a claim about the method.** In this session the two-level model decodes 7.2x faster than the
  published 1M model over the same bytes, but 3.93x of the 7.16x arithmetic ratio is the published model's 50,257-token output layer,
  the remaining 1.82x falls to 1.02x on long text in the configuration whose bits/byte I report, and the rest of the wall-clock
  ratio is how this particular machine treats a 12.9 MB matrix. The fair opponent is an equal-vocabulary dense model (worker p4);
  against our own equal-vocabulary full softmax the measured gain is 1.5-1.9x, at better quality. No breakthrough level follows
  from these numbers, and none should be quoted from the wall-clock ratio.
- **Unresolved by this work:** one machine, two seeds for one configuration, no equal-quality pair (ours sits between the published 1M
  and 3M models), greedy text quality not judged, laptop timings absent.

## What I did, exactly

**Data.** `bash experiments/setup_tinystories.sh` (02:42-03:05 UTC). It printed `TinyStories CLEAN data identical to the reference`.
De-duplication counts equal `results/exp06a0_tinystories_dedup.json`: 1,799,248 train stories kept of 2,119,489; 15,389 validation
stories kept of 21,990 (6,601 removed because they occur in train). Clean train stream 386,421,480 tokens (8,192-token BPE trained on
the first 300 MB of the clean train file). Index = `train[0:200,000,000)`, gradient data = `train[200,000,000:260,000,000)`;
200M + 60M = 260M <= 386.4M. The clean index is 0.851 GB (the raw-file index was 0.812 GB: fewer repeated stories, more distinct n-grams).
Setup overwrote `results/exp06_index_200000000.json` (w7's file); I saved the new one as `results/exp06clean_index_200000000.json` and
restored w7's file with `git checkout`.

**Evaluation sets** (`experiments/p0_evalsets.py`, `results/exp06clean_evalsets.json`).
- clean, all: the first 1,888 stories of the clean validation file, 1,500,161 bytes (verified to be the first entries of the file, so the
  flags line up). Strict: the 1,641 stories (1,305,076 bytes) with flag 0; 247 flagged stories (195,085 bytes) left out.
- old: the first 1,891 stories of the RAW validation file, 1,500,706 bytes: exactly w7's set (same story and byte count). 602 are in the
  train file (audit: 602), in 4 runs of consecutive stories, in-train rate by decile 0.26, 0.26, 0, 0, 0, 0, 0.45, 1.0, 0.40, 0.80 (audit: the same).
  Each of the 602 has exactly one copy in the raw train file. In the CLEAN stream the copy of 552 of them lies inside the indexed first
  200M tokens, of 0 inside the gradient slice, of 50 beyond token 260M (the audit's 502 / 50 / 50 were positions in the raw stream; the
  clean stream is shorter, so the first 200M clean tokens reach further into the file). All 1,289 not-in-train stories are also in the clean set.

**Scoring.** One convention for every row, w7's, unchanged: bits of story tokens 2.. / UTF-8 bytes of all text of the same stories; first
token and end marker not charged. I score per story (published models: `experiments/p0_dense_eval.py` on the union of both sets, 2,490
stories) or per token (count tier and ours: `experiments/p0_score_stream.py`, grouping in `implementations/p0_common.py`), so every group
comes from the same pass. Checks: my per-story pass reproduces w7's published-model numbers on the old set to the last digit
(1M 0.7827, 3M 0.6269, 8M 0.5243, 28M 0.4610, 33M 0.4670; top-1 of the 1M model 0.48931); for our models the clean-set totals are
asserted equal to what `06d` printed at the end of training (difference < 2e-5; observed 0).
Published models on the first 300 clean stories in the raw training-file layout with everything charged: 1M 0.7390 against 0.7346 in the
table's convention; 3M 0.5806 against 0.5765: the convention is worth 0.004, as w7 found.

**Training** (`experiments/06d_tinystories_escape.py`, unchanged; names `clean_*`; d=128, L=2, T=128, bs=64, lr=3e-3, n_index=2e8, n_grad=6e7):
two-level m=64 prior=1 at 2e7 (seed 0, seed 1) and 4e7 tokens; full softmax (full=1) at 2e7 and 4e7.

**Leak check, like for like** (`experiments/p0_leak_check.py`, `results/exp06clean_leak_check.json`). The two-level model before any
gradient step (random network, count prior), same windowing on both sides: held-out clean evaluation stream 5.07 bits/token; three
120,000-token chunks of the gradient slice (start, middle, end) 4.82, 5.20, 5.02 (mean 5.01). Held-out minus gradient slice = +0.06
bits/token, inside the chunk-to-chunk spread (0.38). The index does not know the gradient text better than the held-out text.
(`06d` prints 5.20 for the first training batch against 4.66 for the first 40,000 evaluation tokens at step 0; those two are not
measured alike: the batch has windows with 0-127 tokens of context; the evaluation number uses only positions with >= 64 tokens of
context, is taken after the first update, and covers an easy prefix of the set: 4.74 bits/token before any update, against 5.07 for the whole stream.)

## Commands

```
bash experiments/setup_tinystories.sh                                  # 23 min here
.venv/bin/python experiments/p0_evalsets.py                            # 307 s
.venv/bin/python experiments/p0_score_stream.py kn 4 2e8               # 158 s, peak 8.1 GB      (kn 5: 245 s, 9.1 GB)
.venv/bin/python experiments/p0_dense_eval.py 1M threads=1 machine=..  # 598 s; 3M 662 s; 8M 1,090 s; 28M 1,507 s; 33M 1,455 s (beside other jobs)
.venv/bin/python experiments/06d_tinystories_escape.py clean_esc64_prior       d=128 L=2 n_index=2e8 n_grad=6e7 m=64 prior=1 tokens=2e7 seed=0 threads=3 machine=..
.venv/bin/python experiments/06d_tinystories_escape.py clean_esc64_prior_seed1 ... m=64 prior=1 tokens=2e7 seed=1 threads=1
.venv/bin/python experiments/06d_tinystories_escape.py clean_esc64_prior_40M   ... m=64 prior=1 tokens=4e7 seed=0 threads=2
.venv/bin/python experiments/06d_tinystories_escape.py clean_full_d128L2       ... full=1 tokens=2e7 seed=0 threads=1
.venv/bin/python experiments/06d_tinystories_escape.py clean_full_d128L2_40M   ... full=1 tokens=4e7 seed=0 threads=1
.venv/bin/python experiments/p0_score_stream.py model NAME             # per-token scores on both streams, group results
.venv/bin/python experiments/p0_leak_check.py
.venv/bin/python experiments/p0_index_minus.py 2e8                     # index without the 552 copies: 198 s, peak 8.7 GB
.venv/bin/python experiments/p0_score_stream.py model NAME index=minus ;  ... kn 4 2e8 minus ;  ... kn 5 2e8 minus
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/p0_timing.py run1 rounds=9 tf_stories=100 fr_prompts=100 esc=clean_esc64_prior full=clean_full_d128L2 dense=1M,3M machine=..
... experiments/p0_timing.py run2 rounds=7 tf_stories=40 fr_prompts=40 esc=clean_esc64_prior,clean_esc64_prior_40M full=clean_full_d128L2 dense=1M,3M machine=..
.venv/bin/python experiments/p0_table.py                               # results/reference_table_clean.md, results/exp06_summary_clean.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/p0_membw.py rounds=9
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m pytest tests -q   # 108 passed (94 existing + 14 new), 66 s
```
Queue scripts (kept for the record): `experiments/p0_lanes.sh` (first plan, abandoned), `experiments/p0_ctl.sh` (the plan that ran),
`experiments/p0_timing_window.sh` (run1), `experiments/p0_minus_early.sh` (index-without-copies control and the tests), `experiments/p0_endphase2.sh`
(run2, micro-benchmark); `experiments/p0_endphase.sh` was superseded before it did anything.

## What I changed in the repository

New files only; no existing file was edited, nothing under `research/` was touched, no existing results file was changed.
- `experiments/p0_evalsets.py`, `p0_dense_eval.py`, `p0_score_stream.py`, `p0_leak_check.py`, `p0_index_minus.py`, `p0_timing.py`, `p0_membw.py`, `p0_table.py`, and the queue scripts.
- `implementations/p0_common.py` (per-story grouping), `implementations/tiny_infer_tf.py` (teacher-forced decoding over a stream with the
  reference and the fast engine), `implementations/gptneo_engine.py` (w7's GPT-Neo engine of `06f` as an importable module, plus the
  local-attention window that `06f` did not need for 116-token sequences).
- `tests/test_p0_teacher_forced.py` (14 tests): the teacher-forced windows are those of `06d.evaluate` and cover every target once; the
  compiled teacher-forced paths (two-level exact / always-tail / head-only, full softmax; reference engine, fast engine with and without
  the int8 screen) emit the PyTorch model's greedy tokens; causality (changing tokens after position t changes no prediction up to t);
  the GPT-Neo engine equals HF GPT-Neo with a local window shorter than the sequence (logits, greedy tokens, causality) and does NOT
  equal it without the window; the per-story grouping partitions the stream and equals `tinystories_common.split_bits` on the whole set.
- Results: `results/exp06clean_*.json`, `results/exp06_ts_clean_*.json` (written by `06d`), `results/reference_table_clean.md`,
  `results/exp06_summary_clean.json`, this file.

## Failures, and things that looked suspicious

- **This container is slow and noisy, and I lost about 50 minutes to scheduling mistakes.** Training here runs at 4,621 tokens/s on 3
  threads for the two-level model (w7's container: about 10,000). I first started four one-thread jobs, saw no progress line for 13
  minutes (the one-thread rate turned out to be about 2,000-2,800 tokens/s), killed the reference run and restarted it on 3 threads
  (the aborted log is `logs/aborted/`, not in git); then over-subscribed the machine (7 threads on 4 cores: 6.8k tokens/s in total)
  and stopped two runs with SIGSTOP to end that. Consequences that matter for a reader:
  - **`train_seconds` in `results/exp06_ts_clean_*.json` are NOT training times** for `clean_full_d128L2`, `clean_esc64_prior_40M`,
    `clean_full_d128L2_40M` and `clean_esc64_prior_seed1`: these processes were stopped (SIGSTOP) for 30-60 minutes once or twice
    (during the plan change, and during timing run1) and shared the machine with other jobs; the `seconds` column of their curves
    includes the stops. Only `clean_esc64_prior` ran without a stop (4,867 s, 3 threads, beside one to four other busy threads).
  - Thread counts differ between runs (3, 2, 1, 1, 1). The token stream, the seeds and the arithmetic are the same; PyTorch results are
    not bit-identical across thread counts, so a rerun with another thread count can differ in the last digits.
- **Dense-model speed is set by memory traffic, and differs 3x between two cloud containers** (see the speed section). Any same-engine
  ratio against the published models is machine-dependent by a factor of at least 1.5.
- **The scored configuration costs two core steps per token on long text.** The model has 128 positions; every scored token had
  64-127 tokens of context, which on text longer than 128 tokens means re-reading 64 tokens every 64 tokens. w7's multiply-add column
  (and the 06e timing protocol, 116 tokens) counts one core step per token. Both are given everywhere above; the published models have
  2,048 positions and never re-read.
- **In-train stories are a different kind of story, not a random sample.** They sit in 4 runs of the validation file, and the published
  models find the 552 "copy in the index" stories HARDER than the not-in-train ones (1M: 0.811 against 0.776) and the 50 "copy beyond
  260M" stories much EASIER (0.647). So "in train minus not in train" for one model mixes the copy effect with story difficulty; that
  is why the effect is reported relative to the published 1M model, and why the same-stories control (index with and without the
  copies) is the cleaner number.
- **The strict subset is harder for every model**, by 0.015-0.026 bits/byte: the 247 flagged stories (shared 120-character opening with a
  train story) are easy for everyone (1M: 0.664; ours 20M: 0.618). Ours gains more on them than the published model does (0.046 against
  0.007 on the strict stories), so near-duplicate openings still carry part of the remaining margin.
- **The published 28M and 33M models show a small positive "contamination effect"** against the 1M model (+0.011 and +0.025 on the
  in-train stories; 3M and 8M: -0.002 and -0.008). These models were trained on those very stories for many epochs; a 52-68M-parameter
  model may retain a little of them. It is 4-10 times smaller than the effect on our index-based model and does not change any ranking.
- **`06d` step-0 numbers are not a like-for-like leak check** (5.20 for the first train batch against 4.66 for the first 40,000 evaluation
  tokens): different context lengths, one update in between, and an easy prefix of the evaluation set (4.74 before any update, 5.07 for
  the whole stream). The like-for-like check is `experiments/p0_leak_check.py` (held-out 5.07; gradient slice 4.82 / 5.20 / 5.02, mean 5.01).
- Setup overwrote w7's `results/exp06_index_200000000.json`; restored, the clean record is `results/exp06clean_index_200000000.json`.
- I edited `experiments/p0_lanes.sh` while two shells were executing it (bash reads scripts incrementally). Nothing went wrong that I can
  see (each shell was inside an already parsed `case`), but those shells were killed and replaced by `experiments/p0_ctl.sh`; later scripts were
  only ever replaced atomically or not edited while running.
- `data/tok/ts_bpe8k_evalold.npy` is the old evaluation set in the CLEAN tokenizer (355,364 content tokens; w7's tokenizer gave 355,376), so
  "old set, all" for our models is not token-identical to w7's run: ours 0.732 against w7's 0.735, full softmax 0.828 against 0.831,
  Kneser-Ney 0.879 / 0.809 against 0.884 / 0.815. The published models, which do not depend on our tokenizer or index, agree to the last digit.
