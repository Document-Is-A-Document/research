# Worker p6 — distilling TinyStories-28M into the tiny two-level model

Branch `main-io9rgj-p6`. All timings: **cloud CPU child container (4 vCPU, 16 GB, no GPU), not target hardware**.
One seed per run unless stated. Nothing was tuned on the evaluation set (w = 0.5 and 0.9 were fixed by the task).

## State at stop (final, 10:55 UTC, 22 Dec; wrap-up request from the parent session received 10:31)

- **Finished and checked** (all in the tables below): setup and 06h; teacher scorer verified against 06b; teacher scoring
  of 19,999,796 gradient positions; contamination handling (duplicate-free index and gradient stories; clean / strict /
  all groups); plain runs at 20M and 40M tokens and a second seed at 20M; distillation with w = 0.5 and w = 0.9 at 20M
  and at 40M tokens (the two 40M runs were 10 minutes from the end when the request arrived and were allowed to
  finish); head-only distillation at 20M; decoding speed of the best student with the published 1M and 3M models
  timed in the same session; published 1M / 3M / 28M re-scored on the same groups; 110 tests pass.
- **Stopped at the request, partial, NOT results** (files kept, no `eval` block, in no table):
  `results/p6_d_base_80M.json` (plain, 80M tokens on a 4x larger duplicate-free slice: stopped at about 0.6k of 9.8k
  steps), `results/p6_d_kdheadesc09_20M.json` (head-only distillation with an escape cell: stopped at about 1.4k of
  2.4k steps). Never started: `d_kdheadesc05_20M`, a second seed of a distillation run, a count-only baseline in
  these tokens, decoding speed of the plain student.
- Nothing is running in this container.

## Answer

Evaluation groups: **clean** = the 1,289 evaluation stories that are not in the raw train file (headline), **strict** =
the 1,133 of them that share no 120-character opening with a train story, **all** = all 1,891 stories, 602 of which
are verbatim in the train file (contaminated, for the record). Bits/byte = bits of story tokens 2.. / UTF-8 bytes of the
same stories (06b's convention); bits/token and top-1 on the same positions; all models in the published models' tokens
(GPT-2 BPE, compact ids). Student = two-level short-list model d=128, 2 layers, 64 candidates, count prior, 128
positions, 0.40M core / 4.17M trainable parameters, 0.80 GB index.

| Model | train tokens | bits/byte clean | strict | all (contaminated) | bits/token clean | top-1 clean | same greedy token as teacher | KL(teacher‖student) bits | training CPU-s |
|---|---|---|---|---|---|---|---|---|---|
| Published TinyStories-1M (scored here, 06b protocol) | | 0.776 | 0.789 | 0.783 | 3.232 | 49.7% | | | |
| Published TinyStories-3M | | 0.620 | 0.632 | 0.627 | 2.581 | 56.9% | | | |
| Published TinyStories-28M (the teacher) | | 0.458 | 0.470 | 0.461 | 1.906 | 65.2% | | | |
| Untrained student (count prior only) | 0 | 1.258 | 1.279 | 1.213 | 5.241 | 40.6% | 46.5% | 3.737 | |
| Student, plain (w = 0) | 20M | **0.767** | 0.785 | 0.741 | 3.196 | 49.6% | 57.0% | 1.764 | 2,637 |
| Student, plain, seed 1 | 20M | 0.766 | 0.785 | 0.740 | 3.192 | 49.6% | 57.1% | 1.771 | 2,365 |
| Student, distilled, w = 0.5 | 20M | **0.743** | 0.761 | 0.720 | 3.095 | 50.1% | 59.1% | 1.502 | 7,273 + teacher |
| Student, distilled, w = 0.9 | 20M | **0.742** | 0.759 | 0.720 | 3.091 | 50.1% | 59.7% | 1.453 | 7,242 + teacher |
| Student, head-only distillation, w = 0.9 | 20M | 0.810 | 0.831 | 0.774 | 3.375 | 50.0% | 59.3% | 1.771 | 2,668 + teacher |
| Student, plain | 40M | **0.731** | 0.748 | 0.709 | 3.044 | 51.0% | 58.8% | 1.627 | 4,579 |
| Student, distilled, w = 0.5 | 40M | **0.709** | 0.726 | 0.690 | 2.954 | 51.5% | 60.9% | 1.366 | 14,445 + teacher |
| Student, distilled, w = 0.9 | 40M | **0.709** | 0.725 | 0.690 | 2.952 | 51.5% | 61.7% | 1.316 | 14,326 + teacher |

1. **Does distillation move the tiny model toward the 3M model's 0.620?** A little. At 20M training tokens it lowers
   the student from 0.767 to 0.742–0.743 bits/byte on clean stories (0.785 → 0.759–0.761 strict): **−0.024 to −0.025
   bits/byte, −0.10 bits/token**, about 25 times the difference between two seeds of the plain run (0.001). At 40M
   tokens: 0.731 → 0.709 (0.748 → 0.725–0.726 strict), **−0.022 bits/byte, −0.09 bits/token**. That is one sixth of the
   distance to the 3M model at 20M tokens (0.147 → 0.122) and one fifth at 40M (0.111 → 0.089). The best student
   (distilled, 40M tokens, 0.709) is 0.067 better than the published 1M model and 0.089 worse than the 3M model; no
   run reached the 3M model. w = 0.5 and w = 0.9 are indistinguishable on the headline (0.0009 and 0.0005 apart).
2. **At equal training tokens** distillation wins; **at equal CPU it loses clearly here.** The plain student trained on
   40M tokens reaches 0.731, better than the distilled 20M student (0.742), for 4,579 CPU-seconds in total, against
   7,250 CPU-seconds of distillation training plus the teacher scoring. Doubling the tokens of the plain run was
   worth 0.036 bits/byte, distillation 0.022–0.025; the two gains add (0.767 → 0.709 with both).
3. **What the teacher scoring cost**: 19,999,796 positions took **41,758 one-thread shard-seconds** (4 shards, with 1–2
   other jobs on the 4 cores; the uncontended rate measured on the evaluation set was 573 positions per CPU-second,
   which would be 34,900 CPU-seconds). That is 13–16 times the whole plain 20M-token training run (2,637 CPU-s). Only
   17,434,348 of the scored positions are used after removing duplicated stories. In addition a distillation step
   costs 2.75x (20M runs) to 3.1x (40M runs) a plain step, because the exact student probability of the teacher's tokens needs the 29,364 x 128
   output product at every position (plain training needs it only where the true token is outside the 64
   candidates, 7.7% of positions). In plain-training terms the teacher scoring alone equals roughly 300–365M tokens of
   training at the measured 8,700 tokens per CPU-second (not run: an estimate from the two measured rates). The scoring is a one-off (reused by all four distillation
   runs here, and it would be reused over epochs), and on a GPU it would be cheap; on this CPU budget it does not pay.
4. **The cheap variant does not work as built.** Matching only the teacher tokens that are in the candidate list
   (no full-vocabulary product, same cost as plain training) gives the same top-1 and teacher agreement as full
   distillation (50.0%, 59.3%) but a worse likelihood than no distillation (0.810 vs 0.767): the escape probability
   ends up at half its plain value (mean 0.038 vs 0.076), because that loss says nothing about how the mass outside the
   matched tokens divides between other candidates and the tail, and the true-token term has weight 0.1. A variant
   that assigns the teacher's out-of-list mass to the escape unit (`kd=headesc`, tested) was started and stopped by the
   wrap-up; untested as a result.

## Decoding speed of the best student (distilled, w = 0.9, 40M tokens; 0.709 clean)

06e protocol on the compiled reference engine (`implementations/tiny_infer.py`, unchanged; `experiments/p6_decode.py`):
one thread, nothing else running, greedy, KV cache, 100 new tokens after a 16-token prompt, first 50 evaluation
stories with >= 16 tokens that are not in the train file, best of 3, the whole set of models timed twice in one
session (10:44–10:49 UTC), interleaved. Cloud CPU child container, not target hardware.

| Model | bits/byte clean | new tokens/s (two runs) | bytes/s (two runs) | multiply-adds per byte |
|---|---|---|---|---|
| Student, exact greedy (tail on demand) | 0.709 | 6,185 / 6,536 | 21,778 / 23,012 | 199k |
| Student, tail at every token (same tokens) | 0.709 | 1,304 / 1,361 | 4,593 / 4,792 | 1,004k |
| Student, head only (approximate) | | 13,039 / 12,053 | 48,823 / 45,133 | 97k |
| Published TinyStories-1M, same kind of engine (06f) | 0.776 | 1,324 / 1,358 | 4,825 / 4,951 | 871k |
| Published TinyStories-3M | 0.620 | 670 / 649 | 2,499 / 2,422 | 1,933k |

- The student decodes **4.4–4.8x faster in bytes/s than the published 1M model** at 0.067 bits/byte better quality, and
  8.7–9.5x faster than the 3M model at 0.089 worse (extreme combinations of the two runs). Multiply-adds per byte:
  4.4x and 9.7x fewer (core 393,216 + head 8,320 + 11.2% x 3,758,592 per token, teacher-forced tail rate on clean
  stories, 4.14 bytes/token; published models as in worker p0's table).
- With the published models' 29,364-token vocabulary the tail product is 3.6x larger than with the 8,192-token BPE of
  the reference runs, so exact greedy is only about half as fast as head-only here (it was within 3–19% on the
  8,192-token vocabulary). Free-running, the tail was needed at 10.9% of the new tokens (50 prompts) and 15.7% (200
  prompts: 5,172–5,510 tokens/s).
- Head-only decoding is not a usable shortcut for this model: only 0.5% of 200 head-only continuations are identical to
  exact greedy over 100 tokens.
- Checks in each run: the engine's tokens equal the PyTorch model's exact greedy tokens (5 prompts x 40 tokens); exact
  greedy and tail-at-every-token emit identical tokens; the dense engine matches PyTorch on 20 of 20 continuations.
- The decoding speed of the plain student was not measured (stopped by the wrap-up); its teacher-forced tail rate is
  lower (9.9% against 11.2%), so it should be slightly faster per token.

## Side effects and things that looked suspicious

- **First token and end of story get worse with w** (clean stories, bits, 20M tokens; the 40M runs show the same: 1.50
  → 1.80 → 2.41 and 1.08 → 1.34 → 1.55): first token of a story 1.54 (plain) → 1.85 (w = 0.5) → 2.43 (w = 0.9);
  end-of-story token 1.27 → 1.33 → 1.59. The teacher has no context for a first token (its
  target there is one fixed distribution, 3.2 bits on these stories, while the student sees the previous story), and
  the end-of-story target is a composition (below). These tokens are not charged in the headline; with everything
  charged the clean numbers are 0.7708 (plain), 0.7470 (w = 0.5), 0.7472 (w = 0.9) at 20M tokens and 0.7340, 0.7131,
  0.7136 at 40M: there w = 0.5 is the better choice by a hair. The obvious fix, weight 0 for the
  distillation term on those two kinds of position, was not run.
- **Distilled students need the tail more often in exact greedy decoding**: 10.8% / 11.2% of clean positions (w = 0.5 /
  0.9) against 9.9% plain; mean escape probability 0.082 / 0.088 against 0.076.
- **The teacher is sharper on its own training text**: 1.754 bits/token on the gradient slice against 1.906 on clean
  held-out stories (top-1 67.6% vs 65.2%). The student is distilled from those sharper distributions.
- **The raw-file prefix hurts the teacher on the whole evaluation set**: with `<|endoftext|>\n` in front of every story
  1.9583 bits/token (all 1,891 stories) against 1.9343 without, although on the first 300 stories (w7's check) the
  prefix is slightly better (1.5717 vs 1.5777). The stored targets therefore use the story-only context of 06b.
- **Untrained model**: its loss depends on the seed through the randomly initialised escape unit (gradient windows
  5.37 bits/token with seed 0, 4.87 with seed 1). One optimiser step at the warm-up rate already moves the held-out
  loss by 0.08 bits.
- The KL after distillation is still 1.45 bits/token at 20M tokens and 1.32 at 40M: the student is limited by its size
  and its 128-token window, not by its labels. Its training cross-entropy at the end is 3.19–3.21 (distilled) against
  3.27 (plain) at 20M tokens, 3.05–3.07 against 3.12 at 40M.

## Contamination notice: what I did about it

The parent's notice (602 of the 1,891 evaluation stories verbatim in the raw train file; repeated stories inside the
train file) reached this session at 06:02 UTC. I checked it here (`experiments/p6_dedup.py`, same story identity as
`06a0`: strip, collapse whitespace, lower-case, exact match) before acting on it:

- evaluation set: **602 of 1,891 stories are in the raw train file**; my recomputed `dup`/`near` flags are identical to
  `results/tinystories_eval_v1_flags.json`. 502 of the 602 lie in my index slice.
- my index slice (stream[:200,000,178], 910,168 stories): 59,557 stories (6.5%) repeat an earlier one.
- my gradient slice (stream[200,000,178:219,999,974], 91,133 stories, 19,999,796 tokens): **10,300 stories (11.3%,
  2.34M tokens) also occur in the index slice** and 1,050 more repeat an earlier gradient story.

What was done (the distillation runs had not started yet; only two plain baselines had to be redone):

1. **Evaluation**: every number on the clean, strict and all-stories groups, one pass over the stream restricted to the
   stories of the group (as worker p0 does). Clean is the headline.
2. **Training data, beyond what the notice required** (`dedup=1` in `p6_train.py`): the index is rebuilt from the first
   occurrences among the index-slice stories (850,611 stories, 186,555,452 tokens) and gradient windows come only from
   the 79,783 gradient-slice stories whose text occurs nowhere earlier in the train file (17,434,348 tokens). The count
   features never contain a training story. Teacher rows of dropped stories are not used.
3. The plain runs that had finished on the raw slice are kept and labelled **raw slice, superseded**: `base_20M` 0.769 /
   0.787 / 0.741 (clean / strict / all), `base_40M` 0.732 / 0.750 / 0.709. The duplicate-free runs give 0.767 / 0.785 /
   0.741 and 0.731 / 0.748 / 0.709: removing the leaked 11% changed the result by 0.001–0.002.
4. Decoding prompts come from stories with dup = 0 (`p6_decode.py`; `06f` got an optional "clean" argument).
5. The published models were re-scored here on the same groups (`p6_refs.py`); they agree with worker p0's table
   ("old evaluation set, not in train": 1M 0.776, 3M 0.620, 28M 0.458).

Remaining flaws: the teacher was trained on the whole raw train file (it has seen every gradient story); the index
holds 186.6M tokens, not the 200M of the reference runs; near-duplicates between gradient and index stories (same
opening, different continuation) are not removed; on the contaminated all-stories group every index model looks 0.02–
0.03 bits/byte better than it is.

## Design as built

- **Tokens** (06h, run and checked here, nothing had to be fixed): GPT-2 BPE with ids compacted to the tokens that occur
  in the train file: **29,364 ids** (SEP = 0, UNK = 1). **7 UNK tokens** on the evaluation set (3 stories, all in the
  clean and strict groups); a UNK target is charged −log2 P(UNK) + log2(20,894) = +14.35 bits. 361,478 evaluation
  tokens incl. separators = 06b's 359,586 story tokens + 1,892 separators; texts round-trip exactly.
- **Student**: `implementations/escape_lm.py::Head`, unchanged, on these tokens. Optimiser, schedule and batch as 06d
  (AdamW 3e-3, betas 0.9/0.98, weight decay 0.01, 500 warm-up steps, cosine to 5%, clip 1.0, 64 windows of 128).
- **Teacher**: published TinyStories-28M. One story per sequence, context = the story so far and nothing else (06b's
  protocol, so the stored distributions are the ones behind the published model's bits/token). Stored per target
  position: the 64 most probable compact ids (uint16), their probabilities (float16), the remaining mass (float32) and
  the log-probability of the true token (float32, for checks). Probabilities are normalised over all 50,257 GPT-2
  tokens; tokens without a compact id are part of the remainder. Top-64 holds 99.0% of the mass on average (remainder
  above 5% at 5.1% of positions; true token inside at 99.0%).
  Mapping to the student's stream (`story SEP story`, no "\n" around separators): target s_{j+1} ← output after s_j;
  first token of a story ← the teacher's output after `<|endoftext|> "\n"` (one fixed distribution); end-of-story ←
  output after the last token with P(SEP) = P_T(`<|endoftext|>`) + P_T("\n")·e and P("\n") = P_T("\n")·(1 − e), where
  e = P_T(`<|endoftext|>` | story "\n") comes from feeding the "\n". At other positions the teacher's "\n" mass (3.4% on
  average) is left on "\n" although part of it means "end of story": e is only known where the "\n" is fed.
- **Loss**: (1 − w)·CE(true token) + w·KL, temperature 1, mean over positions. The student distribution is the model's
  exact one over the whole vocabulary (candidates: head softmax; other tokens: P(ESC) × tail softmax). KL is between
  teacher and student after both are coarsened to 65 cells: each of the teacher's 64 tokens, and "any other token"
  (teacher: stored remainder; student: 1 − sum of its probabilities of the 64 tokens, floored at 1e-6). It is a lower
  bound of the full KL. `implementations/distill_lm.py`: the output layer is evaluated in chunks of 2,048 positions and
  its gradient is written by hand into the buffer of the 2,048 x 29,364 product (four passes instead of autograd's
  eight); value and gradients are tested against a brute-force computation over the full distribution.
- **Plain runs** use the same code with w = 0, where the tail normaliser is formed only at positions whose true token is
  outside the candidate list: same loss and gradient as `Head.logp` (tested), 3x cheaper per step.

## Checks

- Setup: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"** (raw files).
- Teacher scorer against known numbers: story-only context, all 1,891 stories: 1.934318 bits/token, top-1 0.6450048
  (06b: 1.934314, 0.6450048); raw-file prefix, first 300 stories: 1.571666, first token 3.2978 (w7: 1.571664, 3.2978).
  Stored float16 probability of the true token against its float32 log-probability: at most 0.0007 bits apart.
- Evaluation code: the distillation code's log-probability of the true token equals `Head.logp` within 4e-5 nats on
  every evaluation position of every run.
- Leak check with the untrained model (count prior only), bits/token: gradient windows 5.37, clean evaluation stories
  5.24, strict 5.34, evaluation stories that are in the train file 4.74 (what a leak looks like).
- The compiled engine reproduces the PyTorch model's exact greedy tokens (5 prompts x 40 tokens on a trained student
  with the 29,364-token vocabulary; unit test after distillation steps).
- Tests: 94 existing + 16 new in `tests/test_distill_lm.py` (exact distribution sums to 1; plain, full, head-only and
  escape-cell losses and gradients equal brute force; KL = 0 for teacher = student; causality; teacher rows aligned
  with the stream for both layouts, batching-independent, causal; engine = PyTorch greedy; dedup helpers).

## Commands and wall-clock

```
bash experiments/setup_tinystories.sh                                  # 13 min
.venv/bin/python experiments/06h_tinystories_gpt2tok.py                # 298 s
.venv/bin/python experiments/p6_teacher.py 28M eval mode=init block=100      # then 4 shards: ... 28M eval threads=1 block=100 shard=i/4
.venv/bin/python experiments/p6_teacher.py 28M eval mode=summary block=100   # 630 CPU-s; also layout=bare (check against 06b)
.venv/bin/python experiments/p6_teacher.py 28M train mode=init n_grad=2e7 block=1000   # then 4 shards (p6_run_main2.sh), mode=summary
.venv/bin/python experiments/p6_dedup.py                               # 255 s; duplicate-free index stream + gradient positions
bash experiments/p6_run_stageB.sh                                      # d_base_20M, d_kd05_20M, d_kd09_20M, d_kd05_40M, d_kd09_40M, d_base_40M (dedup=1, 1 thread each)
bash experiments/p6_run_extras.sh ; bash experiments/p6_run_extras2.sh # d_kdhead09_20M, d_base_20M_s1, (stopped: d_base_80M, d_kdheadesc*)
.venv/bin/python experiments/p6_train.py untrained_d w=0 tokens=0 dedup=1 n_grad=2e7 threads=1
.venv/bin/python experiments/p6_teacher.py 1M eval k=8 ... ; same for 3M ; .venv/bin/python experiments/p6_refs.py 1M:8 3M:8 28M:64
bash experiments/p6_run_timing.sh d_kd09_40M dense:1M dense:3M         # 4 min, idle machine
.venv/bin/python experiments/p6_table.py                               # results/p6_summary.json
```

Wall-clock: teacher scoring 03:04–06:15 UTC with interruptions; plain 20M 59 min, plain 40M 77 min (1 thread, sharing
the machine); distillation 20M 2 h 20 min each, 40M 4 h 20 min each (1 thread, four at once). Environment variables `MALLOC_MMAP_MAX_=0
MALLOC_TRIM_THRESHOLD_=100000000000` were set for teacher and training jobs from 03:39 on.

New files: `implementations/distill_lm.py`, `implementations/tinystories_gpt2c.py`, `experiments/p6_*.py`,
`experiments/p6_run_*.sh`, `tests/test_distill_lm.py`, `results/p6_*.json`, `results/exp06h_tinystories_gpt2tok.json`.
Taken from the parent branch unchanged: `experiments/06a1_eval_v1_flags.py`, `results/tinystories_eval_v1_flags.json`.
Changed existing file: `experiments/06f_tinystories_dense_engine.py` (two optional arguments; default behaviour and
output unchanged). Nothing under `research/` was touched.

## Failures

- **Container restart at 03:15 UTC** killed every job (teacher at 4 of 92 blocks, two plain runs at 2M tokens). Teacher
  blocks resumed from disk; the trainer was made resumable (state every 200 steps, same random windows).
- **Page faults**: glibc mapped and unmapped every 240 MB buffer; 28% of CPU time was system time. Fixed with the two
  allocator variables above (system time fell to about 0%). Side effect: the heap of a teacher
  shard grew by 0.3 GB per block and the machine came within 2 GB of its limit twice; fixed with `malloc_trim` after
  every block and evaluation.
- **Out-of-memory kill at 06:09** of the first version of `p6_dedup.py` (3.7 GB of position arrays); rewritten with
  masks. No result was affected.
- **My own edit script corrupted `p6_teacher.py`** once (a replace with an empty pattern); the file was rewritten and
  every teacher file regenerated afterwards.
- The trainer looked for the teacher files under a stale tag after I renamed the layouts, so the first `base_20M`
  evaluation had no teacher columns; fixed before any distillation run and re-evaluated from the checkpoint.
- The raw-slice baselines were trained before the contamination notice arrived (see above).
