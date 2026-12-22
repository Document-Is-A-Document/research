# Worker p6 — distilling TinyStories-28M into the tiny two-level model

Branch `main-io9rgj-p6`. All timings: **cloud CPU child container (4 vCPU, 16 GB, no GPU), not target hardware**.
One seed per run unless stated. Nothing was tuned on the evaluation set (w = 0.5 and 0.9 were fixed by the task).

## State at stop (10:35 UTC, 22 Dec; wrap-up request from the parent session received 10:31)

- **Finished and checked**: setup and 06h; teacher scorer verified against 06b; teacher scoring of 19,999,796 gradient
  positions; contamination handling (duplicate-free index and gradient stories; clean / strict / all groups); plain runs
  at 20M and 40M tokens (duplicate-free data), a second seed of the plain 20M run; distillation at 20M tokens with
  w = 0.5 and w = 0.9; head-only distillation at 20M (w = 0.9); published 1M / 3M / 28M re-scored on the same groups;
  110 tests pass.
- **Finishing as this is written** (about 10 minutes of training left when the request arrived; the core of the task):
  distillation at 40M tokens, w = 0.5 and w = 0.9 (`d_kd05_40M`, `d_kd09_40M`). If they complete, their numbers and the
  decoding-speed measurement of the best student are added in ONE further push (about 11:05 UTC); if that push is
  missing, they did not finish and the 40M distillation rows and the decoding speed do not exist.
- **Stopped, partial, NOT results** (files kept, no `eval` block, not in any table): `results/p6_d_base_80M.json`
  (plain, 80M tokens on a 4x larger duplicate-free slice: stopped at about 0.6k of 9.8k steps),
  `results/p6_d_kdheadesc09_20M.json` (head-only distillation with an escape cell: stopped at about 1.4k of 2.4k
  steps); `d_kdheadesc05_20M` never started. A second seed of a distillation run and a count-only baseline in these
  tokens were planned and not run.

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
| Student, distilled, w = 0.5 / 0.9 | 40M | see the last section if present | | | | | | | |

1. **Does distillation move the tiny model toward the 3M model's 0.620?** A little. At 20M training tokens it lowers
   the student from 0.767 to 0.742–0.743 bits/byte on clean stories (0.785 → 0.759–0.761 strict): **−0.024 to −0.025
   bits/byte, −0.10 bits/token**, about 25 times the difference between two seeds of the plain run (0.001). That is one
   sixth of the distance to the 3M model (0.147 → 0.122). The distilled student is better than the published 1M model
   by 0.034 (plain: 0.009) and still 0.12 worse than the 3M model. w = 0.5 and w = 0.9 are indistinguishable on the
   headline (0.0009 apart).
2. **At equal training tokens** distillation wins; **at equal CPU it loses clearly here.** The plain student trained on
   40M tokens reaches 0.731, better than the distilled 20M student (0.742), for 4,579 CPU-seconds in total, against
   7,250 CPU-seconds of distillation training plus the teacher scoring.
3. **What the teacher scoring cost**: 19,999,796 positions took **41,758 one-thread shard-seconds** (4 shards, with 1–2
   other jobs on the 4 cores; the uncontended rate measured on the evaluation set was 573 positions per CPU-second,
   which would be 34,900 CPU-seconds). That is 13–16 times the whole plain 20M-token training run (2,637 CPU-s). Only
   17,434,348 of the scored positions are used after removing duplicated stories. In addition a distillation step
   costs 2.75x a plain step, because the exact student probability of the teacher's tokens needs the 29,364 x 128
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

## Side effects and things that looked suspicious

- **First token and end of story get worse with w** (clean stories, bits): first token of a story 1.54 (plain) → 1.85
  (w = 0.5) → 2.43 (w = 0.9); end-of-story token 1.27 → 1.33 → 1.59. The teacher has no context for a first token (its
  target there is one fixed distribution, 3.2 bits on these stories, while the student sees the previous story), and
  the end-of-story target is a composition (below). These tokens are not charged in the headline; with everything
  charged the clean numbers are 0.7708 (plain), 0.7470 (w = 0.5), 0.7472 (w = 0.9). The obvious fix, weight 0 for the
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
- The KL after distillation is still 1.45 bits/token: the student is limited by its size and its 128-token window, not
  by its labels. Its training cross-entropy at the end is 3.19–3.21 (distilled) against 3.27 (plain).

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
.venv/bin/python experiments/p6_table.py                               # results/p6_summary.json
```

Wall-clock: teacher scoring 03:04–06:15 UTC with interruptions; plain 20M 59 min, plain 40M 77 min (1 thread, sharing
the machine); distillation 20M 2 h 20 min each (1 thread, four at once). Environment variables `MALLOC_MMAP_MAX_=0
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
