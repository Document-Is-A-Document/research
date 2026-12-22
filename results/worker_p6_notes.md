# Worker p6 — distilling TinyStories-28M into the tiny two-level model (IN PROGRESS: 20M-token results in, 40M running)

Branch `main-io9rgj-p6`. All timings: **cloud CPU child container (4 vCPU, 16 GB, no GPU), not target hardware**.
One seed per run unless stated. Nothing was tuned on the evaluation set (w = 0.5 and 0.9 were fixed by the task).
Interim state at 08:55 UTC; the final version replaces this file.

## Interim answer (20M training tokens, duplicate-free data, evaluation stories that are NOT in the train file)

| Model | bits/byte clean | strict | all 1,891 (contaminated) | bits/token clean | top-1 clean | same greedy token as teacher | KL(teacher‖student), bits |
|---|---|---|---|---|---|---|---|
| Published TinyStories-1M | 0.776 | 0.789 | 0.783 | 3.232 | 49.7% | | |
| Published TinyStories-3M | 0.620 | 0.632 | 0.627 | 2.581 | 56.9% | | |
| Published TinyStories-28M (teacher) | 0.458 | 0.470 | 0.461 | 1.906 | 65.2% | | |
| Two-level d=128 L=2 m=64, plain, 20M tokens | **0.767** | 0.785 | 0.741 | 3.196 | 49.6% | 57.0% | 1.764 |
| Same, distilled, w = 0.5 | **0.743** | 0.761 | 0.720 | 3.095 | 50.1% | 59.1% | 1.502 |
| Same, distilled, w = 0.9 | **0.742** | 0.759 | 0.720 | 3.091 | 50.1% | 59.7% | 1.453 |

- At equal training tokens distillation is worth **0.024–0.025 bits/byte** (0.10 bits/token), on clean and on strict
  stories alike. It closes about one sixth of the gap to the 3M model (0.147 → 0.122); the student stays between the
  published 1M and 3M models, much nearer the 1M one.
- Cost: the teacher scored 20.0M positions in 41,758 one-thread shard-seconds (about 35,000 CPU-seconds at the
  uncontended rate), and a distillation step costs 2.75x a plain step (7,250 vs 2,637 CPU-seconds for 20M tokens)
  because every position needs the 29,364 x 128 output product. A plain run with twice the tokens (raw slice, 40M:
  0.732 clean) already beats the distilled 20M run at a small fraction of that CPU. Duplicate-free 40M and 80M plain
  runs and the 40M distillation runs are in progress.

## Contamination notice: what I did about it

The parent's notice (602 of the 1,891 evaluation stories verbatim in the raw train file; repeated stories inside the
train file) reached this session at 06:02 UTC. I checked it here (`experiments/p6_dedup.py`, same story identity as
`06a0`: strip, collapse whitespace, lower-case, exact match) before acting on it:

- evaluation set: **602 of 1,891 stories are in the raw train file**; my recomputed `dup`/`near` flags are identical to
  `results/tinystories_eval_v1_flags.json`. 502 of the 602 lie in my index slice.
- my index slice (stream[:200,000,178], 910,168 stories): 59,557 stories (6.5%) repeat an earlier one.
- my gradient slice (stream[200,000,178:219,999,974], 91,133 stories, 19,999,796 tokens): **10,300 stories (11.3%,
  2.34M tokens) also occur in the index slice** and 1,050 more repeat an earlier gradient story.

Consequences and what is now run (the distillation runs had not started yet, so nothing but two plain baselines had to
be redone):

1. **Evaluation**: every number is reported on the stories that are NOT in the train file ("clean", 1,289 stories,
   1,042,199 bytes: the headline), on the 1,133 of them that share no 120-character opening with a train story
   ("strict", 915,266 bytes), and on all 1,891 stories (labelled contaminated, for the record). Same bits/byte
   convention, restricted to the stories of the group (one pass over the stream, as worker p0 does).
2. **Training data, beyond what the notice required** (`dedup=1` in `p6_train.py`): the index is rebuilt from the first
   occurrences among the index-slice stories (850,611 stories, 186,555,452 tokens) and gradient windows come only from
   the 79,783 gradient-slice stories whose text occurs nowhere earlier in the train file (17,434,348 tokens). So the
   count features never contain a training story. The teacher rows of the dropped stories are simply not used.
   The teacher scoring itself (per story, context = the story so far) is unaffected.
3. The two plain runs that had finished on the raw slice (`base_20M`, `base_40M`) are kept, re-scored on the groups, and
   labelled **raw slice, superseded**: 0.769 / 0.787 / 0.741 (clean / strict / all) at 20M tokens, 0.732 / 0.750 / 0.709
   at 40M. The duplicate-free 20M run gives 0.767 / 0.785 / 0.741: removing the leaked 11% changed little here.
4. Decoding prompts come from stories with dup = 0.
5. Reference numbers of the published models were recomputed here on the same groups (`p6_refs.py`) and agree with
   worker p0's table ("old evaluation set, not in train": 1M 0.776, 3M 0.620, 28M 0.458).

Remaining flaws, stated: the teacher was trained on the whole raw train file, so it has seen every gradient story
(its loss on the gradient slice is 1.754 bits/token against 1.906 on clean held-out stories); the index is smaller than
the 200M tokens of the reference runs (186.6M after removing repeats); near-duplicates (same opening, different
continuation) between gradient stories and index stories are not removed.

## Checks done so far

- Setup: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"** (raw files).
- 06h run here and checked: compact vocabulary **29,364**, **7 UNK tokens** on the evaluation set (3 stories, all three in
  the clean and strict groups), 361,478 evaluation tokens incl. separators, texts round-trip exactly. Nothing had to be fixed.
- Teacher scorer: 1.934318 bits/token and top-1 0.6450048 on story tokens 2.. of all 1,891 stories (06b: 1.934314,
  0.6450048); raw-file prefix, first 300 stories: 1.571666 (w7: 1.571664).
- Leak check with the untrained model (count prior only), bits/token: gradient windows 5.37, clean evaluation stories
  5.24, strict 5.34, evaluation stories that are in the train file 4.74 (that is what a leak looks like).
- 109 tests pass (94 existing + 15 new: exact student distribution sums to 1, loss and gradients equal brute force,
  causality, teacher row alignment, compiled engine = PyTorch greedy after distillation steps, dedup helpers).
