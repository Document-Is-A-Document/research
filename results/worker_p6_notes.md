# Worker p6 — distilling TinyStories-28M into the tiny two-level model (IN PROGRESS, interim notes of 07:00 UTC)

Branch `main-io9rgj-p6`. All timings: **cloud CPU child container (4 vCPU, 16 GB, no GPU), not target hardware**.
This file is rewritten when the runs finish; until then it records what is done and how.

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
   labelled **raw slice, superseded**.
4. Decoding prompts come from stories with dup = 0.
5. Reference numbers of the published models were recomputed here on the same groups (`p6_refs.py`) and agree with
   worker p0's table ("old evaluation set, not in train": 1M 0.776, 3M 0.620, 28M 0.458).

Remaining flaws, stated: the teacher was trained on the whole raw train file, so it has seen every gradient story
(its loss on the gradient slice is 1.754 bits/token against 1.906 on clean held-out stories); the index is smaller than
the 200M tokens of the reference runs (186.6M after removing repeats); near-duplicates (same opening, different
continuation) between gradient stories and index stories are not removed.

## Done so far (numbers on the clean / strict / all-contaminated groups, bits per byte)

| Model | clean | strict | all (contaminated) |
|---|---|---|---|
| Published TinyStories-1M, scored here (06b protocol) | 0.776 | 0.789 | 0.783 |
| Published TinyStories-3M | 0.620 | 0.632 | 0.627 |
| Published TinyStories-28M (the teacher) | 0.458 | 0.470 | 0.461 |
| Two-level d=128 L=2 m=64, GPT-2 compact tokens, 20M tokens, RAW slice (superseded) | 0.769 | 0.787 | 0.741 |
| Same, 40M tokens, RAW slice (superseded) | 0.732 | 0.750 | 0.709 |

- Setup: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"** (raw files).
- 06h run here and checked: compact vocabulary **29,364**, **7 UNK tokens** on the evaluation set (3 stories, all three in the clean and
  strict groups), 361,478 evaluation tokens incl. separators, texts round-trip exactly. Nothing had to be fixed.
- Teacher scorer verified: 1.934318 bits/token and top-1 0.6450048 on story tokens 2.. of all 1,891 stories (06b:
  1.934314, 0.6450048); raw-file prefix, first 300 stories: 1.571666 (w7: 1.571664).
- Teacher scoring of the gradient slice: 19,999,796 positions, top-64 + remainder, 41,758 shard-seconds on one thread
  each (4 to 6 processes sharing 4 cores; uncontended rate measured on the evaluation set: 573 positions per CPU-second).
- Running since 06:18 UTC on the duplicate-free data: plain 20M, distillation w=0.5 and w=0.9 at 20M and 40M tokens;
  plain 40M follows. One container restart (03:15 UTC) and one out-of-memory kill (06:09, a helper script) so far;
  teacher blocks and training runs resume from disk.
