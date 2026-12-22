# Worker p8 — EXP-08: speed/quality frontier of the two-level family on TinyStories

Branch `main-io9rgj-p8`. Every timing: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.

## State at stop (2026-12-22 10:33 UTC, stopped on the parent session's wrap-up message)

**Finished and checked**
- Quality side of the frontier on the CLEAN and STRICT evaluation stories for 7 neural-tail models (6 cores + one
  second seed) and 2 count-tail models, plus the published 1M / 3M models scored here on the same stories (table below).
- Code: TinyStories count-tail training (`08a`), faster count-tail decoder `generate_tail_fast` with tests, one-session
  timing script (`08c`), table script (`08d`), clean re-scoring (`08e`, `08f`). `python -m pytest tests -q`: 99 passed.

**Partial (labelled partial; killed at stop, not evaluated, checkpoints only in the container)**
- `results/exp06_ts_p8_d128L2_s1.json` (second seed of d=128 L=2): killed at step ~3,500 of 4,882 (28.7M of 40M tokens). Training curve only.
- `results/exp06_ts_p8_d256L1_s0.json` (d=256 L=1): killed at step ~2,500 of 4,882 (20.5M tokens). Training curve only.

**Not done**
- **The timing session (task item 3) was NOT run**: it needs an idle machine and was scheduled after the last training.
  There is therefore **no valid bytes/s number, no speed ratio to the published models and no "cheapest model at
  least as good as 1M with its speed ratio" from this worker.** Only a dry run of `08c` exists (1 round, two trainings
  running beside it; see "Dry run" below; not to be quoted as a measurement).
- d=192 L=2 was never started. The seed-noise measurement exists for d=128 L=1 only.

## Data contamination (verified here)

602 of the 1,891 evaluation stories are verbatim in the raw train file, hence inside the n-gram index. I checked it
independently (hash of every evaluation story against every train story: 602, identical to
`results/tinystories_eval_v1_flags.json` entry for entry). Consequences, as instructed by the parent's last notice
(no rebuild): every checkpoint and the published models were re-scored on **clean** stories (dup = 0: 1,289 stories,
1,042,199 bytes) and **strict** stories (dup = 0 and near = 0: 1,133 stories, 915,266 bytes); timing prompts in `08c`
come from dup = 0 stories only. The `eval` blocks of `results/exp06_ts_p8_*.json` and `results/exp08_ts_p8_*.json`
are over all 1,891 stories: **contaminated data, superseded** (kept; `results/exp08_rescore_*.json` supersede them).
Remaining flaw, not removed: the index was built on the raw train stream, in which (parent's audit) 11% of the
gradient-slice stories also occur in the index slice; during training the shortlist/prior is therefore better than
at test time on those stories, which works against the two-level models. The re-scoring keeps the stream context
(a clean story is still preceded in the stream by the previous story, possibly a duplicate one).

## Quality table (bits/byte; w7's convention restricted to the subset: story tokens 2.. charged, first token and end marker not, divided by the subset's story bytes)

All ours: m=64, prior=1, 40M gradient tokens (4,882 steps of 64x128) from train[200M:260M], index and tail counts
from train[:200M], lr 3e-3, T=128. One seed unless stated. "dup only" = the 602 memorised stories.

| model | core params | **clean** | strict | all (contaminated) | dup only | top-1 clean | true token outside the list (clean) | tail consulted, teacher-forced (clean) | exact-greedy token is a tail token | bits/byte paid on positions whose true token is outside the list (clean, all story tokens charged) | train s (2 threads) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d=64 L=1, neural tail | 49,856 | **0.7851** | 0.8034 | 0.7554 | 0.6879 | 47.84% | 7.85% | 9.06% | 1.03% | 0.2043 | 5,384 |
| d=64 L=2, neural tail | 99,584 | **0.7702** | 0.7884 | 0.7422 | 0.6787 | 48.65% | 7.85% | 9.40% | 1.08% | 0.1999 | 5,603 |
| d=96 L=1, neural tail | 111,648 | **0.7593** | 0.7771 | 0.7320 | 0.6701 | 48.91% | 7.85% | 9.09% | 1.26% | 0.1960 | 5,984 |
| d=128 L=1, neural tail, seed 0 | 198,016 | **0.7451** | 0.7628 | 0.7192 | 0.6604 | 49.50% | 7.85% | 9.03% | 1.33% | 0.1921 | 4,403 |
| d=128 L=1, neural tail, seed 1 | 198,016 | **0.7426** | 0.7604 | 0.7168 | 0.6582 | 49.70% | 7.85% | 9.28% | 1.33% | 0.1909 | 6,572 |
| d=128 L=2, neural tail (reference) | 395,776 | **0.7248** | 0.7424 | 0.7010 | 0.6470 | 50.51% | 7.85% | 9.59% | 1.41% | 0.1855 | 4,702 |
| d=192 L=1, neural tail | 444,480 | **0.7216** | 0.7390 | 0.6979 | 0.6441 | 50.54% | 7.85% | 9.25% | 1.55% | 0.1838 | 7,654 |
| d=128 L=1, Kneser-Ney bigram count tail | 198,016 | **0.7977** | 0.8183 | 0.7649 | 0.6903 | 49.63% | 7.85% | 9.61% | 0.39% | 0.2473 | 3,390 |
| same network, unigram tail swapped in | 198,016 | 0.8522 | 0.8759 | 0.8135 | 0.7255 | 49.64% | 7.85% | 9.61% | 0.38% | 0.3020 | — |
| d=128 L=2, Kneser-Ney bigram count tail | 395,776 | **0.7873** | 0.8078 | 0.7553 | 0.6825 | 50.25% | 7.85% | 9.79% | 0.40% | 0.2467 | 3,848 |
| same network, unigram tail swapped in | 395,776 | 0.8418 | 0.8653 | 0.8039 | 0.7177 | 50.27% | 7.85% | 9.79% | 0.38% | 0.3014 | — |
| neural-tail d=128 L=1 network, bigram tail swapped in (no retraining) | 198,016 | 0.8013 | 0.8215 | 0.7689 | 0.6954 | 49.18% | 7.85% | 9.03% | 0.34% | 0.2484 | — |
| neural-tail d=128 L=2 network, bigram tail swapped in (no retraining) | 395,776 | 0.7855 | 0.8060 | 0.7546 | 0.6844 | 50.14% | 7.85% | 9.59% | 0.44% | 0.2462 | — |
| published TinyStories-1M (scored here, `08f`) | 398,464 | **0.7759** | 0.7888 | 0.7827 | 0.7981 | 49.65% | | | | | |
| published TinyStories-3M (scored here, `08f`) | — | **0.6197** | 0.6321 | 0.6269 | 0.6435 | 56.91% | | | | | |

Checks: the all-stories column of the published models reproduces w7 to 1e-15 (0.782702 / 0.626932); the
reference run reproduces w7's 0.701 (0.7010 on all stories). The parent quoted 0.773 clean for the 1M model from
worker p0; I measure 0.7759 with the definition above (strict agrees: 0.789); the difference is unexplained here
(p0's clean set or byte denominator may differ).

## Reading (quality only; no speed claim can be made)

- **Contamination flattered the two-level models by 0.024-0.030 bits/byte** (d=128 L=2: 0.701 on all stories,
  0.725 clean, 0.742 strict; on the 602 memorised stories 0.647). The published models go the other way (the
  duplicated stories are slightly harder for them: 1M 0.798 on them vs 0.776 clean), as expected of models without an index.
- **Against the published 1M model on clean data** (0.776 clean / 0.789 strict): d=64 L=1 is worse on both
  (0.785 / 0.803); d=64 L=2 is ahead by 0.006 clean and 0.0004 strict, i.e. a tie within seed noise; **d=96 L=1
  (111,648 core parameters) is the smallest core that is ahead on both (0.759 / 0.777; margins 0.017 / 0.012, several
  times the seed noise)**; d=128 L=1 is ahead by 0.031 / 0.026. Its measured speed ratio to the 1M model does not
  exist (timing session not run). Analytic multiply-adds per generated token (not a measurement of speed):
  d=96 L=1 = 12·96² + 65·96 + 0.0909·8192·96 = 188k against 3,610k for the 1M model (19x fewer), of which the tail
  product is 71k; d=64 L=2 = 153k.
- **No model here approaches the 3M model** (0.620 clean): the best finished core (d=192 L=1, 0.722) is 0.102 behind.
- **Depth vs width at fixed budget**: d=128 L=2 (396k) 0.7248 and d=192 L=1 (444k) 0.7216 are equivalent within noise;
  d=64 L=2 (100k) 0.7702 vs d=96 L=1 (112k) 0.7593. One layer of larger width is not worse per parameter, and
  it is cheaper per multiply-add only if the weights stay in cache (w8), which this worker did not time.
- **Seed noise** (d=128 L=1, seeds 0 / 1): 0.7451 / 0.7426 clean, 0.7628 / 0.7604 strict: a difference of 0.0025
  bits/byte, top-1 49.50% / 49.70%. Two seeds only; d=128 L=2 seed 1 was not finished.
- **Count tail: the expectation in the task was wrong on this corpus.** Although the true token is outside the list
  at only 7.85% of clean positions (23.5% on WikiText), the Kneser-Ney bigram tail costs **+0.053 bits/byte at d=128 L=1
  (0.7977 vs 0.7451) and +0.062 at d=128 L=2 (0.7873 vs 0.7248)**, the same size as on WikiText (+0.054), and it moves
  both models from ahead of the published 1M model to behind it. Reason visible in the last-but-one column: those 7.85% of
  positions already carry 0.19 of the neural-tail model's 0.75 bits/byte, and the count tail raises that to 0.25.
  Top-1 is unchanged within 0.3 points. The unigram tail costs +0.107 to +0.117.
  Swapping the bigram tail into the network trained with the neural tail gives the same score as training with it
  (0.8013 vs 0.7977; 0.7855 vs 0.7873), so nothing is gained by retraining; the loss is a property of the count table.
  What it buys (exact decoding without the V·d product) was not timed in a valid session. Training was 1.3-1.5x
  faster (3,390 / 3,848 s against 4,403-6,572 / 4,702 s; the machine's speed drifted, see below).

## Dry run of the timing script (NOT a measurement: 1 round, two 2-thread trainings running on the same 4 vCPUs)

Purpose: correctness of the pipeline. For d=64 L=1 (neural), d=128 L=2 (neural), d=128 L=2 (count tail): the faster
engine emitted the same tokens as the reference engine on all 200 sequences (exact and head-only), and the engine's
tokens equal the PyTorch model's exact greedy token on 20,000 of 20,000 checked tokens per model; the 06f dense
engine matched the PyTorch KV loop on 10 of 10 prompts for 1M and 3M. Tokens/s seen in that busy single round, for
orientation only: d=64 L=1 exact 74,000 (head-only 126,000; reference engine 34,000); count-tail d=128 L=2 exact
18,800 (head-only 18,100; reference step 8,100); published 1M 891-926, 3M 447-485 (w7 measured 1,298-1,335 and
693 on an idle machine, which shows how much the load depressed these numbers). No ratio should be taken from them.

## Commands

```
bash experiments/setup_tinystories.sh          # printed: "TinyStories data identical to the reference"; index 200M tokens, 0.812 GB, 88 s
nohup bash experiments/08_run_p8_queue.sh W1 &  nohup bash experiments/08_run_p8_queue.sh W2 &      # queue: logs/p8_queue.txt
  06d_tinystories_escape.py p8_d{64,96,128,192}L{1,2}_s{0,1} d=.. L=.. m=64 prior=1 tokens=4e7 n_index=2e8 n_grad=6e7 seed=.. threads=2
  08a_tinystories_count_tail.py p8_ct_d128L{1,2}_s0 tail=bigram d=128 L=.. (same arguments)
bash experiments/08_run_p8_rescore.sh 1        # 08e on every finished checkpoint -> results/exp08_rescore_*.json
.venv/bin/python experiments/08f_tinystories_dense_clean.py 1M|3M threads=1    # -> results/exp08_dense_clean_*.json
# not run on an idle machine:
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/08c_tinystories_frontier_timing.py "label" 7 main \
   p8_d64L1_s0 p8_d64L2_s0 p8_d96L1_s0 p8_d128L1_s0 p8_d128L1_s1 p8_d128L2_s0 p8_d192L1_s0 ct:p8_ct_d128L1_s0 ct:p8_ct_d128L2_s0 dense:1M dense:3M
.venv/bin/python experiments/08d_tinystories_frontier_table.py main
```
The checkpoints (`data/ckpt/ts_p8_*.pt`) are not in git; whoever re-runs the timing must retrain (about 75-125 min per model at 2 threads).

## What I changed / added

New: `experiments/08a_tinystories_count_tail.py`, `08c_tinystories_frontier_timing.py`, `08d_tinystories_frontier_table.py`,
`08e_tinystories_rescore_clean.py`, `08f_tinystories_dense_clean.py`, `08_run_p8_queue.sh`, `08_run_p8_rescore.sh`;
`results/tinystories_eval_v1_flags.json` copied from `origin/main-io9rgj`. Appended (existing code untouched):
`generate_tail_fast` in `implementations/tiny_infer_tail.py` (the count-tail decoding rule on w8's allocation-free
step, bucket-directory lookup, no V·d product) and 5 tests in `tests/test_tail.py` (fast decoder = PyTorch exact
greedy and = reference engine incl. counters, 4 tail/mass combinations; a vocabulary-8,192 case). Nothing under
`research/` was touched; the setup script rewrote `results/exp06_index_200000000.json`, restored with `git checkout`.

## Suspicious / caveats

- The container's worker process was restarted at 03:46 UTC (two trainings 2 minutes old were killed and requeued).
  After it the same training ran slower (d=128 L=1: 4,403 s before, 6,572 s for seed 1 after), so training
  wall-clocks are not comparable across runs.
- Training cost is nearly independent of the core size for the neural tail (5,400 s at d=64 against 4,400-6,600 s at
  d=128): the [B,T,V] softmax of the tail dominates. Hence only 9 of the 12 planned trainings finished.
- Bigram tail table: 1,709,313 entries, 22.8 MB; equals `ngram.KneserNey(order 2)` to 1.8e-15 on 20,000 evaluation positions.
- Kneser-Ney bigram alone scores 5.35 bits/token on those positions, the reason the count tail is expensive per tail position.
- One seed everywhere except d=128 L=1. Differences below about 0.005 bits/byte are not resolved.
