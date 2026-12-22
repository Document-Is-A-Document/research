# Worker p1 — ceiling of the two-level tiny model on TinyStories with much longer training

Branch `main-io9rgj-p1`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**. One seed per model.

## State at stop (10:35 UTC 2026-12-22)

Stopped on the parent session's wrap-up message (received 10:31 UTC); all jobs killed, nothing running.

- **Finished and checked (clean data):** run (a) `p1c_d128L2_80M` — trained, evaluated on all clean stories and the strict subset, timed twice with
  the reference engine and twice with the fast engine (tokens identical between engines in every run).
- **PARTIAL (clean data):** run (b) `p1c_d128L2_240M` was killed at 159.97M of 240M gradient tokens. `results/exp06_ts_p1c_d128L2_240M.json` has
  the mid-run evaluation curve (8 points) and NO final evaluation; the model was never annealed to the end of its cosine schedule and was not timed.
  Resume state (`data/ckpt/ts_p1c_d128L2_240M_resume.pt`, at 159.97M tokens) exists only in this container; `resume=1` would continue it.
- **Not started:** (c) d=128 L=1 80M, (d) d=192 L=2 80M, and the same-container timing of the published 1M/3M models
  (`experiments/06_run_p1_dense.sh`, written, never run). Speed ratios below therefore still use w7's speeds from another container.
- **Contaminated, superseded:** the raw-file runs listed at the end.
- The question of the task (does this core reach the published 3M model with enough training?) is **not answered by a finished run**. The finished
  80M run is 0.075 short; the unfinished 240M run was at 0.669 (0.052 short) with a third of its schedule left.

## Data

- First setup (02:10 UTC, raw files): `TinyStories data identical to the reference`. Everything from it is contaminated (see end).
- 05:49 UTC: read the parent's DATA CONTAMINATION notice (the messages reached this session about 3 h late; a turn was running). I stopped the
  running job, merged `origin/main-io9rgj`, re-ran `bash experiments/setup_tinystories.sh`: **`TinyStories CLEAN data identical to the reference`**
  (clean stream 386,421,480 tokens; index over the first 200M: 0.851 GB, build peak RSS 8.92 GB). A later-delivered message (sent 05:58, read
  10:31) said a rebuild was optional and re-scoring old checkpoints on the dup=0 stories would have sufficed; by then the clean runs existed. I did
  not re-score the contaminated checkpoints with `results/tinystories_eval_v1_flags.json`.
- Clean runs: index = clean train[:2e8]; gradient data = clean train[2e8:386,421,480] (186.4M tokens, disjoint from the index; a 240M-token run
  draws each window position 1.29 times on average). Leak check at step 0: train batch 5.04 bits/token, first 40k evaluation tokens 4.70 (p0: 5.20 / 4.66).
- Evaluation: all 1,888 clean evaluation stories (1,500,161 bytes) and the strict subset (flag 0: 1,641 stories, 1,305,076 bytes), same pass,
  bits of the subset's stories / bytes of the subset's stories. Headline convention = w7/p0's (story tokens 2.. charged).
- Remaining flaw I did not measure on the clean stream: the parent reports that in the RAW stream 11% of gradient-slice stories also occur in the index slice
  (works against index models). The clean stream keeps one copy of each train story, so this should not apply to the clean runs; not verified by me.

## Results on clean data

| run | d | L | gradient tokens | bits/byte all (tokens 2..) | strict | content (all) | incl. end of story (all) | top-1 | head-only top-1 | true token in head | tail rate (teacher-forced) | madds/byte (<=128 tokens) | train s (4 threads) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `p1c_d128L2_80M` (finished) | 128 | 2 | 80.0M | **0.6916** | **0.7115** | 0.6935 | 0.6948 | 51.97% | 51.44% | 92.2% | 9.9% | 120k | 5,528 |
| `p1c_d128L2_240M` (PARTIAL: killed at 160.0M of 240M, lr 0.00089 of 0.003, not annealed) | 128 | 2 | 160.0M of 240M | 0.6693 (mid-run) | 0.6890 (mid-run) | — | — | 53.05% | — | — | — | — | 10,403 to that point |

Reference on the same clean data (worker p0, `results/reference_table_clean.md` on `main-io9rgj-p0`; not my measurements): published 1M 0.773 / 0.789,
published 3M 0.617 / 0.633 (all / strict); same two-level configuration at 20M tokens 0.761 / 0.783, at 40M 0.723 / 0.744.

**Curves (all / strict). The learning rate is a cosine over each run's whole budget, so an intermediate point is NOT what a shorter run would give.**

| tokens | 80M run | 240M run (partial) | lr of the 240M run |
|---|---|---|---|
| 10M | 0.8100 / 0.8325 | | |
| 20M | 0.7692 / 0.7905 | 0.7707 / 0.7920 | 0.00297 |
| 30M | 0.7446 / 0.7654 | | |
| 40M | 0.7272 / 0.7478 | 0.7347 / 0.7556 | 0.00284 |
| 50M | 0.7128 / 0.7331 | | |
| 60M | 0.7017 / 0.7217 | 0.7138 / 0.7341 | 0.00262 |
| 70M | 0.6946 / 0.7145 | | |
| 80M | **0.6916 / 0.7115 (final)** | 0.7009 / 0.7208 | 0.00233 |
| 100M | | 0.6916 / 0.7114 | 0.00199 |
| 120M | | 0.6838 / 0.7036 | 0.00161 |
| 140M | | 0.6760 / 0.6957 | 0.00124 |
| 160M | | 0.6693 / 0.6890 (last point before the stop) | 0.00089 |

**Gain per doubling (end points of separate, fully annealed runs; all / strict):** 20M 0.761 / 0.783 (p0) → 40M 0.723 / 0.744 (p0) → 80M 0.692 / 0.711 (mine):
0.038 / 0.039 for the first doubling, 0.031 / 0.033 for the second. Least squares over the three points: 0.035 / 0.036 bits/byte per doubling.
Caveats: p0's points are quoted to 3 decimals and their gradient windows come from 60M tokens (mine from 186M); one seed each; three points.

**EXTRAPOLATION, not a measurement (tokens needed to reach the published 3M model, 0.617 / 0.633):**
- constant gain, least squares over the three end points: 3.5e8 / 3.6e8 tokens;
- constant gain of the last interval (0.031 / 0.033): 4.1e8 / 4.3e8 tokens;
- gain per doubling shrinking geometrically at the ratio seen between the two intervals (0.83 per doubling): about 1e9 tokens (limit 0.54 / 0.55, so the target is not excluded);
- gain per doubling usually shrinks, so the constant-gain figures are lower bounds. The clean gradient pool is 186M tokens, so 4e8–1e9 tokens means
  2–5 passes over it; whether repeated passes keep the gain is untested.
- Consistent with this, and equally not a result: the 240M run at 160M tokens (0.669 / 0.689, un-annealed) was already 0.022 below the finished 80M
  run; the 80M run gained 0.021 over its own last third while annealing (60M 0.7017 → 80M 0.6916 is 0.010; 50M → 80M 0.021). A finished 240M run
  would most likely have landed between 0.64 and 0.66 [my estimate, NOT measured], i.e. short of 0.617.

## Decoding speed, `p1c_d128L2_80M` (1 thread, idle machine; 06e protocol: 16-token prompt + 100 new tokens, within one 128-token window)

Ranges = two processes x (50 and 200 prompts), best of 3 each. Fast engine = `implementations/tiny_infer_fast.py` with the int8 screen.

| mode | reference engine tok/s | reference bytes/s | fast engine tok/s | fast bytes/s | tokens identical between engines | tail evaluations per new token |
|---|---|---|---|---|---|---|
| exact greedy (tail on demand) | 11,823–13,267 | 44,762–50,229 | 23,893–24,375 | 91,292–92,471 | yes, every run | 0.041–0.048 |
| head-only (approximate) | 14,223–14,959 | 53,680–56,991 | 28,879–29,468 | 108,993–112,608 | yes | 0 |
| always-tail | 3,712–4,027 | 14,184–15,305 | 6,456–7,582 | 24,443–28,708 | yes | 1 |

Exact greedy and always-tail emitted identical tokens in every run. Per-run detail (also the fast engine without the screen, medians, share of head-only
continuations identical to exact): `results/exp06i_fast_inference_p1c_d128L2_80M_run{1,2}.json`, `results/exp06_cpu_inference_p1c_d128L2_80M{,_run1}.json`.

Against the published models. Their speeds (4,730–4,866 bytes/s for 1M, 2,588–2,590 for 3M) were **measured by w7 in another container** with the
compiled dense engine; containers differ by up to ±20%, and p0 measured much lower dense speeds in its container, so treat the bytes/s ratios as rough.

| ours (80M tokens) vs | bits/byte ours − theirs (all / strict) | bytes/s ratio, reference engine | bytes/s ratio, fast engine | multiply-adds per byte, theirs / ours |
|---|---|---|---|---|
| published 1M (0.773 / 0.789) | −0.081 / −0.078 (ours better) | 9.2–10.6× | 18.8–19.5× | 7.2× (871k / 120k) |
| published 3M (0.617 / 0.633) | **+0.075 / +0.078 (ours worse)** | 17.3–19.4× | 35.2–35.7× | 16.1× (1,933k / 120k) |

- The 3M row is NOT an equal-quality comparison: more than 10× the speed is there, the quality is not.
- Multiply-adds: 2·12·128² + 65·128 + 0.099·8,192·128 = 0.505M per token, 120k per byte, within one 128-token window. For long text the scored
  configuration re-reads context (up to 2 core steps per token; p0 counts 214k per byte), which nearly halves the multiply-add ratios.
- w7's caveats still apply: most of the factor against the published models is their 50,257-token output layer; the tiny model carries a 0.85 GB index.

## Honest reading

- On clean data, quadrupling the budget from 20M to 80M tokens moved this 0.40M-parameter core from 0.761 to 0.692 bits/byte: clearly better than
  the published 1M model, still 0.075 behind the 3M model. **No finished run reached the 3M model; the claim "3M quality at >10× the speed" is not supported.**
- The gain per doubling is shrinking slowly (0.038 → 0.031). Nothing measured says the curve stops before 0.617, and nothing says it gets there;
  the extrapolations put it at several 1e8 to 1e9 gradient tokens, i.e. beyond one pass over the available clean gradient data.
- The contamination inflated the picture: the same 80M configuration scored 0.672 on the raw files against 0.692 clean (0.020), and the gap to
  the 3M model was 0.045 contaminated against 0.075 clean.
- Speed is unchanged by training length: the tail rate stays at 9–10% and the fast engine roughly doubles the reference engine (1.8–2.0× exact greedy).

## Commands and wall-clock

```
bash experiments/setup_tinystories.sh        # raw data, 12 min (02:10); again after the merge for the clean data, ~10 min (05:50)
# clean runs (driver experiments/06_run_p1.sh; NGRAD=186421480; training under jemalloc via TRAIN_ENV):
.venv/bin/python experiments/06d_tinystories_escape.py p1c_d128L2_80M  d=128 L=2 m=64 prior=1 seed=0 tokens=8e7   n_index=2e8 n_grad=186421480 threads=4 eval_every=1e7 resume=1 "machine=cloud CPU child container, not target hardware"   # 5,528 s
.venv/bin/python experiments/06d_tinystories_escape.py p1c_d128L2_240M d=128 L=2 m=64 prior=1 seed=0 tokens=2.4e8 n_index=2e8 n_grad=186421480 threads=4 eval_every=2e7 resume=1 "machine=..."   # killed after ~10,500 s at 160M tokens
bash experiments/06_run_p1_timing.sh p1c_d128L2_80M     # 06e twice + 06i twice, ~4 min, idle machine
.venv/bin/python experiments/06j_p1_summary.py          # results/exp06_p1_summary.json  (`contaminated` argument: the superseded table)
```

## Suspicious or worth knowing

- Training speed on this host drifted between 11.5k and 18.9k tokens/s for the same job. With glibc malloc 47% of CPU time was in the kernel
  (large tensors mapped and unmapped every step); jemalloc: 18.9k vs 13.7k tokens/s on a 250-step benchmark, loss equal to 8 digits
  (3.99176510 vs 3.99176508 bits). Run (a) on raw data used glibc; all clean runs used jemalloc. Bitwise equality of long runs between allocators was not checked.
- Running training loss stays above evaluation loss (3.09 vs 2.92 bits/token at the end of the 80M run), as w7 saw; windows with short context are in the training loss only.
- The 240M run's point at 80M tokens (0.7009) is 0.009 worse than the finished 80M run (0.6916): the schedule effect the task warned about, measured.
- Peer messages arrived 3–4.5 h late (queued behind running turns), and in an order that made the first two obsolete when the third was read.

## CONTAMINATED DATA, SUPERSEDED (raw TinyStories files; kept for the record only)

Before the notice reached me I had run, on the raw files (setup line then: `TinyStories data identical to the reference`):
- `p1_d128L2_80M` (d=128 L=2 m=64 prior=1 seed=0, 80M gradient tokens, gradient data raw train[2e8:458,320,100]): 0.6723 bits/byte
  (tokens 2..), 0.6743 content, 0.6757 incl. end of story, top-1 52.47%, tail rate 9.1%. Curve of that one run: 10M 0.7805, 20M 0.7407,
  30M 0.7199, 40M 0.7046, 50M 0.6912, 60M 0.6820, 70M 0.6752, 80M 0.6723. Files `results/exp06_ts_p1_d128L2_80M.json`,
  `exp06_cpu_inference_p1_d128L2_80M*.json`, `exp06i_fast_inference_p1_d128L2_80M_run*.json`, `exp06_p1_summary_contaminated.json`.
- `p1_d128L2_240M`: STOPPED at 78M of 240M tokens (intermediate points 20M 0.742, 40M 0.711, 60M 0.695); `results/exp06_ts_p1_d128L2_240M.json` has no final evaluation.
- The decoding SPEEDS of that model are not affected by the contamination in kind (same architecture and engine), but the model is superseded; the clean models are re-timed.

## Code added or changed (all backward compatible)

- `experiments/06d_tinystories_escape.py`: options `eval_every=N` (full evaluation + checkpoint + resume state every N tokens, appended to
  `eval_curve`), `resume=1`; a `strict` block in every full evaluation when the near-duplicate flag file exists. Defaults reproduce the old behaviour
  (without the flag file, i.e. on old data, the output is unchanged; with it, one extra key `strict`).
- New: `experiments/06i_tinystories_fast_inference.py` (fast engine next to the reference engine, token equality check),
  `experiments/06_run_p1.sh`, `experiments/06_run_p1_timing.sh`, `experiments/06j_p1_summary.py`.
- Training of runs after the first uses jemalloc (`LD_PRELOAD`, see `06_run_p1.sh`/TRAIN_ENV): 18.9k vs 13.7k tokens/s on a 250-step benchmark,
  training loss equal to 8 digits (3.99176508 vs 3.99176510 bits at step 250). Decoding timings run without it.
