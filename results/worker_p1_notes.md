# Worker p1 — ceiling of the two-level tiny model on TinyStories with much longer training (IN PROGRESS)

Branch `main-io9rgj-p1`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**. One seed per model.

## Status (2026-12-22)

- 05:49 UTC: read the parent's DATA CONTAMINATION notice (`experiments/tasks/COMMON.md`; the messages reached this session 3 h late because a
  turn was running). Stopped the running job, merged `origin/main-io9rgj`, re-ran `bash experiments/setup_tinystories.sh`:
  **`TinyStories CLEAN data identical to the reference`** (clean stream 386,421,480 tokens; index over the first 200M: 0.851 GB, peak RSS 8.92 GB).
- Clean runs started 06:01 UTC, names `p1c_*`, in `experiments/06_run_p1.sh`: (a) d=128 L=2 80M tokens, (b) 240M, (c) L=1 80M, (d) d=192 80M.
  Index = clean train[:2e8]; gradient data = clean train[2e8:386,421,480] (186.4M tokens; so the 240M run draws each window position 1.29 times on average).
  Every full evaluation reports all 1,888 clean evaluation stories and the strict subset (1,641 stories, 1,305,076 bytes).

## CLEAN results so far (updated 07:40 UTC)

Run (a) `p1c_d128L2_80M`: d=128 L=2 m=64 prior=1 seed=0, 80M gradient tokens, 5,528 s training on 4 threads.

| | bits/byte tokens 2.., all | strict | content (all) | incl. end of story (all) | top-1 (all) | true token in head | tail rate (teacher-forced) |
|---|---|---|---|---|---|---|---|
| final, 80M tokens | **0.6916** | **0.7115** | 0.6935 | 0.6948 | 51.97% | 92.2% | 9.9% |

Published models on the same clean data (worker p0): 1M 0.773 / 0.789, 3M 0.617 / 0.633 (all / strict). So at 80M tokens: 0.081 / 0.078 better than
the 1M model, **0.075 / 0.078 worse than the 3M model**.
Intermediate points of this one run (all/strict; cosine schedule over 80M, NOT what shorter runs would give):
10M 0.8100/0.8325, 20M 0.7692/0.7905, 30M 0.7446/0.7654, 40M 0.7272/0.7478, 50M 0.7128/0.7331, 60M 0.7017/0.7217, 70M 0.6946/0.7145, 80M 0.6916/0.7115.
Decoding (1 thread, idle machine, 2 processes x 50 and 200 prompts, best of 3): exact greedy 44.8–50.2k bytes/s reference engine, 91.3–92.5k bytes/s
fast engine (token-identical to the reference engine in every run); head-only 53.7–57.0k / 109.0–112.6k; always-tail 14.2–15.3k / 24.4–28.7k.
Prediction written BEFORE run (b) finished: with the 20M→80M gain of 0.035 bits/byte per doubling held constant, 240M tokens would give about
0.636 (all) / 0.655 (strict), i.e. still about 0.02 short of the 3M model [EXTRAPOLATION].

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
