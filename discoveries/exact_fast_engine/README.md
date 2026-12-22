# Faster exact single-thread engine with an int8-screened vocabulary product (M18 h; D15)

Frozen on 2026-12-22 from commit 9b84aa6 (files identical to main-io9rgj at d223344). `MANIFEST.json` holds the
SHA-256 of every file and every commit that touched it (first version aeed187, int8 screen 84bb13b, vectorised
screening cb15f29, int16 option 814e149; worker w8).

## What it is

`implementations/tiny_infer_fast.py`: the same computation as the reference engine `tiny_infer.py` with no
allocation per token, column-form products, polynomial erf / exp, bucket-directory index lookups, and an
int8-screened full-vocabulary product with a proven error bound: the token it selects is bit-identical to the
float32 product's argmax (with exact fallback when the bound cannot decide).

## What stands and what does not (MATHEMATICAL_RESULTS.md M18 h, M20.3)

- Stands: exactness (same tokens as the reference engine on all 537,600 benchmark tokens; 50 tests) and the
  relative speed, about 2x over the reference engine on one cloud CPU thread (random-weight timings: d = 128,
  2 layers head-only 69 -> 39 microseconds per token; full softmax at d = 128 273 -> 125).
- Not an efficiency level: the speed-up is over the project's own first engine (M20.3).
- "10,500 tok/s exact" (DISCOVERIES.md D15, BENCHMARKS.csv) was the best of 5 rounds of a partly contended run
  (median 9,672) that is not in git. `results/exp05e_fast_engine_real_models.json` as committed holds, for the
  d = 128, 2-layer model: exact 10,536 best / 9,978 median tok/s (reference engine 5,779 / 5,662), head-only
  24,762 / 24,454 (12,644 / 12,542); the audit warns that this re-run overlapped its own scans. All cloud CPU.

## Files

| Frozen file | Role |
|---|---|
| `implementations/tiny_infer_fast.py` | the engine |
| `implementations/tiny_infer.py`, `escape_lm.py`, `tiny_lm.py`, `ngram.py` | reference engine and model code the tests compare against |
| `experiments/07_engine_benchmark.py`, `experiments/07b_kernel_variants.py` | benchmark with random weights, kernel variants (EXP-07) |
| `experiments/05e_fast_engine_real_models.py` | trained checkpoints, both engines, token-for-token check (EXP-05e) |
| `tests/frozen_test_tiny_infer_fast.py` | 50 old-vs-new and bound tests |

## Environment and commands

Cloud CPU child container (worker w8): 4 vCPU, 15 GB RAM, no GPU, one thread for timing; Python 3.13,
torch 2.16, numba (version not recorded). Not the target laptop.

```
bash experiments/setup_cloud.sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/07_engine_benchmark.py "cloud CPU child container (w8), 1 thread, not target hardware"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/07b_kernel_variants.py
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/05e_fast_engine_real_models.py "cloud CPU Xeon 2.1GHz, 1 thread, machine otherwise idle; not target hardware"
.venv/bin/python -m pytest discoveries/exact_fast_engine/tests/frozen_test_tiny_infer_fast.py -q
```

The first line is the usage line of the script's docstring with the machine label stored in the result file;
worker w8's exact shell lines are in `results/worker_w8_notes.md`. The index (first 80% of WikiText-103 train)
takes about 2 minutes and 6 GB to build and is cached under `data/`. 05e needs the checkpoints of
`checkpoints/README.md`.

## Verified in the freezing session (worker c1)

SHA-256 identity with the live files only: the tests need torch and numba, which that container did not have.
