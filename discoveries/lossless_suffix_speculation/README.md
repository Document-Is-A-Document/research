# Lossless speculative decoding with free suffix-store drafts (M15, M19; D5, D6, D17)

Frozen on 2026-12-22 from commit 9b84aa6 (files identical to main-io9rgj at d223344). `MANIFEST.json` holds the
SHA-256 of every file and every commit that touched it. The first results were committed at 684bc04
(2026-12-21 16:02 UTC); the SmolLM2-360M replication at 4618d65 / 95862c4 / c0c586a (worker w5).

## What it is

An unchanged greedy model verifies, in one weight pass, k drafted tokens proposed by a suffix match in (a) the
running context and (b) a store of the model's own earlier answers; it accepts the longest matching prefix and
adds one token of its own. The output is identical to plain greedy decoding. Drafts cost a lookup.

## What stands and what does not (MATHEMATICAL_RESULTS.md M15, M19, M20)

- Token counts (hardware-independent): 2.06 tokens per weight pass on SmolLM2-135M with own answers + context
  (95% CI 1.96-2.15), 1.90 on SmolLM2-360M (1.80-2.02); tokens/pass = 1.05 + 0.161 log10(store tokens) over 2.4
  decades (360M: 1.03 + 0.150). The real loop reproduced greedy on 100/100 prompts for both models.
- Pending correction (M20.7): 7 of the 300 test prompts (6 for the 360M) are token-identical to a store prompt
  with the identical answer; the reviewer estimates 2.06 -> about 2.01. Worker a1 reruns the replay without them.
- Wall-clock exists only on cloud CPUs: 1.02x (135M) and 0.88x (360M) with the store at k = 16, 1.22x / 1.15x
  with context only. No level is claimed. The GPU timing on the laptop has not been run.
- Limits: unverified emission is never exact at useful coverage; growing the store cannot reach 10x.
- Novelty: incremental over SuffixDecoding / SSSD / REST (DISCOVERIES.md).

## Files

| Frozen file | Role |
|---|---|
| `implementations/suffix_store.py` | `SuffixStore`, `ContextStore`: longest-suffix-match draft sources |
| `experiments/03a_generate.py` | greedy outputs for the store prompts and the test prompts (EXP-03a) |
| `experiments/03b_replay.py` | offline replay: tokens per pass, scaling fit, confidence table (EXP-03b) |
| `experiments/03c_speculative_loop.py` | the real loop: exactness, pass counts, wall-clock, alpha (EXP-03c) |
| `experiments/03d_compare_models.py` | 135M vs 360M side by side (worker w5) |
| `experiments/setup_cloud.sh`, `experiments/00_download_assets.py` | environment, SmolLM2 models, Dolly-15k |
| `tests/frozen_test_suffix_store.py` | 11 tests against brute-force references |

## Environment in which the numbers were produced

Cloud CPU containers: 4 vCPU Xeon 2.1 GHz, 15 GB RAM, no GPU; Python 3.13, torch 2.16.0+cu132 CPU path,
transformers 5.x (RESUME.md; results/worker_w5_notes.md). Models: HuggingFaceTB/SmolLM2-135M-Instruct and
-360M-Instruct, fp32, greedy, <= 128 new tokens; prompts: databricks-dolly-15k, seed 0. The greedy outputs
themselves are in git (`results/exp03_gen_*.json.gz`), so the replay needs no model.

## Commands

```
bash experiments/setup_cloud.sh

# SmolLM2-135M (parent session; argument order: model_dir n_store n_test batch machine_label).
# The parent's shell lines were not saved; the store holds 7,712 prompts and the test set 300 (result file):
OMP_NUM_THREADS=3 .venv/bin/python experiments/03a_generate.py models/SmolLM2-135M-Instruct 8000 300 32 "cloud CPU 3 threads, not target hardware"
OMP_NUM_THREADS=1 .venv/bin/python experiments/03b_replay.py SmolLM2-135M-Instruct          # 363 s; results/exp03b_replay_SmolLM2-135M-Instruct.json
OMP_NUM_THREADS=4 .venv/bin/python experiments/03c_speculative_loop.py models/SmolLM2-135M-Instruct 100 16 "cloud CPU 4 threads, not target hardware"

# SmolLM2-360M, verbatim from results/worker_w5_notes.md:
OMP_NUM_THREADS=4 nohup .venv/bin/python experiments/03a_generate.py models/SmolLM2-360M-Instruct 5000 300 32 "cloud CPU child container 4 threads, not target hardware" > logs/03a_360.log 2>&1 &
OMP_NUM_THREADS=4 .venv/bin/python experiments/03c_speculative_loop.py models/SmolLM2-360M-Instruct 100 16 "cloud CPU child container 4 threads, not target hardware"
OMP_NUM_THREADS=4 .venv/bin/python experiments/03c_speculative_loop.py models/SmolLM2-360M-Instruct 100 4  "cloud CPU child container 4 threads, not target hardware"
OMP_NUM_THREADS=1 .venv/bin/python experiments/03b_replay.py SmolLM2-360M-Instruct
OMP_NUM_THREADS=1 .venv/bin/python experiments/03d_compare_models.py

# Laptop GPU (pending; NEXT_ACTIONS.md section 1.1):
.venv\Scripts\python.exe experiments\03c_speculative_loop.py models\SmolLM2-135M-Instruct 100 16 "laptop GTX 1650 Ti"

# Tests (numpy only)
python3 -m pytest discoveries/lossless_suffix_speculation/tests/frozen_test_suffix_store.py -q
```

The store size of the 135M generation run (`8000` above) is an inference from the result file (7,712 store
prompts after 288 over-long prompts were dropped, M15), not a saved command line.

## Numbers a re-run should reproduce

| Quantity | 135M | 360M | File |
|---|---|---|---|
| tokens per pass, own answers + context, k = 16 | 2.056 | 1.903 | `results/exp03b_replay_<model>.json` |
| tokens per pass, context only | 1.449 | 1.393 | same |
| gain per decade of store | 0.161 | 0.150 | same (`scaling_fit`) |
| prompts differing from greedy in the real loop | 0 of 100 | 0 of 100 | `results/exp03c_loop_<model>*.json` |
| plain greedy / speculative tok/s on the cloud CPU, k = 16 | 28.3 / 28.7 | 18.3 / 16.0 | same |

## Verified in the freezing session (worker c1)

SHA-256 identity with the live files; `frozen_test_suffix_store.py`: 11 passed (it needs only numpy). The
model-dependent commands were not re-run.
