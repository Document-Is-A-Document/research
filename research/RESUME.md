# RESUME — read this first

Last checkpoint: 2026-12-21 UTC, cloud session 2 (ran overnight in a cloud container while the laptop was off). The work is on git branch `main-io9rgj` of `https://github.com/Document-Is-A-Document/research` (`main` still holds the session-1 checkpoint).

## How to continue in one minute

1. On the laptop: `git fetch origin main-io9rgj && git merge origin/main-io9rgj`.
2. Read `research/CURRENT_STATE.md` (one screen), then `research/NEXT_ACTIONS.md` section 1: the laptop-only measurements are the most valuable next step.
3. Bounds and all measured results with their sources: `research/MATHEMATICAL_RESULTS.md` (M0–M17). Hypothesis graph: `research/RESEARCH_GRAPH.json` (render with `implementations/graph_tool.py`). Every number is also a row in `research/BENCHMARKS.csv`.

## Two environments — do not mix their timings

| | Laptop (target) | Cloud container (session 2) |
|---|---|---|
| Hardware | i5-10300H 4C/8T, GTX 1650 Ti 4 GB, 23.8 GB RAM, NVMe | 4 vCPU Xeon 2.1 GHz, 15 GB RAM, no GPU |
| Python | `.venv/Scripts/python.exe` (3.12, torch 2.6.0+cu124) | `.venv/bin/python` (3.13, torch 2.16.0 CPU path, transformers 5.x) |
| Timings | the only ones that count for the objectives | always labelled "cloud CPU, not target hardware" |

`.venv/`, `models/`, `data/`, `logs/` are not in git. Rebuild data with `experiments/00_download_assets.py`, `04a_tokenize.py gpt2`, `04a_tokenize.py smol`, `04d_bpe8k.py`. Checkpoints (`data/ckpt/*.pt`) are not in git either; the hashed-memory ones are ~0.5 GB each. In the cloud the environment named `research` allows huggingface.co; the Default environment does not.

Cloud lessons: never run two index-building jobs at once (each needs 5–6 GB; three out-of-memory kills happened); keep total threads ≤ 4 or PyTorch slows 5–8×.

## What exists

| Item | Where | Status |
|---|---|---|
| Mandate, metric definitions | `research/OBJECTIVE.md` | done |
| EXP-01 hardware calibration (laptop) | `benchmarks/hardware_calibration.py` → `results/hardware_calibration.json` | done |
| Bounds M0–M11 | `research/MATHEMATICAL_RESULTS.md` | done |
| EXP-02 weight redundancy, 135M and 360M | `experiments/02_weight_redundancy.py` → `results/exp02_*.json` | done (M12) |
| Prior-art survey | `research/PRIOR_ART.md` | written in session 1 by a sub-agent; re-read in session 2; could not be re-verified from the cloud (arXiv unreachable) |
| Suffix-match draft stores | `implementations/suffix_store.py`, `tests/test_suffix_store.py` | tested |
| EXP-03 lossless speculation (135M) | `experiments/03a_generate.py`, `03b_replay.py`, `03c_speculative_loop.py` → `results/exp03*` | done (M15); GPU timing missing |
| Count n-gram tier | `implementations/ngram.py`, `tests/test_ngram.py`, `experiments/04b_ngram_scaling.py` | done (M13) |
| EXP-04c shortlist recall vs pretrained models | `experiments/04c_shortlist.py` → `results/exp04c_*` | done (M14) |
| EXP-04e tiny core ± hashed memory | `experiments/04e_core_memory.py`, `implementations/tiny_lm.py` → `results/exp04e_*` | done at 20 M training tokens (M16) |
| EXP-05 single-thread CPU inference | `implementations/tiny_infer.py`, `tests/test_tiny_infer.py`, `experiments/05_cpu_inference.py` | done on cloud CPU (M16) |
| EXP-04g two-level shortlist output layer | `implementations/escape_lm.py`, `experiments/04g_escape_softmax.py`, `05b_cpu_inference_escape.py` | see CURRENT_STATE for which runs finished (M17) |

All 21 unit tests pass (`python -m pytest tests -q`).

## Key findings so far

See `research/CURRENT_STATE.md` for the table and `research/DISCOVERIES.md` for D1–D11. In one paragraph: exact acceleration of real models tops out near 2× on chat text (2.06 tokens per pass, logarithmic in store size); post-hoc weight compression is worth ~1.2×; count tables are cheap to read but need ~500× more bytes than a neural model of equal quality; the one place a large factor showed up is the output layer of a tiny in-domain core, where an n-gram successor shortlist removes about 70% of the per-token time on a CPU thread without hurting top-1 accuracy. No result has been timed on the laptop yet, so no breakthrough level is final.

## Rules that still bind

Never record a cloud timing as a laptop measurement. Never claim a speed-up without the same-machine baseline and the quality beside it. Mark anything untested as untested. Do not stack factors that were not tested together.
