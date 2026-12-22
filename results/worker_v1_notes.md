# Worker v1 notes: three replication / falsification checks (V-D256-MIX, AN3, AN5)

Branch `main-io9rgj-v1`. Container: cloud CPU child container, 4 vCPU, 15 GB RAM, no GPU.
**Every timing below is "cloud CPU child container, not target hardware".** Bits/token and token counts are
hardware-independent. All times UTC, 2026-12-22. Sections are added as items finish; a section that is not there
yet has not been run.

## Status

| Item | State |
|---|---|
| 1. V-D256-MIX (two-level against a plain mixture at d = 256) | both d = 256 models training since 06:53 (2 threads each) |
| 2. AN3 (pass time against draft length) | script written (`experiments/v1_an3_pass_time.py`); runs when the machine is idle |
| 3. AN5 (training loss above evaluation loss, TinyStories) | code written (`experiments/v1_an5_gap.py`, `implementations/v1_scoring.py`, `steplog=1` in 06d); data downloaded |

## Setup

- `bash experiments/setup_cloud.sh` (06:47-06:54): 247 tests passed. Tokenisation identical to the reference
  (`results/exp04a_tokenize_bpe8k.json`): train 134,705,784 / validation 281,272 / test 321,519 tokens;
  `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b2...fdd7592` (the value in worker w2's notes).
- TinyStories setup: see item 3.

## Code added or changed (nothing under `research/`, no existing result file, no default behaviour)

| File | What |
|---|---|
| `experiments/v1_an3_pass_time.py` | item 2: interleaved pass-time benchmark, one process, 1 and 4 threads |
| `implementations/v1_scoring.py`, `tests/test_v1_scoring.py` (17 tests) | item 3: the evaluation and the training protocol as functions with per-token metadata |
| `experiments/v1_an5_gap.py` | item 3: the decomposition |
| `experiments/06d_tinystories_escape.py` | new option `steplog=1` (default 0 = unchanged; the training trajectory is the same with it): per-step, per-position training loss and batch window starts to `data/dump/` |
