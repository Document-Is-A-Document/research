# Worker p8 — EXP-08: speed/quality frontier of the two-level family on TinyStories (IN PROGRESS)

Branch `main-io9rgj-p8`. Every timing: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.

Status (2026-12-22 02:50 UTC): setup done, code written and tested, trainings running two at a time (2 threads each).
No result yet. This file is rewritten as runs finish.

Setup: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"**
(index: 200,000,000 tokens, 0.812 GB, built in 88 s). `python -m pytest tests -q`: 99 passed (94 existing + 5 new).
The setup script rewrote `results/exp06_index_200000000.json` (timing fields only); restored with `git checkout`.

New files so far: `experiments/08a_tinystories_count_tail.py`, `experiments/08c_tinystories_frontier_timing.py`,
`experiments/08d_tinystories_frontier_table.py`, `experiments/08_run_p8_queue.sh`; `generate_tail_fast` appended to
`implementations/tiny_infer_tail.py` (existing function untouched); 5 tests appended to `tests/test_tail.py`.
