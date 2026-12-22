# Worker q5: produced by the decoder BEFORE the exactness fix, superseded

These timing runs (clean / strict / memorised prompts, 06:21-06:38 UTC, 2026-12-22) are the ones in which the equality
check failed for the first time: 1 of 4,400 compared sequences of `spec:chain4:self0:gt+s16` (clean run) and 1 of 2,800 of
`spec:chain4:index:lt+s16` (strict run) differed from the single-thread engine (`all_outputs_identical_to_fast_engine:
false`). Cause and fix: `results/worker_q5_notes.md`, section "Exactness"; the decoder of these runs is
`git show 139b49e:implementations/spec_decode.py`. `results/q5_exactness_stress_q5_d128L1_40M_BEFORE_FIX.json` is a
14-minute run of that decoder made afterwards to measure the failure rate (3 of 507,522 sequences).
Kept as the record of the failure; the timings themselves are superseded by the runs made with the fixed decoder.
