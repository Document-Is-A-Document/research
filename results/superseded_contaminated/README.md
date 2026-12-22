# Worker q5: contaminated data, superseded

Everything in this folder was measured before the DATA CONTAMINATION NOTICE (experiments/tasks/COMMON.md) reached worker q5
(06:05 UTC, 2026-12-22). The prompts were "the first 200 evaluation stories of at least 40 tokens": 34 of the 200 distinct
prompts came from stories that are verbatim in the train file (hence in the n-gram index), several prompts were repeated,
and the training prompts used to pre-fill the learned guess table included 742 that equal an evaluation prompt. The step-0
leak check scored the evaluation stream without separating the memorised stories. Kept as measured, not to be quoted.
The valid results are in `results/q5_*.json` (prompt sets clean / strict / memorised; see `results/worker_q5_notes.md`).
The timing files here were also produced by the decoder BEFORE its exactness fix (see ../superseded_before_exactness_fix).
