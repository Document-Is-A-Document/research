# Worker n4 — teacher-compiled soft index (IDEAS_ROUND3 N4)

Branch `main-io9rgj-n4`. **STATUS: IN PROGRESS** (this file is rewritten as runs finish; numbers below are final only where a results file is named). All timings: **cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware**.

Setup line (clean data): `TinyStories CLEAN data identical to the reference` (printed by `experiments/setup_tinystories.sh`, 2026-12-22 02:54 UTC). Everything here is on the CLEAN TinyStories files (de-duplicated by `06a0`); nothing was measured on the contaminated files.

## Design as built (decisions and why)

- **Tokens.** GPT-2 compact ids from `06h` on the clean files: 29,364 ids (SEP = 0, UNK = 1), train stream 391,122,153 tokens, evaluation stream 364,018 tokens (1,888 stories, 1,500,161 bytes, 7 UNK). `06h` overwrote the committed (contaminated-data) `results/exp06h_tinystories_gpt2tok.json`; I restored that file and saved the clean statistics as `results/n4_gpt2tok_clean.json`. The script itself needed no fix.
- **Split of the train stream (no overlap).** Index region `train[0 : n_index]`, `n_index` ≤ 340M. Gradient region `train[340,000,158 : 360,000,158]` (20M tokens, starts at a story start). Held-out stream tokens for index diagnostics and the leak check: the 400k tokens after the gradient region. The evaluation set is used for final numbers only; index variants were chosen on the held-out stream tokens.
- **Teacher.** TinyStories-8M (GPT-Neo d=256, 8 layers), fed per story in the raw-file layout `EOT \n story \n` (w7's finding). Own batched forward pass (`implementations/n4_teacher.py`): output product only over the compact vocabulary (the teacher's mass outside it is 8e-7 on average), top-32 stored per position as uint16/float16.
- **Mapping teacher tokens to student tokens (not in the brief; needed).** The student stream has no newline around the separator, and TinyStories has 4.4 single-newline tokens per story (paragraph breaks are two `\n` tokens), so the teacher's `\n` is ambiguous: only 17% of its mass (weighted) is "end of story". The student's SEP is the raw sequence `\n EOT \n`; the student's `\n` is a newline not followed by EOT. For every position, P(SEP) = p(EOT) + r·p(\n) and P(\n) = (1−r)·p(\n) with r = P_teacher(EOT | prefix + \n): read for free where the text itself continues with `\n`, computed by a one-token probe on the cached keys/values where p(\n) > 0.01 (4.4% of positions), set to 1 elsewhere (mean total-variation error 5e-5). After a newline inside a story the teacher's direct p(EOT) is conditioned away (the student saw `\n`, so the story did not end). Tests: `tests/test_n4_teacher.py`.
- **Soft index = exact generalisation of the project's standard index** (`implementations/soft_index.py::build_soft_cont_index`). The standard index (`escape_lm.build_index`) has raw counts at the 3-token-context level and Kneser–Ney continuation counts below. Soft version: 3-token contexts get expected counts E3(c,w) = Σ over occurrences of the teacher's probability of w, share = E3 / occurrences; 2-token contexts get W2(c,w) = Σ over distinct 3-token contexts (u c) of min(1, E3((u c), w)); 1-token contexts the same from E2. With one-hot "teacher" rows every array equals the standard index (test). Same array layout, so the head, the lookups and the compiled engines are unchanged and decode cost per token is the same.
- **Student.** `escape_lm.Head` unchanged in parameters and distribution (d=128, L=2, m=64, prior=1, context 128), trained for 40M tokens (4,882 steps of 64×128) with the optimiser/schedule of `06d`, seed 0. For the 29,364-token vocabulary the loss is computed with the vocabulary product only at positions whose target is outside the list (`implementations/n4_head.py::logp_fast`: same value and gradient as `Head.logp`, tested).
- **Fair baseline: logit distillation** of the same teacher into the same student with the hard index: loss = (1−w)·CE + w·KL(teacher‖student) over {teacher top-32 tokens} + {rest}, for the exact two-level distribution (`n4_head.py::kd_loss`; with `kd_eps=0.01` the tail softmax is evaluated only where the teacher's top-32 tokens outside the list carry ≥ 1% mass).

## Interim numbers (06:35 UTC, 2026-12-22; final tables follow when the runs finish)

- Teacher pass over the 50M-token index region: 10.4 core-hours (1,338 positions/s per single-thread process, 4 processes with a fifth job on the machine; 5,230 positions/s for one 4-thread process in the profile). Teacher bits/token on those positions 2.09–2.15; on the evaluation set, in student tokens with the students' scoring code: **0.516 bits/byte (all), 0.532 (strict)**, the same as worker p0's independent clean reference for the published 8M model (0.516 / 0.531).
- First run, hard index over 50M tokens (`results/n4_run_H50.json`): **0.745 bits/byte all, 0.766 strict** (3.103 / 3.193 bits per token), true token in the list 91.3%, tail needed on 11.1% of positions.
- Network-free check of the indexes on 200k held-out stream tokens ("count head": the two-level distribution with no network, 6 fitted scalars; bits/token; index bytes trimmed to 64 successors per context):

| index over train[:N] | GB | count-head bits/token |
|---|---|---|
| hard 12.5M / 25M / 50M / 100M / 200M / 340M | 0.109 / 0.178 / 0.282 / 0.450 / 0.703 / 0.987 | 4.520 / 4.378 / 4.247 / 4.134 / 4.044 / 3.981 |
| soft 50M, teacher only (top-16, p ≥ 0.003), unpruned | 1.700 | 4.144 |
| soft 50M, 0.8 teacher + 0.2 actual token, entries with weight ≥ 0.05 | 0.621 | 4.109 |
| soft 50M, same mix, pruned to the hard index's size (weights ≥ 0.1, 0.1, 0.5) | 0.272 | 4.142 |

  So without a network the soft 50M index is worth a hard index of roughly 95–120M tokens (multiplier about 1.9–2.4); pruned to equal bytes it keeps 0.105 of the 0.138 bit. Whether this survives under the trained network is what the runs in progress measure (S50m, S50L, S50u against H50, H100, H200, H340).

(Results, falsifier, caveats: filled in as runs finish.)
