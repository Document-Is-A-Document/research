# Worker n4 — teacher-compiled soft index (IDEAS_ROUND3 N4)

## State at stop (2026-12-22 10:32 UTC)

Stopped at the coordinator's request (message from the parent session, 10:29 UTC) before the planned run list was complete. All jobs were killed; nothing is running in this container. Everything below is on the CLEAN TinyStories data; timings are of a cloud CPU child container (4 vCPU), not target hardware.

**Finished and checked** (results files exist, numbers re-read from them; one seed each):

| run | index | index GB (trimmed to 64 per context) | bits/token all / strict | bits/byte all / strict | difference to H50, bits/token (95% bootstrap over stories) |
|---|---|---|---|---|---|
| H50 | hard, 50M tokens | 0.282 | 3.103 / 3.193 | 0.7451 / 0.7656 | - |
| S50m | soft (0.8 teacher + 0.2 actual token), 50M tokens, pruned to the hard index's size | 0.272 | 3.086 / 3.176 | 0.7411 / 0.7616 | −0.016 [−0.020, −0.013] |
| S50L | same, lightly pruned | 0.621 | 3.073 / 3.163 | 0.7380 / 0.7584 | −0.030 [−0.033, −0.026] |
| H200 | hard, 200M tokens | 0.703 | 3.043 / 3.133 | 0.7307 / 0.7514 | −0.060 |
| teacher TinyStories-8M, same tokens and scoring code | - | - | 2.148 / 2.217 | 0.5159 / 0.5317 | - |

Same student everywhere (two-level, d=128, L=2, m=64, 29,364-token GPT-2 compact vocabulary), same 40M gradient tokens (identical windows), convention of 06b (story tokens 2.., divided by all story bytes), 1,888 evaluation stories / 1,641 strict. Files: `results/n4_run_{H50,S50m,S50L,H200}.json`, `results/n4_summary.json`, `results/n4_table.md`, `results/n4_by_context_count_50000000.json`, `results/n4_teacher_evalset_8M.json`.

- **Falsifier of N4 ("multiplier < 2, or < 0.05 bit over hard-50M plus logit distillation"): triggered on the evidence available, with one part unmeasured.** (a) Gain over the hard index of the same 50M tokens is 0.016 bit/token at equal index bytes and 0.030 at 2.2× the bytes: below the 0.05-bit bar already against the baseline WITHOUT distillation, so it cannot be ≥ 0.05 over a baseline that distillation improves. (b) Equivalent corpus multiplier, interpolating between the only two finished hard runs (H50, H200; log-linear): 1.46 (equal bytes) and 1.98 (2.2× bytes); 1.48 and 2.02 on the strict subset. The size-matched index is below 2; the larger one sits on the threshold and costs more bytes than the hard index it equals (bytes multiplier 0.71; size-matched: 1.33). The idea expected about 0.4 bit and a multiplier of 4–10.
- **The distillation baseline itself is NOT finished** (see partial list): there is no final number for hard-50M + logit distillation.
- Mechanism check (finished): the soft index helps where the idea predicted (3-token contexts seen once in the index corpus −0.11 bit/token, seen 2–3 times −0.08 to −0.11) but those are 6.3% of positions; it does nothing for unseen contexts (7.2% of positions; four times more real text gains 0.06 there) and nothing for contexts seen ≥ 256 times (50% of positions). Without a network the same indexes gain 0.105 / 0.138 bit on held-out text (multipliers 1.9 / 2.4); the trained network absorbs most of that.
- Hard-index scaling under this network is about −0.10 bit/token per decade of index tokens (two points), so on this corpus even a true 10× multiplier would be worth about 0.1 bit.
- Teacher pipeline (finished, tested): 50M index positions in 10.4 core-hours, 20M gradient positions in 4.4 core-hours; matches the HF module exactly on a cross-check and matches worker p0's clean reference for the published 8M model (0.516 / 0.531 bits/byte).
- Code and tests (finished): `implementations/n4_teacher.py`, `soft_index.py`, `n4_head.py`, `n4_common.py`; `experiments/n4a`–`n4f`, `n4_queue.py`; `tests/test_n4_*.py`. The whole suite passed at 08:58 UTC (133 tests); no code changed after that except the summary script.

**Partial (files kept, labelled `"status": "PARTIAL ..."`, training curves only, NO final evaluation; not results):**

| run | what it was | stopped at step (of 4,882) | running train loss there, bits/token (H50 at the same step) |
|---|---|---|---|
| H100 | hard index, 100M tokens | 3,250 | 3.259 (3.294) |
| S50u | soft index, teacher only, unpruned (the idea as literally specified; 1.70 GB) | 3,250 | 3.266 (3.294) |
| H50kd5 | hard-50M + logit distillation, w = 0.5 | 2,250 | 3.314 (3.407) |
| H50kd9 | hard-50M + logit distillation, w = 0.9 | 1,750 | 3.409 (3.502) |

These are running averages of the training loss on training windows, given only to show where the runs stood; they are not evaluation numbers and no conclusion rests on them. Checkpoints of step 3,000 / 2,000 / 1,000 are in `data/ckpt/` of this container (not in git).

**Not started:** hard runs at 340M, 25M, 12.5M tokens (indexes built, held-out diagnostics in `results/n4_index_hard_*.json`); soft runs at 25M and 12.5M tokens (indexes built: `results/n4_index_softm8M_{25M,12.5M}_*.json`); raw-count control run; soft index + distillation; second seeds; same-session decode timing (script `experiments/n4d_decode_timing.py` written and smoke-tested, never run for the record, so **no timing is reported**). The TinyStories-28M teacher pass over the first 12.5M tokens was at 4.6M positions (957 positions/s on one thread, contended) when stopped; its partial memmaps are in `data/n4/` only.

**Caveats on what is finished:** one seed per run (differences are 4–8 bootstrap standard errors over stories, but seed noise was not measured here; w4 measured about 0.004 bit on WikiText); the corpus multiplier rests on two hard points; index variants were chosen on held-out train-stream tokens, never on the evaluation set; the teacher was trained on the whole train file (including the gradient region), as in any distillation from a published model; the teacher gives story openings with names little probability even after the first-token fix (see below); the soft index cost 10.4 core-hours of teacher time that the hard index does not need.

**What it means for the project's goal:** on this evidence a teacher-compiled index is a real but small effect, 0.004–0.007 bits/byte at unchanged decode cost, against a 0.23 bits/byte gap between this student and its teacher. It is not a route to large gains at matched quality; whether logit distillation is the better use of the same teacher was the open comparison when the work stopped.

---

(The sections below are the working notes as they stood at 08:45 UTC; the table and falsifier statement above supersede the interim wording.)

Branch `main-io9rgj-n4`. **STATUS: STOPPED at 10:32 UTC on 2026-12-22 (see "State at stop" above).** All timings: **cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware**.

Setup line (clean data): `TinyStories CLEAN data identical to the reference` (printed by `experiments/setup_tinystories.sh`, 2026-12-22 02:54 UTC). Everything here is on the CLEAN TinyStories files (de-duplicated by `06a0`); nothing was measured on the contaminated files.

## Design as built (decisions and why)

- **Tokens.** GPT-2 compact ids from `06h` on the clean files: 29,364 ids (SEP = 0, UNK = 1), train stream 391,122,153 tokens, evaluation stream 364,018 tokens (1,888 stories, 1,500,161 bytes, 7 UNK). `06h` overwrote the committed (contaminated-data) `results/exp06h_tinystories_gpt2tok.json`; I restored that file and saved the clean statistics as `results/n4_gpt2tok_clean.json`. The script itself needed no fix.
- **Split of the train stream (no overlap).** Index region `train[0 : n_index]`, `n_index` ≤ 340M. Gradient region `train[340,000,158 : 360,000,158]` (20M tokens, starts at a story start). Held-out stream tokens for index diagnostics and the leak check: the 400k tokens after the gradient region. The evaluation set is used for final numbers only; index variants were chosen on the held-out stream tokens.
- **Teacher.** TinyStories-8M (GPT-Neo d=256, 8 layers), fed per story in the raw-file layout `EOT \n story \n` (w7's finding). Own batched forward pass (`implementations/n4_teacher.py`): output product only over the compact vocabulary (the teacher's mass outside it is 8e-7 on average), top-32 stored per position as uint16/float16.
- **Mapping teacher tokens to student tokens (not in the brief; needed).** The student stream has no newline around the separator, and TinyStories has 4.4 single-newline tokens per story (paragraph breaks are two `\n` tokens), so the teacher's `\n` is ambiguous: only 17% of its mass (weighted) is "end of story". The student's SEP is the raw sequence `\n EOT \n`; the student's `\n` is a newline not followed by EOT. For every position, P(SEP) = p(EOT) + r·p(\n) and P(\n) = (1−r)·p(\n) with r = P_teacher(EOT | prefix + \n): read for free where the text itself continues with `\n`, computed by a one-token probe on the cached keys/values where p(\n) > 0.01 (4.4% of positions), set to 1 elsewhere (mean total-variation error 5e-5). After a newline inside a story the teacher's direct p(EOT) is conditioned away (the student saw `\n`, so the story did not end). Tests: `tests/test_n4_teacher.py`.
- **Soft index = exact generalisation of the project's standard index** (`implementations/soft_index.py::build_soft_cont_index`). The standard index (`escape_lm.build_index`) has raw counts at the 3-token-context level and Kneser–Ney continuation counts below. Soft version: 3-token contexts get expected counts E3(c,w) = Σ over occurrences of the teacher's probability of w, share = E3 / occurrences; 2-token contexts get W2(c,w) = Σ over distinct 3-token contexts (u c) of min(1, E3((u c), w)); 1-token contexts the same from E2. With one-hot "teacher" rows every array equals the standard index (test). Same array layout, so the head, the lookups and the compiled engines are unchanged and decode cost per token is the same.
- **Student.** `escape_lm.Head` unchanged in parameters and distribution (d=128, L=2, m=64, prior=1, context 128), trained for 40M tokens (4,882 steps of 64×128) with the optimiser/schedule of `06d`, seed 0. For the 29,364-token vocabulary the loss is computed with the vocabulary product only at positions whose target is outside the list (`implementations/n4_head.py::logp_fast`: same value and gradient as `Head.logp`, tested).
- **Fair baseline: logit distillation** of the same teacher into the same student with the hard index: loss = (1−w)·CE + w·KL(teacher‖student) over {teacher top-32 tokens} + {rest}, for the exact two-level distribution (`n4_head.py::kd_loss`; with `kd_eps=0.01` the tail softmax is evaluated only where the teacher's top-32 tokens outside the list carry ≥ 1% mass).

## Interim result (08:45 UTC, 2026-12-22; 4 of ~17 runs finished; final tables follow)

Same student (d=128, L=2, m=64, 29,364-token vocabulary), same 40M gradient tokens (same windows), seed 0; bits/token of story tokens 2.. on the clean evaluation set (all 1,888 stories / strict 1,641):

| run | index | index GB (trimmed to 64 per context) | bits/token all | bits/byte all | bits/token strict | bits/byte strict | true token in list |
|---|---|---|---|---|---|---|---|
| H50 | hard, 50M tokens | 0.282 | 3.103 | 0.7451 | 3.193 | 0.7656 | 91.3% |
| S50m | soft (0.8 teacher + 0.2 actual token), 50M tokens, pruned to the hard index's size | 0.272 | 3.086 | 0.7411 | 3.176 | 0.7616 | 91.9% |
| S50L | same, lightly pruned | 0.621 | 3.073 | 0.7380 | 3.163 | 0.7584 | 92.2% |
| H200 | hard, 200M tokens | 0.703 | 3.043 | 0.7307 | 3.133 | 0.7514 | 92.4% |
| teacher (TinyStories-8M) | - | - | 2.148 | 0.5159 | 2.217 | 0.5317 | - |

- Paired differences to H50 (bootstrap over stories, 95%): S50m −0.016 [−0.020, −0.013], S50L −0.030 [−0.033, −0.026] bits/token; H200 −0.060. The same on the strict subset (−0.017, −0.030).
- **Falsifier status (provisional, until H100/H340 and the distillation runs finish): triggered.** Corpus multiplier by interpolation between H50 and H200: 1.5 (size-matched) and 2.0 (2.2× the bytes); the gain over the plain hard index is 0.016–0.030 bit, below the 0.05-bit bar even before distillation is added to the baseline. The idea's expectation was about 0.4 bit.
- Why (`results/n4_by_context_count_50000000.json`): the soft index helps where the idea said it would (3-token contexts seen once in the index corpus: −0.11 bit/token; seen 2–3 times: −0.08 to −0.11), but those are 6.3% of positions; it does nothing for unseen contexts (7.2% of positions; H200 gains −0.06 there) and nothing for contexts seen ≥ 256 times (50% of positions); and even on the rare contexts four times more real text does better (−0.18 to −0.20). The network also absorbs most of what the index gains without it: on the network-free count head the same indexes gain 0.105 and 0.138 bit.
- Hard-index scaling under this network is only about −0.10 bit/token per decade of index tokens here (H50 → H200), so even a true 10× corpus multiplier would be worth 0.1 bit on this corpus, not 0.4.

Supporting numbers:

- Teacher passes: index region 50M positions in 10.4 core-hours, gradient region 20M positions in 4.4 core-hours (2 threads). Teacher bits/token on those positions 2.09–2.15; on the evaluation set, in student tokens with the students' scoring code: 0.516 bits/byte (all), 0.532 (strict), the same as worker p0's independent clean reference for the published 8M model (0.516 / 0.531).
- Network-free check of the indexes on 200k held-out stream tokens ("count head": the two-level distribution with no network, 6 fitted scalars; bits/token; index bytes trimmed to 64 successors per context):

| index over train[:N] | GB | count-head bits/token |
|---|---|---|
| hard 12.5M / 25M / 50M / 100M / 200M / 340M | 0.109 / 0.178 / 0.282 / 0.450 / 0.703 / 0.987 | 4.520 / 4.378 / 4.247 / 4.134 / 4.044 / 3.981 |
| soft 50M, teacher only (top-16, p ≥ 0.003), unpruned | 1.700 | 4.144 |
| soft 50M, 0.8 teacher + 0.2 actual token, entries with weight ≥ 0.05 (S50L) | 0.621 | 4.109 |
| soft 50M, same mix, pruned to the hard index's size (weights ≥ 0.1, 0.1, 0.5) (S50m) | 0.272 | 4.142 |

(Results, falsifier, caveats: completed as runs finish.)
