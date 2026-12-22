# UNEXPLAINED ANOMALIES

Generated from the anomaly nodes of `RESEARCH_GRAPH.json` by `implementations/research_controller.py render`. Do not edit by hand. Every number is quoted from the file named beside it; nothing here is a new measurement or a new claim. An anomaly stays here until the experiment in its last line has been run and recorded with `evaluate`.

| ID | Anomaly | Status | Leading explanation tested? |
|---|---|---|---|
| AN1 | The first half of the WikiText-103 test set is 0.28-0.44 bit easier for index-based models | partially_supported | in progress (worker a1) |
| AN2 | The zero-layer two-level model scores worse than the count tier it reads (6.06 vs 5.72) | open | in progress (worker n7, form A) |
| AN3 | Pass time steps up between k = 2 and k = 4 in speculative verification | open | no |
| AN4 | Timing drift of 18-26% inside 'idle' sessions | partially_supported | in progress (worker a1) |
| AN5 | Training loss above evaluation loss on TinyStories | open | no |
| AN6 | Four layers no better than one at 20 M training tokens | open | in progress (workers p1, p4) |

## AN1 — The first half of the WikiText-103 test set is 0.28-0.44 bit easier for index-based models

- **What was observed:** Two-level model at 60 M tokens: 5.194 / 5.474 bits/token on the first / second half (50% index), 5.088 / 5.429 (80% index): 0.28 and 0.34 bit. Count tier: 5.749 on the second half against 5.527 overall; the audit puts the index's half-to-half difference at 0.44 bit and the network's at 0.12.
- **Where:** M18(b): `results/w1_two_level_halves_w1_esc64_d128L2_60M.json` (two-level: 5.194 first half / 5.474 second half); M18(b): `results/w1_two_level_halves_w1_esc64_d128L2_60M_idx80.json` (5.088 / 5.429); M16: `results/exp04e_d128L2_dense.json` (Kneser-Ney 5.749 on the second half against 5.527 on the whole set); M17 correction, M20.5: `research/MATHEMATICAL_RESULTS.md`; findings 4-5: `research/AUDIT_SESSION2.md`; M22a: `results/worker_a1_notes.md` (a quarter to a third of the half-to-half gap of the index-based models is the verbatim overlap (0.35 -> 0.26 bit on clean tokens); the rest is the text)
- **Leading explanation:** Verbatim train/test overlap: 8.7% of first-half test tokens lie in spans of >= 32 tokens that occur verbatim in train, against 4.0% in the second half (M20.5). M20 says this explains part of the anomaly, not all of it.
- **Competing explanations:** Untested candidate (worker c1): the topic mix of the articles in each half. The audit did not inspect what the overlapping passages are.
- **Experiment that would settle it:** Worker a1, item 2: bits/token per half for each model on the tokens OUTSIDE the n = 32 overlap spans (implementations/overlap_mask.py). If the half-to-half gap of index-based models falls to the network's 0.12, overlap is the whole explanation.
- **Why it matters:** Every count-versus-neural comparison on WikiText is affected, and M16 / M17 once compared a whole-test number with a second-half number.
- **Graph edges:** IMPL-a1 derived_from AN1; CE-M20-OVERLAP supports AN1; AN1 derived_from NR-M18B-MIX

## AN2 — The zero-layer two-level model scores worse than the count tier it reads (6.06 vs 5.72)

- **What was observed:** L = 0 (256 parameters): 6.056 bits/token; count tier on the same 80% index: 5.723 (order 4), 5.606 (order 5). Top-1 accuracy is the same (31.5% for both). Replacing the raw share by a Kneser-Ney smoothed prior moves the zero-layer model only to 5.991.
- **Where:** M18(e): `results/exp04g_esc64_prior_L0.json` (6.056 bits/token, top-1 31.5%); M17: `results/exp04g_count_baseline.json` (5.723 / 5.606); M18(e): `results/exp05c_count_only_decode.json` (count-only greedy top-1 31.5%); EXP-04g, prior=2, L=0: `results/exp04g_esc64_knprior_L0.json` (Kneser-Ney smoothed prior, no core: 5.991 bits/token against 6.056 with the raw share, i.e. 0.065 of the 0.33-0.45 bit gap to the count tier (5.723 / 5.606); the file is quoted in no document)
- **Leading explanation:** The head reads the counts through a narrow window: raw order-4 successor shares for 64 candidates and 5 calibration scalars, while Kneser-Ney smooths over all orders and the whole vocabulary; tokens outside the list get no count information (for the 2-layer model they are 23.5% of positions at 11.8 bits each, M18 f) (worker_w1_notes.md, worker_w4_notes.md, IDEAS_ROUND3.md N7: 'multi-order mixing is missing from the cheapest model'). Not isolated by any run.
- **Competing explanations:** Untested candidates (worker c1): under-training of the 5 scalars and the embeddings at 20 M tokens; a loss concentrated in the tail rather than in the ranking of the candidates (the equal top-1 accuracy points that way).
- **Experiment that would settle it:** Split the zero-layer model's loss into in-list and out-of-list positions and compare each with the count tier on the same positions (the split exists for the 2-layer model in experiments/w1_two_level_halves.py); then give the zero-layer head a count tail (experiments/04j_count_tail.py) and multi-order features (worker n7, form A). If head-with-count-tail + multi-order mixing reaches 5.61-5.72, the explanation holds.
- **Why it matters:** It bounds what the cheapest model (hundreds of thousands of tokens/s) can be, and it is the fair fast baseline the Level-1 claims lacked.
- **Graph edges:** IMPL-n7 derived_from AN2; AN2 derived_from R-M18E; AN2 shares_structure_with N7

## AN3 — Pass time steps up between k = 2 and k = 4 in speculative verification

- **What was observed:** Pass time between k = 2 and k = 4: 68 -> 99 ms (SmolLM2-360M), 46 -> 62 ms (135M). alpha at k = 4 in the real loop is 0.23 and 0.42 against 0.16-0.195 in the microbenchmark; the microbenchmark's alpha_by_k is itself non-monotonic (135M: 0.081 at k = 2, 0.140 at k = 4, 0.106 at k = 8).
- **Where:** 'Suspicious' item 1: `results/worker_w5_notes.md` (360M: 68 -> 99 ms; 135M: 46 -> 62 ms); M19: `results/exp03c_loop_SmolLM2-360M-Instruct_k4.json`; M19: `results/exp03c_loop_SmolLM2-360M-Instruct_k16.json`; M15: `results/exp03c_loop_SmolLM2-135M-Instruct.json` (alpha_by_k)
- **Leading explanation:** None in the repository: worker w5 wrote 'cause not investigated'. Candidate offered by worker c1, untested: a threading or kernel-selection threshold in the CPU matrix products when the number of positions passes 4-5.
- **Competing explanations:** Baseline drift between runs (5.6% for plain greedy, up to a factor 2 for alpha at k = 1 between two runs: worker_w5_notes.md item 2).
- **Experiment that would settle it:** One process, interleaved: time a verification pass for 1..8 positions on a fixed cache, with 1 and 4 threads, medians of >= 20 repeats (experiments/03c_speculative_loop.py's alpha microbenchmark with a finer k grid). A step that survives interleaving and moves with the thread count is a kernel threshold; one that disappears was drift.
- **Why it matters:** The best CPU policy predicted by the replay is k = 2 (1.35-1.42x at alpha = 0.1); whether k = 2 sits below the step decides if that policy is real.
- **Graph edges:** AN3 derived_from NR-M15-CPU; IMPL-v1 derived_from AN3

## AN4 — Timing drift of 18-26% inside 'idle' sessions

- **What was observed:** w1: the same always-tail arithmetic at 3,605 and 4,271 tok/s 100 minutes apart (18%). exp05d_same_session: 7 interleaved rounds of one configuration between 3.79 and 4.77 s (26%). w7: always-tail 2,246 -> 3,003 tok/s between runs. w5: plain greedy 18.30 vs 17.33 tok/s (5.6%).
- **Where:** 'Suspicious / caveat': `results/worker_w1_notes.md` (always-tail 3,605 vs 4,271 tok/s 100 minutes apart: 18%); audit finding 3: `results/exp05d_same_session.json` (rounds within one session vary by 26%); caveat 8: `results/worker_w7_notes.md` (repeats differ by ~10% (exact) and ~25% (head-only)); finding 3: `research/AUDIT_SESSION2.md`; M22c: `results/a1_timing_one_session.json` (one-thread, affinity-pinned, interleaved protocol: per-round ratios still vary by +-15-25%, medians are stable; timings are compared only within one process)
- **Leading explanation:** Shared cloud hosts: other tenants and frequency changes on the 4-vCPU containers (RESUME.md: 'containers differ by +-20%'); in some runs the project's own jobs (a training job on the other cores; the audit's scans overlapped the 05e re-run).
- **Competing explanations:** Thread-count settings not enforced in early scripts (audit finding 3: EXP-05 writes threads = 1 as a constant). Untested candidate (worker c1): compilation or cache warm-up inside the first rounds.
- **Experiment that would settle it:** Worker a1, item 3: one process, >= 9 interleaved rounds, best AND median, thread count verified from inside the process. On the laptop (worker r2's kit) the same protocol gives the drift of the target machine. Record the round-by-round times, not only the best.
- **Why it matters:** Best-of-N is optimistic on both sides of a ratio; the withdrawn '10,000 tok/s exact' was a best of 5 (median 9,672).
- **Graph edges:** IMPL-a1 derived_from AN4; AN4 shares_structure_with CE-M20-TIMING

## AN5 — Training loss above evaluation loss on TinyStories

- **What was observed:** TinyStories, d = 128, 20 M tokens: 3.28 bits/token running training loss at the end against 3.10 on the evaluation set. The same sign appears on WikiText (5.41 / 5.23 and 5.31 / 5.19 at 60 M tokens; about 0.2 bit at step 0 in the count-tail runs), where it was read as 'no overfitting'.
- **Where:** 'Failures and things that looked suspicious': `results/worker_w7_notes.md` (3.28 bits/token running training loss vs 3.10 on the evaluation set (d = 128, 20 M tokens)); Reading: `results/worker_w1_notes.md` (WikiText: 5.41 train / 5.23 valid (run B), 5.31 / 5.19 (run E)); item 10: `results/worker_w9_notes.md` (at step 0 training loss is ~0.2 bit above held-out in every run); M18(i): `results/exp06_ts_esc64_prior.json`
- **Leading explanation:** Different conventions: training windows start at random positions and include the first 64 positions with short context, the evaluation scores only positions with >= 64 tokens of context (worker w7: 'I did not verify that this is the whole explanation'). The gap of ~0.2 bit already at step 0 on WikiText supports a convention effect.
- **Competing explanations:** On TinyStories the evaluation set was contaminated (602 of its 1,891 stories verbatim in the train file, 502 of them inside the indexed part: M20.1), which would lower the evaluation loss of an index-based model [the link to this gap is an untested inference of worker c1]; the train file may differ along its length (worker w7: index = first 43.6%, gradient data = the next 13%).
- **Experiment that would settle it:** Score a held-out slice of the TRAIN stream (after the gradient slice) with the evaluation protocol (>= 64 tokens of context) next to the running training loss; do it on the clean data of worker p0. Equal numbers on the train slice and the evaluation set mean the gap is the convention; a remaining gap on raw data that vanishes on clean data was contamination.
- **Why it matters:** 'Training loss stays above validation loss' is used in M18(b) as the evidence that the 80/20 split does not overfit; if the gap is a convention artefact that check is weaker than it reads.
- **Graph edges:** CE-M20-CONTAM contradicts AN5; IMPL-v1 derived_from AN5

## AN6 — Four layers no better than one at 20 M training tokens

- **What was observed:** Two-level, m = 64, same index, 20 M tokens: 1 layer 5.508, 2 layers 5.477, 4 layers 5.485 (seed standard deviation 0.004 from two seeds). Full softmax: 2 layers 6.460, 4 layers 6.391. On TinyStories doubling the training budget beat quadrupling the core (worker_w7_notes.md; contaminated data).
- **Where:** M18(e): `results/exp04g_esc64_prior_L1.json` (5.508); M18(e): `results/exp04g_esc64_prior.json` (5.477); M18(e): `results/exp04g_esc64_prior_L4.json` (5.485); M16: `results/exp04e_d128L4_dense.json` (full softmax: 4 layers 6.391 vs 2 layers 6.460); 'Deeper tiny cores': `research/FAILED_APPROACHES.md`
- **Leading explanation:** Under-training: 20 M tokens is 0.74 pass over the 26.9 M gradient tokens and validation curves were still falling (FAILED_APPROACHES.md: 'Under-trained at this budget'); with the index supplying local statistics, what depth would add needs more data.
- **Competing explanations:** Untested candidates (worker c1): the 128-token context and the index leave little for depth to add at any budget; one learning rate was used for every depth.
- **Experiment that would settle it:** The same depth sweep at budgets of 1e8 tokens and more with a second seed (workers p1 and p4 run long budgets and d = 64 / 128 with 8 layers on TinyStories). If the 4-layer model pulls ahead by more than 0.03 bit with data, it was under-training.
- **Why it matters:** It decides whether quality per multiply-add (BN1) can be bought with depth at all in this family.
- **Graph edges:** IMPL-p1 derived_from AN6; IMPL-p4 derived_from AN6; AN6 derived_from R-M18E
