# VERIFIED DISCOVERIES

Generated from `DISCOVERY_LINEAGE.json` by `implementations/research_controller.py render`. Do not edit by hand. This file re-classifies the rows D1-D17 of `DISCOVERIES.md` with the eight classes of RESEARCH_DIRECTIVE.md section XV and the audit status of MATHEMATICAL_RESULTS.md M20. It contains no new measurement and upgrades no claim: where `DISCOVERIES.md` and M20 disagree, M20 and `CURRENT_STATE.md` are followed and the disagreement is listed in `results/worker_c1_notes.md`.

**Breakthrough level currently claimed: none** (CURRENT_STATE.md). No row is classified "potentially original invention" or "demonstrated scalable breakthrough". Every timing in the evidence is a cloud CPU container, not the target laptop, except the hardware constants M0.

Usefulness and novelty are reported separately, as the directive requires.

| # | Classification (directive XV) | Stage reached | Audit status (M20) | Useful? | Novel? |
|---|---|---|---|---|---|
| D1 | proven mathematical result | 1 | stands | high (as a constraint) | none |
| D2 | proven mathematical result | 1 | stands | high (as a constraint) | none |
| D3 | proven mathematical result | 1 | stands | medium | none |
| D4 | experimental observation | 3 | not audited; stands | medium (negative) | none |
| D5 | reproduced discovery | 4 | stands with a pending correction | limited so far | incremental |
| D6 | reproduced discovery | 4 | stands with small corrections | medium (a limit) | incremental |
| D7 | experimental observation | 3 | stands | medium | none |
| D8 | experimental observation | 3 | stands | medium (negative) | none |
| D9 | experimental observation | 4 | Level 1 WITHDRAWN | low as it stands | none |
| D10 | experimental observation | 5 | stands | low-medium (negative) | none |
| D11 | experimental observation | 5 | bits stand, subject to M20.5; Level 1 WITHDRAWN | medium, in the tiny in-domain regime | none in its core |
| D12 | experimental observation | 5 | stands | high (as limits) | none |
| D13 | experimental observation | 5 | stands with a correction | medium | none |
| D14 | experimental observation | 5 | stands | medium | none |
| D15 | verified engineering improvement | 5 | exactness and relative speed stand; Level 1 WITHDRAWN | medium | none claimed |
| D16 | none (claim withdrawn; the figures are measurements on a contaminated evaluation set) | 4 | WITHDRAWN / UNVERIFIED | none until re-measured | none |
| D17 | reproduced discovery | 4 | stands with a pending correction | medium | none |

## D1 — Dense-pass bound on the target laptop

- **Statement that stands:** No scheme that gives every emitted token a full dense pass through more than ~9e7 parameters reaches 10,000 tok/s on this machine; the CPU single-stream limit is ~1.35e6 parameters (M3). At the directive's 50,000 tok/s the same arithmetic gives 1.8e7 and 2.7e5 parameters (M21).
- **Classification:** proven mathematical result. Arithmetic from the constants measured on the laptop (M0).
- **Stage reached:** 1 (Mathematical formulation). A bound, not a candidate method; the later stages do not apply.
- **Audit status (M20):** stands. M20: 'the bounds M0-M11' stand; the reviewer found all hardware constants equal to results/hardware_calibration.json.
- **Usefulness:** high (as a constraint). It decides which inventions are worth building: Path A cannot reach the target on this hardware.
- **Novelty:** none. Not a method (DISCOVERIES.md: 'none of D1-D4 is a new method').
- **Derived from:** M0, M1, M2, M3, M21
- **Experiments:** EXP-01
- **Evidence files:** `results/hardware_calibration.json`, `benchmarks/hardware_calibration.py`
- **Commits:** 5f92c9a 2026-12-22 00:11 (added results/hardware_calibration.json, added benchmarks/hardware_calibration.py, section M0 first written, section M3 first written, row D1 first written in DISCOVERIES.md); c1120a3 2026-12-22 02:38 (section M21 first written, audit corrections (M20))
- **Graph nodes:** P-M3, P-M21, Q1, QA

## D2 — Multi-terabyte models need sparse access

- **Statement that stands:** A dense 2 TB model costs 1,504 s per token here; TB-scale parameters are usable only when each token touches <= 1e-5 of them (M4); at 50,000 tok/s about 3e-8 of a 1 TB store per token, with disk reads requested >= 6 tokens ahead (M21).
- **Classification:** proven mathematical result. Arithmetic from the measured constants M0.
- **Stage reached:** 1 (Mathematical formulation). A bound; the later stages do not apply.
- **Audit status (M20):** stands. M20: 'the bounds M0-M11' stand.
- **Usefulness:** high (as a constraint). It is the envelope of Path D (bottleneck BN2).
- **Novelty:** none. Not a method.
- **Derived from:** M0, M4, M21
- **Experiments:** EXP-01
- **Evidence files:** `results/hardware_calibration.json`
- **Commits:** 5f92c9a 2026-12-22 00:11 (added results/hardware_calibration.json, section M4 first written, row D2 first written in DISCOVERIES.md); c1120a3 2026-12-22 02:38 (section M21 first written, audit corrections (M20))
- **Graph nodes:** P-M4, BN2

## D3 — The vocabulary softmax dominates tiny cores

- **Statement that stands:** For cores small enough for the CPU budget the vocabulary softmax (12.9 M multiply-adds at V = 50,257, d = 256) costs about 5x the whole per-token budget of M3; a shortlist of m candidates costs m*d (M9).
- **Classification:** proven mathematical result. Arithmetic identity.
- **Stage reached:** 1 (Mathematical formulation). Arithmetic; the later stages do not apply.
- **Audit status (M20):** stands. M20: 'the bounds M0-M11' stand.
- **Usefulness:** medium. It motivated the short-list output layer; it is also why the '8x' on TinyStories was a vocabulary factor (M20.2).
- **Novelty:** none. Not a method.
- **Derived from:** M3, M9
- **Experiments:** -
- **Evidence files:** `research/MATHEMATICAL_RESULTS.md`
- **Commits:** 5f92c9a 2026-12-22 00:11 (added research/MATHEMATICAL_RESULTS.md, section M9 first written, row D3 first written in DISCOVERIES.md); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** P-M9

## D4 — Trained weights carry little redundancy beyond their marginal distribution

- **Statement that stands:** SmolLM2-135M: entropy coding of quantised weights saves about 19% at 4 and 8 bits, the weights are not low-rank (88% of rank for 99% of energy) and adjacent layers are uncorrelated (|r| <= 0.017); SmolLM2-360M shows the same picture. Post-hoc weight re-encoding is worth ~1.2-1.3x [ESTIMATE] (M12).
- **Classification:** experimental observation. Measured on two models of one family with the same script in the same session; not an independent reproduction.
- **Stage reached:** 3 (Minimal falsification experiment). Formulated as a null hypothesis (B1) with predictions and measured; there is no prototype to speak of.
- **Audit status (M20):** not audited; stands. The audit covered M13-M19; M20's list of what stands does not name M12. CURRENT_STATE.md lists it as 'Measured on two models'.
- **Usefulness:** medium (negative). It bounds Path B's post-hoc re-encoding (entropy coding, seeds, low-rank, sharing) at ~1.2-1.3x and closes B3.
- **Novelty:** none. Closest prior art: ZipNN and related lossless weight compression (PRIOR_ART.md topic 6).
- **Derived from:** B1 (null hypothesis)
- **Experiments:** EXP-02
- **Evidence files:** `results/exp02_weight_redundancy_SmolLM2-135M-Instruct.json`, `results/exp02_weight_redundancy_SmolLM2-360M-Instruct.json`, `experiments/02_weight_redundancy.py`
- **Commits:** 684bc04 2026-12-21 16:02 (added results/exp02_weight_redundancy_SmolLM2-360M-Instruct.json); 5f92c9a 2026-12-22 00:11 (added results/exp02_weight_redundancy_SmolLM2-135M-Instruct.json, added experiments/02_weight_redundancy.py, section M12 first written, row D4 first written in DISCOVERIES.md)
- **Graph nodes:** B1, R-M12, A4, B2, B3, QB

## D5 — Lossless speculation with free suffix-store drafts: about 2 tokens per weight pass

- **Statement that stands:** On SmolLM2-135M chat answers, drafts from a suffix store of the model's own earlier answers plus the running context certify 2.06 tokens per weight pass (95% CI 1.96-2.15; about 2.01 once 7 duplicated prompts are removed, reviewer's estimate); own-answer text is about twice as useful as human answers; the real loop reproduces greedy output exactly on 100/100 prompts. Wall-clock exists only on a cloud CPU: 1.0-1.2x.
- **Classification:** reproduced discovery. Token counts replicated on a second model by a separate worker session with the same code (D17); arithmetic reproduced by the audit. Not an independent re-implementation.
- **Stage reached:** 4 (Working prototype). Stages 1-4 in order (law M7, predictions, replay, exact loop). Stage 5 is open (no tuned baseline, no target-hardware timing). Evidence also exists for 7 (store size), 8 in the weak sense (second model) and 9 (prior art).
- **Audit status (M20):** stands with a pending correction. M20.7: 7 of 300 test prompts (2.7% of tokens) are token-identical to a store prompt with the identical answer; 2.06 -> about 2.01 [ESTIMATE until worker a1's rerun]. M20.10: human-answer accepted length 0.233.
- **Usefulness:** limited so far. The token-count ceiling is ~2x; on a CPU long drafts cost as much as they save; the laptop GPU timing that would decide a level has not been run.
- **Novelty:** incremental. Stores built from a model's own outputs exist (SuffixDecoding, SSSD). New here: the equal-prompt comparison of own vs human answers and a fitted law for a sub-1B model (DISCOVERIES.md).
- **Derived from:** M7, A1, A2
- **Experiments:** EXP-03
- **Evidence files:** `results/exp03b_replay_SmolLM2-135M-Instruct.json`, `results/exp03c_loop_SmolLM2-135M-Instruct.json`, `results/exp03_gen_SmolLM2-135M-Instruct.json.gz`, `implementations/suffix_store.py`, `experiments/03b_replay.py`, `experiments/03c_speculative_loop.py`
- **Commits:** e3acfea 2026-12-21 13:53 (added results/exp03b_replay_SmolLM2-135M-Instruct.json, added results/exp03_gen_SmolLM2-135M-Instruct.json.gz, added experiments/03b_replay.py, added experiments/03c_speculative_loop.py); 684bc04 2026-12-21 16:02 (added results/exp03c_loop_SmolLM2-135M-Instruct.json, section M15 first written); 2ac02d7 2026-12-21 17:09 (row D5 first written in DISCOVERIES.md); 5f92c9a 2026-12-22 00:11 (added implementations/suffix_store.py); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** A1, R-M15, VD-SPEC, ALG-SUFFIXSPEC, CE-M20-DOLLY
- **Frozen implementation:** `discoveries/lossless_suffix_speculation/` (README with environment and commands, MANIFEST with SHA-256)

## D6 — Scaling law of the speculation gain with store size

- **Statement that stands:** tokens/pass = 1.05 + 0.161 log10(store tokens) over 2.4 decades (3,292 to 931 k tokens); growing the store cannot reach 10x on open-ended answers (never under the logarithmic law; ~5e11 self-generated tokens under the power-law fit, an extrapolation).
- **Classification:** reproduced discovery. The slope was re-measured on SmolLM2-360M (+0.150 per decade) by a separate worker session; fits reproduced by the audit.
- **Stage reached:** 4 (Working prototype). As D5. The scaling experiment itself (stage 7 evidence) covers 2.4 decades and two models.
- **Audit status (M20):** stands with small corrections. M20.10: the smallest store in the fit is 3,292 tokens (M15 and the row say 3.6 k). M20.7 applies.
- **Usefulness:** medium (a limit). It closes store growth as a route past ~2x on open-ended chat answers.
- **Novelty:** incremental. Logarithmic growth is reported for human-corpus stores (REST); the fitted law for self-generated stores on a sub-1B model is the measurement added.
- **Derived from:** D5, A2
- **Experiments:** EXP-03
- **Evidence files:** `results/exp03b_replay_SmolLM2-135M-Instruct.json`, `results/exp03b_replay_SmolLM2-360M-Instruct.json`
- **Commits:** e3acfea 2026-12-21 13:53 (added results/exp03b_replay_SmolLM2-135M-Instruct.json); 684bc04 2026-12-21 16:02 (section M15 first written); 2ac02d7 2026-12-21 17:09 (row D6 first written in DISCOVERIES.md); 4618d65 2026-12-22 00:51 (added results/exp03b_replay_SmolLM2-360M-Instruct.json); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** A2, NR-M15-SCALE, H1

## D7 — Count n-gram tier: quality against corpus size

- **Statement that stands:** Kneser-Ney 5-gram tier on WikiText-103 (GPT-2 BPE): 6.25 bits/token at 117.9 M training tokens, improving 1.24 bits per decade of corpus over 2.07 decades, for about 10 memory reads per token; index 46 bytes per training token.
- **Classification:** experimental observation. One corpus, one implementation (checked against a dictionary reference in tests/test_ngram.py); arithmetic reproduced by the audit.
- **Stage reached:** 3 (Minimal falsification experiment). A measurement of a baseline tier; the scaling relation (stage 7 evidence) is what was measured.
- **Audit status (M20):** stands. M20: 'the count-tier scaling M13' stands, all 25 table cells reproduced. M20.10: 1.38 bits/byte, not 1.37.
- **Usefulness:** medium. It is the exchange rate of 'memory instead of computation' for raw counts: nearly free in compute, poor in bits.
- **Novelty:** none. A measurement of a classical model.
- **Derived from:** G3
- **Experiments:** EXP-04 (04b)
- **Evidence files:** `results/exp04b_ngram_scaling_gpt2.json`, `implementations/ngram.py`, `experiments/04b_ngram_scaling.py`, `tests/test_ngram.py`
- **Commits:** e3acfea 2026-12-21 13:53 (added results/exp04b_ngram_scaling_gpt2.json, added implementations/ngram.py, added experiments/04b_ngram_scaling.py, added tests/test_ngram.py); 684bc04 2026-12-21 16:02 (section M13 first written); 2ac02d7 2026-12-21 17:09 (row D7 first written in DISCOVERIES.md); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** G3, R-M13

## D8 — n-gram successor lists cannot replace a pretrained model's softmax losslessly

- **Statement that stands:** The argmax of SmolLM2-135M is inside 64 order-4 successors on 86.6% of positions and inside 1,024 on 95.7% (126 M-token index); restricting the softmax changes 13% of greedy decisions at m = 64.
- **Classification:** experimental observation. Two models, one index; arithmetic reproduced by the audit.
- **Stage reached:** 3 (Minimal falsification experiment). A falsification experiment for E3 in its post-hoc form.
- **Audit status (M20):** stands. M20: 'shortlist recall on pretrained models M14' stands. M20.10: the recall-vs-index-size series mixes 19,996- and 49,996-position runs.
- **Usefulness:** medium (negative). It closes the post-hoc shortlist for pretrained general models.
- **Novelty:** none. n-gram successor lists as the candidate set of a neural LM are Bengio et al.'s short list (2000); only the recall table is the project's.
- **Derived from:** E3, M9
- **Experiments:** EXP-04 (04c)
- **Evidence files:** `results/exp04c_shortlist_SmolLM2-135M-Instruct_125690275.json`, `results/exp04c_shortlist_SmolLM2-360M-Instruct_125690275.json`, `experiments/04c_shortlist.py`
- **Commits:** e3acfea 2026-12-21 13:53 (added experiments/04c_shortlist.py); 43d7000 2026-12-21 14:27 (added results/exp04c_shortlist_SmolLM2-135M-Instruct_125690275.json, added results/exp04c_shortlist_SmolLM2-360M-Instruct_125690275.json); 684bc04 2026-12-21 16:02 (section M14 first written); 2ac02d7 2026-12-21 17:09 (row D8 first written in DISCOVERIES.md); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** E3, R-M14, CE-M14-GATE, H4

## D9 — Post-hoc 64-candidate shortlist on a tiny in-domain core

- **Statement that stands:** For a 0.4 M-parameter core trained on the same corpus, restricting the output layer to 64 successors left next-token top-1 accuracy unchanged (29.9% vs 29.5%, 20 k positions) in one run timed at 12,670 against 3,688 tok/s on a contended cloud CPU core. The restricted model is not a distribution and 6.5% of its choices differ from the full softmax.
- **Classification:** experimental observation. One run, one seed, contended timing.
- **Stage reached:** 4 (Working prototype). A working prototype exists; the baseline comparison (stage 5) is not like-for-like.
- **Audit status (M20):** Level 1 WITHDRAWN. M20.3: the 3.4x is a post-hoc shortlist with no loss defined; the run was contended and its thread count unverified. The accuracy and tok/s figures remain as measurements of that run.
- **Usefulness:** low as it stands. A speed point for a weak model (1.55 bits/byte) whose outputs differ from the baseline's.
- **Novelty:** none. Bengio et al. (2000); candidate-set output layers in machine translation.
- **Derived from:** D3, D8, E3
- **Experiments:** EXP-04 (04e), EXP-05
- **Evidence files:** `results/exp05_cpu_inference_d128L2_min18.json`, `experiments/05_cpu_inference.py`, `implementations/tiny_infer.py`
- **Commits:** 29ae9a7 2026-12-21 16:29 (added experiments/05_cpu_inference.py, added implementations/tiny_infer.py); 2ac02d7 2026-12-21 17:09 (added results/exp05_cpu_inference_d128L2_min18.json, row D9 first written in DISCOVERIES.md); 63652a8 2026-12-21 18:46 (section M16 first written); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** E3, R-M16-SPEED, CE-M20-TIMING
- **Withdrawn or superseded parts:** The row's 'Level 1' was withdrawn by M20; DISCOVERIES.md already says so.

## D10 — Hashed n-gram memory helps a tiny core, and a count tier absorbs the gain

- **Statement that stands:** Hashed n-gram input memory (4 tables x 2^18 rows) lowers the loss of a 0.4 M-parameter core by 0.235 bit/token at equal core FLOPs and training tokens; the gain disappears once a count-based 5-gram tier is interpolated (5.48 vs 5.49 bits).
- **Classification:** experimental observation. One seed, 20 M training tokens, one corpus.
- **Stage reached:** 5 (Competitive baseline comparison). Stages 1-5 at the 0.4 M-core scale only (baseline: dense core at equal FLOPs, and the count-tier interpolation).
- **Audit status (M20):** stands. M20: 'hashed memory vs counts M16' stands. M20.10: the gain is 0.235 bit (the row says 0.23, M16 says 0.24).
- **Usefulness:** low-medium (negative). At this scale hashed tables learn what counts already know; nothing is known at useful scale.
- **Novelty:** none. Hashed n-gram memory next to a neural core is established; the absorption is a small negative result, not a method.
- **Derived from:** C1, G3
- **Experiments:** EXP-04 (04e)
- **Evidence files:** `results/exp04e_d128L2_dense.json`, `results/exp04e_d128L2_min18.json`, `results/exp04e_d128L2_mout18.json`, `experiments/04e_core_memory.py`, `implementations/tiny_lm.py`
- **Commits:** 43d7000 2026-12-21 14:27 (added experiments/04e_core_memory.py); 684bc04 2026-12-21 16:02 (added results/exp04e_d128L2_dense.json); 29ae9a7 2026-12-21 16:29 (added results/exp04e_d128L2_min18.json, added implementations/tiny_lm.py); 2ac02d7 2026-12-21 17:09 (row D10 first written in DISCOVERIES.md); 4d295a9 2026-12-21 17:45 (added results/exp04e_d128L2_mout18.json); 63652a8 2026-12-21 18:46 (section M16 first written); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** C1, R-M16, F3

## D11 — Two-level output layer with the n-gram successor short list as its head

- **Statement that stands:** A 0.4 M-parameter core with a 64-candidate short-list head, escape unit and count prior scores 5.477 bits/token on WikiText-103 against 6.460 for the same core with a full softmax (0.56-0.64 bit better at 60 M tokens) and 5.61-5.72 for the count tier on the same index. On identical positions it is 0.03-0.13 bit behind a plain mixture of the full-softmax model with the same count tier. Same-container decoding ratios: 1.45x exact, 2.85x head-only (approximate).
- **Classification:** experimental observation. Bits/token measured by the parent and re-measured with a second seed by worker w4 (5.477 / 5.482); the baseline has one seed; the like-for-like timing is still owed.
- **Stage reached:** 5 (Competitive baseline comparison). Stages 1-5 for quality on tiny cores. Held-out evaluation (6) is not clean (variants compared on test; train/test overlap). Evidence also exists for 7 (M18 b-e) and 9 (Bengio et al. 2000).
- **Audit status (M20):** bits stand, subject to M20.5; Level 1 WITHDRAWN. M20.3: 1.38x / 3.07x were not like-for-like; M20.4: behind the mixture; M20.5: 6.4% of test tokens lie in spans that occur verbatim in train; M20.8: the count model alone scores 5.61 at lookup speed; M20.10: the index is 1.49 GB.
- **Usefulness:** medium, in the tiny in-domain regime. Better and cheaper than the same tiny core with a plain softmax; about mixture quality; far from a model of useful ability (1.37 bits/byte against 0.98 for SmolLM2-135M).
- **Novelty:** none in its core. Bengio, Ducharme and Vincent (2000), section 3. Incremental differences: learned escape mass, count prior inside the logits, the exact-greedy test (PRIOR_ART.md 10b).
- **Derived from:** D3, D7, D8, D9, E3
- **Experiments:** EXP-04 (04g), EXP-05 (05b), w1, w4
- **Evidence files:** `results/exp04g_esc64_prior.json`, `results/exp04g_count_baseline.json`, `results/exp05b_cpu_inference_esc64_prior.json`, `results/exp04g_w4_idx_0p8_seed1.json`, `implementations/escape_lm.py`, `experiments/04g_escape_softmax.py`
- **Commits:** 4d295a9 2026-12-21 17:45 (added experiments/04g_escape_softmax.py); 2f7b374 2026-12-21 17:52 (added implementations/escape_lm.py); 63652a8 2026-12-21 18:46 (added results/exp04g_esc64_prior.json); 251dd0e 2026-12-21 19:50 (added results/exp04g_count_baseline.json, added results/exp05b_cpu_inference_esc64_prior.json); 60f5869 2026-12-21 20:20 (section M17 first written, row D11 first written in DISCOVERIES.md); 1d472d4 2026-12-22 02:00 (added results/exp04g_w4_idx_0p8_seed1.json); ba98cf4 2026-12-22 02:02 (section M18 first written); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** E3, ALG-2LEVEL, R-M17, R-M18A, R-M17-SPEED, R-M18B, NR-M18B-MIX, CE-M20-OVERLAP
- **Frozen implementation:** `discoveries/two_level_shortlist_head/` (README with environment and commands, MANIFEST with SHA-256)
- **Withdrawn or superseded parts:** '1.38x (exact greedy) to 3.07x (head-only) faster' and 'exact greedy needs the full vocabulary product on 42% of tokens' in the row: the ratios are superseded (M20.3); the tail rate is 37.9% of teacher-forced test positions in the result file and 42% of free-running tokens in the timing run.

## D12 — Limits of the two-level head

- **Statement that stands:** Its speed advantage shrinks as the core grows (output cost grows as d, core cost as d^2: at d = 256 a short list is worth at most 2.2x); index growth is worth 0.44 bit/token per decade against 0.95-1.01 for raw counts; depth beyond one layer adds nothing at 20 M tokens; on identical positions its quality is 0.03-0.13 bit below a plain mixture at 60 M tokens.
- **Classification:** experimental observation. Four worker sessions, one or two seeds (seed s.d. 0.004 bit from two values).
- **Stage reached:** 5 (Competitive baseline comparison). Stages 1-5; the scaling experiments themselves (stage 7 evidence): core width, index size over 1.5 decades, training tokens.
- **Audit status (M20):** stands. M20: M18 a-e reproduced ('its qualitative limits' stand). M20.4: at d = 256 the mixture comparison was not made on equal terms.
- **Usefulness:** high (as limits). They say where the approach stops: tiny cores, in-domain text; they define bottlenecks BN1 and BN2.
- **Novelty:** none. Measurements; nothing claimed as new.
- **Derived from:** D11
- **Experiments:** w1, w2, w3, w4, EXP-04 (04g)
- **Evidence files:** `results/exp04g_w2_esc64_d256L2.json`, `results/exp04e_w3_d256L2_dense.json`, `results/w4_index_scaling.json`, `results/exp04g_esc64_prior_L4.json`, `results/w1_two_level_halves_w1_esc64_d128L2_60M.json`
- **Commits:** 88963c2 2026-12-21 22:46 (added results/w4_index_scaling.json); 248ac38 2026-12-21 23:12 (added results/exp04e_w3_d256L2_dense.json); 528aa85 2026-12-21 23:18 (added results/exp04g_w2_esc64_d256L2.json); ba98cf4 2026-12-22 02:02 (added results/exp04g_esc64_prior_L4.json, section M18 first written); 28135cc 2026-12-22 02:25 (row D12 first written in DISCOVERIES.md); 544f7fc 2026-12-22 02:28 (added results/w1_two_level_halves_w1_esc64_d128L2_60M.json); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** NR-M18C, NR-M18D, NR-M18B-MIX, R-M18E, BN1, BN2, AN6
- **Withdrawn or superseded parts:** The row's '3.4x at d=128' is the post-hoc shortlist ratio of D9, withdrawn as a level by M20.3; the measured same-container ratios at d = 128 are 1.45x exact and 2.85x head-only.

## D13 — Count-model tail: exact decoding with no vocabulary-sized product

- **Statement that stands:** A Kneser-Ney bigram tail in place of the neural tail costs 0.216 bit/token at m = 64 (5.692 vs 5.477) and 0.16 at m = 256; exact greedy decoding then runs at head-only speed (2.0x the neural-tail exact speed in one session). The learned escape is worth 0.30 bit over a fixed list mass at equal tail.
- **Classification:** experimental observation. One seed; same-session timing of 7 interleaved rounds.
- **Stage reached:** 5 (Competitive baseline comparison). Stages 1-5 (baseline: the neural tail in the same session).
- **Audit status (M20):** stands with a correction. M20.6: the escape is worth 0.30 bit, not 0.51, and the fixed-mass arm is mis-specified as a test of Bengio's form (worker a1 item 5 reruns it properly).
- **Usefulness:** medium. It removes every V*d product from training and decoding at a known cost in bits; it is what makes very large vocabularies affordable (q2).
- **Novelty:** none. Bengio et al. (2000) used the trigram for out-of-list words.
- **Derived from:** D11
- **Experiments:** w9
- **Evidence files:** `results/exp04j_tail_bi64.json`, `results/exp04j_tail_bi256.json`, `results/exp04j_tail_bi64_fixedmass.json`, `results/exp05d_same_session.json`, `implementations/escape_tail_lm.py`, `implementations/tiny_infer_tail.py`
- **Commits:** 1662575 2026-12-21 23:03 (added implementations/escape_tail_lm.py, added implementations/tiny_infer_tail.py); e2925bf 2026-12-21 23:29 (added results/exp04j_tail_bi64.json); 7d5c70d 2026-12-21 23:45 (added results/exp04j_tail_bi256.json); 2c06ff5 2026-12-22 00:59 (added results/exp04j_tail_bi64_fixedmass.json); 60f33d9 2026-12-22 01:38 (added results/exp05d_same_session.json); ba98cf4 2026-12-22 02:02 (section M18 first written); 28135cc 2026-12-22 02:25 (row D13 first written in DISCOVERIES.md); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** ALG-COUNTTAIL, R-M18F
- **Withdrawn or superseded parts:** The row of DISCOVERIES.md (and a line of FAILED_APPROACHES.md) still says 0.51 bit; M20.6 and M18(f) say 0.30.

## D14 — Context-cache candidates and features in the head

- **Statement that stands:** Cache candidates and features from the 128-token window lower the two-level model's loss by 0.156 bit/token (5.321); with a recent-token source 5.304 (seed 0) and 5.306 (seed 1) against 5.477 / 5.482, i.e. -0.173 and -0.177. No decoding path or timing exists.
- **Classification:** experimental observation. Two seeds for the main configuration, in one worker session.
- **Stage reached:** 5 (Competitive baseline comparison). Stages 1-5 for likelihood only; no decoding prototype.
- **Audit status (M20):** stands. M20: 'the four cache-head numbers match the JSON files'; the WikiText overlap caveat M20.5 applies.
- **Usefulness:** medium. -0.17 bit at an unchanged core; for scale, quadrupling the core bought 0.105 bit in M18(c), measured on a different split and budget. Its decoding cost is unknown.
- **Novelty:** none. The neural cache / pointer idea inside a candidate head.
- **Derived from:** D11
- **Experiments:** w6
- **Evidence files:** `results/exp04h_c16_feats.json`, `results/exp04h_c16_feats_recent.json`, `results/exp04h_c16_feats_recent_seed1.json`, `implementations/escape_cache_lm.py`, `experiments/04h_escape_cache.py`
- **Commits:** 35a441b 2026-12-21 22:29 (added implementations/escape_cache_lm.py, added experiments/04h_escape_cache.py); d377946 2026-12-21 23:53 (added results/exp04h_c16_feats.json); 30ce26e 2026-12-22 01:20 (added results/exp04h_c16_feats_recent.json); ba98cf4 2026-12-22 02:02 (section M18 first written); 28135cc 2026-12-22 02:25 (row D14 first written in DISCOVERIES.md); 7a2d689 2026-12-22 02:28 (added results/exp04h_c16_feats_recent_seed1.json); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** ALG-CACHEHEAD, R-M18G, G5, V-CACHE-DECODE
- **Withdrawn or superseded parts:** The row says 'one seed; final notes pending'; M18(g) and the result files hold two seeds.

## D15 — A faster exact engine for tiny models

- **Statement that stands:** tiny_infer_fast.py emits the same tokens as the reference engine on all 537,600 benchmark tokens (50 tests), including an int8-screened full-vocabulary product with a proven error bound that returns the bit-identical argmax; it is about 2x faster than the project's first engine on one cloud CPU thread.
- **Classification:** verified engineering improvement. Exactness is tested and the relative speed was measured in two sessions (w8 and the parent). The improvement is over the project's own first engine only, on cloud CPUs.
- **Stage reached:** 5 (Competitive baseline comparison). Stages 1-5 with the project's own reference engine as the baseline; no external tuned baseline; not timed on the laptop.
- **Audit status (M20):** exactness and relative speed stand; Level 1 WITHDRAWN. M20.3: a speed-up over the project's own first engine is not an efficiency level; '10,500 tok/s exact' was the best of 5 rounds of a partly contended run (median 9,672), in 8k-BPE tokens.
- **Usefulness:** medium. Every later timing of the tiny models uses it; the screen makes the exact full-vocabulary argmax 2.2x cheaper at d = 128 (273 -> 125 microseconds).
- **Novelty:** none claimed. In the family of certified sub-vocabulary decoding (CSV-Decode) and bound-based maximum-inner-product search.
- **Derived from:** D11, A5
- **Experiments:** EXP-07, EXP-05 (05e), w8
- **Evidence files:** `results/exp07_engine_benchmark.json`, `results/exp07b_kernel_variants.json`, `results/exp05e_fast_engine_real_models.json`, `implementations/tiny_infer_fast.py`, `tests/test_tiny_infer_fast.py`
- **Commits:** aeed187 2026-12-21 22:34 (added implementations/tiny_infer_fast.py, added tests/test_tiny_infer_fast.py); 7c94ec2 2026-12-21 23:29 (added results/exp07_engine_benchmark.json); 814e149 2026-12-22 00:02 (added results/exp07b_kernel_variants.json); ba98cf4 2026-12-22 02:02 (added results/exp05e_fast_engine_real_models.json, section M18 first written); 28135cc 2026-12-22 02:25 (row D15 first written in DISCOVERIES.md); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** ALG-INT8SCREEN, R-M18H, A5, X-PIPE
- **Frozen implementation:** `discoveries/exact_fast_engine/` (README with environment and commands, MANIFEST with SHA-256)
- **Withdrawn or superseded parts:** The row's '10,500 tok/s exact and 24,400 head-only ... 15,500 / 57,100 at one layer' are not the values in results/exp05e_fast_engine_real_models.json (best 10,536 / 24,762 and 15,210 / 51,334; medians 9,978 / 24,454 and 14,952 / 50,745): the row quotes an earlier, partly contended run that is not in git.

## D16 — Tiny two-level model against the published TinyStories-1M model

- **Statement that stands:** WITHDRAWN. As measured on the raw files: 0.735 / 0.701 bits/byte against 0.783 for the published 1M model at 7.6-10x its bytes/s. The evaluation set was contaminated (31.8% of its stories verbatim in the train file, hence in the index) and the speed factor is the published model's 50,257-token output layer. 'Better than the published 1M model' is unverified.
- **Classification:** none (claim withdrawn; the figures are measurements on a contaminated evaluation set). M20.1-2.
- **Stage reached:** 4 (Working prototype). A working prototype was compared with published models, but the baseline comparison and the held-out evaluation it relied on are invalid.
- **Audit status (M20):** WITHDRAWN / UNVERIFIED. M20.1: reviewer's proxy puts the leak at 0.06-0.11 bits/byte, as large as the claimed margin (0.048). M20.2: against a 1M-style core with an 8,192-token output the analytic gap is 1.8x at unknown quality. Clean re-run: worker p0; equal-vocabulary baselines: worker p4; sample quality: worker q9.
- **Usefulness:** none until re-measured. The failed result is preserved, as directive XIV requires; worker p0 measures how large the contamination effect was.
- **Novelty:** none. A measurement against published models.
- **Derived from:** D11, D15
- **Experiments:** EXP-06, w7
- **Evidence files:** `results/exp06_summary.json`, `results/exp06a0_tinystories_dedup.json`, `results/worker_w7_notes.md`, `experiments/06a0_tinystories_dedup.py`
- **Commits:** ae69953 2026-12-22 00:18 (added results/exp06_summary.json); 711641d 2026-12-22 01:57 (added results/worker_w7_notes.md); ba98cf4 2026-12-22 02:02 (section M18 first written); 28135cc 2026-12-22 02:25 (row D16 first written in DISCOVERIES.md); c1120a3 2026-12-22 02:38 (added results/exp06a0_tinystories_dedup.json, added experiments/06a0_tinystories_dedup.py, section M20 first written, audit corrections (M20))
- **Graph nodes:** R-M18I, Q2, CE-M20-CONTAM, CE-M20-VOCAB
- **Withdrawn or superseded parts:** The whole row.

## D17 — Lossless speculation replicated on SmolLM2-360M

- **Statement that stands:** All M15 findings replicate on SmolLM2-360M: 1.90 tokens per pass (95% CI 1.80-2.02), +0.150 per decade of store, own answers 1.8x human answers, exact loop on 100/100 prompts; on a cloud CPU the larger model makes speculation slower than plain greedy (0.88x at k = 16).
- **Classification:** reproduced discovery. It is the replication of D5 / D6 on a second model by a separate worker session (same code).
- **Stage reached:** 4 (Working prototype). As D5; this row is the stage-8 evidence in the weak sense.
- **Audit status (M20):** stands with a pending correction. M20.7: 6 test prompts duplicated in the store for the 360M run.
- **Usefulness:** medium. It shows the ~2x ceiling is not a property of one model and that a larger model is slightly less predictable from suffix memory.
- **Novelty:** none. A replication.
- **Derived from:** D5, D6
- **Experiments:** w5
- **Evidence files:** `results/exp03b_replay_SmolLM2-360M-Instruct.json`, `results/exp03c_loop_SmolLM2-360M-Instruct_k16.json`, `results/exp03c_loop_SmolLM2-360M-Instruct_k4.json`, `results/exp03d_compare_SmolLM2-360M-Instruct_vs_SmolLM2-135M-Instruct.json`, `results/worker_w5_notes.md`
- **Commits:** 95862c4 2026-12-22 00:21 (added results/exp03c_loop_SmolLM2-360M-Instruct_k16.json); c0c586a 2026-12-22 00:45 (added results/exp03c_loop_SmolLM2-360M-Instruct_k4.json); 4618d65 2026-12-22 00:51 (added results/exp03b_replay_SmolLM2-360M-Instruct.json); 2aa3469 2026-12-22 00:53 (added results/exp03d_compare_SmolLM2-360M-Instruct_vs_SmolLM2-135M-Instruct.json, added results/worker_w5_notes.md); ba98cf4 2026-12-22 02:02 (section M19 first written); 28135cc 2026-12-22 02:25 (row D17 first written in DISCOVERIES.md); c1120a3 2026-12-22 02:38 (audit corrections (M20))
- **Graph nodes:** R-M19, VD-SPEC, A1, A2, AN3
