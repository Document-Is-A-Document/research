# HYPOTHESES

Generated from `RESEARCH_GRAPH.json` by `implementations/research_controller.py render`. Do not edit by hand.

154 nodes (5 algorithm, 6 anomaly, 3 bottleneck, 4 combined_invention, 8 counterexample, 49 hypothesis, 37 implementation, 9 negative_result, 7 proposition, 5 question, 20 result, 1 verified_discovery), 221 typed edges. Paths: A exact execution, B representational transformation, C new architecture, D knowledge-computation decoupling. Classification and stage follow RESEARCH_DIRECTIVE.md section XV; a stage is the highest one for which the node cites evidence, and `selection` values are priors (judgments), not measurements.

## Status overview

| ID | Type | Path | Status | Classification | Stage | Title |
|---|---|---|---|---|---|---|
| A1 | hypothesis | A | partially_supported | reproduced discovery | 4 | How many final tokens can one weight pass of an unchanged model certify? |
| A2 | hypothesis | A | supported | reproduced discovery | 4 | Does a datastore built from the model's OWN outputs raise acceptance, and how does acceptance scale with store size? |
| A3 | hypothesis | A | deferred | speculative insight | 2 | Can remaining layers be provably skipped once the argmax is certain? |
| A4 | hypothesis | A | partially_supported | experimental observation | 3 | Can lossless entropy coding of weights cut memory traffic? |
| A5 | hypothesis | A | proposed | speculative insight | 2 | Can the exact argmax over the vocabulary be found without the full V*d product? |
| A6 | hypothesis | A | deferred | speculative insight | 2 | Does Jacobi fixed-point iteration make exact greedy decoding parallel? |
| B1 | hypothesis | B | supported | experimental observation | 3 | Do trained weights contain exploitable redundancy beyond quantisation? |
| B2 | hypothesis | B | deferred | speculative insight | 2 | Can weights be regenerated from seeds faster than they can be read? |
| B3 | hypothesis | B | refuted | experimental observation | 3 | Can one shared block plus small per-layer deltas replace L distinct layers? |
| B4 | hypothesis | B | supported | mathematical conjecture | 1 | What is the minimum storage for the knowledge in a multi-TB model? |
| B5 | hypothesis | B | proposed | speculative insight | 2 | Do tensor-train/Kronecker factorisations of embeddings keep quality? |
| C1 | hypothesis | D | partially_supported | experimental observation | 5 | Can a tiny in-cache dense core plus a very large sparsely-read hashed n-gram memory beat a dense model at equal bytes touched per token? |
| C2 | hypothesis | C | proposed | speculative insight | 2 | Can product-quantised lookup replace matrix multiplication in the core? |
| C3 | hypothesis | C | proposed | speculative insight | 2 | Can tree-routed feed-forward layers cut MLP cost to log time? |
| C4 | hypothesis | C | proposed | speculative insight | 2 | Is a constant-state recurrent core better than attention at the 1-5M parameter scale? |
| C5 | hypothesis | C | selected | speculative insight | 2 | Can a large model run once per K tokens with a tiny decoder emitting the K tokens? |
| C6 | hypothesis | C | proposed | speculative insight | 2 | Can binary hypervector algebra (XOR/popcount) carry language modelling? |
| D1 | proposition | none | supported | proven mathematical result | 1 | How many tokens can be sampled in parallel without changing the distribution? |
| D2 | hypothesis | C | proposed | speculative insight | 2 | Can a small autoregressive head emit k tokens from one trunk state? |
| D3 | hypothesis | A | refuted | experimental observation | 3 | Can runs of deterministic tokens be emitted in one step from memory? |
| D4 | hypothesis | C | proposed | speculative insight | 2 | Can a plan be expanded in parallel segments? |
| E1 | hypothesis | C | partially_supported | experimental observation | 3 | Can compute be spent in proportion to surprisal? |
| E2 | hypothesis | B | proposed | speculative insight | 2 | Can MLP rows that will be inactive be skipped before they are read? |
| E3 | hypothesis | C | partially_supported | experimental observation | 5 | Can the vocabulary softmax be restricted to candidates proposed by memory? |
| E4 | hypothesis | B | proposed | speculative insight | 2 | How often is the final greedy token already decided at an intermediate layer? |
| E5 | hypothesis | D | proposed | speculative insight | 2 | Can attention over very long contexts be replaced by index lookups? |
| F1 | hypothesis | B | selected | speculative insight | 2 | Can a large model's behaviour be distilled into core + memory rather than into a small dense net? |
| F2 | hypothesis | B | proposed | speculative insight | 2 | Can regular behaviour be compiled into explicit programs? |
| F3 | hypothesis | D | selected | speculative insight | 2 | Do facts and skills separate, so that a small core holds skills and memory holds facts? |
| G1 | hypothesis | D | selected | speculative insight | 2 | Can TB-scale parameters live on SSD and be paged sparsely at interactive rates? |
| G2 | proposition | D | supported | proven mathematical result | 1 | How large a RAM-resident memory can be consulted at 10k tok/s? |
| G3 | hypothesis | D | supported | experimental observation | 5 | How much does a count-based infinity-gram tier add to a neural core? |
| G4 | hypothesis | D | selected | speculative insight | 2 | Can learning be done by writing to memory instead of gradient descent? |
| G5 | hypothesis | D | proposed | speculative insight | 2 | Can the context itself be indexed so that 1M-token contexts cost O(log T) per token? |
| H1 | hypothesis | A | refuted | experimental observation | 3 | Is generated text 'decision-sparse'? |
| H2 | hypothesis | A | deferred | speculative insight | 1 | Can hidden-state computation be memoised across contexts? |
| H3 | hypothesis | C | proposed | speculative insight | 2 | Can a fixed random dynamical system with a trained readout model language? |
| H4 | hypothesis | C | refuted | experimental observation | 3 | Can upper reasoning tiers run asynchronously, only on prediction error? |
| H5 | hypothesis | B | proposed | speculative insight | 2 | Can a model be partially evaluated with respect to a fixed context? |
| H6 | hypothesis | A | refuted | mathematical conjecture | 1 | Is there a certificate that a drafted token is correct that is cheaper than the forward pass? |
| Q1 | question | none | open | none | 0 | Can 50,000 useful tokens/s of general-purpose quality run on the target laptop? |
| Q2 | question | none | open | none | 0 | Was the reported ~8x on small models a constant factor, a scaling relation, or an artefact? |
| Q3 | question | none | open | none | 0 | Which of the project's results and running ideas are new relative to published work? |
| QA | question | A | open | none | 0 | How far can exact execution of existing models go on this hardware? |
| QB | question | B | open | none | 0 | What does transforming an existing model's representation buy beyond quantisation? |
| P-M3 | proposition | none | stands | proven mathematical result | 1 | Largest dense model at 10,000 tok/s on the laptop (M3; discovery D1) |
| P-M4 | proposition | D | stands | proven mathematical result | 1 | Multi-terabyte models: dense evaluation impossible, sparse access forced (M4; discovery D2) |
| P-M9 | proposition | C | stands | proven mathematical result | 1 | Output-layer arithmetic (M9; discovery D3) |
| P-M7 | proposition | A | stands | proven mathematical result | 1 | Lossless speculation law (M7) |
| P-M21 | proposition | none | stands | proven mathematical result | 1 | Budgets at 50,000 tok/s on the target laptop (M21) |
| BN1 | bottleneck | C | open | proven mathematical result | 1 | Deficit (i): quality per multiply-add of the per-token core |
| BN2 | bottleneck | D | open | proven mathematical result | 1 | Deficit (ii): quality per byte read of a memory touched at <= 1e-5 per token |
| BN3 | bottleneck | C | open | proven mathematical result | 1 | Deficit (iii): heavy computation amortised over many tokens or moved off the critical path |
| ALG-2LEVEL | algorithm | C | stands_with_correction | experimental observation | 5 | Two-level output layer with the n-gram successor short list as its head |
| ALG-COUNTTAIL | algorithm | C | stands_with_correction | experimental observation | 5 | Count-model (Kneser-Ney bigram) tail: no vocabulary-sized product anywhere |
| ALG-CACHEHEAD | algorithm | C | stands | experimental observation | 5 | Context-cache candidates and features in the short-list head |
| ALG-INT8SCREEN | algorithm | A | stands | verified engineering improvement | 5 | Faster exact engine with an int8-screened full-vocabulary product |
| ALG-SUFFIXSPEC | algorithm | A | stands_with_correction | reproduced discovery | 4 | Lossless speculative loop with free suffix-store drafts |
| R-M12 | negative_result | B | stands | experimental observation | 3 | M12: trained weights carry little redundancy beyond their marginal distribution |
| R-M13 | result | D | stands_with_correction | experimental observation | 3 | M13: count n-gram tier, quality against corpus size |
| R-M14 | negative_result | B | stands_with_correction | experimental observation | 3 | M14: n-gram successor lists do not contain a pretrained model's argmax often enough |
| CE-M14-GATE | counterexample | B | stands | experimental observation | 3 | M14 gating table: count-tier confidence does not identify where the model can be skipped |
| R-M15 | result | A | stands_with_correction | reproduced discovery | 4 | M15: lossless speculation with free suffix-store drafts certifies about 2 tokens per weight pass |
| NR-M15-SCALE | negative_result | A | stands_with_correction | reproduced discovery | 4 | M15: the gain grows only logarithmically with store size |
| CE-M15-EMIT | counterexample | A | stands | reproduced discovery | 3 | M15: emitting the stored successor without a model pass is never exact at useful coverage |
| NR-M15-CPU | negative_result | A | stands | experimental observation | 5 | M15/M19: on a CPU long drafts cost as much as they save |
| R-M16 | result | D | stands_with_correction | experimental observation | 5 | M16: hashed n-gram memory helps a tiny core, and the count tier absorbs the gain |
| R-M16-SPEED | result | C | withdrawn | none | 4 | M16 timing: post-hoc 64-candidate shortlist on a tiny core, 12,670 vs 3,688 tok/s |
| R-M17 | result | C | stands_with_correction | experimental observation | 5 | M17: two-level short-list head on a 0.4 M-parameter core, bits per token |
| R-M17-SPEED | result | C | superseded | none | 4 | M17 timing ratios of the two-level head (1.38x exact, 3.07x head-only) |
| R-M18B | result | C | stands_with_correction | experimental observation | 5 | M18(b): at 60 M training tokens the head keeps a 0.56-0.64 bit lead over the full softmax |
| NR-M18B-MIX | negative_result | C | stands | experimental observation | 5 | M18(b): on identical positions the two-level head is slightly behind a plain mixture |
| NR-M18C | negative_result | C | stands | experimental observation | 5 | M18(c): the short list's speed advantage shrinks as the core grows |
| NR-M18D | negative_result | D | stands | experimental observation | 5 | M18(d): index growth is worth only 0.44 bit per decade to the two-level model |
| R-M18E | result | C | stands | experimental observation | 5 | M18(e): core-size ablation at 20 M tokens |
| R-M18A | result | C | stands | experimental observation | 3 | M18(a): run-to-run noise of the two-level model |
| R-M18F | result | C | stands_with_correction | experimental observation | 5 | M18(f): count-model tail in place of the neural tail |
| R-M18G | result | C | stands | experimental observation | 5 | M18(g): context cache in the head |
| R-M18H | result | A | stands | experimental observation | 5 | M18(h): faster exact engine |
| R-M18I | result | C | withdrawn | none | 5 | M18(i): tiny two-level model against the published TinyStories models |
| R-M19 | result | A | stands_with_correction | reproduced discovery | 4 | M19: lossless speculation replicated on SmolLM2-360M |
| VD-SPEC | verified_discovery | A | stands_with_correction | reproduced discovery | 4 | Lossless speculation with free suffix-store drafts: about 2 tokens per weight pass, exact, logarithmic in store size, on two models |
| CE-M20-CONTAM | counterexample | none | stands | experimental observation | 3 | Audit finding 1: the TinyStories evaluation set was not unseen text |
| CE-M20-VOCAB | counterexample | none | stands | proven mathematical result | 1 | Audit finding 2: the TinyStories speed factor was the published model's vocabulary |
| CE-M20-TIMING | counterexample | none | stands | experimental observation | 3 | Audit finding 3: the speed ratios of M16 / M17 were not like-for-like |
| CE-M20-OVERLAP | counterexample | none | stands | experimental observation | 3 | Audit finding 5: WikiText-103 test shares long verbatim passages with train |
| CE-M20-DOLLY | counterexample | none | stands | experimental observation | 3 | Audit finding 7: Dolly test and store prompts are not disjoint in content |
| N1 | hypothesis | C | proposed | speculative insight | 2 | Lagged heavy lane |
| N2 | hypothesis | C | proposed | speculative insight | 2 | Activation-addressed sparse-stream core |
| N3 | hypothesis | D | proposed | speculative insight | 2 | Neural-key successor index |
| N4 | hypothesis | D | proposed | speculative insight | 2 | Teacher-compiled soft index |
| N5 | hypothesis | C | proposed | speculative insight | 2 | Phrase vocabulary with spell-out escape |
| N6 | hypothesis | D | proposed | speculative insight | 2 | Topic-paged index (working-set law) |
| N7 | hypothesis | C | proposed | speculative insight | 2 | Context-mixing head with no matrix product |
| N8 | hypothesis | C | proposed | speculative insight | 2 | Stateless on-demand core |
| N9 | hypothesis | C | proposed | speculative insight | 2 | Linear-cost lookup core (C2 refined) |
| X-PIPE | hypothesis | A | proposed | speculative insight | 2 | Speculative pipelined decoding of one stream on idle cores |
| AN1 | anomaly | none | partially_supported | experimental observation | 3 | The first half of the WikiText-103 test set is 0.28-0.44 bit easier for index-based models |
| AN2 | anomaly | C | open | experimental observation | 3 | The zero-layer two-level model scores worse than the count tier it reads (6.06 vs 5.72) |
| AN3 | anomaly | A | open | experimental observation | 3 | Pass time steps up between k = 2 and k = 4 in speculative verification |
| AN4 | anomaly | none | partially_supported | experimental observation | 3 | Timing drift of 18-26% inside 'idle' sessions |
| AN5 | anomaly | none | open | experimental observation | 3 | Training loss above evaluation loss on TinyStories |
| AN6 | anomaly | C | open | experimental observation | 3 | Four layers no better than one at 20 M training tokens |
| IMPL-p0 | implementation | C | running | none | 0 | Worker p0: Clean re-baseline of the TinyStories comparison and the size of the contamination |
| IMPL-p1 | implementation | C | running | none | 0 | Worker p1: Much longer training (80 M, 240 M tokens) of the 0.40 M-parameter two-level model on TinyStories |
| IMPL-p2 | implementation | C | running | none | 0 | Worker p2: Best head on TinyStories at fixed core: smoothed prior, context cache, context 256, m=128, combination, second seed |
| IMPL-p3 | implementation | D | running | none | 0 | Worker p3: Memory-lean index build; index-size sweep 10 M-400 M tokens and order-5 index on TinyStories |
| IMPL-p4 | implementation | C | running | none | 0 | Worker p4: Equal-vocabulary dense baselines (8,192 tokens, full softmax), long-trained, with timings |
| IMPL-p5 | implementation | C | running | none | 0 | Worker p5: Global trunk once every K tokens + tiny local decoder |
| IMPL-p6 | implementation | B | running | none | 0 | Worker p6: Distillation from TinyStories-28M into the two-level model |
| IMPL-p7 | implementation | A | running | none | 0 | Worker p7: Tiny model as a free draft model for lossless speed-up of TinyStories-28M/8M/3M |
| IMPL-p8 | implementation | C | running | none | 0 | Worker p8: Speed/quality frontier of core sizes with the fast engine; count tail on TinyStories; same-session ratios |
| IMPL-p9 | implementation | A | done | none | 0 | Worker p9: Multi-draft (tree) lossless speculation with free index drafts on SmolLM2-135M/360M |
| IMPL-p10 | implementation | A | running | none | 0 | Worker p10: Draft head reading the target's hidden state (EAGLE-style) + index drafts |
| IMPL-q1 | implementation | C | running | none | 0 | Worker q1: Two-exit model: run the core only where the counts are unsure |
| IMPL-q2 | implementation | C | running | none | 0 | Worker q2: Very large vocabulary (32k-512k, multi-word tokens) with short-list head and count tail |
| IMPL-q5 | implementation | A | running | none | 0 | Worker q5: Speculative pipelined decoding of one stream on 2-4 cores, exact output |
| IMPL-q6 | implementation | D | running | none | 0 | Worker q6: Learning by writing to the index instead of gradient steps |
| IMPL-q9 | implementation | C | done | none | 0 | Worker q9: Sample-quality audit: blind grading and strong-model likelihood of generated stories |
| IMPL-n1 | implementation | C | running | none | 0 | Worker n1: Lagged heavy lane: staleness curve rho(K) |
| IMPL-n2 | implementation | C | running | none | 0 | Worker n2: Sparse-stream core vs dense at equal multiply-adds |
| IMPL-n3 | implementation | D | running | none | 0 | Worker n3: Neural-key successor index vs a non-neural control |
| IMPL-n4 | implementation | D | running | none | 0 | Worker n4: Teacher-compiled soft index |
| IMPL-n6 | implementation | D | running | none | 0 | Worker n6: Topic-paged index: working-set curve, RAM at matched bits |
| IMPL-n7 | implementation | C | running | none | 0 | Worker n7: Context-mixing head with no matrix product; the fast baseline at tiny-model quality |
| IMPL-a1 | implementation | none | done | none | 0 | Worker a1: Audit corrections: WikiText overlap mask and clean-token numbers, one-session like-for-like timings, Dolly prompt duplicates |
| IMPL-r1 | implementation | none | done | none | 0 | Worker r1: Prior-art sweep for all round-2 ideas, reading the papers |
| IMPL-r2 | implementation | none | done | none | 0 | Worker r2: Laptop kit: one command for every pending target-hardware measurement |
| IMPL-c1 | implementation | none | done | none | 0 | Worker c1: Research controller, typed graph, experiment registry, lineage and memory files |
| CI-TRUNK-SHORTLIST | combined_invention | C | proposed | speculative insight | 2 | Global trunk once per K tokens + short-list local decoder |
| CI-TINY-DRAFTER | combined_invention | A | proposed | speculative insight | 2 | The tiny two-level model as a free draft model for lossless speculation |
| CI-BIGVOCAB-COUNTTAIL | combined_invention | C | proposed | speculative insight | 2 | Very large vocabulary made free by the short-list head and a count tail |
| CI-MIXHEAD-TRUNK | combined_invention | C | proposed | speculative insight | 1 | Context-mixing head under a larger, amortised core |
| A2-REP | hypothesis | A | proposed | speculative insight | 2 | Lossless speculation on a repetitive workload (code edits, SQL) |
| V-D256-MIX | implementation | C | running | none | 0 | Like-for-like mixture comparison at d = 256 |
| V-CACHE-DECODE | implementation | C | planned | none | 0 | Decoding path and timing for the context-cache head |
| V-PRIOR-2026 | implementation | none | running | none | 0 | Re-verify the 2026 citations of PRIOR_ART.md |
| V-PRIOR-N | implementation | none | running | none | 0 | Read the closest prior art for N1-N9 |
| V-LAPTOP | implementation | none | planned | none | 0 | Run the laptop kit: every pending target-hardware measurement |
| V-M128 | implementation | D | running | none | 0 | m = 128 at the 80% index: is the flat index slope a coverage effect? |
| R-M22A | result | C | stands | experimental observation | 6 | M22(a): two-level head against full softmax, count tiers and mixtures on identical clean WikiText tokens |
| NR-M22B | negative_result | C | stands | experimental observation | 5 | M22(b): the learned escape is worth 0.015 bit over Bengio's fixed list mass |
| R-M22C | result | C | stands | experimental observation | 5 | M22(c): like-for-like timing of the two-level head, one process, one verified thread |
| R-M22D | result | A | stands | reproduced discovery | 8 | M22(d): lossless speculation with duplicate prompts removed: 2.00 (135M) and 1.87 (360M) tokens per weight pass |
| R-M22E | result | C | stands | experimental observation | 6 | M22(e): on de-duplicated TinyStories the tiny two-level model is level with the published 1M model |
| IMPL-v1 | implementation | none | running | none | 0 | Worker v1: d=256 mixture comparison, pass-time step, train/eval loss gap |
| IMPL-r3 | implementation | none | done | none | 0 | Worker r3: prior art read in full for N1-N7, q6, p7/p9/p10 and three unstarted ideas; citation re-verification |
| IMPL-b1 | implementation | B | running | none | 0 | Worker b1: a core made of table lookups instead of matrix products |
| IMPL-x1 | implementation | A | running | none | 0 | Worker x1: lossless speculation on code-edit and rewriting workloads |
| NR-M23 | negative_result | C | stands | experimental observation | 6 | M23: per-token gating between published small and large models cannot reach 2x at near-matched quality |
| CE-M24 | counterexample | C | stands | experimental observation | 6 | M24: bits/byte parity with TinyStories-1M does not carry over to generated text |
| R-M25 | result | A | stands | experimental observation | 6 | M25: a large model as veto-only critic of a small one keeps the large model's text quality; exact speculative sampling accepts as often as greedy |
| R-M26 | result | A | stands | experimental observation | 6 | M26: tree-shaped free drafts on SmolLM2: 2.5-2.9 tokens per pass at 16-64 nodes, ceiling near 4 |
| IMPL-m1 | implementation | A | running | none | 0 | Worker m1: speculative cascades with the project's tiny draft models |

## Track A — Exact computational acceleration

### A1 — How many final tokens can one weight pass of an unchanged model certify?

- **Type / path:** hypothesis / A (Exact execution); legacy track A; bottleneck QA
- **Hypothesis:** On bandwidth-bound hardware a pass over k drafted positions costs about one single-token pass, so lossless speed-up equals mean accepted draft length + 1 when drafts are free (suffix lookup).
- **Mathematical formulation:** S = E[L+1] / (1 + alpha*k + c_draft); iid acceptance p gives E[L] = p(1-p^k)/(1-p), S -> 1/(1-p).
- **Assumptions:** Greedy decoding; verification cost sub-linear in k (alpha << 1).
- **Expected advantage:** 2-10x exact, no retraining.
- **Existing research:** Leviathan 2023 speculative decoding; REST; prompt-lookup decoding; SAM-decoding; Token Recycling.
- **Predicted failure conditions:** alpha not small (compute-bound GPU, or tiny models where per-position compute dominates); low p on novel text.
- **Experiment:** EXP-03: SmolLM2 greedy with suffix-store drafts; measure alpha, E[L], wall-clock, exact match.
- **Results:** EXP-03 (M15), SmolLM2-135M, 300 Dolly test prompts: one weight pass certifies 2.06 tokens on average with own-answer store + context drafts (95% CI 1.96-2.15); 1.45 with context only. Real loop reproduces greedy exactly on 100/100 prompts. Wall-clock on cloud CPU only: 1.02x (store+context, k=16), 1.22x (context). GPU wall-clock on the laptop not measured. Prediction S in 1.5-3x holds for the token count; S > 5x not seen (best category 3.7). Replicated on SmolLM2-360M (w5, M19): 1.90 tokens/pass (CI 1.80-2.02), exact loop 100/100 at k=16 and k=4; CPU wall-clock 0.88x-1.15x. Tree-shaped multi-draft speculation is being measured (worker p9, p7).
- **Audit status (M20):** M20.7: 7 of the 300 Dolly test prompts (2.7% of tokens) have a token-identical prompt with the identical answer in the store; the reviewer estimates 2.06 -> about 2.01 tokens per pass [ESTIMATE until worker a1's rerun]. No level is claimed: the only wall-clock numbers are 1.0-1.2x on a cloud CPU.
- **Evidence:** M15: `results/exp03b_replay_SmolLM2-135M-Instruct.json` (2.06 tokens per pass, own answers + context); M15: `results/exp03c_loop_SmolLM2-135M-Instruct.json` (real loop exact on 100/100 prompts; cloud CPU 1.02x-1.22x); M19: `results/exp03b_replay_SmolLM2-360M-Instruct.json` (1.90 tokens per pass on SmolLM2-360M); M19: `results/worker_w5_notes.md`
- **Confidence:** high (one model, one prompt set)
- **Status:** partially_supported; **classification:** reproduced discovery; **stage reached:** 4 (Working prototype) — Stages 1-4 have evidence (law M7, predictions, replay EXP-03b, exact loop EXP-03c). Stage 5 is open: the wall-clock baseline is plain greedy in the same framework on a cloud CPU; no tuned baseline and no target-hardware timing exist. Later stages with evidence: 7 (store size over 2.4 decades, two model sizes), 8 in the weak sense (the same code re-run on SmolLM2-360M by a separate worker session, M19), 9 (PRIOR_ART.md section 1).
- **Selection priors (judgment):** p = 0.5, impact = 4/10, cost = 2 container-hours, information gain = 0.6; allocation class implementation_evaluation; after propagation p = 0.4796, impact = 4.4. Basis: judgment of worker c1 from NEXT_ACTIONS.md section 1.1; the GPU value of alpha is unmeasured
- **Edges:** H1 generalises A1; A2 depends_on A1; A6 competes_with A1; D3 shares_structure_with A1; H6 contradicts A1; IMPL-p7 derived_from A1; IMPL-p9 derived_from A1; IMPL-p10 derived_from A1; P-M7 supports A1; R-M15 supports A1; R-M19 supports A1; NR-M15-CPU derived_from A1; ALG-SUFFIXSPEC derived_from A1; CI-TINY-DRAFTER derived_from A1; A1 can_combine_with ALG-2LEVEL; A1 depends_on V-LAPTOP; R-M25 supports A1; R-M26 supports A1

### A2 — Does a datastore built from the model's OWN outputs raise acceptance, and how does acceptance scale with store size?

- **Type / path:** hypothesis / A (Exact execution); legacy track A; bottleneck QA
- **Hypothesis:** Self-distilled suffix stores match the model's greedy continuation more often than human-text stores, with E[L] growing roughly linearly in log(store tokens).
- **Mathematical formulation:** E[L](M) ~ a + c*log10(M) for store size M tokens; lossless S(M) ~ E[L](M)+1.
- **Assumptions:** The model's local continuation is largely a function of a short suffix.
- **Expected advantage:** Converts idle offline compute and SSD space into exact online speed.
- **Existing research:** REST (corpus store), Token Recycling (recycles own candidates online), infini-gram scaling.
- **Predicted failure conditions:** Slope c too small: a 10x gain would need more store than fits on disk.
- **Experiment:** EXP-03: stores of 10^4..10^6+ self-generated tokens vs equal-size human text; fit slope; test on held-out prompts.
- **Reopen if:** A workload with repetitive outputs (code edits, SQL, agents), where prior art reports 5x (FAILED_APPROACHES.md)
- **Results:** EXP-03b: store of the model's own answers gives accepted length 0.48 vs 0.24 for human answers to the same prompts, slope +0.13 vs +0.065 accepted tokens per decade of store. Scaling is logarithmic: tokens/pass = 1.05 + 0.161 log10(store tokens) with context. 10x is unreachable by store growth (log law: never; power law N^0.22: ~5e11 tokens). Prior art (SuffixDecoding, SSSD) already uses own outputs; the equal-prompt self-vs-human comparison and the fitted law are the new measurements. Replicated on SmolLM2-360M: own answers accept 1.8x what human answers do; +0.150 tokens/pass per decade.
- **Audit status (M20):** M20.10: the smallest store in the fit is 3,292 tokens (M15 says 3.6 k); M20.7 applies (duplicate prompts).
- **Evidence:** M15: `results/exp03b_replay_SmolLM2-135M-Instruct.json` (tokens/pass = 1.05 + 0.161 log10(store tokens)); M19: `results/exp03b_replay_SmolLM2-360M-Instruct.json` (+0.150 tokens/pass per decade)
- **Confidence:** high for the direction; scaling law measured over 2.4 decades only
- **Status:** supported; **classification:** reproduced discovery; **stage reached:** 4 (Working prototype) — Stages 1-4 as A1; stage 7 (2.4 decades of store size) and the weak form of stage 8 (re-run on a second model, M19) have evidence.
- **Edges:** A2 depends_on A1; R-M15 supports A2; NR-M15-SCALE specialises A2; A2-REP specialises A2

### A3 — Can remaining layers be provably skipped once the argmax is certain?

- **Type / path:** hypothesis / A (Exact execution); legacy track A; bottleneck QA
- **Hypothesis:** A Lipschitz/interval bound on the remaining layers certifies the greedy token early for a useful fraction of tokens.
- **Mathematical formulation:** Skip layers l+1..L if margin_l > 2*prod_j Lip_j * ||residual bound||.
- **Assumptions:** Tight per-layer Lipschitz bounds exist.
- **Expected advantage:** Exact layer skipping.
- **Existing research:** CALM, LayerSkip (not exact); interval bound propagation.
- **Predicted failure conditions:** Bounds grow exponentially with depth; LayerNorm/attention have large worst-case Lipschitz constants.
- **Experiment:** Compute empirical vs certified margins on SmolLM2.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** low (expect vacuous bounds)
- **Status:** deferred; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.05, impact = 3/10, cost = 8 container-hours, information gain = 0.3; allocation class unconventional; after propagation p = 0.05, impact = 3. Basis: judgment of worker c1 from the node's v1 confidence label ('low (expect vacuous bounds)') and its stated experiment; not a measurement
- **Edges:** E4 competes_with A3

### A4 — Can lossless entropy coding of weights cut memory traffic?

- **Type / path:** hypothesis / A (Exact execution); legacy track A; bottleneck QA
- **Hypothesis:** Quantised weights have entropy well below their stored bit width, so in-cache decoding raises tokens/s on bandwidth-bound hardware.
- **Mathematical formulation:** traffic = N*H(w)/8 bytes instead of N*b/8; gain b/H if decode rate > bandwidth.
- **Assumptions:** Decoder throughput exceeds DRAM bandwidth per core.
- **Expected advantage:** <= b/H, expected 1.1-1.5x.
- **Existing research:** ZipNN, Huff-LLM, entropy-coded quantisation.
- **Predicted failure conditions:** H close to b (measured in EXP-02); decoder slower than DRAM.
- **Experiment:** EXP-02 measures H(w) at several bit widths.
- **Reopen if:** A decoder faster than DRAM is shown and 1.2x matters (FAILED_APPROACHES.md)
- **Results:** EXP-02: entropy coding saves 19% at 4 bits (3.26 bits) and 19% at 8 bits (6.45 bits); lossless zstd on fp16 gives 12.3 of 16 bits (1.30x). Upper bound on traffic reduction about 1.2-1.3x, before decoder cost. Decoder speed not measured.
- **Evidence:** M12: `results/exp02_weight_redundancy_SmolLM2-135M-Instruct.json` (4-bit entropy 3.26 bits, 8-bit 6.45); M12 replication: `results/exp02_weight_redundancy_SmolLM2-360M-Instruct.json` (4-bit entropy 3.34 bits)
- **Confidence:** high that gain is <= 1.25x
- **Status:** partially_supported; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment) — The entropy was measured (EXP-02); decoder speed, on which the gain depends, was not.
- **Selection priors (judgment):** p = 0.3, impact = 1/10, cost = 8 container-hours, information gain = 0.2; allocation class existing_generalisation; after propagation p = 0.3656, impact = 1. Basis: judgment of worker c1 from the node's v1 confidence label ('high that gain is <= 1.25x') and its stated experiment; not a measurement
- **Edges:** B1 supports A4; R-M12 supports A4

### A5 — Can the exact argmax over the vocabulary be found without the full V*d product?

- **Type / path:** hypothesis / A (Exact execution); legacy track A; bottleneck QA
- **Hypothesis:** Norm-bounded pruning (Cauchy-Schwarz on residual dimensions after a low-dim projection) certifies the top-1 token after scoring a small fraction of V.
- **Mathematical formulation:** score(v) <= s_k(v) + ||h_rest||*||e_rest(v)||; stop when bound < best exact score.
- **Assumptions:** Output embeddings have fast-decaying spectrum in a rotated basis.
- **Expected advantage:** Exact output layer at 5-20x fewer MACs; matters only for tiny cores where V*d dominates.
- **Existing research:** Exact MIPS bounds, SVD-softmax (Shim 2017), adaptive softmax.
- **Predicted failure conditions:** Flat spectrum makes bounds loose.
- **Experiment:** Measure candidates surviving the bound on SmolLM2 output layer.
- **Results:** (none yet)
- **Evidence:** M18(h): `results/exp07_engine_benchmark.json` (bears on it: an int8-screened full-vocabulary product with a proven bound returns the identical argmax)
- **Confidence:** medium
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions) — The node's own experiment (candidates surviving a norm bound on the SmolLM2 output layer) was not run. A related exact method exists for the tiny models: the int8-screened product of M18(h) (node ALG-INT8SCREEN).
- **Selection priors (judgment):** p = 0.4, impact = 3/10, cost = 12 container-hours, information gain = 0.4; allocation class existing_generalisation; after propagation p = 0.43, impact = 2.7. Basis: judgment of worker c1 from the node's v1 confidence label ('medium') and its stated experiment; not a measurement
- **Edges:** E3 competes_with A5; ALG-INT8SCREEN supports A5

### A6 — Does Jacobi fixed-point iteration make exact greedy decoding parallel?

- **Type / path:** hypothesis / A (Exact execution); legacy track A; bottleneck QA
- **Hypothesis:** Iterating all k future positions in parallel converges in fewer than k passes.
- **Mathematical formulation:** y^(i+1)_t = argmax f(y^(i)_<t); passes <= k with equality in the worst case.
- **Assumptions:** Many positions stabilise early.
- **Expected advantage:** Reported ~1.4x.
- **Existing research:** Santilli 2023 Jacobi decoding; consistency LLMs.
- **Predicted failure conditions:** Language has long dependency chains: each pass usually fixes only one new token.
- **Experiment:** Subsumed by A1 (a draft source is strictly more informative than a random init).
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** high that A1 dominates
- **Status:** deferred; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.1, impact = 2/10, cost = 6 container-hours, information gain = 0.2; allocation class unconventional; after propagation p = 0.1, impact = 1.8. Basis: judgment of worker c1 from the node's v1 confidence label ('high that A1 dominates') and its stated experiment; not a measurement
- **Edges:** A6 competes_with A1


## Track B — Representational compression

### B1 — Do trained weights contain exploitable redundancy beyond quantisation?

- **Type / path:** hypothesis / B (Representational transformation); legacy track B; bottleneck QB
- **Hypothesis:** NULL: trained transformer weights are close to incompressible structured noise; entropy after b-bit quantisation is near b bits, spectra are heavy but not low-rank, cross-layer correlation is near zero.
- **Mathematical formulation:** H(Q_b(w)) vs b; stable rank ||W||_F^2/||W||_2^2; energy captured by rank-r SVD; corr(vec W_l, vec W_m).
- **Assumptions:** SmolLM2-class models are representative.
- **Expected advantage:** Bounds what direct weight compression (Track B) can ever give.
- **Existing research:** ZipNN; low-rank studies; lottery ticket literature.
- **Predicted failure conditions:** Strong hidden structure appears (then exploit it).
- **Experiment:** EXP-02 on SmolLM2-135M/360M weights.
- **Results:** EXP-02, SmolLM2-135M, 211 matrices, 134.5M params. Entropy after b-bit uniform quantisation: 1.86/2, 2.58/3, 3.26/4, 4.74/6, 6.45/8 bits. zstd-19 on the symbols is never below order-0 entropy (no sequential structure). 88% of rank is needed for 99% of energy, 61% for 90% (not low-rank). Adjacent-layer weight correlation |r| <= 0.017. Only structure found: top-32 residual-stream singular subspaces of adjacent layers overlap 0.18-0.29 vs 0.056 random. Gap to the Gaussian rate-distortion bound is about 0.5 bit/weight. Replicated on SmolLM2-360M (361.8M params): 4-bit entropy 3.34, fp16 zstd 12.28 bits, 88% rank for 99% energy, adjacent-layer |r| <= 0.017.
- **Audit status (M20):** M12 was outside the scope of the audit (it covered M13-M19) and M20's list of what stands does not name it; CURRENT_STATE.md lists it as 'Measured on two models'.
- **Evidence:** M12: `results/exp02_weight_redundancy_SmolLM2-135M-Instruct.json`; M12 replication: `results/exp02_weight_redundancy_SmolLM2-360M-Instruct.json`
- **Confidence:** high (two models of one family)
- **Status:** supported; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment) — Measured on two models of one family with the same script in the same session; no independent reproduction.
- **Edges:** B1 supports A4; B1 contradicts B2; B1 contradicts B3; R-M12 supports B1

### B2 — Can weights be regenerated from seeds faster than they can be read?

- **Type / path:** hypothesis / B (Representational transformation); legacy track B; bottleneck QB
- **Hypothesis:** Blocks of weights expressed as few coefficients over a PRNG basis reach < 2 bits/weight with usable accuracy and are reconstructed in cache.
- **Mathematical formulation:** w_block ~ U(seed) c, c in R^k, k << block; bits = (seed + k*b_c)/block.
- **Assumptions:** Random bases span weight blocks adequately.
- **Expected advantage:** Memory traffic replaced by compute (which the GPU has spare: 16 FLOP/byte balance).
- **Existing research:** SeedLM (Apple 2024), random-projection compression.
- **Predicted failure conditions:** If B1's null holds, random bases need k ~ block size: no gain beyond ~3 bits.
- **Experiment:** Synthetic: least-squares fit of real weight blocks on PRNG bases; error vs bits.
- **Reopen if:** A model with visible weight structure is found (FAILED_APPROACHES.md)
- **Results:** Not run. EXP-02 shows no structure beyond the marginal distribution, and random-codebook coding cannot beat the rate-distortion bound, so at most about 0.5 bit/weight is available to any better quantiser on this evidence.
- **Evidence:** M12: `results/exp02_weight_redundancy_SmolLM2-135M-Instruct.json` (bears on it: no structure beyond the marginal distribution was found)
- **Confidence:** low
- **Status:** deferred; **classification:** speculative insight; **stage reached:** 2 (Testable predictions) — Not run.
- **Selection priors (judgment):** p = 0.03, impact = 2/10, cost = 6 container-hours, information gain = 0.15; allocation class unconventional; after propagation p = 0.0146, impact = 2. Basis: judgment of worker c1 from the node's v1 confidence label ('low') and its stated experiment; not a measurement; FAILED_APPROACHES.md predicts failure
- **Edges:** B1 contradicts B2; R-M12 contradicts B2

### B3 — Can one shared block plus small per-layer deltas replace L distinct layers?

- **Type / path:** hypothesis / B (Representational transformation); legacy track B; bottleneck QB
- **Hypothesis:** Layers are perturbations of a shared operator after basis alignment.
- **Mathematical formulation:** W_l = W_0 + U_l V_l^T, rank r << d.
- **Assumptions:** Residual stream keeps a common basis.
- **Expected advantage:** Up to L-fold size cut; shared block stays in cache.
- **Existing research:** ALBERT, Universal Transformer, MiniViT weight multiplexing.
- **Predicted failure conditions:** Cross-layer weight correlation ~0 (EXP-02) means post-hoc sharing fails; needs training from scratch.
- **Experiment:** EXP-02 cross-layer correlation and delta rank.
- **Reopen if:** Sharing is trained in from scratch (FAILED_APPROACHES.md)
- **Results:** EXP-02: same-role matrices in adjacent layers are uncorrelated (|r| <= 0.017), so W_l = W_0 + low-rank delta does not hold for a trained model. A weak shared residual subspace exists (3-5x random overlap in the top 32 of 576 directions). Sharing would have to be trained in, not extracted.
- **Evidence:** M12: `results/exp02_weight_redundancy_SmolLM2-135M-Instruct.json` (adjacent-layer correlation |r| <= 0.017)
- **Confidence:** high for post-hoc sharing
- **Status:** refuted; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Edges:** B1 contradicts B3; R-M12 contradicts B3

### B4 — What is the minimum storage for the knowledge in a multi-TB model?

- **Type / path:** hypothesis / B (Representational transformation); legacy track B; bottleneck BN2
- **Hypothesis:** Knowledge capacity is about 2 bits/parameter, so a 10^12-parameter model carries up to ~250 GB of irreducible knowledge.
- **Mathematical formulation:** bits_knowledge <= ~2N (empirical law); RAM 24 GB << 250 GB.
- **Assumptions:** Allen-Zhu & Li scaling law transfers to large models.
- **Expected advantage:** Shows O3 needs disk-resident sparse access, not compression into RAM.
- **Existing research:** Allen-Zhu & Li 2024 (Physics of LMs 3.3).
- **Predicted failure conditions:** Large models are far below capacity (then they compress much further).
- **Experiment:** Analytical; see MATHEMATICAL_RESULTS R11.
- **Results:** (none yet)
- **Evidence:** M10: `research/MATHEMATICAL_RESULTS.md`
- **Confidence:** medium
- **Status:** supported; **classification:** mathematical conjecture; **stage reached:** 1 (Mathematical formulation) — An estimate (M10) resting on an empirical law, not a theorem.
- **Edges:** B4 supports G1

### B5 — Do tensor-train/Kronecker factorisations of embeddings keep quality?

- **Type / path:** hypothesis / B (Representational transformation); legacy track B; bottleneck QB
- **Hypothesis:** Embedding tables factor far better than transformer blocks.
- **Mathematical formulation:** E ~ TT-cores, params O(sum r^2 n_i) vs V*d.
- **Assumptions:** Token embeddings have low multilinear rank.
- **Expected advantage:** Embeddings are 20-60% of small-model parameters.
- **Existing research:** TT-embeddings (Hrinchuk 2020), Kronecker embeddings.
- **Predicted failure conditions:** Loss of rare-token precision.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** medium
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.3, impact = 1.5/10, cost = 12 container-hours, information gain = 0.2; allocation class unconventional; after propagation p = 0.3, impact = 1.5. Basis: judgment of worker c1 from the node's v1 confidence label ('medium') and its stated experiment; not a measurement


## Track C — Architectural reinvention

### C1 — Can a tiny in-cache dense core plus a very large sparsely-read hashed n-gram memory beat a dense model at equal bytes touched per token?

- **Type / path:** hypothesis / D (Knowledge-computation decoupling); legacy track C; bottleneck BN2
- **Hypothesis:** At a fixed budget (core <= ~5M params, <= ~30 memory rows read per token), adding hashed n-gram memory lowers held-out bits/token materially and keeps improving as the table grows.
- **Mathematical formulation:** h0 = E[x_t] + sum_n M_n[hash_n(x_{t-n+1..t})]; cost = 2*N_core FLOP + (N_orders) row reads; table size S free.
- **Assumptions:** Much of next-token information is a function of the recent suffix; collisions are tolerable.
- **Expected advantage:** Knowledge capacity grows with table size at constant compute: the only route to O1/O3 allowed by R2-R4.
- **Existing research:** RNNME (Mikolov 2011), SCONE (2025), BLT hash n-gram embeddings, N-Grammer, Memory Layers at Scale.
- **Predicted failure conditions:** Gain saturates with table size; gain vanishes as the core grows; no help on reasoning-type tokens.
- **Experiment:** EXP-04: train matched dense vs core+memory models on the same data; sweep table size; report bits/token vs bytes touched.
- **Results:** EXP-04e (M16), d=128, 20M training tokens, CPU: hashed input memory -0.24 bit/token, output memory -0.31, both -0.26, against -0.07 for doubling core depth, at equal core FLOPs. Falsifier (gain < 0.1 bit) not triggered. The gain disappears after interpolation with a count tier (5.45-5.49 for all). EXP-04g (M17): supplying the memory as an n-gram successor index through a two-level output layer gives 5.48 bits/token against 6.46, and is faster.
- **Audit status (M20):** M20.10: the input-memory gain is 0.235 bit (M16 says 0.24).
- **Evidence:** M16: `results/exp04e_d128L2_min18.json` (input memory 6.225 vs 6.460 bits/token); M16: `results/exp04e_d128L2_mout18.json` (output memory 6.151); M16: `results/exp04e_d128L2_dense.json` (after interpolation with the count tier all models are within 0.04 bit); M17 variants: `results/exp04g_esc64_prior_min18.json` (hashed input memory on top of the index: 5.605 vs 5.477, worse)
- **Confidence:** medium at 0.4M-parameter cores; unknown at useful scale
- **Status:** partially_supported; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison) — Stages 1-5 have evidence at 0.4 M-parameter cores and 20 M training tokens only (falsifier not triggered; baseline = dense core at equal FLOPs, and the count-tier interpolation that absorbs the gain). Nothing at useful scale.
- **Selection priors (judgment):** p = 0.2, impact = 6/10, cost = 24 container-hours, information gain = 0.6; allocation class existing_generalisation; after propagation p = 0.2054, impact = 6.6. Basis: judgment of worker c1: at 20 M tokens the gain did not survive (D10); v1 confidence 'medium at 0.4M-parameter cores; unknown at useful scale'
- **Edges:** C1 depends_on G2; C1 can_combine_with E3; C1 shares_structure_with G3; C1 depends_on F3; F1 depends_on C1; G1 can_combine_with C1; C4 can_combine_with C1; R-M16 supports C1

### C2 — Can product-quantised lookup replace matrix multiplication in the core?

- **Type / path:** hypothesis / C (New architecture); legacy track C; bottleneck BN1
- **Hypothesis:** Encoding activations with C sub-codebooks turns W x into C table lookups at d_in/C fewer operations.
- **Mathematical formulation:** W x ~ sum_c T_c[code_c(x)], T_c in R^{K x d_out}; cost C*d_out adds + encoding.
- **Assumptions:** Activations are quantisable with small error after training-aware tuning.
- **Expected advantage:** 10-30x fewer operations per layer; multiplication-free.
- **Existing research:** MADDNESS, LUT-NN, Stella Nera.
- **Predicted failure conditions:** Error compounds across layers; tables (K*C*d_out) exceed cache and become bandwidth-bound.
- **Experiment:** Synthetic: PQ error vs C on real activations.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** low-medium
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.2, impact = 5/10, cost = 6 container-hours, information gain = 0.4; allocation class unconventional; after propagation p = 0.2, impact = 5. Basis: judgment of worker c1 from the node's v1 confidence label ('low-medium') and its stated experiment; not a measurement
- **Edges:** C2 competes_with C3; N9 specialises C2; IMPL-b1 derived_from C2

### C3 — Can tree-routed feed-forward layers cut MLP cost to log time?

- **Type / path:** hypothesis / C (New architecture); legacy track C; bottleneck BN1
- **Hypothesis:** A binary tree of neurons selects O(log n) neurons per token with small loss.
- **Mathematical formulation:** cost O(d log n) instead of O(d n).
- **Assumptions:** Hard routing trainable.
- **Expected advantage:** Up to 100x on the MLP.
- **Existing research:** Fast feedforward networks, UltraFastBERT.
- **Predicted failure conditions:** Accuracy collapse on generative LM; attention then dominates.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** low
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.08, impact = 4/10, cost = 48 container-hours, information gain = 0.3; allocation class unconventional; after propagation p = 0.08, impact = 4. Basis: judgment of worker c1 from the node's v1 confidence label ('low') and its stated experiment; not a measurement
- **Edges:** C2 competes_with C3

### C4 — Is a constant-state recurrent core better than attention at the 1-5M parameter scale?

- **Type / path:** hypothesis / C (New architecture); legacy track C; bottleneck BN1
- **Hypothesis:** With memory tables supplying local context, a recurrent core gives equal quality at lower per-token traffic (no KV cache growth).
- **Mathematical formulation:** state O(d) vs O(T*d*L); cost per token independent of context length.
- **Assumptions:** Long-range needs are modest at this scale.
- **Expected advantage:** Unbounded context at O(1) per token.
- **Existing research:** RWKV, Mamba, xLSTM, minGRU.
- **Predicted failure conditions:** Recall of distant tokens fails.
- **Experiment:** EXP-04 ablation if time permits.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** medium
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.3, impact = 4/10, cost = 24 container-hours, information gain = 0.4; allocation class unconventional; after propagation p = 0.3, impact = 4.4. Basis: judgment of worker c1 from the node's v1 confidence label ('medium') and its stated experiment; not a measurement
- **Edges:** C4 can_combine_with C1

### C5 — Can a large model run once per K tokens with a tiny decoder emitting the K tokens?

- **Type / path:** hypothesis / C (New architecture); legacy track C; bottleneck BN3
- **Hypothesis:** Per-token cost C_global/K + C_local with small quality loss.
- **Mathematical formulation:** cost/token = 2 N_g / K + 2 N_l.
- **Assumptions:** Semantics change slower than tokens.
- **Expected advantage:** K-fold on the dominant term.
- **Existing research:** MegaByte, Block Transformer, Byte Latent Transformer, Large Concept Models.
- **Predicted failure conditions:** Local decoder too weak; quality loss at K > 4-8.
- **Experiment:** Not scheduled this session (needs long training).
- **Results:** In progress: worker p5 (global trunk once every K tokens + tiny local decoder with the short-list head) on TinyStories.
- **Evidence:** (none)
- **Confidence:** medium
- **Status:** selected; **classification:** speculative insight; **stage reached:** 2 (Testable predictions) — No result yet (worker p5 is running; N1 is the lagged variant).
- **Selection priors (judgment):** p = 0.3, impact = 7/10, cost = 16 container-hours, information gain = 0.7; allocation class unconventional; after propagation p = 0.255, impact = 9.24. Basis: judgment of worker c1; IDEAS_ROUND3.md gives 30% for >= 2x to the lagged variant N1, which 'sharpens existing node C5'
- **Edges:** C5 shares_structure_with D2; C5 shares_structure_with H4; IMPL-p5 derived_from C5; N1 specialises C5; C5 invalidates_assumption_of NR-M18C; C5 can_combine_with ALG-2LEVEL; CI-TRUNK-SHORTLIST derived_from C5; CI-MIXHEAD-TRUNK derived_from C5; N7 can_combine_with C5

### C6 — Can binary hypervector algebra (XOR/popcount) carry language modelling?

- **Type / path:** hypothesis / C (New architecture); legacy track C; bottleneck BN1
- **Hypothesis:** Binding and bundling of 10k-bit vectors replaces float matmul.
- **Mathematical formulation:** cost d/64 word ops per bind.
- **Assumptions:** Similarity structure suffices.
- **Expected advantage:** Bit-parallel CPU arithmetic.
- **Existing research:** Hyperdimensional computing (Kanerva), binary networks.
- **Predicted failure conditions:** Far below neural quality on LM benchmarks.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** low
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.05, impact = 4/10, cost = 24 container-hours, information gain = 0.2; allocation class unconventional; after propagation p = 0.05, impact = 4. Basis: judgment of worker c1 from the node's v1 confidence label ('low') and its stated experiment; not a measurement


## Track D — Parallel generation

### D1 — How many tokens can be sampled in parallel without changing the distribution?

- **Type / path:** proposition / none (No single path (bounds, methods, cross-path)); legacy track D
- **Hypothesis:** Exactly those sets whose conditional total correlation is zero; in practice the low-entropy tokens.
- **Mathematical formulation:** KL(p(x_S|c) || prod_i p(x_i|c)) = TC(x_S|c).
- **Assumptions:** Factorised per-position sampling.
- **Expected advantage:** Explains and bounds diffusion-LM speed-ups.
- **Existing research:** MDLM, SEDD, Mercury; Li & Cai 2025.
- **Predicted failure conditions:** N/A (identity).
- **Experiment:** Analytical (R8); EXP-03 measures the free-token fraction.
- **Results:** (none yet)
- **Evidence:** M8: `research/MATHEMATICAL_RESULTS.md`
- **Confidence:** proven identity
- **Status:** supported; **classification:** proven mathematical result; **stage reached:** 1 (Mathematical formulation) — An identity (M8); stages beyond formulation do not apply.
- **Edges:** H1 shares_structure_with D1; D1 supports D4

### D2 — Can a small autoregressive head emit k tokens from one trunk state?

- **Type / path:** hypothesis / C (New architecture); legacy track D; bottleneck BN3
- **Hypothesis:** Trunk cost amortised over k tokens with graceful loss.
- **Mathematical formulation:** cost/token = C_trunk/k + C_head.
- **Assumptions:** Trunk state carries k tokens of plan.
- **Expected advantage:** k-fold.
- **Existing research:** Multi-token prediction (Gloeckle 2024), Block Transformer.
- **Predicted failure conditions:** Quality loss grows with k.
- **Experiment:** Covered conceptually by C5.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** medium
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions) — Covered conceptually by C5; no experiment of its own.
- **Selection priors (judgment):** p = 0.3, impact = 6/10, cost = 24 container-hours, information gain = 0.5; allocation class unconventional; after propagation p = 0.3, impact = 6. Basis: judgment of worker c1 from the node's v1 confidence label ('medium') and its stated experiment; not a measurement
- **Edges:** C5 shares_structure_with D2; IMPL-p5 derived_from D2; N1 shares_structure_with D2

### D3 — Can runs of deterministic tokens be emitted in one step from memory?

- **Type / path:** hypothesis / A (Exact execution); legacy track D; bottleneck QA
- **Hypothesis:** A measurable fraction of output tokens lie in runs where the suffix store has a unique successor that the model would also choose.
- **Mathematical formulation:** tokens/step = 1 + E[run length of agreed unique successors].
- **Assumptions:** Store is large; agreement predictor calibrated.
- **Expected advantage:** Multiplies any core's tokens/s by mean run length.
- **Existing research:** Copy-is-all-you-need, NEST, phrase-level retrieval generation.
- **Predicted failure conditions:** Runs short on novel text; unverified emission changes outputs.
- **Experiment:** EXP-03 run-length statistics (lossless variant = A1).
- **Reopen if:** Never as an exact method; usable only as a draft (FAILED_APPROACHES.md)
- **Results:** EXP-03b confidence table: no threshold gives exact unverified emission with useful coverage. Order>=16 & unanimous: 4.5% of tokens at 97.1% precision; order>=12 & >=8 unanimous matches: 0.39% of tokens, 116/116 correct. Runs must still be verified; as drafts they are already counted in A1.
- **Evidence:** M15: `results/exp03b_replay_SmolLM2-135M-Instruct.json` (order >= 16 and unanimous: 4.5% of tokens at 97.1% precision); M19 / worker_w5_notes.md: `results/exp03b_replay_SmolLM2-360M-Instruct.json` (239/239 correct at 1.0% coverage)
- **Confidence:** medium-high (one model)
- **Status:** refuted; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Edges:** D3 shares_structure_with A1; CE-M15-EMIT contradicts D3

### D4 — Can a plan be expanded in parallel segments?

- **Type / path:** hypothesis / C (New architecture); legacy track D; bottleneck BN3
- **Hypothesis:** Outline then parallel infill gives near-linear speed-up in segments.
- **Mathematical formulation:** passes ~ len(plan) + max segment length.
- **Assumptions:** Segments conditionally independent given the plan.
- **Expected advantage:** Segment-fold on long outputs.
- **Existing research:** Skeleton-of-Thought.
- **Predicted failure conditions:** Cross-segment coherence loss; limited by compute bound R3.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** medium
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.2, impact = 4/10, cost = 36 container-hours, information gain = 0.3; allocation class unconventional; after propagation p = 0.23, impact = 4. Basis: judgment of worker c1 from the node's v1 confidence label ('medium') and its stated experiment; not a measurement
- **Edges:** D1 supports D4


## Track E — Computation elimination

### E1 — Can compute be spent in proportion to surprisal?

- **Type / path:** hypothesis / C (New architecture); legacy track E; bottleneck BN1
- **Hypothesis:** A cheap predictor's confidence identifies tokens whose big-model argmax it already matches, so the big model can be skipped there with bounded disagreement.
- **Mathematical formulation:** skip iff conf_cheap > tau; cost = (1-f_skip)*C_big + C_cheap; error = P(disagree | skipped).
- **Assumptions:** Cheap confidence is calibrated against big-model agreement.
- **Expected advantage:** 1/(1-f_skip); non-exact.
- **Existing research:** Cascades, Big-Little decoders, BLT entropy patching.
- **Predicted failure conditions:** Skipped tokens still must be absorbed into the big model's state, so cost is deferred not removed (unless batched).
- **Experiment:** EXP-03: agreement vs confidence curves.
- **Results:** EXP-03b: the model must still be consulted on 48.6% of tokens with the best store (63% of passes accept nothing). Surprisal-proportional compute via memory saves about half the passes, not an order of magnitude. EXP-04c: count-tier confidence does not identify positions where the model can be skipped (59% agreement at the confident 19% of positions). Trained-in gating (two-exit model) is being tested by worker q1.
- **Evidence:** M15: `results/exp03b_replay_SmolLM2-135M-Instruct.json` (the model must still be consulted on 48.6% of tokens); M14: `results/exp04c_shortlist_SmolLM2-135M-Instruct_125690275.json` (count-tier confidence agrees with the model only 59% of the time at its confident 18.9% of positions); M23: `results/exp08c_gate_ceiling_1M_28M.json` (two independently trained models: gating ceiling below 2x (M23); jointly trained two-exit form still open (worker q1))
- **Confidence:** medium
- **Status:** partially_supported; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment) — The post-hoc form on pretrained models was measured and does not work (M14 gating, M15 decision fraction). The trained-in form (two-exit model, worker q1) has no result yet.
- **Selection priors (judgment):** p = 0.3, impact = 5/10, cost = 18 container-hours, information gain = 0.6; allocation class unconventional; after propagation p = 0.144, impact = 5. Basis: judgment of worker c1; the post-hoc form was refuted (H4), v1 confidence 'medium'
- **Edges:** H1 generalises E1; H4 generalises E1; IMPL-q1 derived_from E1; CE-M14-GATE contradicts E1; N8 specialises E1; NR-M23 contradicts E1

### E2 — Can MLP rows that will be inactive be skipped before they are read?

- **Type / path:** hypothesis / B (Representational transformation); legacy track E; bottleneck QB
- **Hypothesis:** A cheap predictor selects the 10-20% of MLP neurons that matter per token.
- **Mathematical formulation:** traffic *= active fraction.
- **Assumptions:** Activation sparsity is predictable.
- **Expected advantage:** 3-6x less MLP traffic.
- **Existing research:** Deja Vu, LLM in a flash, ReLU strikes back.
- **Predicted failure conditions:** SiLU/GELU models have weak sparsity; predictor cost.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** medium
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.25, impact = 3/10, cost = 16 container-hours, information gain = 0.3; allocation class unconventional; after propagation p = 0.25, impact = 3. Basis: judgment of worker c1 from the node's v1 confidence label ('medium') and its stated experiment; not a measurement

### E3 — Can the vocabulary softmax be restricted to candidates proposed by memory?

- **Type / path:** hypothesis / C (New architecture); legacy track E; bottleneck BN1
- **Hypothesis:** The union of n-gram successor lists plus the most frequent tokens (about 64-256 ids) contains the full-softmax argmax >95% of the time.
- **Mathematical formulation:** cost m*d instead of V*d; error = P(argmax not in shortlist).
- **Assumptions:** Store coverage of local continuations.
- **Expected advantage:** V/m (about 200-800x) on the output layer, which dominates tiny cores.
- **Existing research:** NMT candidate lists (Jean 2015), adaptive softmax, kNN-LM.
- **Predicted failure conditions:** Rare/novel tokens missed; recall drops out of domain.
- **Experiment:** EXP-04: shortlist recall and resulting greedy-agreement.
- **Results:** EXP-04c (M14): order-4 successor shortlist from 126M tokens of WikiText-103 contains the argmax of SmolLM2-135M on 86.6% of positions at m=64, 92.1% at m=256, 95.7% at m=1024 (360M model: 85.7/91.6/95.4%). Restricting the softmax changes 13% of greedy decisions at m=64. Recall grows ~4.8 points per decade of index. A frequency-only list reaches 47.9% at m=64. In-domain tiny cores (EXP-04e/05, M16): shortlist at m=64 keeps top-1 accuracy (29.9% vs 29.5%) and gives 3.4x tokens/s on one cloud CPU thread. Trained-in two-level form (EXP-04g, M17): head = 64 successors + escape, tail only after escape: 5.48 vs 6.46 bits/token for the same core, 1.38x (exact greedy) to 3.07x (head-only) faster; exact greedy needs the tail on 42% of tokens. Round-1 workers (M18): the two-level head equals interpolation with the same count model in quality (5.334 vs 5.331 at 60M tokens), keeps a 0.56-bit lead over the full softmax at d=128/60M and 0.30 at d=256/30M; speed advantage shrinks with core size; count-model tail gives exact decoding at head-only speed for +0.16-0.22 bit; on TinyStories the model beats the published 1M model at 7.6-10x its speed (vocabulary confound). Prior art: Bengio et al. 2000 short list.
- **Audit status (M20):** M20: the Level-1 statements built on this node (M16, M17, M18 i, D9, D11, D16) are WITHDRAWN. The v1 results text of this node predates the audit: 'equals interpolation ... (5.334 vs 5.331)' holds for the order-4 tier only, on identical positions the head is 0.03-0.13 bit BEHIND a plain mixture (M20.4); '1.38x / 3.07x' are not like-for-like, the same-container figures are 1.45x exact and 2.85x head-only (M20.3); 'beats the published 1M model at 7.6-10x its speed' is UNVERIFIED (contaminated evaluation set, vocabulary factor; M20.1-2). Not a new idea: Bengio, Ducharme and Vincent (2000).
- **Evidence:** M14: `results/exp04c_shortlist_SmolLM2-135M-Instruct_125690275.json` (pretrained models: argmax inside 64 successors 86.6%); M17: `results/exp04g_esc64_prior.json` (5.477 bits/token vs 6.460 for the same core with a full softmax); M18(b): `results/exp04g_w1_esc64_d128L2_60M.json` (5.334 at 60 M tokens); M18(b): `results/w1_two_level_halves_w1_esc64_d128L2_60M.json` (identical positions: 5.474 vs mixtures 5.442 / 5.387); M18(c): `results/exp04g_w2_esc64_d256L2.json` (d=256: 5.384); M18(d): `results/w4_index_scaling.json` (-0.444 bit per decade of index)
- **Confidence:** high that it fails for pretrained models; medium that the trained-in form scales
- **Status:** partially_supported; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison) — Stages 1-5 have evidence for the trained-in two-level form on tiny cores: quality against the same core with a full softmax, against the count tier and against a plain mixture on identical positions (M17, M18 b). Stage 6 is not clean: many variants were compared on the test split (M20.9) and the WikiText test set shares verbatim passages with train (M20.5). Evidence also exists for stage 7 (index size, core size, training tokens: M18 b-e) and stage 9 (PRIOR_ART.md 10b: Bengio et al. 2000).
- **Selection priors (judgment):** p = 0.35, impact = 5/10, cost = 14 container-hours, information gain = 0.8; allocation class existing_generalisation; after propagation p = 0.3083, impact = 5.5. Basis: judgment of worker c1: the only same-container exact ratio so far is 1.45x (below 2x); the analytic gap to a 1M-style 8k-vocabulary core is 1.8x (M20.2)
- **Edges:** C1 can_combine_with E3; E3 competes_with A5; IMPL-p0 derived_from E3; IMPL-p1 derived_from E3; IMPL-p2 derived_from E3; IMPL-p8 derived_from E3; P-M9 supports E3; R-M14 contradicts E3; R-M17 supports E3; R-M18B supports E3; NR-M18B-MIX contradicts E3; R-M18E supports E3; ALG-2LEVEL derived_from E3; N7 competes_with E3

### E4 — How often is the final greedy token already decided at an intermediate layer?

- **Type / path:** hypothesis / B (Representational transformation); legacy track E; bottleneck QB
- **Hypothesis:** A large fraction of tokens are decided by mid-depth.
- **Mathematical formulation:** f(l) = P(argmax_l = argmax_L).
- **Assumptions:** Logit lens is usable without retraining.
- **Expected advantage:** Up to L/l on easy tokens (non-exact).
- **Existing research:** CALM, LayerSkip, logit lens.
- **Predicted failure conditions:** Pretrained models without early-exit training are poorly calibrated at intermediate layers.
- **Experiment:** Optional add-on to EXP-03.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** medium
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.4, impact = 2/10, cost = 4 container-hours, information gain = 0.3; allocation class unconventional; after propagation p = 0.4, impact = 2. Basis: judgment of worker c1 from the node's v1 confidence label ('medium') and its stated experiment; not a measurement
- **Edges:** E4 competes_with A3

### E5 — Can attention over very long contexts be replaced by index lookups?

- **Type / path:** hypothesis / D (Knowledge-computation decoupling); legacy track E; bottleneck BN2
- **Hypothesis:** A suffix/hash index over the context retrieves the few positions that matter in O(log T).
- **Mathematical formulation:** cost O(log T + k d) instead of O(T d).
- **Assumptions:** Useful attention mass is concentrated on lexically or semantically matching positions.
- **Expected advantage:** 1M-token contexts at near-constant cost.
- **Existing research:** Reformer LSH attention, kNN attention, Unlimiformer.
- **Predicted failure conditions:** Diffuse attention patterns; aggregation tasks.
- **Experiment:** Covered partially by G5.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** medium
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.2, impact = 5/10, cost = 48 container-hours, information gain = 0.4; allocation class unconventional; after propagation p = 0.2, impact = 5. Basis: judgment of worker c1 from the node's v1 confidence label ('medium') and its stated experiment; not a measurement
- **Edges:** G5 competes_with E5


## Track F — Intelligence distillation

### F1 — Can a large model's behaviour be distilled into core + memory rather than into a small dense net?

- **Type / path:** hypothesis / B (Representational transformation); legacy track F; bottleneck BN3, QB
- **Hypothesis:** Memory tables trained on teacher outputs absorb the teacher's context-specific facts; the core only needs the residual.
- **Mathematical formulation:** min KL(teacher || core+memory) over tables of size S; residual entropy falls with S.
- **Assumptions:** C1 holds.
- **Expected advantage:** Student quality bounded by table size, not core size.
- **Existing research:** Standard distillation; residual n-gram learning (Li 2022).
- **Predicted failure conditions:** Residual is dominated by reasoning that tables cannot hold.
- **Experiment:** Follow-up to EXP-04 if C1 is supported.
- **Results:** In progress: worker p6 (distillation of TinyStories-28M into the two-level model in shared GPT-2-compact tokens).
- **Evidence:** (none)
- **Confidence:** low-medium
- **Status:** selected; **classification:** speculative insight; **stage reached:** 2 (Testable predictions) — No result yet (worker p6 is running).
- **Selection priors (judgment):** p = 0.35, impact = 5/10, cost = 16 container-hours, information gain = 0.6; allocation class existing_generalisation; after propagation p = 0.35, impact = 5.5. Basis: judgment of worker c1 from the node's v1 confidence label ('low-medium') and its stated experiment; not a measurement
- **Edges:** F1 depends_on C1; IMPL-p6 derived_from F1; N4 shares_structure_with F1; F1 can_combine_with ALG-2LEVEL

### F2 — Can regular behaviour be compiled into explicit programs?

- **Type / path:** hypothesis / B (Representational transformation); legacy track F; bottleneck QB
- **Hypothesis:** Formatting, arithmetic and syntax can be executed by synthesised automata at near-zero cost.
- **Mathematical formulation:** cost O(1) per token for rule-covered tokens.
- **Assumptions:** Rule coverage identifiable.
- **Expected advantage:** Removes compute on rule-covered tokens.
- **Existing research:** Grammar-constrained decoding, neurosymbolic distillation, tool use.
- **Predicted failure conditions:** Coverage small outside structured output.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** medium for code/JSON only
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.3, impact = 2/10, cost = 24 container-hours, information gain = 0.2; allocation class unconventional; after propagation p = 0.3, impact = 2. Basis: judgment of worker c1 from the node's v1 confidence label ('medium for code/JSON only') and its stated experiment; not a measurement

### F3 — Do facts and skills separate, so that a small core holds skills and memory holds facts?

- **Type / path:** hypothesis / D (Knowledge-computation decoupling); legacy track F; bottleneck BN2
- **Hypothesis:** Core capacity needed for reasoning procedures is small once factual recall is externalised.
- **Mathematical formulation:** loss(core, memory) decomposes; d loss/d core-size small at large memory.
- **Assumptions:** Separation exists.
- **Expected advantage:** Would make O1 and O4 compatible.
- **Existing research:** RAG, Memory Layers at Scale, retrieval-pretrained LMs.
- **Predicted failure conditions:** Reasoning quality tracks core size regardless of memory (expected by many).
- **Experiment:** EXP-04: core-size x memory-size grid, interaction term.
- **Results:** Not tested directly. EXP-04e: hashed memory and count tier are substitutes at the 0.4M-core scale (gain of one vanishes when the other is present), which is evidence that at this scale both store the same local statistics rather than separating facts from skills.
- **Evidence:** M16: `results/exp04e_d128L2_dense.json` (bears on it: memory gain vanishes when the count tier is present)
- **Confidence:** low
- **Status:** selected; **classification:** speculative insight; **stage reached:** 2 (Testable predictions) — Not tested directly. The one bearing measurement (M16) is against it at the 0.4 M-core scale: hashed memory and the count tier are substitutes.
- **Selection priors (judgment):** p = 0.1, impact = 8/10, cost = 48 container-hours, information gain = 0.7; allocation class unconventional; after propagation p = 0.08, impact = 8. Basis: judgment of worker c1 from the node's v1 confidence label ('low') and its stated experiment; not a measurement; NEXT_ACTIONS.md section 3 says the grid needs the GPU
- **Edges:** C1 depends_on F3; R-M16 contradicts F3


## Track G — Memory and knowledge

### G1 — Can TB-scale parameters live on SSD and be paged sparsely at interactive rates?

- **Type / path:** hypothesis / D (Knowledge-computation decoupling); legacy track G; bottleneck BN2
- **Hypothesis:** With <= I/r page reads per token (about 30 at 10k tok/s), a disk-resident table extends memory beyond RAM.
- **Mathematical formulation:** pages/token <= IOPS / r; bytes/token <= 4096*IOPS/r.
- **Assumptions:** Measured QD32 random-read IOPS; lookups batchable across a speculative window.
- **Expected advantage:** Capacity limited by disk (TB) rather than RAM.
- **Existing research:** DiskANN, SCONE offloaded embeddings, infini-gram on disk.
- **Predicted failure conditions:** QD1 latency (about 50-100 us) caps serial dependent lookups at ~1 per token at 10k tok/s.
- **Experiment:** EXP-01 measures IOPS; table-on-disk prototype if C1 is supported.
- **Results:** Not run. M13 gives the read cost of a count tier (about 10 random reads per token); a disk-resident version would need ~10 SSD reads per token, i.e. ~5,000 tok/s at the measured 49k IOPS (estimate from M0, not measured). Index-size scaling measured (w4, M18 d): 0.44 bit/token per decade for the two-level model, so a TB-scale index would not by itself give a strong model.
- **Evidence:** M0: `results/hardware_calibration.json` (SSD random 4 KiB reads: 8.6e3 /s at queue depth 1, >= 4.9e4 /s in parallel); M18(d): `results/w4_index_scaling.json` (bears on it: 0.44 bit/token per decade of index)
- **Confidence:** medium
- **Status:** selected; **classification:** speculative insight; **stage reached:** 2 (Testable predictions) — Not run. Only the budgets (M0, M4, M21) and the index-size law (M18 d) bear on it.
- **Selection priors (judgment):** p = 0.4, impact = 5/10, cost = 12 container-hours, information gain = 0.5; allocation class existing_generalisation; after propagation p = 0.276, impact = 5.5. Basis: judgment of worker c1 from the node's v1 confidence label ('medium') and its stated experiment; not a measurement; the v1 text is written for 10,000 tok/s, M21 governs now
- **Edges:** B4 supports G1; G1 can_combine_with C1; IMPL-p3 derived_from G1; IMPL-n6 derived_from G1; NR-M18D contradicts G1; N6 specialises G1

### G2 — How large a RAM-resident memory can be consulted at 10k tok/s?

- **Type / path:** proposition / D (Knowledge-computation decoupling); legacy track G; bottleneck BN2
- **Hypothesis:** About 10^3 uncached 64-byte reads per token are affordable, so a ~20 GB table is usable at full rate.
- **Mathematical formulation:** reads/token <= R_random / r.
- **Assumptions:** Measured random-access rate with memory-level parallelism.
- **Expected advantage:** 20-40 billion low-precision memory parameters at constant per-token cost.
- **Existing research:** Product-key memory, Memory Layers at Scale.
- **Predicted failure conditions:** TLB misses on 4 KiB pages.
- **Experiment:** EXP-01.
- **Results:** M5: 3,200 random DRAM reads per token at 10k tok/s. M13: an order-5 count tier needs ~10 reads per token, 0.3% of that budget; its index is 46 bytes per training token (5.5 GB for 118M tokens).
- **Audit status (M20):** The v1 text is stated for 10,000 tok/s. At the directive's 50,000 tok/s the budget is 636 reads per token and 1.9e-5 of a 24 GB memory (M21).
- **Evidence:** M0: `results/hardware_calibration.json` (3.2e7 random DRAM reads/s); M5, M21: `research/MATHEMATICAL_RESULTS.md` (3,200 reads per token at 10,000 tok/s; 636 at 50,000 tok/s)
- **Confidence:** high (arithmetic from measured constants; count-tier cost estimated)
- **Status:** supported; **classification:** proven mathematical result; **stage reached:** 1 (Mathematical formulation) — Arithmetic from the measured constants M0; stages beyond formulation do not apply.
- **Edges:** C1 depends_on G2

### G3 — How much does a count-based infinity-gram tier add to a neural core?

- **Type / path:** hypothesis / D (Knowledge-computation decoupling); legacy track G; bottleneck BN2
- **Hypothesis:** Interpolating suffix-array counts with a small core gives large perplexity gains that grow with corpus size.
- **Mathematical formulation:** p = lambda(conf) p_ngram + (1-lambda) p_core.
- **Assumptions:** Corpus matches the test domain.
- **Expected advantage:** Training-free capacity growth.
- **Existing research:** infini-gram, kNN-LM, neural cache.
- **Predicted failure conditions:** Domain shift; sparse counts at long orders.
- **Experiment:** EXP-04 baseline row (n-gram alone and interpolated).
- **Results:** M13: KN-5 alone 6.25 bits/token (GPT-2 BPE, 118M tokens), 1.24 bits per decade of corpus. M16: on the 8k BPE the count tier alone (5.53) beats every tiny neural model (6.15-6.46); interpolation gives 5.45-5.49, i.e. the tier adds ~0.7-1.0 bit to a 0.4-0.8M core and the core adds ~0.3 bit to the tier. M17: the same combination as one model with a shortlist head: 5.48.
- **Audit status (M20):** M20: M13 stands (all 25 table cells reproduced by the reviewer); M20.10: Kneser-Ney order 5 on GPT-2 BPE is 1.38 bits/byte (M13 says 1.37).
- **Evidence:** M13: `results/exp04b_ngram_scaling_gpt2.json` (6.25 bits/token at 117.9 M tokens; 1.24 bits per decade); M16: `results/exp04e_d128L2_dense.json` (interpolation 5.487 on the second half of test); M17: `results/exp04g_count_baseline.json` (5.72 / 5.61 on the 80% index)
- **Confidence:** high at small scale
- **Status:** supported; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison) — Stages 1-5 have evidence at small scale; stage 7 evidence: corpus size over 2.07 decades (M13) and index size over 1.5 decades (M18 d).
- **Edges:** C1 shares_structure_with G3; G4 depends_on G3; R-M13 supports G3; R-M16 supports G3

### G4 — Can learning be done by writing to memory instead of gradient descent?

- **Type / path:** hypothesis / D (Knowledge-computation decoupling); legacy track G; bottleneck BN2
- **Hypothesis:** Appending n-gram rows from new text improves held-out loss on that domain immediately, with no forgetting.
- **Mathematical formulation:** loss(new domain) after insertion of M tokens, zero gradient steps on the core.
- **Assumptions:** C1/G3 hold.
- **Expected advantage:** Continual learning at disk-write cost.
- **Existing research:** kNN-LM datastore growth, neural cache, RETRO.
- **Predicted failure conditions:** Only surface statistics are learned.
- **Experiment:** EXP-04 add-on: insert domain text into the count tier.
- **Results:** In progress: worker q6 (adding text to the index versus gradient fine-tuning, domain shift and new names).
- **Evidence:** (none)
- **Confidence:** medium
- **Status:** selected; **classification:** speculative insight; **stage reached:** 2 (Testable predictions) — No result yet (worker q6 is running).
- **Selection priors (judgment):** p = 0.5, impact = 4/10, cost = 16 container-hours, information gain = 0.5; allocation class unconventional; after propagation p = 0.55, impact = 4.4. Basis: judgment of worker c1 from the node's v1 confidence label ('medium') and its stated experiment; not a measurement
- **Edges:** G4 depends_on G3; IMPL-q6 derived_from G4; G4 can_combine_with ALG-2LEVEL

### G5 — Can the context itself be indexed so that 1M-token contexts cost O(log T) per token?

- **Type / path:** hypothesis / D (Knowledge-computation decoupling); legacy track G; bottleneck BN2
- **Hypothesis:** An online suffix index over the context supplies copy candidates and memory rows regardless of context length.
- **Mathematical formulation:** per-token cost O(log T) lookups vs O(T d) attention.
- **Assumptions:** Long-context use is dominated by retrieval/copy.
- **Expected advantage:** Context length decoupled from compute.
- **Existing research:** Prompt-lookup decoding, neural cache, infini-gram.
- **Predicted failure conditions:** Tasks needing aggregation over the whole context.
- **Experiment:** EXP-03 prompt-lookup variant at long contexts.
- **Results:** (none yet)
- **Evidence:** M18(g): `results/exp04h_window_analysis.json` (bears on it: the index list misses the true token on 23.6% of positions; on 5.0% that token occurs earlier in the 128-token window)
- **Confidence:** medium
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions) — Not run. The 128-token window cache of M18(g) bears on the short-context end only.
- **Selection priors (judgment):** p = 0.3, impact = 4/10, cost = 24 container-hours, information gain = 0.4; allocation class existing_generalisation; after propagation p = 0.3225, impact = 4. Basis: judgment of worker c1 from the node's v1 confidence label ('medium') and its stated experiment; not a measurement
- **Edges:** G5 competes_with E5; ALG-CACHEHEAD supports G5


## Track H — Unconventional inventions

### H1 — Is generated text 'decision-sparse'?

- **Type / path:** hypothesis / A (Exact execution); legacy track H; bottleneck QA
- **Hypothesis:** Only a minority of output tokens are decisions that require the full model; the rest are determined by a short suffix. The decision fraction f_d bounds lossless speed-up at 1/f_d.
- **Mathematical formulation:** f_d = P(cheap predictor argmax != model argmax); S_lossless <= 1/f_d (given free drafts, alpha=0).
- **Assumptions:** Greedy decoding.
- **Expected advantage:** A single measurable quantity that governs Tracks A, D and E.
- **Existing research:** Speculative decoding acceptance rates; Nguyen 2024 n-gram rule coverage of transformer predictions.
- **Predicted failure conditions:** f_d > 0.5 on realistic tasks (then lossless routes cap at 2x).
- **Experiment:** EXP-03.
- **Reopen if:** Much larger stores on repetitive workloads (FAILED_APPROACHES.md)
- **Results:** EXP-03b: decision fraction 0.486 with own-answer store + context; 0.69 with context only. Not decision-sparse at this scale; decreases only ~0.04 per decade of store.
- **Evidence:** M15: `results/exp03b_replay_SmolLM2-135M-Instruct.json` (decision fraction 0.486 with the best store); M19: `results/exp03b_replay_SmolLM2-360M-Instruct.json` (0.526)
- **Confidence:** medium (one small model, 0.9M-token store)
- **Status:** refuted; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Edges:** H1 generalises A1; H1 shares_structure_with D1; H1 generalises E1; NR-M15-SCALE contradicts H1

### H2 — Can hidden-state computation be memoised across contexts?

- **Type / path:** hypothesis / A (Exact execution); legacy track H; bottleneck QA
- **Hypothesis:** For frequent suffixes the top-layer state is predictable from a table keyed by the suffix hash, and a cheap consistency check validates it.
- **Mathematical formulation:** h_L(context) ~ T[hash(suffix_k)] + low-rank correction.
- **Assumptions:** A cheap validity certificate exists.
- **Expected advantage:** Skips the forward pass on cache hits.
- **Existing research:** Attention memoisation, kNN-LM.
- **Predicted failure conditions:** No certificate cheaper than the forward pass (see H6); without it this is just E1.
- **Experiment:** Analytical; merged into E1/A1.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** low
- **Status:** deferred; **classification:** speculative insight; **stage reached:** 1 (Mathematical formulation) — Analytical only; merged into E1/A1 in v1.
- **Selection priors (judgment):** p = 0.05, impact = 4/10, cost = 12 container-hours, information gain = 0.2; allocation class unconventional; after propagation p = 0.0125, impact = 4. Basis: judgment of worker c1 from the node's v1 confidence label ('low') and its stated experiment; not a measurement
- **Edges:** H2 depends_on H6

### H3 — Can a fixed random dynamical system with a trained readout model language?

- **Type / path:** hypothesis / C (New architecture); legacy track H; bottleneck BN1
- **Hypothesis:** A large sparse reservoir (or cellular automaton) plus linear readout approaches trained-RNN quality.
- **Mathematical formulation:** s_t = f(A s_{t-1} + B x_t), A fixed sparse; train readout only.
- **Assumptions:** Echo-state property gives enough memory.
- **Expected advantage:** Training and inference with sparse integer updates.
- **Existing research:** Echo state networks, reservoir computing for text.
- **Predicted failure conditions:** Known: far worse than trained networks per parameter.
- **Experiment:** Cheap check inside EXP-04 if time permits.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** low
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.05, impact = 3/10, cost = 8 container-hours, information gain = 0.2; allocation class unconventional; after propagation p = 0.05, impact = 3. Basis: judgment of worker c1 from the node's v1 confidence label ('low') and its stated experiment; not a measurement

### H4 — Can upper reasoning tiers run asynchronously, only on prediction error?

- **Type / path:** hypothesis / C (New architecture); legacy track H; bottleneck BN3
- **Hypothesis:** An event-driven hierarchy in which tier i+1 is invoked only when tier i's surprisal exceeds a threshold preserves quality at a fraction of compute.
- **Mathematical formulation:** cost = sum_i C_i * P(surprise_{i-1} > tau_i).
- **Assumptions:** Surprisal predicts need for deeper computation.
- **Expected advantage:** Compute proportional to information content.
- **Existing research:** Predictive coding, hierarchical multiscale RNN, BLT entropy patching, dynamic token pooling.
- **Predicted failure conditions:** Upper tier must still ingest skipped tokens (state continuity).
- **Experiment:** EXP-04: gate the neural core by count-tier confidence; measure quality vs fraction of core calls.
- **Reopen if:** A core trained on the count tier's residual (FAILED_APPROACHES.md)
- **Results:** EXP-04c gating table: where the count tier is confident (context order>=3, share>=0.8; 18.9% of positions) its top candidate equals the 135M model's argmax 59% of the time. Running the core only on count-tier prediction error is not lossless; the count tier is a different predictor (75% accurate vs the model's 63% there).
- **Evidence:** M14: `results/exp04c_shortlist_SmolLM2-135M-Instruct_125690275.json` (gating table: 59% agreement at the count tier's confident 18.9% of positions)
- **Confidence:** medium
- **Status:** refuted; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment) — Refuted in its post-hoc form on a pretrained model.
- **Edges:** C5 shares_structure_with H4; H4 generalises E1; CE-M14-GATE contradicts H4; N8 shares_structure_with H4

### H5 — Can a model be partially evaluated with respect to a fixed context?

- **Type / path:** hypothesis / B (Representational transformation); legacy track H; bottleneck QB
- **Hypothesis:** Specialising the network to a system prompt or domain yields a smaller residual network.
- **Mathematical formulation:** f(prompt, x) -> f_prompt(x) with fewer active parameters.
- **Assumptions:** Context makes many units constant.
- **Expected advantage:** Smaller active set per deployment.
- **Existing research:** KV prefix caching, prompt compression, pruning for a task.
- **Predicted failure conditions:** Few units are context-constant.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Evidence:** (none)
- **Confidence:** low
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.1, impact = 3/10, cost = 24 container-hours, information gain = 0.25; allocation class unconventional; after propagation p = 0.1, impact = 3. Basis: judgment of worker c1 from the node's v1 confidence label ('low') and its stated experiment; not a measurement

### H6 — Is there a certificate that a drafted token is correct that is cheaper than the forward pass?

- **Type / path:** hypothesis / A (Exact execution); legacy track H; bottleneck QA
- **Hypothesis:** A randomised sketch (Freivalds-style) could verify drafts in sub-linear time.
- **Mathematical formulation:** Freivalds verifies AB=C in O(n^2) given C; a network's output is not given, only a guessed token.
- **Assumptions:** Linear-algebraic verification transfers to nonlinear networks.
- **Expected advantage:** Would break bound R3.
- **Existing research:** Freivalds' algorithm; verifiable computation (needs a prover that did the work).
- **Predicted failure conditions:** A guessed argmax carries ~17 bits; verifying it requires the logits' ordering, which depends on all weights. No prover exists who has done the work.
- **Experiment:** Analytical argument in MATHEMATICAL_RESULTS R3.
- **Reopen if:** A sub-linear certificate for dense networks appears (FAILED_APPROACHES.md)
- **Results:** No such certificate is known; exact per-token verification costs a full pass. Treated as a working impossibility, not a theorem.
- **Evidence:** M3 consequence 2: `research/MATHEMATICAL_RESULTS.md`
- **Confidence:** high that it fails
- **Status:** refuted; **classification:** mathematical conjecture; **stage reached:** 1 (Mathematical formulation) — Closed analytically; the impossibility is a working assumption, not a theorem (M3 consequence 2).
- **Edges:** H6 contradicts A1; H2 depends_on H6; P-M3 depends_on H6


## Nodes of type question

### Q1 — Can 50,000 useful tokens/s of general-purpose quality run on the target laptop?

- **Type / path:** question / none (No single path (bounds, methods, cross-path))
- **Summary:** The directive's target (RESEARCH_DIRECTIVE.md section II): 20 microseconds per useful token, single user, offline. M21 reduces it to three deficits (BN1-BN3) and one bound on Path A.
- **Assumptions:** Hardware constants M0 of the reference laptop.
- **Predictions:** Reachable only by a per-token core of about 0.2 M parameters on the CPU, or by a GPU architecture emitting >= 4-20 tokens per call with <= 1.8e7 parameters of dense work per token (M21, CURRENT_STATE.md).
- **Evidence:** II, XI: `research/RESEARCH_DIRECTIVE.md`; M21: `research/MATHEMATICAL_RESULTS.md`
- **Status:** open; **classification:** none; **stage reached:** 0 (none)
- **Edges:** Q1 depends_on P-M21

### Q2 — Was the reported ~8x on small models a constant factor, a scaling relation, or an artefact?

- **Type / path:** question / none (No single path (bounds, methods, cross-path))
- **Summary:** Directive sections XII and XIV ask for an independent review of the approximate 8x result (tiny two-level model vs the published TinyStories-1M model). The audit (M20.1-2) found the evaluation set contaminated and the speed factor to be the published model's 50,257-token vocabulary. The clean re-run (p0) and equal-vocabulary baselines (p4) are in progress.
- **Assumptions:** (none stated)
- **Predictions:** Against a 1M-style core with an 8,192-token output the analytic gap is 1.8x at unknown quality (M20.2).
- **Evidence:** findings 1-2: `research/AUDIT_SESSION2.md`; M20.1-2, M18(i): `research/MATHEMATICAL_RESULTS.md`
- **Status:** open; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p0 derived_from Q2; IMPL-p4 derived_from Q2; IMPL-q9 derived_from Q2; Q2 derived_from R-M18I

### Q3 — Which of the project's results and running ideas are new relative to published work?

- **Type / path:** question / none (No single path (bounds, methods, cross-path))
- **Summary:** The directive (XIII, XV) requires usefulness and novelty to be reported separately. The two-level head turned out to be Bengio et al.'s short list (PRIOR_ART.md 10b); the references of IDEAS_ROUND3.md are search snippets only.
- **Assumptions:** (none stated)
- **Evidence:** 10, 10b: `research/PRIOR_ART.md`; prior-art limits: `research/IDEAS_ROUND3.md`
- **Status:** open; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-r1 derived_from Q3; V-PRIOR-2026 derived_from Q3; V-PRIOR-N derived_from Q3

### QA — How far can exact execution of existing models go on this hardware?

- **Type / path:** question / A (Exact execution)
- **Summary:** M21 consequence 1: Path A cannot reach the target on this hardware by any batching or speculation (the arithmetic alone is 7.6x to 5.6e6 x over the GPU budget for 1.35e8-1e14 parameters); it remains worth pursuing for factors of 2-10 on real models.
- **Assumptions:** (none stated)
- **Evidence:** M3, M21: `research/MATHEMATICAL_RESULTS.md`
- **Status:** open; **classification:** none; **stage reached:** 0 (none)
- **Edges:** QA derived_from P-M3

### QB — What does transforming an existing model's representation buy beyond quantisation?

- **Type / path:** question / B (Representational transformation)
- **Summary:** M12: post-hoc compression of weights as numbers is worth roughly 1.2-1.3x on memory traffic (two models of one family). Path B candidates must therefore change what is computed, not re-encode the same weights.
- **Assumptions:** (none stated)
- **Evidence:** M12: `research/MATHEMATICAL_RESULTS.md`; M12: `results/exp02_weight_redundancy_SmolLM2-135M-Instruct.json`
- **Status:** open; **classification:** none; **stage reached:** 0 (none)
- **Edges:** QB derived_from R-M12


## Nodes of type bottleneck

### BN1 — Deficit (i): quality per multiply-add of the per-token core

- **Type / path:** bottleneck / C (New architecture)
- **Summary:** The 20-microsecond budget is met on one CPU thread only by cores of about 0.2 M parameters or less (M21 consequence 4, cloud CPU timings); models that fast are far below a useful assistant (1.3-1.6 bits/byte on WikiText against 0.98 for SmolLM2-135M, CURRENT_STATE.md). Candidates named by M21: sparse-stream cores (n2), gated computation (q1), context mixing (n7), large vocabulary (q2).
- **Assumptions:** Assumes the per-token work is a dense core whose cost grows as d^2 while the short-list head grows as d (M18 c).
- **Evidence:** M21 consequence 5(i): `research/MATHEMATICAL_RESULTS.md`; Objectives: `research/CURRENT_STATE.md`
- **Status:** open; **classification:** proven mathematical result; **stage reached:** 1 (Mathematical formulation)
- **Edges:** BN1 derived_from P-M21; NR-M18C supports BN1; CE-M24 derived_from BN1

### BN2 — Deficit (ii): quality per byte read of a memory touched at <= 1e-5 per token

- **Type / path:** bottleneck / D (Knowledge-computation decoupling)
- **Summary:** A model with 1e11-1e14 stored parameters meets the budget only if each token touches ~3e-8 (1 TB) to ~3e-10 (100 TB) of them from disk and ~2e-5 of RAM. The only such memory measured (count index) costs ~3-10 reads per token but its knowledge is worth only 0.44-1.0 bit per decade of size (M13, M18 d). Candidates named by M21: index scaling (p3), neural keys (n3), topic paging (n6), soft index (n4), writing to memory (q6).
- **Assumptions:** Assumes n-gram-keyed (literal surface form) addressing.
- **Evidence:** M21 consequences 2 and 5(ii): `research/MATHEMATICAL_RESULTS.md`; M18(d): `results/w4_index_scaling.json`
- **Status:** open; **classification:** proven mathematical result; **stage reached:** 1 (Mathematical formulation)
- **Edges:** BN2 derived_from P-M21; BN2 derived_from P-M4; NR-M18D supports BN2

### BN3 — Deficit (iii): heavy computation amortised over many tokens or moved off the critical path

- **Type / path:** bottleneck / C (New architecture)
- **Summary:** The GPU is usable at 50,000 tok/s only by architectures that emit many tokens per call or keep a heavy network off the per-token critical path; its ceiling is a ~1.8e7-parameter dense-equivalent per token. Candidates named by M21: trunk (p5), lagged heavy lane (n1), distillation (p6).
- **Assumptions:** Assumes semantics change more slowly than tokens, so that state computed K tokens ago is still useful.
- **Evidence:** M21 consequences 3 and 5(iii): `research/MATHEMATICAL_RESULTS.md`
- **Status:** open; **classification:** proven mathematical result; **stage reached:** 1 (Mathematical formulation)
- **Edges:** BN3 derived_from P-M21; NR-M23 derived_from BN3; R-M25 derived_from BN3


## Nodes of type hypothesis

### N1 — Lagged heavy lane

- **Type / path:** hypothesis / C (New architecture); bottleneck BN3
- **Summary:** A per-token fast lane (tiny core + index head) sees a heavy model's state only for tokens <= t - Delta, so the heavy lane processes K = Delta positions per pass exactly, with no speculation or rollback. The unmeasured quantity is rho(Delta), the fraction of the heavy model's advantage that survives the lag.
- **Assumptions:** The heavy model's advantage is slow state, not fast local composition; a GPU is available (on a CPU there is no multiply-add gain).
- **Predictions:** rho(1) 0.6-0.8, rho(8) 0.3-0.5, rho(32) 0.15-0.3 (expected, IDEAS_ROUND3.md) | 10-18x tokens/s for the same heavy weights on the laptop GPU [ESTIMATE in the source]
- **Existing research:** Tandem Transformers, Block Transformer, N-vium (search snippets only; unverified)
- **Falsifier:** rho(8) < 0.2; that would also close C5 and D2 at this scale
- **Experiment:** experiments/tasks/n1.md: staleness curve rho(K) with TinyStories-28M as the heavy lane
- **Evidence:** N1: `research/IDEAS_ROUND3.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.3, impact = 8/10, cost = 144 container-hours, information gain = 0.9; allocation class unconventional; after propagation p = 0.3, impact = 8.8. Basis: IDEAS_ROUND3.md: prior 30% for >= 2x on its stated metric (5% for >= 10x), cost 6 container-days in its ranking table; impact and information gain are judgments of worker c1 from the report's text; the report calls it the experiment most informative about larger scale
- **Edges:** IMPL-n1 derived_from N1; N1 specialises C5; N1 shares_structure_with D2; N1 can_combine_with ALG-2LEVEL; N1 requires_verification V-PRIOR-N

### N2 — Activation-addressed sparse-stream core

- **Type / path:** hypothesis / C (New architecture); bottleneck BN1
- **Summary:** A wide (d = 1024-4096), exactly k-sparse residual stream: every matrix product becomes a sum of k weight rows, so core cost is linear in d, the same order as the short-list head.
- **Assumptions:** Top-k training works without dead units; row gathers cost about what their arithmetic suggests.
- **Predictions:** sparse d1024/k16 is about equal to a dense core costing 2-4x more (expected, IDEAS_ROUND3.md)
- **Existing research:** TopK Language Models, Spark Transformer, product-key memory (search snippets only; unverified)
- **Falsifier:** not at least 0.02 bits/byte better than dense d128 L2 at equal multiply-adds
- **Experiment:** experiments/tasks/n2.md
- **Evidence:** N2: `research/IDEAS_ROUND3.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.3, impact = 8/10, cost = 192 container-hours, information gain = 0.7; allocation class unconventional; after propagation p = 0.3, impact = 9.6. Basis: IDEAS_ROUND3.md: prior 30% for >= 2x on its stated metric (5% for >= 10x), cost 8+ container-days in its ranking table; impact and information gain are judgments of worker c1 from the report's text
- **Edges:** IMPL-n2 derived_from N2; N2 invalidates_assumption_of NR-M18C; N2 competes_with N9; N2 requires_verification V-PRIOR-N

### N3 — Neural-key successor index

- **Type / path:** hypothesis / D (Knowledge-computation decoupling); bottleneck BN2
- **Summary:** Successor lists keyed by a learned discrete code of the context (product-quantised core state) as well as by the literal n-gram, filled by counting: learned context classes pool statistics across surface forms.
- **Assumptions:** The code carries information the core does not already use (risk: circularity, the M16 absorption again).
- **Predictions:** coverage 80-83%, -0.15 to -0.35 bit at 3-6 extra RAM reads (expected, IDEAS_ROUND3.md)
- **Existing research:** kNN-LM, RetoMaton, Lngram (search snippets only; unverified)
- **Falsifier:** less than 0.08 bit over the non-neural control
- **Experiment:** experiments/tasks/n3.md
- **Evidence:** N3: `research/IDEAS_ROUND3.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.35, impact = 5/10, cost = 72 container-hours, information gain = 0.6; allocation class unconventional; after propagation p = 0.35, impact = 6.75. Basis: IDEAS_ROUND3.md: prior 35% for >= 2x on its stated metric (8% for >= 10x), cost 3 container-days in its ranking table; impact and information gain are judgments of worker c1 from the report's text
- **Edges:** IMPL-n3 derived_from N3; N3 invalidates_assumption_of NR-M18D; N3 shares_structure_with N4; N3 can_combine_with ALG-CACHEHEAD; N3 requires_verification V-PRIOR-N

### N4 — Teacher-compiled soft index

- **Type / path:** hypothesis / D (Knowledge-computation decoupling); bottleneck BN2
- **Summary:** Successor lists filled with a strong teacher's next-token distributions averaged over occurrences instead of one-hot corpus successors.
- **Assumptions:** Variance, not the bias of a 4-gram key, limits the index.
- **Predictions:** soft-50M is about equal to hard-200M to hard-500M (expected, IDEAS_ROUND3.md)
- **Existing research:** Deoras et al. 2011, Suresh et al. 2019 (search snippets only; unverified)
- **Falsifier:** corpus multiplier < 2, or < 0.05 bit over hard-50M plus logit distillation
- **Experiment:** experiments/tasks/n4.md
- **Evidence:** N4: `research/IDEAS_ROUND3.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.4, impact = 4/10, cost = 96 container-hours, information gain = 0.5; allocation class unconventional; after propagation p = 0.4, impact = 4. Basis: IDEAS_ROUND3.md: prior 40% (index bytes; 20% as decode speed) for >= 2x on its stated metric (12% for >= 10x), cost 4 container-days in its ranking table; impact and information gain are judgments of worker c1 from the report's text
- **Edges:** IMPL-n4 derived_from N4; N3 shares_structure_with N4; N4 shares_structure_with F1

### N5 — Phrase vocabulary with spell-out escape

- **Type / path:** hypothesis / C (New architecture); bottleneck BN1
- **Summary:** A short-list head costs m*d whatever V is, so use 1e5-1e6 multi-token units and replace the vocabulary tail by an escape into sub-unit spelling: fewer core passes per byte, no V*d product.
- **Assumptions:** Successor lists do not thin out too fast as V grows.
- **Predictions:** within +-0.01 bits/byte at 1.6-2.2x bytes/s (expected, IDEAS_ROUND3.md); ceiling about 2-3x
- **Existing research:** SuperBPE, dynamic vocabularies, zip2zip (search snippets only; unverified)
- **Falsifier:** more than 0.03 bits/byte worse with less than 1.5x bytes/s at every V
- **Experiment:** IDEAS_ROUND3.md N5; worker q2 tests the large-vocabulary part with a count tail (experiments/tasks/q2.md), not the spell-out escape
- **Evidence:** N5: `research/IDEAS_ROUND3.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.35, impact = 3/10, cost = 48 container-hours, information gain = 0.4; allocation class unconventional; after propagation p = 0.35, impact = 3.3. Basis: IDEAS_ROUND3.md: prior 35% for >= 2x on its stated metric (1% for >= 10x), cost 2 container-days in its ranking table; impact and information gain are judgments of worker c1 from the report's text
- **Edges:** IMPL-q2 derived_from N5; N5 can_combine_with ALG-COUNTTAIL; N5 depends_on ALG-2LEVEL; CI-BIGVOCAB-COUNTTAIL derived_from N5

### N6 — Topic-paged index (working-set law)

- **Type / path:** hypothesis / D (Knowledge-computation decoupling); bottleneck BN2
- **Summary:** Partition the index by document cluster and keep in RAM only the shards selected by the running context, re-selected every ~64 tokens with sequential SSD reads issued ahead of need.
- **Assumptions:** Text has topical structure the selector can read causally (WikiText is the friendly case).
- **Predictions:** a selected 5% of the index is within 0.05 bit of the full index (expected, IDEAS_ROUND3.md)
- **Existing research:** Mahajan, Beeferman and Huang 1999 (search snippet only; unverified)
- **Falsifier:** selected-5% more than 0.2 bit worse than full, or no better than random-20%
- **Experiment:** experiments/tasks/n6.md (phase 1 needs no training)
- **Evidence:** N6: `research/IDEAS_ROUND3.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.65, impact = 6/10, cost = 12 container-hours, information gain = 0.8; allocation class unconventional; after propagation p = 0.65, impact = 6.6. Basis: IDEAS_ROUND3.md: prior 65% for >= 2x on its stated metric (30% for >= 10x), cost 0.5 container-day in its ranking table; impact and information gain are judgments of worker c1 from the report's text; the report says it decides whether a TB-scale index has a route at all
- **Edges:** IMPL-n6 derived_from N6; N6 specialises G1; N6 can_combine_with ALG-2LEVEL

### N7 — Context-mixing head with no matrix product

- **Type / path:** hypothesis / C (New architecture); bottleneck BN1
- **Summary:** Score candidates by gated logistic mixing of many count statistics, mixer weights selected by a hashed context (PAQ / gated linear networks); also the fast CPU baseline at tiny-model quality that the project has not run.
- **Assumptions:** Stays in the tiny-quality regime; does not address capability.
- **Predictions:** 5.35-5.55 bits/token at 150-400k tok/s (expected, IDEAS_ROUND3.md)
- **Existing research:** PAQ / lpaq, gated linear networks (search snippets only; unverified). Essentially nothing new as a method.
- **Falsifier:** no configuration beats 5.60 bits at >= 160k tok/s
- **Experiment:** experiments/tasks/n7.md
- **Evidence:** N7: `research/IDEAS_ROUND3.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.45, impact = 5/10, cost = 72 container-hours, information gain = 0.8; allocation class unconventional; after propagation p = 0.45, impact = 4.95. Basis: IDEAS_ROUND3.md: prior 45% for >= 2x on its stated metric (12% for >= 10x), cost 1 container-day plus ~2 days of coding in its ranking table; impact and information gain are judgments of worker c1 from the report's text; if it wins, D9 and D11 must be restated against it
- **Edges:** IMPL-n7 derived_from N7; N7 competes_with E3; N7 can_combine_with ALG-COUNTTAIL; AN2 shares_structure_with N7; CI-MIXHEAD-TRUNK derived_from N7; N7 can_combine_with C5; N7 requires_verification V-PRIOR-N

### N8 — Stateless on-demand core

- **Type / path:** hypothesis / C (New architecture); bottleneck BN1
- **Summary:** All cross-token state in a cheap path computed for every token; the expensive path is position-local and runs only when a gate computed from index statistics alone says the head is undecided, so the skip pattern is known at training time.
- **Assumptions:** A position-local heavy path suffices (it cannot do multi-hop composition).
- **Predictions:** 30% gating within 0.01 bits/byte of always-on (expected, IDEAS_ROUND3.md); honest ceiling about 3x
- **Existing research:** N-vium, M2R2, FlexiDepth (search snippets only; unverified)
- **Falsifier:** no better than the dense baseline at equal average cost (+-0.005)
- **Experiment:** IDEAS_ROUND3.md N8 (not assigned; worker q1's two-exit model is the nearest running experiment)
- **Evidence:** N8: `research/IDEAS_ROUND3.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.3, impact = 3/10, cost = 72 container-hours, information gain = 0.4; allocation class unconventional; after propagation p = 0.205, impact = 3. Basis: IDEAS_ROUND3.md: prior 30% for >= 2x on its stated metric (1% for >= 10x), cost 3 container-days in its ranking table; impact and information gain are judgments of worker c1 from the report's text
- **Edges:** N8 specialises E1; N8 shares_structure_with H4; NR-M23 contradicts N8

### N9 — Linear-cost lookup core (C2 refined)

- **Type / path:** hypothesis / C (New architecture); bottleneck BN1
- **Summary:** Each d x d product replaced by C table lookups indexed by learned hash codes of sub-vectors, trained from scratch: core cost C*d int8 adds, linear in d.
- **Assumptions:** Error does not compound with depth; lookups beat SIMD multiplies.
- **Predictions:** a d = 512 lookup core costs about what a dense d = 128 core costs (IDEAS_ROUND3.md)
- **Existing research:** MADDNESS, LUT-NN, LookupFFN (search snippets / PRIOR_ART.md section 3)
- **Falsifier:** FFN-only loses more than 0.02 bits/byte against dense d256, or is less than 2x faster in the engine
- **Experiment:** IDEAS_ROUND3.md N9 (not assigned)
- **Evidence:** N9: `research/IDEAS_ROUND3.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.15, impact = 5/10, cost = 120 container-hours, information gain = 0.4; allocation class unconventional; after propagation p = 0.15, impact = 6. Basis: IDEAS_ROUND3.md: prior 15% for >= 2x on its stated metric (2% for >= 10x), cost 5 container-days in its ranking table; impact and information gain are judgments of worker c1 from the report's text; the report calls it the least likely of the nine
- **Edges:** N9 invalidates_assumption_of NR-M18C; N9 specialises C2; N2 competes_with N9; IMPL-b1 derived_from N9

### X-PIPE — Speculative pipelined decoding of one stream on idle cores

- **Type / path:** hypothesis / A (Exact execution); bottleneck BN1
- **Summary:** While one core computes the network state for position t, other cores already compute position t+1 for the 1-3 most likely values of token t (the index proposes them before the network runs); output exactly equals single-thread greedy.
- **Assumptions:** Hand-off between threads is cheap relative to a 16-40 microsecond step.
- **Predictions:** a two-core pipeline approaches 1/(1 - p/2) for first-guess hit probability p (to be derived exactly, experiments/tasks/q5.md)
- **Existing research:** Value prediction in processors; lookahead decoding (named in the brief; worker r1 checks)
- **Falsifier:** measured tokens/s on 2-4 threads no better than 1 thread
- **Experiment:** experiments/tasks/q5.md
- **Evidence:** task brief: `experiments/tasks/q5.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.4, impact = 3/10, cost = 17.5 container-hours, information gain = 0.5; allocation class unconventional; after propagation p = 0.4, impact = 3.375. Basis: judgment of worker c1 from the task brief; no prior is given in the source
- **Edges:** IMPL-q5 derived_from X-PIPE; X-PIPE can_combine_with ALG-INT8SCREEN; X-PIPE depends_on ALG-2LEVEL

### A2-REP — Lossless speculation on a repetitive workload (code edits, SQL)

- **Type / path:** hypothesis / A (Exact execution); bottleneck QA
- **Summary:** EXP-03 on a workload with repetitive outputs, where prior art reports the largest speculation gains; the project's own extraction and closed-QA prompts already give 3.2-3.7 tokens per pass.
- **Assumptions:** A repetitive workload is available locally (code edits or SQL).
- **Predictions:** tokens per pass well above the 2.06 of open-ended chat answers; prior art reports 5x (FAILED_APPROACHES.md)
- **Falsifier:** tokens per pass <= 2.5 on such a workload
- **Experiment:** experiments/03a_generate.py + 03b_replay.py on a code-edit or SQL prompt set
- **Evidence:** section 4: `research/NEXT_ACTIONS.md`; A2 'Reopen if': `research/FAILED_APPROACHES.md`; M15: `results/exp03b_replay_SmolLM2-135M-Instruct.json` (information extraction 3.70, closed QA 3.24 tokens per pass)
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.5, impact = 4/10, cost = 6 container-hours, information gain = 0.5; allocation class existing_generalisation; after propagation p = 0.6, impact = 4. Basis: judgment of worker c1 from the task breakdown of M15
- **Edges:** A2-REP specialises A2; IMPL-x1 derived_from A2-REP


## Nodes of type proposition

### P-M3 — Largest dense model at 10,000 tok/s on the laptop (M3; discovery D1)

- **Type / path:** proposition / none (No single path (bounds, methods, cross-path))
- **Summary:** No scheme that gives every emitted token a full dense pass through more than ~9e7 parameters reaches 10,000 tok/s on this machine; the CPU single-stream limit is ~1.35e6 parameters. Conditional part: exact acceleration of a larger model cannot reach it, given that certifying a token requires evaluating the network (H6).
- **Assumptions:** Measured constants M0; consequence 2 assumes no cheaper certificate (H6: a working assumption, not a theorem).
- **Evidence:** M3: `research/MATHEMATICAL_RESULTS.md`; M0: `results/hardware_calibration.json`
- **Status:** stands; **classification:** proven mathematical result; **stage reached:** 1 (Mathematical formulation)
- **Edges:** P-M21 generalises P-M3; QA derived_from P-M3; P-M3 depends_on H6

### P-M4 — Multi-terabyte models: dense evaluation impossible, sparse access forced (M4; discovery D2)

- **Type / path:** proposition / D (Knowledge-computation decoupling)
- **Summary:** A dense 2 TB model costs >= 1,504 s per token here; a multi-TB parameter set is usable only if each token touches <= 1e-5 of it (at 10 tok/s) through address-then-read structures; a dependent chain of SSD reads costs 116 microseconds per hop.
- **Assumptions:** Measured constants M0.
- **Evidence:** M4: `research/MATHEMATICAL_RESULTS.md`; M0: `results/hardware_calibration.json`
- **Status:** stands; **classification:** proven mathematical result; **stage reached:** 1 (Mathematical formulation)
- **Edges:** BN2 derived_from P-M4

### P-M9 — Output-layer arithmetic (M9; discovery D3)

- **Type / path:** proposition / C (New architecture)
- **Summary:** A full softmax costs V*d multiply-adds (V = 50,257, d = 256: 12.9 M, nearly five times the one-stream CPU budget of M3); a shortlist of m candidates costs m*d. Greedy decoding is unchanged iff the argmax is inside the shortlist.
- **Assumptions:** (none stated)
- **Evidence:** M9: `research/MATHEMATICAL_RESULTS.md`
- **Status:** stands; **classification:** proven mathematical result; **stage reached:** 1 (Mathematical formulation)
- **Edges:** P-M9 supports E3

### P-M7 — Lossless speculation law (M7)

- **Type / path:** proposition / A (Exact execution)
- **Summary:** S = E[L + 1] / (1 + alpha k + c_d/c_0); with independent acceptance p, S -> 1/(1 - p): lossless 10x needs p >= 0.9. S can never exceed the compute bound of M3.
- **Assumptions:** Verification cost c(k) = c0 (1 + alpha k); greedy decoding.
- **Evidence:** M7: `research/MATHEMATICAL_RESULTS.md`
- **Status:** stands; **classification:** proven mathematical result; **stage reached:** 1 (Mathematical formulation)
- **Edges:** P-M7 supports A1

### P-M21 — Budgets at 50,000 tok/s on the target laptop (M21)

- **Type / path:** proposition / none (No single path (bounds, methods, cross-path))
- **Summary:** At 20 microseconds per token: GPU 35.7 MFLOP (a dense pass through <= 17.8 M parameters per emitted token, however batched) and >= 4.2 tokens per synchronous GPU call; one CPU thread 0.55 MFLOP (<= 0.27 M parameters); 636 random DRAM reads; about one SSD page, requested >= 6 tokens ahead. Dense use of 1e11-1e14 parameters is 5,600x to 5.6e6 x over the GPU arithmetic budget.
- **Assumptions:** Measured constants M0 (laptop); the energy row is an estimate; consequence 4 uses cloud CPU timings.
- **Predictions:** Path A cannot reach the target on this hardware (consequence 1). | The GPU is usable only by architectures emitting >= 4, realistically 20-100, tokens per call (consequence 3).
- **Evidence:** M21: `research/MATHEMATICAL_RESULTS.md`; M0: `results/hardware_calibration.json`
- **Status:** stands; **classification:** proven mathematical result; **stage reached:** 1 (Mathematical formulation)
- **Edges:** BN1 derived_from P-M21; BN2 derived_from P-M21; BN3 derived_from P-M21; P-M21 generalises P-M3; Q1 depends_on P-M21


## Nodes of type algorithm

### ALG-2LEVEL — Two-level output layer with the n-gram successor short list as its head

- **Type / path:** algorithm / C (New architecture)
- **Summary:** Head = softmax over m successor candidates of the context plus an escape unit, count prior of 5 learned scalars; tail = softmax over the rest. A proper distribution; exact greedy decoding needs the tail only when P(best candidate) < P(ESC) [PROVEN, M17]. Implementation frozen in discoveries/two_level_shortlist_head/.
- **Assumptions:** An n-gram index disjoint from the gradient data (the leak of M17); in-domain text; tiny core.
- **Audit status (M20):** M20: bits/token stand subject to the WikiText overlap (M20.5); every Level-1 statement is withdrawn; speed ratios await worker a1's one-process timing.
- **Evidence:** M17: `implementations/escape_lm.py`; M17: `experiments/04g_escape_softmax.py`; M17: `results/exp04g_esc64_prior.json` (5.477 bits/token, top-1 34.2%); M17: `tests/test_tiny_infer.py` (engine reproduces PyTorch)
- **Status:** stands_with_correction; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison) — As E3: quality comparisons through stage 5; held-out evaluation not clean (M20.5, M20.9); prior art checked (Bengio et al. 2000: not a new idea).
- **Edges:** NR-M18C derived_from ALG-2LEVEL; ALG-2LEVEL derived_from E3; ALG-COUNTTAIL specialises ALG-2LEVEL; ALG-CACHEHEAD specialises ALG-2LEVEL; R-M18I derived_from ALG-2LEVEL; N5 depends_on ALG-2LEVEL; X-PIPE depends_on ALG-2LEVEL; N6 can_combine_with ALG-2LEVEL; G4 can_combine_with ALG-2LEVEL; C5 can_combine_with ALG-2LEVEL; F1 can_combine_with ALG-2LEVEL; N1 can_combine_with ALG-2LEVEL; CI-TRUNK-SHORTLIST derived_from ALG-2LEVEL; CI-TINY-DRAFTER derived_from ALG-2LEVEL; A1 can_combine_with ALG-2LEVEL; NR-M22B specialises ALG-2LEVEL; R-M22C supports ALG-2LEVEL; CE-M24 invalidates_assumption_of ALG-2LEVEL

### ALG-COUNTTAIL — Count-model (Kneser-Ney bigram) tail: no vocabulary-sized product anywhere

- **Type / path:** algorithm / C (New architecture)
- **Summary:** Replacing the neural tail by a Kneser-Ney bigram renormalised outside the list costs 0.216 bit at m = 64 (5.692 vs 5.477) and 0.16 bit at m = 256; exact greedy decoding then runs at head-only speed (12,081 vs 5,910 tok/s in one session, cloud CPU).
- **Assumptions:** (none stated)
- **Audit status (M20):** M20.6: the learned escape is worth 0.30 bit over the fixed list mass at equal tail (not 0.51), and that arm is mis-specified as a test of Bengio's form. One seed. Follows Bengio et al. (2000), who used the trigram for out-of-list words.
- **Evidence:** M18(f): `implementations/escape_tail_lm.py`; M18(f): `results/exp04j_tail_bi64.json` (5.692 bits/token); M18(f): `results/exp05d_same_session.json` (2.04x best / 2.01x median over the neural tail, same session)
- **Status:** stands_with_correction; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** ALG-COUNTTAIL specialises ALG-2LEVEL; R-M18F supports ALG-COUNTTAIL; N7 can_combine_with ALG-COUNTTAIL; N5 can_combine_with ALG-COUNTTAIL; CI-BIGVOCAB-COUNTTAIL derived_from ALG-COUNTTAIL

### ALG-CACHEHEAD — Context-cache candidates and features in the short-list head

- **Type / path:** algorithm / C (New architecture)
- **Summary:** Up to 16 of the 64 slots filled from the 128-token window plus cache features (9 new scalars): 5.321 bits/token; with a recent-token source 5.304 (seed 0) and 5.306 (seed 1) against 5.477 / 5.482. No decoding path or timing exists.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20: the four cache-head numbers match the result files; WikiText overlap caveat M20.5 applies. Prior art: neural cache / pointer (PRIOR_ART.md, DISCOVERIES.md note for D14).
- **Evidence:** M18(g): `implementations/escape_cache_lm.py`; M18(g): `results/exp04h_c16_feats_recent.json` (5.304); M18(g): `results/exp04h_c16_feats_recent_seed1.json` (5.306); M18(g): `tests/test_escape_cache.py`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** ALG-CACHEHEAD specialises ALG-2LEVEL; ALG-CACHEHEAD supports G5; R-M18G supports ALG-CACHEHEAD; N3 can_combine_with ALG-CACHEHEAD; V-CACHE-DECODE derived_from ALG-CACHEHEAD; ALG-CACHEHEAD requires_verification V-CACHE-DECODE

### ALG-INT8SCREEN — Faster exact engine with an int8-screened full-vocabulary product

- **Type / path:** algorithm / A (Exact execution)
- **Summary:** tiny_infer_fast.py: no allocation per token, column-form products, bucket-directory lookups, and an int8-screened vocabulary product with a proven error bound whose selected token is bit-identical to the float32 product's. Same tokens as the reference engine on all 537,600 benchmark tokens; 50 new tests.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20: 'the exactness and relative speed of the faster engine' stand; a speed-up over the project's own first engine is not an efficiency level; '10,500 tok/s exact' was the best of 5 rounds of a partly contended run (median 9,672).
- **Evidence:** M18(h): `implementations/tiny_infer_fast.py`; M18(h): `tests/test_tiny_infer_fast.py`; M18(h): `results/exp07_engine_benchmark.json`; M18(h): `results/exp05e_fast_engine_real_models.json` (trained models, both engines, identical tokens)
- **Status:** stands; **classification:** verified engineering improvement; **stage reached:** 5 (Competitive baseline comparison) — The improvement is over the project's own first engine (M20.3), on cloud CPUs only.
- **Edges:** ALG-INT8SCREEN supports A5; R-M18H supports ALG-INT8SCREEN; X-PIPE can_combine_with ALG-INT8SCREEN; ALG-INT8SCREEN requires_verification V-LAPTOP

### ALG-SUFFIXSPEC — Lossless speculative loop with free suffix-store drafts

- **Type / path:** algorithm / A (Exact execution)
- **Summary:** Drafts from a suffix store of the model's own earlier answers plus the running context, verified in one pass; output identical to plain greedy (0 of 100 prompts differ on both models). Implementation frozen in discoveries/lossless_suffix_speculation/.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20.7 (duplicate prompts): about 2.01 instead of 2.06 tokens per pass by the reviewer's estimate, pending worker a1.
- **Evidence:** M15: `implementations/suffix_store.py`; M15: `experiments/03c_speculative_loop.py`; M15: `results/exp03c_loop_SmolLM2-135M-Instruct.json`; M19: `results/exp03c_loop_SmolLM2-360M-Instruct_k16.json`; M15: `tests/test_suffix_store.py`
- **Status:** stands_with_correction; **classification:** reproduced discovery; **stage reached:** 4 (Working prototype)
- **Edges:** ALG-SUFFIXSPEC derived_from A1


## Nodes of type implementation

### IMPL-p0 — Worker p0: Clean re-baseline of the TinyStories comparison and the size of the contamination

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** Experiment of worker p0 (branch main-io9rgj-p0); deadline 12:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/p0.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p0 derived_from E3; IMPL-p0 derived_from Q2; R-M18I requires_verification IMPL-p0

### IMPL-p1 — Worker p1: Much longer training (80 M, 240 M tokens) of the 0.40 M-parameter two-level model on TinyStories

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** Experiment of worker p1 (branch main-io9rgj-p1); deadline 16:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** Swarm status: `research/RESUME.md` (brief given in the session prompt, summarised in RESUME.md)
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p1 derived_from E3; IMPL-p1 derived_from AN6

### IMPL-p2 — Worker p2: Best head on TinyStories at fixed core: smoothed prior, context cache, context 256, m=128, combination, second seed

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** Experiment of worker p2 (branch main-io9rgj-p2); deadline 16:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** Swarm status: `research/RESUME.md` (brief given in the session prompt, summarised in RESUME.md)
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p2 derived_from E3

### IMPL-p3 — Worker p3: Memory-lean index build; index-size sweep 10 M-400 M tokens and order-5 index on TinyStories

- **Type / path:** implementation / D (Knowledge-computation decoupling); bottleneck BN2
- **Summary:** Experiment of worker p3 (branch main-io9rgj-p3); deadline 16:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** Swarm status: `research/RESUME.md` (brief given in the session prompt, summarised in RESUME.md)
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p3 derived_from G1

### IMPL-p4 — Worker p4: Equal-vocabulary dense baselines (8,192 tokens, full softmax), long-trained, with timings

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** Experiment of worker p4 (branch main-io9rgj-p4); deadline 16:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** Swarm status: `research/RESUME.md` (brief given in the session prompt, summarised in RESUME.md)
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p4 derived_from Q2; IMPL-p4 derived_from AN6; R-M18I requires_verification IMPL-p4

### IMPL-p5 — Worker p5: Global trunk once every K tokens + tiny local decoder

- **Type / path:** implementation / C (New architecture); bottleneck BN3
- **Summary:** Experiment of worker p5 (branch main-io9rgj-p5); deadline 18:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/p5.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p5 derived_from C5; IMPL-p5 derived_from D2; IMPL-p5 derived_from CI-TRUNK-SHORTLIST

### IMPL-p6 — Worker p6: Distillation from TinyStories-28M into the two-level model

- **Type / path:** implementation / B (Representational transformation); bottleneck BN3
- **Summary:** Experiment of worker p6 (branch main-io9rgj-p6); deadline 18:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/p6.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p6 derived_from F1

### IMPL-p7 — Worker p7: Tiny model as a free draft model for lossless speed-up of TinyStories-28M/8M/3M

- **Type / path:** implementation / A (Exact execution); bottleneck QA
- **Summary:** Experiment of worker p7 (branch main-io9rgj-p7); deadline 18:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/p7.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p7 derived_from A1; IMPL-p7 derived_from CI-TINY-DRAFTER

### IMPL-p8 — Worker p8: Speed/quality frontier of core sizes with the fast engine; count tail on TinyStories; same-session ratios

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** Experiment of worker p8 (branch main-io9rgj-p8); deadline 16:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** Swarm status: `research/RESUME.md` (brief given in the session prompt, summarised in RESUME.md)
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p8 derived_from E3

### IMPL-p9 — Worker p9: Multi-draft (tree) lossless speculation with free index drafts on SmolLM2-135M/360M

- **Type / path:** implementation / A (Exact execution); bottleneck QA
- **Summary:** Experiment of worker p9 (branch main-io9rgj-p9); deadline 14:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/p9.md`; `results/worker_p9_notes.md` (finished, checked and merged 2026-12-22 10:20 UTC)
- **Status:** done; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p9 derived_from A1

### IMPL-p10 — Worker p10: Draft head reading the target's hidden state (EAGLE-style) + index drafts

- **Type / path:** implementation / A (Exact execution); bottleneck QA
- **Summary:** Experiment of worker p10 (branch main-io9rgj-p10); deadline 18:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/p10.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-p10 derived_from A1

### IMPL-q1 — Worker q1: Two-exit model: run the core only where the counts are unsure

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** Experiment of worker q1 (branch main-io9rgj-q1); deadline 20:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/q1.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-q1 derived_from E1

### IMPL-q2 — Worker q2: Very large vocabulary (32k-512k, multi-word tokens) with short-list head and count tail

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** Experiment of worker q2 (branch main-io9rgj-q2); deadline 20:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/q2.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-q2 derived_from N5; IMPL-q2 derived_from CI-BIGVOCAB-COUNTTAIL

### IMPL-q5 — Worker q5: Speculative pipelined decoding of one stream on 2-4 cores, exact output

- **Type / path:** implementation / A (Exact execution); bottleneck BN1
- **Summary:** Experiment of worker q5 (branch main-io9rgj-q5); deadline 20:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/q5.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-q5 derived_from X-PIPE

### IMPL-q6 — Worker q6: Learning by writing to the index instead of gradient steps

- **Type / path:** implementation / D (Knowledge-computation decoupling); bottleneck BN2
- **Summary:** Experiment of worker q6 (branch main-io9rgj-q6); deadline 18:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/q6.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-q6 derived_from G4

### IMPL-q9 — Worker q9: Sample-quality audit: blind grading and strong-model likelihood of generated stories

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** Experiment of worker q9 (branch main-io9rgj-q9); deadline 18:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/q9.md`; `results/worker_q9_notes.md` (finished, checked against its result files and merged 2026-12-22 09:10 UTC)
- **Status:** done; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-q9 derived_from Q2; R-M18I requires_verification IMPL-q9

### IMPL-n1 — Worker n1: Lagged heavy lane: staleness curve rho(K)

- **Type / path:** implementation / C (New architecture); bottleneck BN3
- **Summary:** Experiment of worker n1 (branch main-io9rgj-n1); deadline 08:00 Dec 23 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/n1.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-n1 derived_from N1

### IMPL-n2 — Worker n2: Sparse-stream core vs dense at equal multiply-adds

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** Experiment of worker n2 (branch main-io9rgj-n2); deadline 08:00 Dec 23 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/n2.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-n2 derived_from N2

### IMPL-n3 — Worker n3: Neural-key successor index vs a non-neural control

- **Type / path:** implementation / D (Knowledge-computation decoupling); bottleneck BN2
- **Summary:** Experiment of worker n3 (branch main-io9rgj-n3); deadline 08:00 Dec 23 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/n3.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-n3 derived_from N3

### IMPL-n4 — Worker n4: Teacher-compiled soft index

- **Type / path:** implementation / D (Knowledge-computation decoupling); bottleneck BN2
- **Summary:** Experiment of worker n4 (branch main-io9rgj-n4); deadline 08:00 Dec 23 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/n4.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-n4 derived_from N4

### IMPL-n6 — Worker n6: Topic-paged index: working-set curve, RAM at matched bits

- **Type / path:** implementation / D (Knowledge-computation decoupling); bottleneck BN2
- **Summary:** Experiment of worker n6 (branch main-io9rgj-n6); deadline 20:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/n6.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-n6 derived_from N6; IMPL-n6 derived_from G1

### IMPL-n7 — Worker n7: Context-mixing head with no matrix product; the fast baseline at tiny-model quality

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** Experiment of worker n7 (branch main-io9rgj-n7); deadline 20:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/n7.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-n7 derived_from N7; IMPL-n7 derived_from AN2

### IMPL-a1 — Worker a1: Audit corrections: WikiText overlap mask and clean-token numbers, one-session like-for-like timings, Dolly prompt duplicates

- **Type / path:** implementation / none (No single path (bounds, methods, cross-path))
- **Summary:** Experiment of worker a1 (branch main-io9rgj-a1); deadline 16:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/a1.md`; `results/worker_a1_notes.md` (finished, checked against its result files and merged by the parent 2026-12-22 06:10-06:35 UTC)
- **Status:** done; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-a1 derived_from AN1; IMPL-a1 derived_from AN4; R-M18H requires_verification IMPL-a1; R-M17-SPEED requires_verification IMPL-a1; R-M17 requires_verification IMPL-a1; R-M15 requires_verification IMPL-a1; VD-SPEC requires_verification IMPL-a1

### IMPL-r1 — Worker r1: Prior-art sweep for all round-2 ideas, reading the papers

- **Type / path:** implementation / none (No single path (bounds, methods, cross-path)); bottleneck Q3
- **Summary:** Experiment of worker r1 (branch main-io9rgj-r1); deadline 12:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/r1.md`; `results/worker_r1_notes.md` (finished, checked against its result files and merged by the parent 2026-12-22 06:10-06:35 UTC)
- **Status:** done; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-r1 derived_from Q3

### IMPL-r2 — Worker r2: Laptop kit: one command for every pending target-hardware measurement

- **Type / path:** implementation / none (No single path (bounds, methods, cross-path))
- **Summary:** Experiment of worker r2 (branch main-io9rgj-r2); deadline 12:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/r2.md`; `results/worker_r2_notes.md` (finished, checked against its result files and merged by the parent 2026-12-22 06:10-06:35 UTC)
- **Status:** done; **classification:** none; **stage reached:** 0 (none)
- **Edges:** V-LAPTOP depends_on IMPL-r2

### IMPL-c1 — Worker c1: Research controller, typed graph, experiment registry, lineage and memory files

- **Type / path:** implementation / none (No single path (bounds, methods, cross-path))
- **Summary:** Experiment of worker c1 (branch main-io9rgj-c1); deadline 10:00 Dec 22 UTC. No result has been merged and checked by the parent session yet.
- **Assumptions:** (none stated)
- **Evidence:** task brief: `experiments/tasks/c1.md`; `results/worker_c1_notes.md` (finished, checked against its result files and merged by the parent 2026-12-22 06:10-06:35 UTC)
- **Status:** done; **classification:** none; **stage reached:** 0 (none)

### V-D256-MIX — Like-for-like mixture comparison at d = 256

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** Audit finding 4: at d = 256 the two-level head was never compared with a plain mixture on identical positions; the available numbers (5.175 on the harder half with a whole-corpus tier against 5.384) suggest it loses by more than 0.1 bit.
- **Assumptions:** (none stated)
- **Falsifier:** the head is within 0.03 bit of the same-index mixture at d = 256
- **Experiment:** experiments/w1_two_level_halves.py plus the 50%-index Kneser-Ney mixture (experiments/w1_count_baseline_50pct.py) for the w2 / w3 pair; the checkpoints are not in git, so both d = 256 models are retrained (about 66 min each)
- **Evidence:** finding 4: `research/AUDIT_SESSION2.md`; M20.4: `research/MATHEMATICAL_RESULTS.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Selection priors (judgment):** p = 0.7, impact = 3/10, cost = 3 container-hours, information gain = 0.5; allocation class replication_falsification; after propagation p = 0.7, impact = 3. Basis: judgment of worker c1 from audit finding 4; cost from the wall-clock of worker_w2_notes.md and worker_w3_notes.md
- **Edges:** V-D256-MIX derived_from NR-M18B-MIX; NR-M18B-MIX requires_verification V-D256-MIX; IMPL-v1 derived_from V-D256-MIX

### V-CACHE-DECODE — Decoding path and timing for the context-cache head

- **Type / path:** implementation / C (New architecture); bottleneck BN1
- **Summary:** M18(g): 'No decoding path or timing exists yet for the cache head'. Its 0.17 bit gain is so far a likelihood number only.
- **Assumptions:** (none stated)
- **Falsifier:** exact greedy with the cache head is more than 20% slower than the plain head
- **Experiment:** a compiled decoding path for implementations/escape_cache_lm.py in the style of tiny_infer_fast.py, tested against PyTorch, timed in one session with the plain head
- **Evidence:** M18(g): `research/MATHEMATICAL_RESULTS.md`; M18(g): `results/worker_w6_notes.md`
- **Status:** planned; **classification:** none; **stage reached:** 0 (none)
- **Selection priors (judgment):** p = 0.6, impact = 3/10, cost = 8 container-hours, information gain = 0.4; allocation class implementation_evaluation; after propagation p = 0.6, impact = 3. Basis: judgment of worker c1
- **Edges:** V-CACHE-DECODE derived_from ALG-CACHEHEAD; ALG-CACHEHEAD requires_verification V-CACHE-DECODE

### V-PRIOR-2026 — Re-verify the 2026 citations of PRIOR_ART.md

- **Type / path:** implementation / none (No single path (bounds, methods, cross-path)); bottleneck Q3
- **Summary:** NEXT_ACTIONS.md section 4: the cloud session could not reach arXiv when PRIOR_ART.md was written; the environment now allows arxiv.org.
- **Assumptions:** (none stated)
- **Falsifier:** a cited 2026 paper does not exist or says something else
- **Experiment:** fetch the abstract of every [S] / [U] entry of PRIOR_ART.md and mark it [V] or remove it
- **Evidence:** section 4: `research/NEXT_ACTIONS.md`; References that could not be verified in this pass: `research/PRIOR_ART.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Selection priors (judgment):** p = 0.8, impact = 2/10, cost = 3 container-hours, information gain = 0.4; allocation class prior_art_cross_discipline; after propagation p = 0.8, impact = 2. Basis: judgment of worker c1
- **Edges:** V-PRIOR-2026 derived_from Q3; IMPL-r3 derived_from V-PRIOR-2026

### V-PRIOR-N — Read the closest prior art for N1-N9

- **Type / path:** implementation / none (No single path (bounds, methods, cross-path)); bottleneck Q3
- **Summary:** IDEAS_ROUND3.md: 'every external source is [snippet]'; the task briefs tell workers to treat every reference there as unverified. Worker r1's sweep covers the round-2 ideas, not N1-N9.
- **Assumptions:** (none stated)
- **Falsifier:** one of the running ideas is already published in full
- **Experiment:** read Tandem Transformers, N-vium, TopK Language Models, Lngram v1/v2, COUNT, gated linear networks in full and compare point by point (method of experiments/tasks/r1.md)
- **Evidence:** Prior-art limits; References: `research/IDEAS_ROUND3.md`; scope of r1: `experiments/tasks/r1.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Selection priors (judgment):** p = 0.5, impact = 3/10, cost = 6 container-hours, information gain = 0.6; allocation class prior_art_cross_discipline; after propagation p = 0.5, impact = 3. Basis: judgment of worker c1: the project re-discovered a 26-year-old idea once (PRIOR_ART.md 10b)
- **Edges:** V-PRIOR-N derived_from Q3; N1 requires_verification V-PRIOR-N; N2 requires_verification V-PRIOR-N; N3 requires_verification V-PRIOR-N; N7 requires_verification V-PRIOR-N; IMPL-r3 derived_from V-PRIOR-N

### V-LAPTOP — Run the laptop kit: every pending target-hardware measurement

- **Type / path:** implementation / none (No single path (bounds, methods, cross-path))
- **Summary:** Every timing so far is a cloud CPU container and has not been reproduced on the target laptop (CURRENT_STATE.md). NEXT_ACTIONS.md section 1 lists the runs: EXP-03c on the GPU (decides whether D5 is a Level-1 result), EXP-05 on the laptop CPU, a tuned llama.cpp baseline, energy.
- **Assumptions:** (none stated)
- **Falsifier:** -
- **Experiment:** laptop/run_all.py (worker r2's kit) on the i5-10300H / GTX 1650 Ti
- **Evidence:** section 1: `research/NEXT_ACTIONS.md`; task brief: `experiments/tasks/r2.md`
- **Status:** planned; **classification:** none; **stage reached:** 0 (none)
- **Selection priors (judgment):** p = 0.9, impact = 6/10, cost = 4 container-hours, information gain = 0.9; allocation class implementation_evaluation; after propagation p = 0.9, impact = 6. Basis: judgment of worker c1; the cost is a guess until the kit states its own time estimate
- **Edges:** V-LAPTOP depends_on IMPL-r2; VD-SPEC requires_verification V-LAPTOP; ALG-INT8SCREEN requires_verification V-LAPTOP; A1 depends_on V-LAPTOP

### V-M128 — m = 128 at the 80% index: is the flat index slope a coverage effect?

- **Type / path:** implementation / D (Knowledge-computation decoupling); bottleneck BN2
- **Summary:** Worker w4's hypothesis for the flat slope of M18(d): the shortlist's coverage grows slowly (66.5% -> 76.5% over the sweep) and tokens outside it are priced by the tiny core. 'The m = 128 run is the direct test of the coverage explanation; it had not finished when these notes were written.' Status at migration: queued on worker w4's branch (RESUME.md: 'seed 2 and m=128 pending').
- **Assumptions:** (none stated)
- **Falsifier:** m = 128 does not steepen the index slope
- **Experiment:** experiments/w4_queue.sh 3 w4_idx_0p8_m128:0.8:0:128 (queued on worker w4's branch); then the same at a small index fraction to get a slope
- **Evidence:** 'What the numbers mean' item 3: `results/worker_w4_notes.md`; Swarm status: w4 'seed 2 and m=128 pending': `research/RESUME.md`
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Selection priors (judgment):** p = 0.5, impact = 3/10, cost = 2 container-hours, information gain = 0.4; allocation class replication_falsification; after propagation p = 0.5, impact = 3. Basis: judgment of worker c1; m = 256 bought only 0.06 bit at the 80% index (M17 variants)
- **Edges:** V-M128 derived_from NR-M18D

### IMPL-v1 — Worker v1: d=256 mixture comparison, pass-time step, train/eval loss gap

- **Type / path:** implementation / none (No single path (bounds, methods, cross-path))
- **Summary:** Experiment of worker v1 (branch main-io9rgj-v1, session_0173x55wU5guqYxd7TbTcgzL); deadline 16:00 Dec 22 UTC. Brief: experiments/tasks/v1.md.
- **Assumptions:** (none stated)
- **Evidence:** (none)
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-v1 derived_from V-D256-MIX; IMPL-v1 derived_from AN3; IMPL-v1 derived_from AN5

### IMPL-r3 — Worker r3: prior art read in full for N1-N7, q6, p7/p9/p10 and three unstarted ideas; citation re-verification

- **Type / path:** implementation / none (No single path (bounds, methods, cross-path))
- **Summary:** Experiment of worker r3 (branch main-io9rgj-r3, session_0173x55wrckpbBwDL5sggh2e); deadline 15:00 Dec 22 UTC. Brief: experiments/tasks/r3.md.
- **Assumptions:** (none stated)
- **Evidence:** `results/worker_r3_notes.md` (finished, checked and merged 2026-12-22 10:20 UTC)
- **Status:** done; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-r3 derived_from V-PRIOR-N; IMPL-r3 derived_from V-PRIOR-2026

### IMPL-b1 — Worker b1: a core made of table lookups instead of matrix products

- **Type / path:** implementation / B (Representational transformation)
- **Summary:** Experiment of worker b1 (branch main-io9rgj-b1, session_0173x55yVFwE2iL5VmygkYNg); deadline 23:00 Dec 22 UTC. Brief: experiments/tasks/b1.md. Falsifier fixed in advance: feed-forward-only lookup model at d=256 loses more than 0.02 bits/byte against dense d=256, or its engine is less than 2x faster per token.
- **Assumptions:** (none stated)
- **Evidence:** (none)
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-b1 derived_from C2; IMPL-b1 derived_from N9

### IMPL-x1 — Worker x1: lossless speculation on code-edit and rewriting workloads

- **Type / path:** implementation / A (Exact execution)
- **Summary:** Experiment of worker x1 (branch main-io9rgj-x1, session_0173x55zCWu1YJiSPxYptjXE); deadline 18:00 Dec 22 UTC. Brief: experiments/tasks/x1.md. Falsifier: tokens per pass <= 2.5 on such a workload.
- **Assumptions:** (none stated)
- **Evidence:** (none)
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-x1 derived_from A2-REP

### IMPL-m1 — Worker m1: speculative cascades with the project's tiny draft models

- **Type / path:** implementation / A (Exact execution)
- **Summary:** Experiment of worker m1 (branch main-io9rgj-m1, session_0173x55zkPHmfsfpYzDYCZqL); deadline 23:00 Dec 22 UTC. Brief: experiments/tasks/m1.md. Exact speculative sampling, mixture targets and context-dependent weights with two-level draft models against the published 8M / 28M critics; generation judged by a third model.
- **Assumptions:** (none stated)
- **Evidence:** (none)
- **Status:** running; **classification:** none; **stage reached:** 0 (none)
- **Edges:** IMPL-m1 derived_from CI-TINY-DRAFTER; IMPL-m1 derived_from R-M25


## Nodes of type result

### R-M13 — M13: count n-gram tier, quality against corpus size

- **Type / path:** result / D (Knowledge-computation decoupling)
- **Summary:** Kneser-Ney order 5 on WikiText-103 (GPT-2 BPE): 8.82 bits/token at 1 M training tokens to 6.25 at 117.9 M; about 1.24 bits per decade, no saturation at 1e8 tokens; 46 bytes of index per training token; ~10 random reads per query.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20: stands; all 25 table cells reproduced by the reviewer. M20.10: 1.38 bits/byte, not 1.37.
- **Evidence:** M13: `results/exp04b_ngram_scaling_gpt2.json`
- **Status:** stands_with_correction; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment) — A measurement of a baseline tier, not a candidate method: stages 1-3 in order. The scaling relation itself (stage 7 evidence) was measured over 2.07 decades.
- **Edges:** R-M13 supports G3

### R-M15 — M15: lossless speculation with free suffix-store drafts certifies about 2 tokens per weight pass

- **Type / path:** result / A (Exact execution)
- **Summary:** SmolLM2-135M, 300 Dolly test prompts, k = 16: own answers + context 2.06 tokens per pass (95% CI 1.96-2.15); own answers alone 1.48, human answers 1.23, context only 1.45. The real loop reproduces greedy on 100/100 prompts with 2.064 tokens per pass.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20.7: 7 of 300 test prompts are token-identical to a store prompt with the identical answer; estimate 2.06 -> about 2.01 [ESTIMATE until worker a1's rerun]. M20.10: human-answer accepted length is 0.233.
- **Evidence:** M15: `results/exp03b_replay_SmolLM2-135M-Instruct.json`; M15: `results/exp03c_loop_SmolLM2-135M-Instruct.json`
- **Status:** stands_with_correction; **classification:** reproduced discovery; **stage reached:** 4 (Working prototype)
- **Edges:** R-M15 supports A1; R-M19 supports R-M15; R-M15 supports A2; VD-SPEC derived_from R-M15; CE-M20-DOLLY invalidates_assumption_of R-M15; R-M15 requires_verification IMPL-a1; R-M22D supports R-M15

### R-M16 — M16: hashed n-gram memory helps a tiny core, and the count tier absorbs the gain

- **Type / path:** result / D (Knowledge-computation decoupling)
- **Summary:** d = 128, 2 layers, 20 M training tokens: dense 6.46 bits/token; + input memory 6.22; + output memory 6.15; doubling depth 6.39. After interpolation with a Kneser-Ney 5-gram tier (second half of test) all four land within 0.04 bit (5.45-5.49); the count tier alone scores 5.53 on the whole test set.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20: 'hashed memory vs counts M16' stands; M20.10: input-memory gain 0.235 bit.
- **Evidence:** M16: `results/exp04e_d128L2_dense.json`; M16: `results/exp04e_d128L2_min18.json`; M16: `results/exp04e_d128L2_mout18.json`; M16: `results/exp04e_d128L4_dense.json`
- **Status:** stands_with_correction; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** R-M16 supports C1; R-M16 supports G3; R-M16 contradicts F3; R-M16-SPEED derived_from R-M16

### R-M16-SPEED — M16 timing: post-hoc 64-candidate shortlist on a tiny core, 12,670 vs 3,688 tok/s

- **Type / path:** result / C (New architecture)
- **Summary:** One cloud CPU thread with a training job on the other cores: full softmax 3,688 tok/s, post-hoc shortlist m = 64 12,670 tok/s; 6.5% of teacher-forced choices differ from the full softmax.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20.3: WITHDRAWN as a Level-1 result. The 3.4x is a post-hoc shortlist with no loss defined (not a distribution); the run was contended; thread count unverified. The numbers remain as measurements of that run.
- **Evidence:** M16: `results/exp05_cpu_inference_d128L2_min18.json`
- **Status:** withdrawn; **classification:** none; **stage reached:** 4 (Working prototype)
- **Edges:** R-M16-SPEED derived_from R-M16; CE-M20-TIMING invalidates_assumption_of R-M16-SPEED

### R-M17 — M17: two-level short-list head on a 0.4 M-parameter core, bits per token

- **Type / path:** result / C (New architecture)
- **Summary:** WikiText-103, 8k BPE, index on the first 80% of the corpus, 20 M gradient tokens: 5.477 bits/token (top-1 34.2%) against 6.46 for the same core with a full softmax and 5.72 / 5.61 for the count tier of order 4 / 5 on the same index. Seeds 0 and 1: 5.477 and 5.482.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20: stands subject to item 5 (6.4% of test tokens lie in spans of >= 32 tokens that occur verbatim in train; numbers outside those spans are owed by worker a1). M20.8: on the same index the count model alone scores 5.61 at lookup speed, so the network buys 0.13 bit. M20.10: the index is 1.49 GB, not 1.8. The baseline saw 15% of one epoch; one seed for the baseline.
- **Evidence:** M17: `results/exp04g_esc64_prior.json`; M17: `results/exp04g_count_baseline.json`; M16: `results/exp04e_d128L2_dense.json` (full-softmax baseline 6.460); M18(a): `results/exp04g_w4_idx_0p8_seed1.json` (seed 1: 5.482)
- **Status:** stands_with_correction; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** R-M17 supports E3; R-M17-SPEED derived_from R-M17; R-M18A supports R-M17; CE-M20-OVERLAP invalidates_assumption_of R-M17; R-M17 requires_verification IMPL-a1; R-M22A supports R-M17

### R-M17-SPEED — M17 timing ratios of the two-level head (1.38x exact, 3.07x head-only)

- **Type / path:** result / C (New architecture)
- **Summary:** 5,089 tok/s exact greedy and 11,308 head-only on one cloud CPU thread, divided by 3,688 tok/s for a full-softmax model.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20.3: NOT like-for-like (the 3,688 comes from a different process and a different model, timed under contention). Superseded by the same-container figures of worker w1: 1.45x exact and 2.85x head-only (head-only is approximate). Level 1 withdrawn until worker a1's same-process, interleaved, median-based timing exists.
- **Evidence:** M17: `results/exp05b_cpu_inference_esc64_prior.json`; M18(b): `results/exp05b_cpu_inference_w1_esc64_d128L2_60M.json` (same-container figures of worker w1)
- **Status:** superseded; **classification:** none; **stage reached:** 4 (Working prototype)
- **Edges:** R-M17-SPEED derived_from R-M17; CE-M20-TIMING invalidates_assumption_of R-M17-SPEED; R-M17-SPEED requires_verification IMPL-a1

### R-M18B — M18(b): at 60 M training tokens the head keeps a 0.56-0.64 bit lead over the full softmax

- **Type / path:** result / C (New architecture)
- **Summary:** d = 128: full softmax 5.898; two-level 5.334 (50% index) and 5.258 (80% index); its core adds 0.35-0.57 bit over the count tier on the same index (0.13-0.25 at 20 M). Same-container timing: 6,509 exact / 12,808 head-only vs 4,497 tok/s full softmax.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20: numbers reproduced; overlap caveat M20.5; timing drift of 18% between runs in one container (worker_w1_notes.md).
- **Evidence:** M18(b): `results/exp04g_w1_esc64_d128L2_60M.json`; M18(b): `results/exp04g_w1_esc64_d128L2_60M_idx80.json`; M18(b): `results/exp04e_w1_d128L2_dense_60M.json`; M18(b): `results/worker_w1_notes.md`
- **Status:** stands_with_correction; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison) — Stages 1-5 in order; stage 7 evidence: a second training budget (20 M -> 60 M tokens).
- **Edges:** R-M18B supports E3

### R-M18E — M18(e): core-size ablation at 20 M tokens

- **Type / path:** result / C (New architecture)
- **Summary:** Same index, m = 64: no core (embeddings only) 6.056 bits/token; d = 64, 1 layer 5.603; d = 128, 1 layer 5.508; 2 layers 5.477; 4 layers 5.485. Count index alone 5.72 (order-4 tier). Kneser-Ney smoothed prior: 5.440 (2 layers), 5.991 (no core).
- **Assumptions:** (none stated)
- **Evidence:** M18(e): `results/exp04g_esc64_prior_L0.json`; M18(e): `results/exp04g_esc64_prior_d64L1.json`; M18(e): `results/exp04g_esc64_prior_L1.json`; M18(e): `results/exp04g_esc64_prior.json`; M18(e): `results/exp04g_esc64_prior_L4.json`; M18(e): `results/exp04g_esc64_knprior.json`; `results/exp04g_esc64_knprior_L0.json` (5.991; in the result file, not quoted in M18)
- **Status:** stands; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison) — Stages 1-5 in order; stage 7 evidence: five core sizes at one budget.
- **Edges:** R-M18E supports E3; AN2 derived_from R-M18E; AN6 derived_from R-M18E

### R-M18A — M18(a): run-to-run noise of the two-level model

- **Type / path:** result / C (New architecture)
- **Summary:** Seeds 0 and 1 of the main configuration: 5.477 and 5.482 bits/token (sample standard deviation 0.004 from two values).
- **Assumptions:** (none stated)
- **Audit status (M20):** M20.9: 'differences >= 0.03 bit are real' rests on two pairs of seeds; a third seed is on worker w4's branch, not merged.
- **Evidence:** M18(a): `results/exp04g_w4_idx_0p8_seed1.json`; M18(a): `results/exp04g_esc64_prior.json`; M18(a): `results/w4_index_scaling.json` (seed_noise_at_index_frac_0.8_m64)
- **Status:** stands; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Edges:** R-M18A supports R-M17

### R-M18F — M18(f): count-model tail in place of the neural tail

- **Type / path:** result / C (New architecture)
- **Summary:** Kneser-Ney bigram tail: 5.692 bits/token at m = 64 against 5.477 with the neural tail (+0.216), 5.580 at m = 256; unigram tail 6.093 (+0.62); fixed list mass 5.989 (+0.30 at equal tail). Exact greedy at head-only speed: 12,081 against 5,910 tok/s for the neural tail in the same session (cloud CPU).
- **Assumptions:** (none stated)
- **Audit status (M20):** M20.6: the learned escape is worth 0.30 bit, not 0.51 (corrected in M18 f; DISCOVERIES.md D13 still says 0.51); the fixed-mass arm takes the list's mass from a bigram while the list comes from 3-token contexts, so it is mis-specified as a test of Bengio's form (worker a1 item 5). One seed.
- **Evidence:** M18(f): `results/exp04j_tail_bi64.json`; M18(f): `results/exp04j_tail_bi256.json`; M18(f): `results/exp04j_tail_uni64.json`; M18(f): `results/exp04j_tail_bi64_fixedmass.json`; M18(f): `results/exp05d_same_session.json`; M18(f): `results/worker_w9_notes.md`
- **Status:** stands_with_correction; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** R-M18F supports ALG-COUNTTAIL; NR-M22B contradicts R-M18F

### R-M18G — M18(g): context cache in the head

- **Type / path:** result / C (New architecture)
- **Summary:** Up to 16 cache slots plus cache features: 5.321 bits/token (-0.156 against 5.477); with a recent-token source 5.304 (seed 0) and 5.306 (seed 1) against 5.477 and 5.482; candidates alone and features alone are each worth about 0.074 bit and add up. Model-free bound: the index list misses the true token on 23.6% of positions and on only 5.0% is that token present earlier in the window.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20: the four cache-head numbers match the result files; overlap caveat M20.5. No decoding path or timing exists.
- **Evidence:** M18(g): `results/exp04h_c16_feats.json`; M18(g): `results/exp04h_c16_feats_recent.json`; M18(g): `results/exp04h_c16_feats_recent_seed1.json`; M18(g): `results/exp04h_c0_feats.json` (features only: 5.402); M18(g): `results/exp04h_c16_nofeats.json` (candidates only: 5.404); M18(g): `results/exp04h_window_analysis.json`; M18(g): `results/worker_w6_notes.md`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** R-M18G supports ALG-CACHEHEAD

### R-M18H — M18(h): faster exact engine

- **Type / path:** result / A (Exact execution)
- **Summary:** Same tokens as the reference engine on all 537,600 benchmark tokens, 50 new tests. Random-weight timings on one cloud CPU thread: d = 128, 2 layers head-only 69 -> 39 microseconds per token; d = 128, 1 layer 30 -> 16; d = 64, 1 layer 14 -> 6.2; full softmax at d = 128 273 -> 125.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20.3: the speed-up is over the project's own first engine (not an efficiency level); '10,500 tok/s exact' was the best of 5 rounds of a partly contended run (median 9,672), in 8k-BPE tokens. M20: 'the exactness and relative speed of the faster engine' stand.
- **Evidence:** M18(h): `results/exp07_engine_benchmark.json`; M18(h): `results/exp07b_kernel_variants.json`; M18(h): `results/exp05e_fast_engine_real_models.json` (trained models; this committed re-run overlapped the audit's scans); M18(h): `results/worker_w8_notes.md`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** R-M18H supports ALG-INT8SCREEN; R-M18H requires_verification IMPL-a1

### R-M18I — M18(i): tiny two-level model against the published TinyStories models

- **Type / path:** result / C (New architecture)
- **Summary:** As measured by worker w7 on the raw files: two-level d = 128 0.735 bits/byte (0.701 with 40 M tokens) against 0.783 for the published TinyStories-1M model, at 7.6-10x its bytes/s in the same compiled engine and 7.3x fewer multiply-adds per byte.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20.1-2: WITHDRAWN / UNVERIFIED. 602 of the 1,891 evaluation stories (31.8%) occur verbatim in the train file (502 inside the indexed 200 M tokens); the reviewer's proxy puts the effect at 0.06-0.11 bits/byte, as large as the margin claimed (0.048). The whole 7.3x is the published model's 50,257 x 64 output product; against a 1M-style core with an 8,192-token output the analytic gap is 1.8x at unknown quality. Every TinyStories number of M18(i), D16 and the w7 files is superseded pending workers p0 and p4.
- **Evidence:** M18(i): `results/exp06_summary.json`; M18(i): `results/worker_w7_notes.md`; M20.1: `results/exp06a0_tinystories_dedup.json` (320,241 of 2,119,489 train stories repeat an earlier one; 6,601 of 21,990 validation stories occur in train)
- **Status:** withdrawn; **classification:** none; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** R-M18I derived_from ALG-2LEVEL; CE-M20-CONTAM invalidates_assumption_of R-M18I; CE-M20-VOCAB invalidates_assumption_of R-M18I; R-M18I requires_verification IMPL-p0; R-M18I requires_verification IMPL-p4; R-M18I requires_verification IMPL-q9; Q2 derived_from R-M18I; R-M22E contradicts R-M18I

### R-M19 — M19: lossless speculation replicated on SmolLM2-360M

- **Type / path:** result / A (Exact execution)
- **Summary:** 300 test prompts, store of 4,999 prompts (492 k tokens): 1.90 tokens per pass (95% CI 1.80-2.02; 135M at a comparable store size 1.98); own answers accept 1.8x what human answers do; +0.150 tokens/pass per decade; real loop exact on 100/100 prompts at k = 16 and k = 4.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20.7: 6 test prompts duplicated in the store for the 360M run.
- **Evidence:** M19: `results/exp03b_replay_SmolLM2-360M-Instruct.json`; M19: `results/exp03d_compare_SmolLM2-360M-Instruct_vs_SmolLM2-135M-Instruct.json`; M19: `results/worker_w5_notes.md`
- **Status:** stands_with_correction; **classification:** reproduced discovery; **stage reached:** 4 (Working prototype) — Stages 1-4 in order (as A1). Stage 8 evidence in the weak sense: the same code on a second model by a separate worker session, not an independent re-implementation.
- **Edges:** R-M19 supports A1; R-M19 supports R-M15; VD-SPEC derived_from R-M19

### R-M22A — M22(a): two-level head against full softmax, count tiers and mixtures on identical clean WikiText tokens

- **Type / path:** result / C (New architecture)
- **Summary:** d=128 L=2, 2e7 tokens, index 80% / gradient 20%: two-level 5.618 bits/token on the 301,006 clean test tokens; same-core full softmax 6.538; count tiers 5.880 / 5.813; plain mixtures 5.587 / 5.531. Margin +0.920 over the full softmax, -0.031 and -0.087 against the mixtures (paired block bootstrap intervals exclude zero). No M17/M18 conclusion changes sign on clean tokens.
- **Assumptions:** (none stated)
- **Evidence:** M22a: `results/a1_clean_tokens.json` (worker a1 item 2; per-position log-probabilities in results/a1_clean_tokens_lp.npz)
- **Status:** stands; **classification:** experimental observation; **stage reached:** 6 (Held-out evaluation)
- **Edges:** R-M22A supports R-M17; R-M22A supports NR-M18B-MIX; R-M22A derived_from CE-M20-OVERLAP

### R-M22C — M22(c): like-for-like timing of the two-level head, one process, one verified thread

- **Type / path:** result / C (New architecture)
- **Summary:** 15 interleaved rounds, same core and vocabulary on both sides: two-level exact / full softmax = 1.28 (free-running) and 1.43 (teacher-forced, identical text) with the reference engine, 1.40 / 1.45 with the faster engine; head-only (approximate) 2.6-2.9x. Two-level exact 6,810-7,127 tok/s median (best 8,650), cloud CPU. Below Level 1.
- **Assumptions:** (none stated)
- **Evidence:** M22c: `results/a1_timing_one_session.json` (worker a1 item 3; replaces R-M17-SPEED and the 10,500 tok/s figure)
- **Status:** stands; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** R-M22C derived_from CE-M20-TIMING; R-M22C supports ALG-2LEVEL

### R-M22D — M22(d): lossless speculation with duplicate prompts removed: 2.00 (135M) and 1.87 (360M) tokens per weight pass

- **Type / path:** result / A (Exact execution)
- **Summary:** Removing the 7 (6) test prompts that have a token-identical prompt in the store: own answers + context 2.001 [1.93, 2.09] for SmolLM2-135M and 1.867 [1.78, 1.98] for -360M at draft length 16. Unverified emission at order >= 16 and unanimous drops to 2.0% of tokens at 93.0% precision.
- **Assumptions:** (none stated)
- **Evidence:** M22d: `results/exp03b_replay_SmolLM2-135M-Instruct_dedup.json` (worker a1 item 4)
- **Status:** stands; **classification:** reproduced discovery; **stage reached:** 8 (Independent reproduction)
- **Edges:** R-M22D supports R-M15; R-M22D derived_from CE-M20-DOLLY

### R-M22E — M22(e): on de-duplicated TinyStories the tiny two-level model is level with the published 1M model

- **Type / path:** result / C (New architecture)
- **Summary:** Clean evaluation set (1,888 stories): ours (d=128, 2 layers, 0.85 GB index, 20M tokens) 0.761 / 0.783 bits/byte (all / strict); published 1M 0.773 / 0.789; 3M 0.617; 8M 0.516; 28M 0.459; count tiers 0.919 / 0.886. Equal core cost (0.39 M multiply-adds per token); the 7.2x multiply-add difference is the published model's 50k output layer. Contamination was worth 0.035 bits/byte to our model on the old set (0.113 on the copied stories).
- **Assumptions:** (none stated)
- **Evidence:** M22e: `results/exp06_summary_clean.json` (worker p0, interim (seed 1, 40M tokens, same-core full softmax and timings pending))
- **Status:** stands; **classification:** experimental observation; **stage reached:** 6 (Held-out evaluation)
- **Edges:** R-M22E derived_from CE-M20-CONTAM; R-M22E contradicts R-M18I; CE-M24 invalidates_assumption_of R-M22E

### R-M25 — M25: a large model as veto-only critic of a small one keeps the large model's text quality; exact speculative sampling accepts as often as greedy

- **Type / path:** result / A (Exact execution)
- **Summary:** Published TinyStories models, clean data. Exact speculative sampling acceptance 0.69-0.70 (3M drafts for 28M) = greedy agreement 0.70. Veto sampler at T=0.7 judged by TinyStories-33M: 3M drafts + 28M vetoes at tau=0.03 scores 0.280 bits/byte (critic alone 0.295, 3M alone 0.557) with 84% of tokens from the draft model and 5.7 tokens per critic pass; as a probability model it gives up 0.03-0.07 bits/byte against the critic. The critic still reads every token: this fixes tokens per call, not arithmetic.
- **Assumptions:** (none stated)
- **Evidence:** M25: `results/exp08f_critic_generation_T0.7.json` (EXP-08e/f/g (parent); also results/exp08g_veto_likelihood_3M_28M.json, exp08e_sampling_acceptance_3M_28M.json)
- **Status:** stands; **classification:** experimental observation; **stage reached:** 6 (Held-out evaluation)
- **Edges:** R-M25 supports A1; R-M25 supports CI-TINY-DRAFTER; R-M25 derived_from BN3; IMPL-m1 derived_from R-M25

### R-M26 — M26: tree-shaped free drafts on SmolLM2: 2.5-2.9 tokens per pass at 16-64 nodes, ceiling near 4

- **Type / path:** result / A (Exact execution)
- **Summary:** Worker p9, de-duplicated store: 135M 2.503 (16 nodes), 2.910 (64), 3.221 (256) against 2.001 for the chain; 360M 2.315 / 2.632 / 2.873 against 1.867. Exact in the real loop. Predicted 1.7-2.4x wall-clock at alpha 0.05-0.005; measured on the cloud CPU 1.05-1.13x at 16 nodes. Does not lead to 10x.
- **Assumptions:** (none stated)
- **Evidence:** M26: `results/worker_p9_notes.md` (results/p9_tables.md)
- **Status:** stands; **classification:** experimental observation; **stage reached:** 6 (Held-out evaluation)
- **Edges:** R-M26 supports A1


## Nodes of type counterexample

### CE-M14-GATE — M14 gating table: count-tier confidence does not identify where the model can be skipped

- **Type / path:** counterexample / B (Representational transformation)
- **Summary:** Where the n-gram tier is confident (context >= 3 tokens, top share >= 0.8; 18.9% of positions) its first candidate equals the 135M model's argmax only 59% of the time, although it is right about the actual next token 75% of the time against 63% for the model.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20: the gating figures (18.9%, 59%, 75% vs 63%) reproduced.
- **Evidence:** M14: `results/exp04c_shortlist_SmolLM2-135M-Instruct_125690275.json`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Edges:** CE-M14-GATE contradicts H4; CE-M14-GATE contradicts E1; NR-M23 supports CE-M14-GATE

### CE-M15-EMIT — M15: emitting the stored successor without a model pass is never exact at useful coverage

- **Type / path:** counterexample / A (Exact execution)
- **Summary:** Match order >= 16 and unanimous successors: 4.5% of tokens at 97.1% precision; order >= 12 with >= 8 unanimous matches: 116/116 correct but 0.39% of tokens (360M: 239/239 at 1.0%).
- **Assumptions:** (none stated)
- **Evidence:** M15: `results/exp03b_replay_SmolLM2-135M-Instruct.json`; M19: `results/exp03b_replay_SmolLM2-360M-Instruct.json`
- **Status:** stands; **classification:** reproduced discovery; **stage reached:** 3 (Minimal falsification experiment)
- **Edges:** CE-M15-EMIT contradicts D3

### CE-M20-CONTAM — Audit finding 1: the TinyStories evaluation set was not unseen text

- **Type / path:** counterexample / none (No single path (bounds, methods, cross-path))
- **Summary:** 320,241 of 2,119,489 train stories (15.1%) repeat an earlier train story; 6,601 of 21,990 validation stories (30.0%) occur verbatim in the train file, 602 of the 1,891 used for evaluation. An n-gram index stores them exactly; a 1-3 M-parameter network cannot: the leak is one-sided.
- **Assumptions:** (none stated)
- **Evidence:** M20.1: `results/exp06a0_tinystories_dedup.json`; finding 1: `research/AUDIT_SESSION2.md`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Edges:** CE-M20-CONTAM invalidates_assumption_of R-M18I; CE-M20-CONTAM contradicts AN5; R-M22E derived_from CE-M20-CONTAM

### CE-M20-VOCAB — Audit finding 2: the TinyStories speed factor was the published model's vocabulary

- **Type / path:** counterexample / none (No single path (bounds, methods, cross-path))
- **Summary:** The published 1M model's core costs exactly what ours does (393,216 multiply-adds per token); the whole 7.3x is its 50,257 x 64 output product. Against a 1M-style core with an 8,192-token output the analytic gap is 1.8x, at unknown quality.
- **Assumptions:** (none stated)
- **Evidence:** finding 2: `research/AUDIT_SESSION2.md`; M20.2: `research/MATHEMATICAL_RESULTS.md`; M18(i): `results/exp06_summary.json` (multiply-add counts)
- **Status:** stands; **classification:** proven mathematical result; **stage reached:** 1 (Mathematical formulation)
- **Edges:** CE-M20-VOCAB invalidates_assumption_of R-M18I

### CE-M20-TIMING — Audit finding 3: the speed ratios of M16 / M17 were not like-for-like

- **Type / path:** counterexample / none (No single path (bounds, methods, cross-path))
- **Summary:** M17's 1.38x and 3.07x divide by a full-softmax figure from a different process and model, timed under contention; '10,500 tok/s exact' is the best of 5 rounds of a partly contended run (median 9,672); rounds within one 'idle' session vary by up to 26%.
- **Assumptions:** (none stated)
- **Evidence:** finding 3: `research/AUDIT_SESSION2.md`; `results/exp05d_same_session.json` (round-to-round spread inside one session)
- **Status:** stands; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Edges:** CE-M20-TIMING invalidates_assumption_of R-M17-SPEED; CE-M20-TIMING invalidates_assumption_of R-M16-SPEED; AN4 shares_structure_with CE-M20-TIMING; R-M22C derived_from CE-M20-TIMING

### CE-M20-OVERLAP — Audit finding 5: WikiText-103 test shares long verbatim passages with train

- **Type / path:** counterexample / none (No single path (bounds, methods, cross-path))
- **Summary:** 6.4% of test tokens lie inside spans of 32 or more tokens that occur verbatim in train (8.7% in the first half of test, 4.0% in the second). This favours an index over a small network.
- **Assumptions:** (none stated)
- **Evidence:** finding 5: `research/AUDIT_SESSION2.md`; M20.5: `research/MATHEMATICAL_RESULTS.md`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment) — Measured by the reviewer's scratch scripts, which are not in the repository; worker a1 re-measures it with implementations/overlap_mask.py.
- **Edges:** CE-M20-OVERLAP invalidates_assumption_of R-M17; CE-M20-OVERLAP supports AN1; R-M22A derived_from CE-M20-OVERLAP

### CE-M20-DOLLY — Audit finding 7: Dolly test and store prompts are not disjoint in content

- **Type / path:** counterexample / none (No single path (bounds, methods, cross-path))
- **Summary:** 7 of 300 test prompts (791 of 29,757 tokens) have a token-identical prompt in the store with the identical answer (6 prompts for the 360M run).
- **Assumptions:** (none stated)
- **Evidence:** finding 7: `research/AUDIT_SESSION2.md`; M20.7: `research/MATHEMATICAL_RESULTS.md`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Edges:** CE-M20-DOLLY invalidates_assumption_of R-M15; R-M22D derived_from CE-M20-DOLLY

### CE-M24 — M24: bits/byte parity with TinyStories-1M does not carry over to generated text

- **Type / path:** counterexample / C (New architecture)
- **Summary:** Worker q9: the two-level model is 0.03-0.05 bits/byte ahead of TinyStories-1M on clean stories but its 150-token samples are graded lower (win rate 0.26-0.28, two graders; TinyStories-28M finds them 0.03-0.10 bits/byte less plausible). The same core with a full softmax needs 0.042 bits/byte more and writes equally good text: the index improves next-token prediction, not generation. Graders are model instances.
- **Assumptions:** (none stated)
- **Evidence:** M24: `results/q9_grades_summary.json` (also results/q9_clean_eval_summary.json, results/worker_q9_notes.md)
- **Status:** stands; **classification:** experimental observation; **stage reached:** 6 (Held-out evaluation)
- **Edges:** CE-M24 invalidates_assumption_of R-M22E; CE-M24 invalidates_assumption_of ALG-2LEVEL; CE-M24 derived_from BN1


## Nodes of type negative_result

### R-M12 — M12: trained weights carry little redundancy beyond their marginal distribution

- **Type / path:** negative_result / B (Representational transformation)
- **Summary:** SmolLM2-135M: entropy after 4-bit quantisation 3.26 bits (19% saving), 8-bit 6.45; fp16 zstd 12.3 of 16 bits; 88% of rank for 99% of energy; adjacent-layer |r| <= 0.017. SmolLM2-360M: 3.34 bits, 12.28 bits, 88%, |r| <= 0.017. Post-hoc re-encoding is worth ~1.2-1.3x on memory traffic [ESTIMATE].
- **Assumptions:** (none stated)
- **Audit status (M20):** Outside the audit's scope (M13-M19); not named in M20's list of what stands; CURRENT_STATE.md: 'Measured on two models'.
- **Evidence:** M12: `results/exp02_weight_redundancy_SmolLM2-135M-Instruct.json`; M12 replication: `results/exp02_weight_redundancy_SmolLM2-360M-Instruct.json`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Edges:** QB derived_from R-M12; R-M12 supports B1; R-M12 contradicts B2; R-M12 contradicts B3; R-M12 supports A4

### R-M14 — M14: n-gram successor lists do not contain a pretrained model's argmax often enough

- **Type / path:** negative_result / B (Representational transformation)
- **Summary:** Order-4 successor lists (125.7 M tokens): SmolLM2-135M's argmax is inside 64 candidates on 86.6% of positions, 95.7% at 1,024 (360M: 85.7% / 95.4%); +4.8 points per decade of index. Restricting the softmax changes 13% of greedy decisions at m = 64.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20: stands (every cell reproduced). M20.10: the recall-vs-index-size series mixes 19,996- and 49,996-position runs.
- **Evidence:** M14: `results/exp04c_shortlist_SmolLM2-135M-Instruct_125690275.json`; M14: `results/exp04c_shortlist_SmolLM2-360M-Instruct_125690275.json`
- **Status:** stands_with_correction; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Edges:** R-M14 contradicts E3

### NR-M15-SCALE — M15: the gain grows only logarithmically with store size

- **Type / path:** negative_result / A (Exact execution)
- **Summary:** tokens/pass = 1.05 + 0.161 log10(store tokens) over 2.4 decades (smallest store 3,292 tokens per M20.10, largest 931 k); power-law fit of accepted length L ~ N^0.22. A 10x lossless ratio needs L ~ 9: never under the logarithmic law, ~5e11 self-generated tokens under the power law [EXTRAPOLATION].
- **Assumptions:** (none stated)
- **Audit status (M20):** M20: fits reproduced (1.05 + 0.161; exponent 0.22); smallest store 3,292 tokens, not 3.6 k.
- **Evidence:** M15: `results/exp03b_replay_SmolLM2-135M-Instruct.json` (scaling_fit); M19: `results/exp03b_replay_SmolLM2-360M-Instruct.json` (1.03 + 0.150 per decade)
- **Status:** stands_with_correction; **classification:** reproduced discovery; **stage reached:** 4 (Working prototype) — In order as A1 (stages 1-4); the scaling experiment itself (stage 7 evidence) covers 2.4 decades of store size on two models.
- **Edges:** NR-M15-SCALE specialises A2; NR-M15-SCALE contradicts H1

### NR-M15-CPU — M15/M19: on a CPU long drafts cost as much as they save

- **Type / path:** negative_result / A (Exact execution)
- **Summary:** Cloud CPU, 4 threads: own answers + context at k = 16 gives 1.02x (135M) and 0.88x (360M) over plain greedy; context only 1.22x and 1.15x. Marginal cost of a verified position alpha ~ 0.04-0.14 of a one-token pass (0.10-0.13 on the 360M).
- **Assumptions:** Assumes a compute-bound processor, where extra verified positions are not free (M2). The GPU value of alpha on the laptop is unmeasured.
- **Evidence:** M15: `results/exp03c_loop_SmolLM2-135M-Instruct.json`; M19: `results/exp03c_loop_SmolLM2-360M-Instruct_k16.json`; M19: `results/exp03c_loop_SmolLM2-360M-Instruct_k4.json`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** NR-M15-CPU derived_from A1; AN3 derived_from NR-M15-CPU

### NR-M18B-MIX — M18(b): on identical positions the two-level head is slightly behind a plain mixture

- **Type / path:** negative_result / C (New architecture)
- **Summary:** Second half of test, 60 M tokens: two-level 5.474 (50% index) and 5.429 (80%); full softmax + order-4 / order-5 count tier of the same index 5.442 / 5.387 (50%) and 5.374 / 5.300 (80%); + whole-corpus order-5 tier 5.273. The head is 0.03-0.13 bit behind the same-index mixtures.
- **Assumptions:** The mixture needs the full V*d product on every token, so the head's merit over it is speed, not quality.
- **Audit status (M20):** M20.4: confirmed; at d = 256 the like-for-like comparison was not made and the available numbers suggest the head loses by more than 0.1 bit.
- **Evidence:** M18(b): `results/w1_two_level_halves_w1_esc64_d128L2_60M.json`; M18(b): `results/w1_two_level_halves_w1_esc64_d128L2_60M_idx80.json`; M18(b): `results/w1_count_baseline_50pct.json`; M18(b): `results/w1_count_baseline_80pct.json`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** NR-M18B-MIX contradicts E3; AN1 derived_from NR-M18B-MIX; V-D256-MIX derived_from NR-M18B-MIX; NR-M18B-MIX requires_verification V-D256-MIX; R-M22A supports NR-M18B-MIX

### NR-M18C — M18(c): the short list's speed advantage shrinks as the core grows

- **Type / path:** negative_result / C (New architecture)
- **Summary:** d = 256, 2 layers, 30 M tokens: full softmax 5.682 bits/token at 1,292 tok/s; two-level 5.384 at 1,896 exact / 2,859 head-only. Same-container control at d = 128: 5.489; quadrupling the core buys 0.105 bit and costs 2.9x in exact and 4.5x in head-only speed. A post-hoc shortlist is worth at most 2.2x at this width.
- **Assumptions:** Dense core whose cost grows as d^2 while the output product grows as d; the core runs once per token.
- **Reopen if:** Cores whose own cost is amortised (trunk once per K tokens: p5) or linear in d (FAILED_APPROACHES.md; IDEAS_ROUND3.md N2, N9)
- **Evidence:** M18(c): `results/exp04g_w2_esc64_d256L2.json`; M18(c): `results/exp04e_w3_d256L2_dense.json`; M18(c): `results/exp05_cpu_inference_w3_d256L2_dense.json`; M18(c): `results/exp04g_w2_esc64_d128L2_ctrl.json`; M18(c): `results/worker_w2_notes.md`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison) — Stages 1-5 in order; stage 7 evidence: two core widths in one container.
- **Edges:** NR-M18C derived_from ALG-2LEVEL; NR-M18C supports BN1; N2 invalidates_assumption_of NR-M18C; N9 invalidates_assumption_of NR-M18C; C5 invalidates_assumption_of NR-M18C

### NR-M18D — M18(d): index growth is worth only 0.44 bit per decade to the two-level model

- **Type / path:** negative_result / D (Knowledge-computation decoupling)
- **Summary:** Index from 3.4 M to 107.8 M tokens (1.5 decades): two-level 6.151 -> 5.477 bits/token (slope -0.444 per decade, rms residual 0.015); count tier -0.946 (order 4) and -1.010 (order 5). Reaching 3.9 bits/token by index growth alone would need about 4e11 in-domain tokens [EXTRAPOLATION].
- **Assumptions:** Literal n-gram keys; 64 candidates from order-4 successor lists; one tiny, under-trained core; one corpus.
- **Reopen if:** A different kind of memory (not n-gram keyed) or a core that uses long context (FAILED_APPROACHES.md)
- **Evidence:** M18(d): `results/w4_index_scaling.json`; M18(d): `results/w4_count_baselines.json`; M18(d): `results/worker_w4_notes.md`
- **Status:** stands; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison) — Stages 1-5 in order; stage 7 evidence: six index sizes over 1.5 decades.
- **Edges:** NR-M18D contradicts G1; NR-M18D supports BN2; N3 invalidates_assumption_of NR-M18D; V-M128 derived_from NR-M18D

### NR-M22B — M22(b): the learned escape is worth 0.015 bit over Bengio's fixed list mass

- **Type / path:** negative_result / C (New architecture)
- **Summary:** With the list mass taken from the order-4 count model that supplies the list, fixed mass scores 5.707 / 5.605 (bigram / order-4 tail) against 5.692 / 5.589 with the learned escape: 0.015 [0.011, 0.019] bit. The earlier 0.30 (and 0.51) came from a mis-specified arm. What the project's variant adds to the 2000 design is the neural tail (0.11 bit over an order-4 count tail).
- **Assumptions:** (none stated)
- **Evidence:** M22b: `results/worker_a1_notes.md` (worker a1 item 5 (a1_fixed_mass_kn4.py))
- **Status:** stands; **classification:** experimental observation; **stage reached:** 5 (Competitive baseline comparison)
- **Edges:** NR-M22B contradicts R-M18F; NR-M22B specialises ALG-2LEVEL

### NR-M23 — M23: per-token gating between published small and large models cannot reach 2x at near-matched quality

- **Type / path:** negative_result / C (New architecture)
- **Summary:** Published TinyStories models, clean stories, teacher-forced. To stay within 0.02 bits/byte of the 28M model, a KL oracle needs it on 58% / 45% / 21% of tokens (small model 1M / 3M / 8M); the small model's entropy or a learned function of its confidence needs 72% / 62% / 36%; random 93% / 87% / 66%. The gap is concentrated only in hindsight (80% of it in 21% / 13% / 5% of tokens by outcome); it grows with context length and sits on ordinary word choices. Equal-quality models (28M, 33M) agree on 80% of greedy choices.
- **Assumptions:** (none stated)
- **Evidence:** M23: `results/exp08c_gate_ceiling_1M_28M.json` (EXP-08 (parent, local); also results/exp08b_gap_analysis.json)
- **Status:** stands; **classification:** experimental observation; **stage reached:** 6 (Held-out evaluation)
- **Edges:** NR-M23 contradicts E1; NR-M23 contradicts N8; NR-M23 supports CE-M14-GATE; NR-M23 derived_from BN3


## Nodes of type verified_discovery

### VD-SPEC — Lossless speculation with free suffix-store drafts: about 2 tokens per weight pass, exact, logarithmic in store size, on two models

- **Type / path:** verified_discovery / A (Exact execution)
- **Summary:** The one experimental result of the project that has been replicated on a second model (M15 -> M19) and whose arithmetic the audit reproduced. It is a token-count law (hardware-independent); it carries no wall-clock gain on a CPU and no level is claimed.
- **Assumptions:** (none stated)
- **Audit status (M20):** M20: 'what stands', subject to item 7 (about 2.01 after removing duplicated prompts, estimate). Incremental over SuffixDecoding / SSSD / REST (DISCOVERIES.md novelty note).
- **Evidence:** M15: `results/exp03b_replay_SmolLM2-135M-Instruct.json`; M19: `results/exp03b_replay_SmolLM2-360M-Instruct.json`; Checked and found correct: M15 / M19: `research/AUDIT_SESSION2.md`
- **Status:** stands_with_correction; **classification:** reproduced discovery; **stage reached:** 4 (Working prototype) — See A1: stages 1-4 in order; 7, 8 (weak) and 9 also have evidence; 5 (tuned baseline, target hardware) and 10 are open.
- **Edges:** VD-SPEC derived_from R-M15; VD-SPEC derived_from R-M19; VD-SPEC requires_verification IMPL-a1; VD-SPEC requires_verification V-LAPTOP


## Nodes of type anomaly

### AN1 — The first half of the WikiText-103 test set is 0.28-0.44 bit easier for index-based models

- **Type / path:** anomaly / none (No single path (bounds, methods, cross-path))
- **Summary:** Index-based models score the first half of the test set 0.28-0.44 bit/token better than the second half; a plain network differs by only 0.12.
- **Assumptions:** (none stated)
- **Observed:** Two-level model at 60 M tokens: 5.194 / 5.474 bits/token on the first / second half (50% index), 5.088 / 5.429 (80% index): 0.28 and 0.34 bit. Count tier: 5.749 on the second half against 5.527 overall; the audit puts the index's half-to-half difference at 0.44 bit and the network's at 0.12.
- **Leading explanation:** Verbatim train/test overlap: 8.7% of first-half test tokens lie in spans of >= 32 tokens that occur verbatim in train, against 4.0% in the second half (M20.5). M20 says this explains part of the anomaly, not all of it.
- **Experiment that would settle it:** Worker a1, item 2: bits/token per half for each model on the tokens OUTSIDE the n = 32 overlap spans (implementations/overlap_mask.py). If the half-to-half gap of index-based models falls to the network's 0.12, overlap is the whole explanation.
- **Evidence:** M18(b): `results/w1_two_level_halves_w1_esc64_d128L2_60M.json` (two-level: 5.194 first half / 5.474 second half); M18(b): `results/w1_two_level_halves_w1_esc64_d128L2_60M_idx80.json` (5.088 / 5.429); M16: `results/exp04e_d128L2_dense.json` (Kneser-Ney 5.749 on the second half against 5.527 on the whole set); M17 correction, M20.5: `research/MATHEMATICAL_RESULTS.md`; findings 4-5: `research/AUDIT_SESSION2.md`; M22a: `results/worker_a1_notes.md` (a quarter to a third of the half-to-half gap of the index-based models is the verbatim overlap (0.35 -> 0.26 bit on clean tokens); the rest is the text)
- **Status:** partially_supported; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Selection priors (judgment):** p = 0.6, impact = 3/10, cost = 4 container-hours, information gain = 0.6; allocation class replication_falsification; after propagation p = 0.69, impact = 3. Basis: judgment of worker c1; M20.5 says overlap explains part of it
- **Edges:** IMPL-a1 derived_from AN1; CE-M20-OVERLAP supports AN1; AN1 derived_from NR-M18B-MIX

### AN2 — The zero-layer two-level model scores worse than the count tier it reads (6.06 vs 5.72)

- **Type / path:** anomaly / C (New architecture); bottleneck BN1
- **Summary:** With no transformer layers the two-level head reaches 6.056 bits/token, while the order-4 count tier built on the same index scores 5.72 (order 5: 5.61).
- **Assumptions:** (none stated)
- **Observed:** L = 0 (256 parameters): 6.056 bits/token; count tier on the same 80% index: 5.723 (order 4), 5.606 (order 5). Top-1 accuracy is the same (31.5% for both). Replacing the raw share by a Kneser-Ney smoothed prior moves the zero-layer model only to 5.991.
- **Leading explanation:** The head reads the counts through a narrow window: raw order-4 successor shares for 64 candidates and 5 calibration scalars, while Kneser-Ney smooths over all orders and the whole vocabulary; tokens outside the list get no count information (for the 2-layer model they are 23.5% of positions at 11.8 bits each, M18 f) (worker_w1_notes.md, worker_w4_notes.md, IDEAS_ROUND3.md N7: 'multi-order mixing is missing from the cheapest model'). Not isolated by any run.
- **Experiment that would settle it:** Split the zero-layer model's loss into in-list and out-of-list positions and compare each with the count tier on the same positions (the split exists for the 2-layer model in experiments/w1_two_level_halves.py); then give the zero-layer head a count tail (experiments/04j_count_tail.py) and multi-order features (worker n7, form A). If head-with-count-tail + multi-order mixing reaches 5.61-5.72, the explanation holds.
- **Evidence:** M18(e): `results/exp04g_esc64_prior_L0.json` (6.056 bits/token, top-1 31.5%); M17: `results/exp04g_count_baseline.json` (5.723 / 5.606); M18(e): `results/exp05c_count_only_decode.json` (count-only greedy top-1 31.5%); EXP-04g, prior=2, L=0: `results/exp04g_esc64_knprior_L0.json` (Kneser-Ney smoothed prior, no core: 5.991 bits/token against 6.056 with the raw share, i.e. 0.065 of the 0.33-0.45 bit gap to the count tier (5.723 / 5.606); the file is quoted in no document)
- **Status:** open; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Selection priors (judgment):** p = 0.6, impact = 4/10, cost = 3 container-hours, information gain = 0.6; allocation class replication_falsification; after propagation p = 0.6, impact = 4. Basis: judgment of worker c1 from the readings in worker_w1_notes.md and worker_w4_notes.md
- **Edges:** IMPL-n7 derived_from AN2; AN2 derived_from R-M18E; AN2 shares_structure_with N7

### AN3 — Pass time steps up between k = 2 and k = 4 in speculative verification

- **Type / path:** anomaly / A (Exact execution); bottleneck QA
- **Summary:** The time of one verification pass is not linear in the number of drafted positions: it jumps between k = 2 and k = 4 on both models.
- **Assumptions:** (none stated)
- **Observed:** Pass time between k = 2 and k = 4: 68 -> 99 ms (SmolLM2-360M), 46 -> 62 ms (135M). alpha at k = 4 in the real loop is 0.23 and 0.42 against 0.16-0.195 in the microbenchmark; the microbenchmark's alpha_by_k is itself non-monotonic (135M: 0.081 at k = 2, 0.140 at k = 4, 0.106 at k = 8).
- **Leading explanation:** None in the repository: worker w5 wrote 'cause not investigated'. Candidate offered by worker c1, untested: a threading or kernel-selection threshold in the CPU matrix products when the number of positions passes 4-5.
- **Experiment that would settle it:** One process, interleaved: time a verification pass for 1..8 positions on a fixed cache, with 1 and 4 threads, medians of >= 20 repeats (experiments/03c_speculative_loop.py's alpha microbenchmark with a finer k grid). A step that survives interleaving and moves with the thread count is a kernel threshold; one that disappears was drift.
- **Evidence:** 'Suspicious' item 1: `results/worker_w5_notes.md` (360M: 68 -> 99 ms; 135M: 46 -> 62 ms); M19: `results/exp03c_loop_SmolLM2-360M-Instruct_k4.json`; M19: `results/exp03c_loop_SmolLM2-360M-Instruct_k16.json`; M15: `results/exp03c_loop_SmolLM2-135M-Instruct.json` (alpha_by_k)
- **Status:** open; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Selection priors (judgment):** p = 0.5, impact = 2/10, cost = 2 container-hours, information gain = 0.4; allocation class replication_falsification; after propagation p = 0.5, impact = 2. Basis: judgment of worker c1; the source gives no explanation
- **Edges:** AN3 derived_from NR-M15-CPU; IMPL-v1 derived_from AN3

### AN4 — Timing drift of 18-26% inside 'idle' sessions

- **Type / path:** anomaly / none (No single path (bounds, methods, cross-path))
- **Summary:** The same arithmetic timed twice in one container, or in consecutive rounds of one session, differs by 18% to 26%.
- **Assumptions:** (none stated)
- **Observed:** w1: the same always-tail arithmetic at 3,605 and 4,271 tok/s 100 minutes apart (18%). exp05d_same_session: 7 interleaved rounds of one configuration between 3.79 and 4.77 s (26%). w7: always-tail 2,246 -> 3,003 tok/s between runs. w5: plain greedy 18.30 vs 17.33 tok/s (5.6%).
- **Leading explanation:** Shared cloud hosts: other tenants and frequency changes on the 4-vCPU containers (RESUME.md: 'containers differ by +-20%'); in some runs the project's own jobs (a training job on the other cores; the audit's scans overlapped the 05e re-run).
- **Experiment that would settle it:** Worker a1, item 3: one process, >= 9 interleaved rounds, best AND median, thread count verified from inside the process. On the laptop (worker r2's kit) the same protocol gives the drift of the target machine. Record the round-by-round times, not only the best.
- **Evidence:** 'Suspicious / caveat': `results/worker_w1_notes.md` (always-tail 3,605 vs 4,271 tok/s 100 minutes apart: 18%); audit finding 3: `results/exp05d_same_session.json` (rounds within one session vary by 26%); caveat 8: `results/worker_w7_notes.md` (repeats differ by ~10% (exact) and ~25% (head-only)); finding 3: `research/AUDIT_SESSION2.md`; M22c: `results/a1_timing_one_session.json` (one-thread, affinity-pinned, interleaved protocol: per-round ratios still vary by +-15-25%, medians are stable; timings are compared only within one process)
- **Status:** partially_supported; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Selection priors (judgment):** p = 0.7, impact = 3/10, cost = 3 container-hours, information gain = 0.5; allocation class replication_falsification; after propagation p = 0.77, impact = 3. Basis: judgment of worker c1 from the within-run ratios of worker_w1_notes.md (1.78-1.81x)
- **Edges:** IMPL-a1 derived_from AN4; AN4 shares_structure_with CE-M20-TIMING

### AN5 — Training loss above evaluation loss on TinyStories

- **Type / path:** anomaly / none (No single path (bounds, methods, cross-path))
- **Summary:** The two-level models end training with a running training loss above their loss on the evaluation set.
- **Assumptions:** (none stated)
- **Observed:** TinyStories, d = 128, 20 M tokens: 3.28 bits/token running training loss at the end against 3.10 on the evaluation set. The same sign appears on WikiText (5.41 / 5.23 and 5.31 / 5.19 at 60 M tokens; about 0.2 bit at step 0 in the count-tail runs), where it was read as 'no overfitting'.
- **Leading explanation:** Different conventions: training windows start at random positions and include the first 64 positions with short context, the evaluation scores only positions with >= 64 tokens of context (worker w7: 'I did not verify that this is the whole explanation'). The gap of ~0.2 bit already at step 0 on WikiText supports a convention effect.
- **Experiment that would settle it:** Score a held-out slice of the TRAIN stream (after the gradient slice) with the evaluation protocol (>= 64 tokens of context) next to the running training loss; do it on the clean data of worker p0. Equal numbers on the train slice and the evaluation set mean the gap is the convention; a remaining gap on raw data that vanishes on clean data was contamination.
- **Evidence:** 'Failures and things that looked suspicious': `results/worker_w7_notes.md` (3.28 bits/token running training loss vs 3.10 on the evaluation set (d = 128, 20 M tokens)); Reading: `results/worker_w1_notes.md` (WikiText: 5.41 train / 5.23 valid (run B), 5.31 / 5.19 (run E)); item 10: `results/worker_w9_notes.md` (at step 0 training loss is ~0.2 bit above held-out in every run); M18(i): `results/exp06_ts_esc64_prior.json`
- **Status:** open; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Selection priors (judgment):** p = 0.7, impact = 2/10, cost = 2 container-hours, information gain = 0.4; allocation class replication_falsification; after propagation p = 0.42, impact = 2. Basis: judgment of worker c1 from the step-0 gap reported in worker_w9_notes.md
- **Edges:** CE-M20-CONTAM contradicts AN5; IMPL-v1 derived_from AN5

### AN6 — Four layers no better than one at 20 M training tokens

- **Type / path:** anomaly / C (New architecture); bottleneck BN1
- **Summary:** At d = 128 and 20 M training tokens the two-level model with 4 layers (5.485 bits/token) is no better than with 2 (5.477) and only 0.023 bit better than with 1 (5.508).
- **Assumptions:** (none stated)
- **Observed:** Two-level, m = 64, same index, 20 M tokens: 1 layer 5.508, 2 layers 5.477, 4 layers 5.485 (seed standard deviation 0.004 from two seeds). Full softmax: 2 layers 6.460, 4 layers 6.391. On TinyStories doubling the training budget beat quadrupling the core (worker_w7_notes.md; contaminated data).
- **Leading explanation:** Under-training: 20 M tokens is 0.74 pass over the 26.9 M gradient tokens and validation curves were still falling (FAILED_APPROACHES.md: 'Under-trained at this budget'); with the index supplying local statistics, what depth would add needs more data.
- **Experiment that would settle it:** The same depth sweep at budgets of 1e8 tokens and more with a second seed (workers p1 and p4 run long budgets and d = 64 / 128 with 8 layers on TinyStories). If the 4-layer model pulls ahead by more than 0.03 bit with data, it was under-training.
- **Evidence:** M18(e): `results/exp04g_esc64_prior_L1.json` (5.508); M18(e): `results/exp04g_esc64_prior.json` (5.477); M18(e): `results/exp04g_esc64_prior_L4.json` (5.485); M16: `results/exp04e_d128L4_dense.json` (full softmax: 4 layers 6.391 vs 2 layers 6.460); 'Deeper tiny cores': `research/FAILED_APPROACHES.md`
- **Status:** open; **classification:** experimental observation; **stage reached:** 3 (Minimal falsification experiment)
- **Selection priors (judgment):** p = 0.6, impact = 4/10, cost = 24 container-hours, information gain = 0.5; allocation class replication_falsification; after propagation p = 0.6, impact = 4. Basis: judgment of worker c1 from FAILED_APPROACHES.md
- **Edges:** IMPL-p1 derived_from AN6; IMPL-p4 derived_from AN6; AN6 derived_from R-M18E


## Nodes of type combined_invention

### CI-TRUNK-SHORTLIST — Global trunk once per K tokens + short-list local decoder

- **Type / path:** combined_invention / C (New architecture); bottleneck BN3, BN1
- **Summary:** Combination of C5 and ALG-2LEVEL: The trunk's cost is divided by K while the tiny index-backed decoder still emits every token, so the per-token core stays inside the CPU budget and the d^2-versus-d shrinkage of M18(c) applies only to the small local part.
- **Assumptions:** (none stated)
- **Predictions:** Cost per token = trunk/K + local core + head: with a D = 256, 4-layer trunk about 3.1 M multiply-adds per call, 0.79 M per token at K = 4 (experiments/tasks/p5.md); the quality is what is being measured.
- **Falsifier:** does not reach the published 3M model's bits/byte at >= 26,000 bytes/s (the question of the brief)
- **Experiment:** experiments/tasks/p5.md
- **Expected interaction:** The trunk's cost is divided by K while the tiny index-backed decoder still emits every token, so the per-token core stays inside the CPU budget and the d^2-versus-d shrinkage of M18(c) applies only to the small local part.
- **Possible incompatibilities:** The local decoder may be too weak to use a stale block summary; Block Transformer and MegaByte are known prior art.
- **Evidence:** task brief: `experiments/tasks/p5.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.25, impact = 7/10, cost = 15.5 container-hours, information gain = 0.7; allocation class unconventional; after propagation p = 0.2305, impact = 7. Basis: judgment of worker c1; components C5 (p 0.3) and the working two-level head
- **Edges:** CI-TRUNK-SHORTLIST derived_from C5; CI-TRUNK-SHORTLIST derived_from ALG-2LEVEL; IMPL-p5 derived_from CI-TRUNK-SHORTLIST

### CI-TINY-DRAFTER — The tiny two-level model as a free draft model for lossless speculation

- **Type / path:** combined_invention / A (Exact execution); bottleneck QA
- **Summary:** Combination of A1 and ALG-2LEVEL: The tiny model generates 10,000-60,000 tokens/s on one CPU thread, hundreds of times faster than the model it drafts for, so drafts cost nothing and can be long or several in parallel; the gain is bounded by how often its greedy token equals the target's.
- **Assumptions:** (none stated)
- **Predictions:** None quantified in the source; token and pass counts are the primary result (experiments/tasks/p7.md).
- **Falsifier:** tokens per target pass no higher than suffix-match drafts alone
- **Experiment:** experiments/tasks/p7.md
- **Expected interaction:** The tiny model generates 10,000-60,000 tokens/s on one CPU thread, hundreds of times faster than the model it drafts for, so drafts cost nothing and can be long or several in parallel; the gain is bounded by how often its greedy token equals the target's.
- **Possible incompatibilities:** Agreement with the target, not likelihood of the text, is what matters; a drafter trained for likelihood may agree too rarely.
- **Evidence:** task brief: `experiments/tasks/p7.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.35, impact = 4/10, cost = 15.5 container-hours, information gain = 0.5; allocation class existing_generalisation; after propagation p = 0.4025, impact = 4. Basis: judgment of worker c1
- **Edges:** CI-TINY-DRAFTER derived_from A1; CI-TINY-DRAFTER derived_from ALG-2LEVEL; IMPL-p7 derived_from CI-TINY-DRAFTER; R-M25 supports CI-TINY-DRAFTER; IMPL-m1 derived_from CI-TINY-DRAFTER

### CI-BIGVOCAB-COUNTTAIL — Very large vocabulary made free by the short-list head and a count tail

- **Type / path:** combined_invention / C (New architecture); bottleneck BN1
- **Summary:** Combination of N5 and ALG-COUNTTAIL: With a short-list head and a count-model tail the output cost is 64 candidates whatever the vocabulary size, so tokens can be whole words and multi-word chunks: each step emits more bytes at no cost in arithmetic.
- **Assumptions:** (none stated)
- **Predictions:** None quantified in the brief; IDEAS_ROUND3.md N5 expects 1.6-2.2x bytes/s within +-0.01 bits/byte.
- **Falsifier:** no vocabulary gives more bytes/s at equal or better bits/byte
- **Experiment:** experiments/tasks/q2.md
- **Expected interaction:** With a short-list head and a count-model tail the output cost is 64 candidates whatever the vocabulary size, so tokens can be whole words and multi-word chunks: each step emits more bytes at no cost in arithmetic.
- **Possible incompatibilities:** Sparser counts per token, more escapes, slower index lookups, under-trained embeddings (experiments/tasks/q2.md).
- **Evidence:** task brief: `experiments/tasks/q2.md`; N5: `research/IDEAS_ROUND3.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 2 (Testable predictions)
- **Selection priors (judgment):** p = 0.3, impact = 3/10, cost = 17.5 container-hours, information gain = 0.4; allocation class unconventional; after propagation p = 0.3, impact = 3. Basis: judgment of worker c1 from IDEAS_ROUND3.md N5 (35% for >= 2x)
- **Edges:** CI-BIGVOCAB-COUNTTAIL derived_from N5; CI-BIGVOCAB-COUNTTAIL derived_from ALG-COUNTTAIL; IMPL-q2 derived_from CI-BIGVOCAB-COUNTTAIL

### CI-MIXHEAD-TRUNK — Context-mixing head under a larger, amortised core

- **Type / path:** combined_invention / C (New architecture); bottleneck BN1, BN3
- **Summary:** Combination of N7 and C5: IDEAS_ROUND3.md lists 'use as the head under a larger core' as what is still new in N7: a head with no matrix product leaves the whole per-token arithmetic budget to a core that runs once per K tokens.
- **Assumptions:** (none stated)
- **Predictions:** None quantified in the source; to be derived after workers n7 and p5 report.
- **Falsifier:** either component fails its own falsifier
- **Experiment:** Not designed yet: needs the results of n7 (does the mixing head reach 5.60 bits at >= 160k tok/s) and p5 (does a trunk help the tiny decoder).
- **Expected interaction:** IDEAS_ROUND3.md lists 'use as the head under a larger core' as what is still new in N7: a head with no matrix product leaves the whole per-token arithmetic budget to a core that runs once per K tokens.
- **Possible incompatibilities:** Both components are unproven; the mixing head stays in the tiny-quality regime.
- **Evidence:** N7 'Still new': `research/IDEAS_ROUND3.md`
- **Status:** proposed; **classification:** speculative insight; **stage reached:** 1 (Mathematical formulation)
- **Selection priors (judgment):** p = 0.24, impact = 7/10, cost = 48 container-hours, information gain = 0.5; allocation class unconventional; after propagation p = 0.2213, impact = 7. Basis: created by the combine operation: p = 0.8 x min(p of N7, p of C5); cost and impact are judgments of worker c1
- **Edges:** CI-MIXHEAD-TRUNK derived_from N7; CI-MIXHEAD-TRUNK derived_from C5
