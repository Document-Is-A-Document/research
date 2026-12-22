# CURRENT STATE (2026-12-22 ~08:20 UTC; cloud session 2; directive "Project Infinity V3"; audit corrections applied and re-measured)

Governing documents: `RESEARCH_DIRECTIVE.md` (50,000 tok/s target, four paths A-D), `OBJECTIVE.md` (original brief). Every timing so far is a cloud CPU container and has NOT been reproduced on the target laptop (one command does it: `laptop/README.md`).

## What is demonstrated, what is not

| Claim | Status | Evidence |
|---|---|---|
| Hardware bounds: at 50,000 tok/s the laptop affords 36 MFLOP on the GPU (>= 4.2 tokens per call) or 0.55 MFLOP on a CPU thread per token; no dense pass through more than 1.8e7 parameters per token; disk reads must be requested >= 6 tokens ahead | Proven from measured constants | M0, M3, M4, M21 |
| Lossless speculation with free suffix-store drafts: 2.00 tokens per weight pass on SmolLM2-135M, 1.87 on -360M (duplicate prompts removed), exact, logarithmic in store size | Measured (token counts), two models; no CPU wall-clock gain (0.88-1.22x in the cloud); GPU timing pending on the laptop | M15, M19, M22(d) |
| Post-hoc weight re-encoding beyond quantisation is worth ~1.2-1.3x | Measured on two models | M12 |
| Count n-gram tier: 1.24 bits/token per decade of corpus, ~10 reads per token | Measured | M13 |
| Short-list output layer over an n-gram index (Bengio et al. 2000, re-discovered): on clean WikiText tokens 0.92 bit/token better than the same 0.4 M-parameter core with a full softmax, 0.03-0.09 bit BEHIND a plain mixture of that model with the count tier, without the vocabulary product | Measured, identical positions, bootstrap intervals, one seed per model | M22(a) |
| What the project's variant adds to the 2000 design: a neural tail (0.11 bit over an order-4 count tail) and a learned escape (0.015 bit) | Measured | M22(b) |
| Its speed: 1.3-1.45x exact over a full softmax of the same core at equal vocabulary; 2.6-2.9x head-only (approximate); 6,800-7,100 tok/s median exact on one cloud thread | Measured in one process, 15 interleaved rounds | M22(c) |
| Its limits: advantage shrinks with core size; index growth worth 0.44 bit per decade; count tail, context cache, smoothed-prior variants | Measured | M18 b-g |
| A faster exact engine (same tokens, 1.6-1.8x the first engine, on both the two-level and the full-softmax model) | Measured | M18 h, M22(c) |
| TinyStories, de-duplicated: our 0.4 M-core model with a 0.85 GB index scores 0.761 bits/byte, level with the published 1M model (0.773) and 0.144 behind the 3M (0.617). The cores cost the same (0.39 M multiply-adds per token); the 7.2x multiply-add difference is the published model's 50k output layer | Measured, one seed, 20M training tokens; equal-vocabulary opponents pending (p4) | M22(e) |
| "Tiny model + index beats the published TinyStories-1M model at ~8x its speed" | **Withdrawn.** Contaminated evaluation set; the speed factor was vocabulary size | M20, M22(e) |
| Novelty of the round-2 ideas | Every one is published at least in parts; the certified int8 screen and speculative pipelined decoding are published outright | M22(f), `results/prior_art_round2.md` |

**Breakthrough level currently claimed: none.**

## Objectives (directive section II) against the evidence

- 50,000 tok/s: reachable on this laptop only by a per-token core of ~0.27 M parameters on a CPU thread, or by a GPU design that emits >= 4.2 tokens per call with <= 1.8e7 parameters of dense work per token (M21). On TinyStories the first corresponds to the published 1M model's quality class (0.77 bits/byte), the second to the 8M-28M class (0.46-0.52) IF several tokens per GPU call can be had without loss: that is the question of workers n1, p5 (lagged / amortised large model) and p7, p9, p10 (lossless drafts).
- General-purpose capability at that speed: no evidence. The fast models here are far below a useful assistant.
- 100 B-100 T parameters: dense use is excluded by arithmetic (M21); usable only as storage touched at <= 1e-5 (RAM) / <= 3e-8 (SSD) per token. The only such memory measured so far (count index) improves slowly with size (0.44 bit per decade).

## In progress

See RESUME.md "Swarm status": 26 worker sessions measuring one lever each (tokens per large-model pass, gating, sparse cores, large vocabularies, memory variants, lagged large model), plus phase 3 started 06:47-08:12 UTC: replication checks (v1), prior art for the round-3 ideas (r3), a lookup-table core (b1), speculation on code edits (x1). The parent runs EXP-08 locally (where the large published models' advantage over the small ones sits, token by token).

## Controller and graph

`implementations/research_controller.py` (operations generate / expand / evaluate / combine / reopen / propagate / select, defined in `OPERATION_GRAPH.json`) over `RESEARCH_GRAPH.json` (140 typed nodes, 189 edges). `NEXT_EXPERIMENTS.md` is its output; the phase-3 workers are its picks 1-4 and its lowest-share classes. Also new: `EXPERIMENT_REGISTRY.json`, `DISCOVERY_LINEAGE.json`, `VERIFIED_DISCOVERIES.md`, `SCALING_RESULTS.md`, `UNEXPLAINED_ANOMALIES.md`, `/discoveries`, `/checkpoints`.
