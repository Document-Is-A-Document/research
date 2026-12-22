# CURRENT STATE (2026-12-22 ~03:00 UTC; cloud session 2; directive "Project Infinity V3" received; audit corrections applied)

Governing documents: `RESEARCH_DIRECTIVE.md` (new, 50,000 tok/s target, four paths A-D), `OBJECTIVE.md` (original brief). Every timing so far is a cloud CPU container and has NOT been reproduced on the target laptop.

## What is demonstrated, what is not

| Claim | Status | Evidence |
|---|---|---|
| Hardware bounds: at 50,000 tok/s the laptop affords 36 MFLOP on the GPU (>= 4 tokens per call) or 0.55 MFLOP on a CPU thread per token; no dense pass through more than 1.8e7 parameters per token; disk reads must be requested >= 6 tokens ahead | Proven from measured constants | M0, M3, M4, M21 |
| Lossless speculation with free suffix-store drafts: ~2 tokens per weight pass, exact, logarithmic in store size, on SmolLM2-135M and -360M | Measured (token counts), replicated on two models; small prompt-duplicate correction pending; no CPU wall-clock gain; GPU timing pending on the laptop | M15, M19, M20.7 |
| Post-hoc weight re-encoding beyond quantisation is worth ~1.2-1.3x | Measured on two models | M12 |
| Count n-gram tier: 1.24 bits/token per decade of corpus, ~10 reads per token | Measured | M13 |
| Short-list ("two-level") output layer over an n-gram index (Bengio et al. 2000, re-discovered): much better than the same tiny core with a plain softmax (0.56-0.98 bit/token on WikiText-103), about level with or slightly behind a plain mixture with the count model, without the vocabulary product | Measured in bits (one or two seeds; WikiText test/train overlap caveat M20.5). Speed ratios: 1.45x exact and 2.85x head-only in the one same-container comparison; clean one-session re-measurement in progress (a1) | M17, M18, M20 |
| Its limits: advantage shrinks with core size; index growth worth 0.44 bit per decade; count tail, context cache, smoothed prior variants | Measured | M18 b-g |
| A faster exact engine (same tokens, ~2x the project's first engine) | Measured, cloud | M18 h |
| "Tiny model + index beats the published TinyStories-1M model at ~8x its speed" | **NOT established.** The evaluation set was contaminated (32% of evaluation stories verbatim in the train file and in the index) and the speed factor was the published model's 50k vocabulary. Clean re-run and equal-vocabulary baselines in progress (p0, p4) | M20.1-2 |
| 10,000 tok/s exact on one CPU thread | Not established as stated (best-of-5 10,502, median 9,672, partly contended, 8k-BPE tokens); head-only decoding of tiny cores is well above it. Re-measurement in progress (a1) | M20.3 |

**Breakthrough level currently claimed: none.**

## Objectives (directive section II) against the evidence

- 50,000 tok/s: reachable on this laptop only by a per-token core of ~0.2 M parameters on the CPU, or by a GPU architecture emitting >= 4-20 tokens per call with <= 1.8e7 parameters of dense work per token (M21). Measured so far: tiny cores at 16-40 microseconds per token in the cloud.
- General-purpose capability at that speed: no evidence. The fast models here are far below a useful assistant (1.3-1.6 bits/byte on WikiText against 0.98 for SmolLM2-135M).
- 100 B-100 T parameters: dense use is excluded by arithmetic (5,600x to 5.6e6 x over the GPU budget, M21); usable only as storage touched at <= 1e-5 (RAM) / <= 3e-8 (SSD) per token. The only such memory measured so far (count index) improves slowly with size.

## In progress

See RESUME.md "Swarm status". Round 2 (p1-p10, q1-q9, r1, r2) and round 3 (n1-n7), plus audit-driven work: clean TinyStories re-baseline (p0), WikiText/Dolly/timing corrections (a1), research controller and project-memory migration required by the directive (c1). All TinyStories workers have been told to rebuild on the de-duplicated data.

## Graph

`RESEARCH_GRAPH.json`: 40 hypotheses from session 1 plus round-2/3 ideas (N1-N9 in IDEAS_ROUND3.md); being migrated to the directive's node/edge types with an executable controller (worker c1).
