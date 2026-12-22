# CURRENT STATE (2026-12-22 12:10 UTC; STOPPED at the owner's request; nothing is running)

Governing documents: `RESEARCH_DIRECTIVE.md`, `OBJECTIVE.md`. Every timing is a cloud CPU container; NOTHING has been measured on the target laptop (one command does it: `laptop/README.md`).

**Breakthrough level claimed: none.** The 50,000 tokens/s general-purpose target is not supported by any measurement: at that speed this laptop affords about 1.8e7 parameters of dense work per token on the GPU and 2.7e5 on a CPU thread (M21); a useful assistant needs about 1e9.

## Checked by the parent session against result files (M22-M26)

| Finding | Evidence |
|---|---|
| Lossless drafting from a suffix store: 2.00 (SmolLM2-135M) and 1.87 (360M) tokens per weight pass; with trees 2.5-2.9, ceiling near 4 | M22(d), M26 |
| Exact speculative sampling accepts as often as exact greedy verification (0.69-0.70 for 3M against 28M) | M25(a) |
| A large model as critic of a small one: mixture target gives acceptance 0.75 at +0.001 bits/byte and 0.845 at +0.025 (3M drafts for 28M); veto rules are about 9x worse; the critic still reads every token | M25(b-d) |
| Switching between a small and a large model by confidence cannot reach 2x at matched quality (even a perfect predictor needs the large model on 58% / 45% / 21% of tokens for 1M / 3M / 8M small models) | M23 |
| Equal-quality models agree on only 80% of greedy choices: single exact drafts top out near 5 tokens per pass | M23(b) |
| Short-list output layer (Bengio 2000 re-discovered): 0.92 bit better than the same tiny core with a full softmax, 0.03-0.09 behind a plain mixture, 1.3-1.45x faster exact at equal vocabulary; the learned escape is worth 0.015 bit | M22(a-c) |
| On de-duplicated TinyStories the tiny model ties the published 1M model in bits/byte (0.761 vs 0.773) and writes worse stories (wins 26% of blind comparisons, graded by model instances) | M22(e), M24 |
| The earlier "8x" was vocabulary size plus a contaminated evaluation set: withdrawn | M20, M22(e) |
| Every idea tested is published at least in parts | PRIOR_ART.md section 11 |

## Reported by workers at the stop, NOT checked by the parent (M27)

Stale large-model state is useless to a tiny model after about 4 tokens (n1, p5); neural-key and teacher-compiled memories add nothing useful (n3, n4); a count-statistics-gated two-exit model matches the plain one at 2.2-2.8x fewer multiply-adds (q1); a context-mixing head with no matrix product runs at 200-330k tok/s at count-level quality (n7); a topic-selected 5% of the index beats the whole index (n6); copy drafts on code edits are token-exact at about 3x on a cloud CPU (x1, partial); a tiny draft model gives 3.1 tokens per pass for TinyStories-28M, exact (p7). The lookup-table core (b1) and the speculative cascades with tiny draft models (m1) were stopped before any result.

## Where things are

- Branch `main-io9rgj`: everything above; 19 worker branches merged with their code; for v1, p1, p3, p4, q5, x1 only the result files and notes are merged (their code conflicts with later changes and stays on `main-io9rgj-<id>`).
- Results: `research/MATHEMATICAL_RESULTS.md` (M0-M27), `research/BENCHMARKS.csv`, graph `research/RESEARCH_GRAPH.json` (controller: `implementations/research_controller.py`).
- No worker session and no scheduled task is left running.
