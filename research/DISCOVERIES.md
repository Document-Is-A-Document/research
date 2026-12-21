# DISCOVERIES

Only experimentally verified or proven results. No breakthrough level (mandate section 10) has been earned yet.

| # | Result | Type | Level claimed | Evidence |
|---|---|---|---|---|
| D1 | On the target laptop, no scheme that gives every emitted token a full dense pass through more than ~9×10⁷ parameters can reach 10,000 tok/s; the CPU single-stream limit is ~1.35×10⁶ parameters. | Proven from measured constants | none (a bound) | MATHEMATICAL_RESULTS M0, M3 |
| D2 | A dense 2 TB model costs 1,504 s/token here; TB-scale parameters are usable only when each token touches ≤10⁻⁵ of them. | Proven from measured constants | none (a bound) | M4 |
| D3 | For cores small enough for the CPU budget, the vocabulary softmax (12.9 M multiply-adds) costs ~5× the whole per-token budget. | Proven arithmetic | none | M9 |
| D4 | SmolLM2-135M weights show almost no redundancy beyond their marginal distribution: entropy coding saves ~19%, they are not low-rank, adjacent layers are uncorrelated. Post-hoc weight re-encoding is worth ~1.2–1.3×. | Measured, one model | below Level 1 | M12, EXP-02 |

Novelty: none of D1–D4 is a new method. They are constraints that decide which inventions are worth building. Closest prior art for D4: ZipNN and related lossless weight compression (see PRIOR_ART.md, topic 6).
