# DISCOVERIES

Only experimentally verified or proven results. No breakthrough level (mandate section 10) has been earned yet.

| # | Result | Type | Level claimed | Evidence |
|---|---|---|---|---|
| D1 | On the target laptop, no scheme that gives every emitted token a full dense pass through more than ~9×10⁷ parameters can reach 10,000 tok/s; the CPU single-stream limit is ~1.35×10⁶ parameters. | Proven from measured constants | none (a bound) | MATHEMATICAL_RESULTS M0, M3 |
| D2 | A dense 2 TB model costs 1,504 s/token here; TB-scale parameters are usable only when each token touches ≤10⁻⁵ of them. | Proven from measured constants | none (a bound) | M4 |
| D3 | For cores small enough for the CPU budget, the vocabulary softmax (12.9 M multiply-adds) costs ~5× the whole per-token budget. | Proven arithmetic | none | M9 |
| D4 | SmolLM2-135M weights show almost no redundancy beyond their marginal distribution: entropy coding saves ~19%, they are not low-rank, adjacent layers are uncorrelated. Post-hoc weight re-encoding is worth ~1.2–1.3×. | Measured, one model | below Level 1 | M12, EXP-02 |
| D5 | Lossless speculative decoding with drafts from a suffix store of the model's own earlier answers plus the running context certifies 2.06 tokens per weight pass (95% CI 1.96–2.15) on SmolLM2-135M chat answers; own-answer text is twice as useful as human answers to the same prompts (accepted length 0.48 vs 0.24). The real loop reproduces greedy output exactly (100/100 prompts). | Measured (token counts); wall-clock only on a cloud CPU: 1.0–1.2× | none claimed (needs the laptop GPU timing; ceiling is 2.06×) | M15, EXP-03 |
| D6 | Scaling law of that gain: tokens/pass = 1.05 + 0.161·log₁₀(store tokens) over 3.6 k–931 k tokens. Growing the store cannot reach 10× on open-ended answers. | Measured fit, extrapolation labelled | none (a limit) | M15 |
| D7 | Count-based 5-gram tier on WikiText-103: 6.25 bits/token at 118 M tokens, improving 1.24 bits per decade of corpus, for ~10 memory reads per token; index 46 bytes per training token. | Measured | none | M13, EXP-04b |
| D8 | n-gram successor lists do not contain a pretrained model's argmax often enough to replace its softmax losslessly: 86.6% at 64 candidates, 95.7% at 1,024 (SmolLM2-135M, 126 M-token index). | Measured | none (negative) | M14, EXP-04c |
| D9 | For a tiny core trained on the same corpus (0.4 M core parameters + hashed memory, 8k BPE) the successor shortlist is sufficient: restricting the output layer to 64 candidates leaves next-token top-1 accuracy unchanged (29.9% vs 29.5% full softmax, 20 k positions) and raises measured single-thread decoding from 3,510 to 13,017 tokens/s on a cloud CPU core. | Measured; cloud CPU, not the laptop; tiny model of low quality (1.55 bits/byte) | Level 1 (3.7× tokens/s on this model at equal top-1 accuracy), provisional until re-timed on the laptop | M16, EXP-05 |
| D10 | Hashed n-gram input memory (4 tables × 2¹⁸ rows) lowers the loss of a 0.4 M-parameter core by 0.23 bits/token at equal core FLOPs and equal training tokens, but the gain disappears once a count-based 5-gram tier is interpolated (5.48 vs 5.49 bits). | Measured, small scale, 20 M training tokens | none | M16, EXP-04e |

Novelty: none of D1–D4 is a new method. They are constraints that decide which inventions are worth building. Closest prior art for D4: ZipNN and related lossless weight compression (see PRIOR_ART.md, topic 6).

Novelty notes for D5–D10 (closest prior art in PRIOR_ART.md; arXiv could not be reached from the cloud session, so these rest on the earlier survey):

- D5/D6: stores built from a model's own outputs exist (SuffixDecoding 2411.04975, SSSD 2411.05894) and logarithmic growth with store size is reported for human corpora (REST 2311.08252). New here: the equal-prompt comparison of own vs human answers and a fitted law for a sub-1B model. Incremental.
- D8/D9: candidate-set output layers are old in machine translation (Jean et al. 1412.2007; L'Hostis et al. 1610.00072); the survey found no use of n-gram successor lists as the candidate set of a language model. The measured recall table (D8) and the tiny-core speed/accuracy point (D9) are the contribution. Incremental; novelty not established beyond a limited search.
- D10: hashed n-gram memory next to a neural core is established (LookupLM 2104.04552, Engram 2601.07372 and others). The observation that its gain is absorbed by a count tier at this scale is a small negative result, not a method.
