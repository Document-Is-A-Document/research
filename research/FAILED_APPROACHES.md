# FAILED / CLOSED APPROACHES

Kept so they are not repeated.

| Node | Approach | Outcome | Why | Reopen if |
|---|---|---|---|---|
| B3 | Extract one shared block + low-rank per-layer deltas from a trained model | Refuted post-hoc (EXP-02) | Adjacent-layer weights are uncorrelated, \|r\| ≤ 0.017 | Sharing is trained in from scratch |
| A4 | Entropy-code quantised weights to cut memory traffic | Bounded at ~1.2–1.3× (EXP-02) | Entropy is 3.26 of 4 bits, 6.45 of 8; no context structure | A decoder faster than DRAM is shown and 1.2× matters |
| B2 | Regenerate weights from PRNG seeds below 2 bits/weight | Not run; predicted to fail | EXP-02 finds no structure; random codebooks cannot beat rate-distortion | A model with visible weight structure is found |
| H6 | Certify a drafted token more cheaply than a forward pass | Closed analytically | No prover has done the work; the argmax depends on all weights | A sub-linear certificate for dense networks appears |
| A (whole track, as a route to 10k tok/s) | Exact acceleration of ≥10⁸-parameter dense models to 10,000 tok/s | Impossible on this hardware (M3) | Compute bound P/2N | Never on this hardware; still useful for 2–10× |
| — | Running GPU work in the cloud session | Not possible | Cloud has no GTX 1650 Ti and none of the downloaded models | — |
