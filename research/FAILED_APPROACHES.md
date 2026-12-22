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
| A2 (as a route past ~2×) | Grow a self-generated draft store until lossless speculation gives 10× | Refuted by measured scaling (EXP-03b) | +0.16 tokens/pass per decade of store; 10× needs ≥5×10¹¹ self-generated tokens under the most favourable fit | A workload with repetitive outputs (code edits, SQL, agents), where prior art reports 5× |
| D3 | Emit stored continuations without verification when the match is long and unanimous | Refuted (EXP-03b) | 97.1% precision at 4.5% coverage; 100% only at 0.39% coverage (116 tokens) | Never as an exact method; usable only as a draft |
| H1 | "Text is decision-sparse": most tokens need no model pass | Refuted at this scale (EXP-03b) | 48.6% of tokens still need a pass with the best store | Much larger stores on repetitive workloads |
| E3 (pretrained models) | Replace the softmax of a pretrained model by 64 n-gram successors | Refuted (EXP-04c) | Argmax is inside the list only 86.6% of the time; +4.8 points per decade of index | A model trained with the shortlist in the loop; in-domain tiny cores (works: D9) |
| H4 | Skip the neural core when the count tier is confident | Refuted (EXP-04c) | At its confident 19% of positions the count tier agrees with the model only 59% of the time | A core trained on the count tier's residual |
| A1 on a CPU | Long speculative drafts on a CPU | Measured: no gain (cloud CPU, EXP-03c) | Each verified position costs 4–14% of a pass; k = 16 gives 1.02× | GPU, where extra positions are nearly free (to be measured on the laptop) |
| — | Running two index-building jobs at once in the 15 GB cloud box | Out-of-memory kills (three times) | Each order-4/5 index needs 5–6 GB while building | Run one heavy job at a time |
| E3 (first attempt at training with the shortlist) | Count features computed from an index that includes the training positions | Invalid: training loss 3.0 bits vs 6.6 held out | Each training position's features contain its own target | Never; build the index on a disjoint part of the corpus (done, M17) |
| G1/G2 as a route to strong models | Grow the n-gram index until the tiny model is good | Refuted by measured scaling (w4, M18 d) | 0.44 bit/token per tenfold index growth; ~4e11 in-domain tokens to reach SmolLM2-135M level by naive extrapolation | A different kind of memory (not n-gram keyed) or a core that uses long context |
| C1 on top of the index | Hashed n-gram input memory added to the two-level model | Worse (5.605 vs 5.477; M17 variants) | Tables overfit the 27 M gradient tokens; the index already supplies local statistics | Much more gradient data |
| Deeper tiny cores | 4 layers instead of 1-2 at d=128, 20 M tokens | No gain (5.485 vs 5.477; M18 e) | Under-trained at this budget; one layer of width 64 already gives most of the core's contribution | Budgets of hundreds of millions of tokens (p1, p4 test this) |
| Short list as a universal speed-up | Short-list head on larger cores | Advantage shrinks (M18 c) | Output cost grows as d, core cost as d^2 | Cores whose own cost is amortised (trunk once per K tokens: p5) |
| Unigram tail / fixed list mass | Cheapest possible tails for the two-level model | +0.62 bit (unigram), +0.51 bit (fixed mass) (w9) | Tail tokens are 23% of positions and need context; the escape mass must be learned | - |
| A1 on a CPU, larger model | Speculation with the 360M model on a CPU | 0.88x with the store at k=16 (w5) | Each verified position costs 10-13% of a pass on a CPU | GPU (laptop) |
