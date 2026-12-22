# CURRENT STATE (2026-12-22 ~02:25 UTC; cloud session 2 running, round-2 workers active)

Where each objective stands, with the evidence. Laptop = target hardware (i5-10300H, GTX 1650 Ti). Every timing below is a cloud CPU container and has NOT been reproduced on the laptop.

| Objective | State | Evidence |
|---|---|---|
| O1: 10,000 tok/s single user | **Reached on one cloud CPU thread by tiny models only** (0.05-0.4 M-parameter core + n-gram index): 10,500 tok/s exact and 24,400 head-only (d=128, 2 layers), far more for smaller cores, on WikiText-103; 36,800-48,200 bytes/s exact on TinyStories. Quality is far below a useful assistant. For real models (135M-360M) the measured ceiling of exact acceleration is ~2 tokens per weight pass. | M16-M18, M15, M19, M3 |
| O2: 10^9-fold efficiency | Not achieved. Largest factor at matched-or-better quality against an external baseline: 7.3x fewer multiply-adds per byte and 7.6-10x bytes/s versus the published TinyStories-1M model, most of it due to that model's 50k vocabulary. | M18(i), M6 |
| O3: multi-TB models on the laptop | Not achieved. Dense form impossible; a count index is cheap to read (about 10 reads/token) but gives the two-level model only 0.44 bit/token per tenfold growth. | M4, M13, M18(d) |
| O4: smaller models, same intelligence | Partial, narrow: on TinyStories a 0.40 M-parameter core + 0.81 GB index is better in bits/byte than the published 1M model (3.75 M parameters); it does not reach the 3M model. Post-hoc weight re-encoding is worth ~1.2-1.3x. | M18(i), M12 |
| O5: cheaper reasoning/memory, offline | Count memory through a short-list output layer improves a tiny core by 0.5-1 bit/token and makes it faster; a context cache adds 0.16 bit. Everything runs offline. | M17, M18 |

## What session 2 established, in order of importance

1. **The short-list ("two-level") output layer over an n-gram index** (M17, M18). Prior art: Bengio et al., NIPS 2000 ("short list"); not a new idea. Measured here: same tiny core, better loss (5.48 vs 6.46 bits/token at 20 M tokens; 5.33 vs 5.90 at 60 M) and faster decoding; in quality about level with, or slightly behind (0.03-0.13 bit at 60 M tokens on identical positions), a plain mixture of the full-softmax model with the same count model, but without the vocabulary product, hence 1.5-1.7x faster exact decoding. Variants measured: count-model tail (exact decoding at head-only speed for +0.16-0.22 bit), context cache (-0.16 bit), smoothed prior (-0.04), core sizes from zero layers to d=256.
2. **Its limits** (M18 b-e). The advantage shrinks with core size (output cost ~ d, core ~ d^2: 3.4x at d=128, at most 2.2x at d=256); index growth gives 0.44 bit per decade (half the count tier's slope); depth beyond one layer adds nothing at these budgets; hashed memory tables on top of the index hurt.
3. **TinyStories, against published models** (M18 i). Better than TinyStories-1M at 7.6-10x its speed in the same engine; below TinyStories-3M. Caveats: vocabulary size explains most of the factor, 0.81 GB index, 128-token context, one seed.
4. **Lossless speculative decoding** (M15, M19): ~2 tokens per pass with own-answer stores + context, exact, logarithmic in store size, replicated on SmolLM2-360M; no wall-clock gain on a CPU; GPU timing pending on the laptop.
5. **A faster exact engine** (M18 h): 1.5-2.9x over the reference engine, same tokens, including an int8-screened vocabulary product with a proven bound.
6. Count-tier scaling (M13), shortlists do not transfer to pretrained models (M14), hashed memory vs counts (M16), weight redundancy on two models (M12).

## In progress (round 2; see RESUME.md "Swarm status")

Workers, all on TinyStories where published dense models give external baselines: longer training (p1), best head (p2), index size/order (p3), equal-vocabulary dense baselines (p4), global trunk + local decoder (p5), distillation (p6), tiny model as free drafter for larger models (p7), speed/quality frontier (p8), gated computation (q1), very large vocabulary (q2), speculative pipelined decoding on idle cores (q5), sample-quality audit (q9); plus a prior-art sweep for these ideas (r1), a laptop kit (r2), an independent audit of session-2 claims and a new-hypotheses report.

## Graph

40 hypotheses. Supported: A2, B1, B4, D1, G2, G3. Partially supported: A1, A4, C1, E1, E3 (trained-in form only). Refuted: B3, D3, H1, H4, H6, and E3 for pretrained models. Round 2 addresses C5 (trunk + local decoder), F1 (distillation), E1 (gated computation), multi-token emission through vocabulary size, A1 with a neural drafter.

## Breakthrough level earned so far

- **Level 1 (>= 2x), provisional**, on two metrics: (a) single-stream CPU tokens/s of a tiny in-domain language model at equal or better loss than the same core with a full softmax (1.4-3.4x, same machine); (b) decoding speed at better bits/byte than the nearest published dense model on TinyStories (7.3x in multiply-adds per byte, 7.6-10x measured). Provisional: cloud CPU, one seed for most numbers, weak models, vocabulary confound in (b), and the method is 26 years old.
- Nothing at Level 2 or above is claimed. No factor has been multiplied with another.
