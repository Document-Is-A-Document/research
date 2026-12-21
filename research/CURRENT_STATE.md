# CURRENT STATE (2026-12-21 UTC, end of cloud session 2)

Where each objective stands, with the evidence. Laptop = target hardware (i5-10300H, GTX 1650 Ti). Cloud timings are never laptop measurements.

| Objective | State | Evidence |
|---|---|---|
| O1: 10,000 tok/s single user | **Reached on one cloud CPU thread by a tiny model** (0.4 M-parameter core + n-gram index): 11,300–12,700 tok/s at 5.5–6.2 bits/token on WikiText-103 (8k BPE). Not yet timed on the laptop; quality is far below a useful assistant (1.37–1.55 bits/byte vs 0.98 for SmolLM2-135M). For real models the measured ceiling of exact acceleration is ~2×. | M16, M17, M15, M3 |
| O2: 10⁹-fold efficiency | Not achieved. Largest measured factor: 3.1–3.4× tokens/s on the tiny model's output layer. | M16, M17, M6 |
| O3: multi-TB models on the laptop | Not achieved. Dense form impossible; sparse-read memory is cheap to read (≈10 reads/token) but count tables need ~500× the bytes of a neural model of equal quality. | M4, M13 |
| O4: smaller models, same intelligence | No positive result. Post-hoc weight re-encoding bounded at ~1.2–1.3× on two models. | M12 |
| O5: cheaper reasoning/memory, offline | One positive small-scale result: giving a tiny core an n-gram successor index through a two-level output layer improves it by ~1 bit/token and makes it faster at the same time. Everything runs offline. | M17 |

## Results of session 2 in order of importance

1. **Two-level shortlist output layer (EXP-04g, M17). Prior art: this is a variant of the "short list" of Bengio et al. (NIPS 2000); the contribution is the measurement, not the idea (PRIOR_ART.md 10b).** Head = softmax over 64 n-gram successors of the context plus an escape unit; tail = the rest of the vocabulary, evaluated only after an escape. Same 0.4 M-parameter core and training budget as the full-softmax baseline: 5.48 vs 6.46 bits/token, top-1 accuracy 34.2% vs 29.5%, and decoding 5,089 tok/s exact / 11,308 tok/s head-only vs 3,688 tok/s (one cloud CPU thread). The count tier on the same index data scores 5.72 (order 4) and 5.61 (order 5), so most of the gain is the index; the network adds 0.13–0.25 bit.
2. **Lossless speculative decoding (EXP-03, M15).** 2.06 tokens per weight pass with a store of the model's own answers plus context; exact (100/100 prompts); gain grows only logarithmically with store size; no CPU wall-clock gain; GPU timing pending.
3. **Shortlists do not transfer to pretrained models (EXP-04c, M14).** 86.6% argmax recall at 64 candidates.
4. **Count tier scaling (EXP-04b, M13).** 1.24 bits/token per decade of corpus; 46 bytes of index per token.
5. **Hashed memory helps a tiny core (−0.24 to −0.31 bit) but the count tier absorbs it (EXP-04e, M16).**
6. **Weight redundancy replicated on the 360M model (M12).**

## Experiments

Done: EXP-01 (laptop), EXP-02 (135M, 360M), EXP-03a/b/c (135M), EXP-04a–e, EXP-04g, EXP-05, EXP-05b. See RESUME.md for files. Runs that had not finished when this file was last edited are listed at the bottom of MATHEMATICAL_RESULTS.md M17.

## Graph

40 hypotheses. Supported: A2, B1, B4, D1, G2. Partially supported: A1, A4, C1, E1, G3. Refuted: B3, D3, E3 (pretrained form), H1, H4, H6. Newly opened: E3 in trained-in form (the two-level head). The rest proposed/selected/deferred.

## Breakthrough level earned so far

- **Level 1 (≥2×), provisional:** single-stream CPU tokens/s of a tiny in-domain language model, 3.4× (shortlist on an existing model, equal top-1 accuracy) and 3.1× (two-level head with head-only decoding against the full-softmax model of the same core, with better loss and accuracy). Provisional because it is timed on a cloud CPU, on one corpus, one seed, with a weak model.
- Nothing at Level 2 or above. No factor has been multiplied with another.
