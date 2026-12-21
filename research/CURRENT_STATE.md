# CURRENT STATE (2026-12-22)

| Objective | State | Evidence |
|---|---|---|
| O1: 10,000 tok/s single user | Not achieved. Bounds derived: needs ≤ ~10⁶ (CPU) or ≤ ~4×10⁷ (GPU) active parameters per token plus sparse memory. No model built yet. | M3 |
| O2: 10⁹-fold efficiency | Not achieved. Shown to be a baseline-arithmetic statement unless quality is matched. | M6 |
| O3: multi-TB models on the laptop | Not achieved. Dense form proven impossible here; sparse-access form physically allowed (≈5 SSD pages/token at 10k tok/s). | M4 |
| O4: smaller models, same intelligence | No positive result. Post-hoc weight re-encoding bounded at ~1.2–1.3× on one model. | M12 |
| O5: cheaper reasoning/memory, offline | Nothing measured. Everything runs offline. | — |

Experiments: EXP-01 hardware calibration (done), EXP-02 weight redundancy on the 135M model (done). EXP-03 and EXP-04 not started.
Graph: 40 hypotheses; supported: B1, B4, D1; partially: A4; refuted: B3, H6; the rest proposed/selected/deferred.
Breakthrough level earned so far: none.
