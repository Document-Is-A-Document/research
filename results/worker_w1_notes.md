# Worker w1 notes: does the two-level shortlist head keep its advantage at 60M training tokens?

Branch `main-io9rgj-w1`. All runs: d = 128, L = 2, seed 0, `tokens=6e7` (7,324 steps × 64 × 128 = 59,998,208 tokens), WikiText-103, 8k BPE.
**Every timing below is "cloud CPU child container, not target hardware"** (4 vCPU, 15 GB, no GPU). One seed each: differences below ~0.03 bit are not resolved.

Setup check: `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69…` (matches), train split = 134,705,784 tokens (matches), 21 unit tests pass. Numbers are directly comparable with the parent's. As a further check, my count-tier script reproduces the parent's 80% numbers to all printed digits (5.72273195966756 / 5.605821608809126).

## Short answer

1. **Against the full softmax, the two-level head is still far ahead, but the gap shrank**: 0.98 bit at 20M → 0.64 bit at 60M (same 80% split), 0.56 bit with the clean 50/50 split.
2. **Against the count tier alone on the same index, the gap grew**: 0.25 / 0.13 bit (order 4 / 5) at 20M → 0.46 / 0.35 bit at 60M (80% index), 0.57 / 0.48 bit (50% index). The core now contributes more than the last tenth of a bit.
3. **Against "full softmax interpolated with the count tier", the two-level head no longer ties; it is slightly behind.** On identical test positions (second half), the plain mixture with a count tier on the *same* index beats the two-level head by 0.03–0.06 bit (order-4 tier) and 0.09–0.13 bit (order-5 tier); the mixture with the whole-corpus 5-gram (what 04e prints as `interp`) beats it by 0.16–0.20 bit. At 20M the parent had them level (5.48 vs 5.49, not on identical positions).
4. **The speed advantage is intact**: 1.45–1.69× (exact greedy) and 2.85–3.41× (head-only) over the full-softmax baseline timed in this container, with +3.7 to +4.5 points of top-1 accuracy.
5. **Run E (parent's 80/20 split, 27M gradient tokens seen ~2.2×) does not overfit** and is the best single model here: 5.26 bits/token, top-1 35.4%.

## Key numbers (test split, 321,472 scored tokens unless stated)

| Model | Index data | Test bits/token | bits/byte | Top-1 | tok/s exact | tok/s head-only | tok/s tail always |
|---|---|---|---|---|---|---|---|
| A. Full softmax, 60M | — | 5.898 | 1.473 | 30.9% (20,092 pos.) | 4,497 (full softmax) | 14,760 (shortlist m=64, approximate) | — |
| B. Two-level, m=64, prior, 60M | first 50% (67.35M) | 5.334 | 1.332 | 34.6% | 6,509 | 12,808 | 3,605 |
| E. Two-level, m=64, prior, 60M | first 80% (107.76M) | 5.258 | 1.313 | 35.4% | 7,620 | 15,327 | 4,271 |
| C. Count only, KN order 4 | first 50% | 5.901 | — | — | — | — | — |
| C. Count only, KN order 5 | first 50% | 5.814 | — | — | — | — | — |
| Count only, KN order 4 | first 80% | 5.723 | — | — | — | — | — |
| Count only, KN order 5 | first 80% | 5.606 | — | — | — | — | — |
| Count only, KN order 5 | whole corpus | 5.527 | — | — | — | — | — |

Reference at 20M (parent): full softmax 6.46; two-level (80% index) 5.48, top-1 34.2%; count tier 80%: 5.72 / 5.61.

Gradient data: run B trains on the second half (67.35M tokens available, 60M drawn, under one pass); run E on the last 20% (26.94M available, ~2.2 passes); run A on the whole corpus (the index is not involved in its training).

### Mixtures on identical positions (positions 5.., weight chosen on the first half, reported on the second half: 160,734 tokens)

| Model | Second-half bits/token | Count-tier weight |
|---|---|---|
| A alone | 5.976 | — |
| A + KN5 whole corpus (04e `interp`) | **5.273** | 0.60 |
| A + KN4 on first 50% | 5.442 | 0.45 |
| A + KN5 on first 50% | 5.387 | 0.50 |
| B, two-level (50% index) | 5.474 | — |
| A + KN4 on first 80% | 5.374 | 0.55 |
| A + KN5 on first 80% | 5.300 | 0.55 |
| E, two-level (80% index) | 5.429 | — |
| KN5 whole corpus alone | 5.749 | — |

(The second half of the test split is harder than the first for every model: B is 5.194 / 5.474 on first / second half, E is 5.088 / 5.429. So second-half numbers must only be compared with second-half numbers. The parent's 20M comparison, 5.48 full-test vs 5.49 second-half, mixed the two.)

### Gaps, 20M → 60M

| Gap (bits/token, positive = two-level better) | 20M (80% index, parent) | 60M, 80% index (run E) | 60M, 50% index (run B) |
|---|---|---|---|
| Two-level vs full softmax | 0.98 | 0.64 | 0.56 |
| Two-level vs count-only order 4, same index | 0.25 | 0.46 | 0.57 |
| Two-level vs count-only order 5, same index | 0.13 | 0.35 | 0.48 |
| Two-level vs full softmax + KN5 whole corpus (second half) | ≈ 0 (5.48 full-test vs 5.49 second-half; not the same positions) | −0.16 | −0.20 |
| Two-level vs full softmax + KN4 same index (second half) | not measured | −0.06 | −0.03 |
| Two-level vs full softmax + KN5 same index (second half) | not measured | −0.13 | −0.09 |

Improvement from tripling the training tokens: full softmax 6.46 → 5.90 (−0.56); two-level with the 80% index 5.48 → 5.26 (−0.22); full softmax + whole-corpus KN5 5.49 → 5.27 (−0.21).

## Reading

- The two-level head's lead over the plain network is mostly the index, and the plain network catches up as it trains: its own loss falls 2.5× faster with more tokens than the two-level model's. Extrapolating beyond 60M from two points would be a guess; the gap is still 0.56–0.64 bit here.
- The core inside the two-level head is doing more work than at 20M (gap to count-only grew from 0.13–0.25 to 0.35–0.57 bit), so the model is not "counts plus a rounding error".
- Negative result: as a *quality* device the two-level head is not better than the cheapest alternative, a linear mixture of the full-softmax model and a count tier on the same data. It is slightly worse at 60M (0.03–0.13 bit like-for-like). The plausible reasons, not tested: the head only sees order-4 successor shares truncated to 64 candidates with 5 scalars of calibration, while Kneser–Ney smooths over all orders and the whole vocabulary; the tail (25% of tokens, 11.2–11.3 bits each when the true token is outside the shortlist, vs 3.41 bits inside) gets no count information at all.
- What the two-level head still has that the mixture does not: the mixture needs the full V·d product on every token plus the count lookup, so it is slower than model A; the two-level head is faster than model A. The honest claim at 60M is "about the quality of full softmax + count mixture on the same index (within 0.03–0.13 bit), at 1.5–1.7× the exact-greedy speed and ~3× head-only", not "better than both".
- Index size matters more than gradient-data size at this scale: run E (bigger index, 2.5× less gradient data, seen twice) beats run B by 0.08 bit and 0.8 point of top-1. Final training loss stays above validation loss in both (B: 5.41 train / 5.23 valid on 40k tokens; E: 5.31 / 5.19), so neither overfits. The count-only tier improves by 0.18–0.21 bit going from 50% to 80%, the two-level model by only 0.08.
- Learned prior scale a = 0.86 (B), 0.88 (E); the unigram-level offset is strongly negative (−3.2, −4.1), i.e. the model distrusts candidates that only come from the unigram fill.

## Timing details (one thread, idle machine, best of 3, 200 prompts × 112 new tokens; cloud CPU child container, not target hardware)

| | new tokens/s | vs A full softmax (4,497) | notes |
|---|---|---|---|
| A full softmax | 4,497 | 1.00× | top-1 30.9% |
| A shortlist m=16 / 64 / 256 / 1024 (approximate) | 15,205 / 14,760 / 11,580 / 6,942 | 3.38 / 3.28 / 2.58 / 1.54× | same choice as full softmax 83.0 / 92.0 / 96.8 / 99.0%; restricted top-1 31.3 / 31.1 / 31.1 / 31.0% |
| B exact greedy | 6,509 | 1.45× | tail needed on 40.5% of tokens; outputs identical to always-tail |
| B head-only | 12,808 | 2.85× | 45% of sequences identical to exact; top-1 34.50% vs 34.56% |
| B always-tail | 3,605 | 0.80× | |
| E exact greedy | 7,620 | 1.69× | tail needed on 35.2% of tokens; outputs identical to always-tail |
| E head-only | 15,327 | 3.41× | 45.5% of sequences identical to exact; top-1 35.30% vs 35.36% |
| E always-tail | 4,271 | 0.95× | |

**Suspicious / caveat:** "always-tail" does the same arithmetic for B and E (same core, same m), yet measured 3,605 vs 4,271 tok/s in runs 100 minutes apart: an 18% drift of this container between runs. Cross-run ratios (the "vs A" column) carry that uncertainty; within-run ratios are tighter: exact vs always-tail 1.81× (B) and 1.78× (E), head-only vs always-tail 3.55× (B) and 3.59× (E). Note also that model A with a plain m=64 shortlist is as fast as the two-level head-only mode (14,760 tok/s) but at 31.1% top-1 instead of 34.5–35.3%, and it is not a proper distribution.

Index RAM: 1.03 GB (50%) and 1.49 GB (80%) as summed array bytes; M17 quotes 1.8 GB for the 80% index, the parent's own results file says 1,490,844,696 bytes, the same as mine.

## Commands and wall-clock

| Run | Command | Wall-clock |
|---|---|---|
| setup | `bash experiments/setup_cloud.sh` | 22:02–22:23 UTC (21 min) |
| A | `OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 .venv/bin/python experiments/04e_core_memory.py w1_d128L2_dense_60M d=128 L=2 tokens=6e7 kn=1 sl=1 machine="cloud CPU child container, not target hardware"` | 56 min (training 3,048 s at 19.7k tok/s) |
| B | `… experiments/04g_escape_softmax.py w1_esc64_d128L2_60M d=128 L=2 m=64 prior=1 tokens=6e7 index_frac=0.5 grad_from=0.5 machine="cloud CPU child container, not target hardware"` | 80 min (index 66 s, training 4,668 s at 12.9k tok/s) |
| B timing | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/05b_cpu_inference_escape.py w1_esc64_d128L2_60M "cloud CPU child container, 1 thread, idle machine, not target hardware"` | 107 s |
| D | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/05_cpu_inference.py w1_d128L2_dense_60M "cloud CPU child container, 1 thread, idle machine, not target hardware"` | 182 s |
| C | `.venv/bin/python experiments/w1_count_baseline_50pct.py` → `results/w1_count_baseline_50pct.json` | 162 s |
| E | `… experiments/04g_escape_softmax.py w1_esc64_d128L2_60M_idx80 d=128 L=2 m=64 prior=1 tokens=6e7 index_frac=0.8 grad_from=0.8 machine=…` | 90 min (index 119 s, training 5,204 s at 11.5k tok/s) |
| E timing | `05b_cpu_inference_escape.py w1_esc64_d128L2_60M_idx80 "cloud CPU child container, 1 thread, idle machine, not target hardware"` | ~2 min |
| extra | `.venv/bin/python experiments/w1_two_level_halves.py NAME` for B and E → `results/w1_two_level_halves_*.json` | ~90 s each |
| extra | `.venv/bin/python experiments/w1_count_baseline_50pct.py frac=0.8` → `results/w1_count_baseline_80pct.json` | ~3 min |

Jobs ran strictly one at a time; nothing else was running during the timing scripts. No run failed, crashed or was cut short; no out-of-memory kill.

## What I added (no shared code changed, nothing under research/ touched, no existing results file modified)

- `experiments/w1_count_baseline_50pct.py`: run C. Beyond the requested count-only numbers it also interpolates run A's checkpoint with each count tier (same protocol as 04e: weight from the first half, reported on the second half), because 04e's `interp` only uses a 5-gram on the whole corpus, which is not like-for-like with a two-level head that sees 50% or 80%. It reproduces run A's test loss from the checkpoint exactly (5.8975955149147214) before mixing. `frac=0.8` gives the 80% case.
- `experiments/w1_two_level_halves.py`: re-scores a two-level checkpoint per position to give its first-half / second-half bits (it reproduces the 04g test number before splitting) and the loss split by shortlist membership.

## Not done / limits

- One seed per configuration. No m = 16 / 256 variants, no input-memory variant at 60M.
- Top-1 for model A is from 05's 20,092 teacher-forced positions; for B and E from all 321,472 scored test tokens. Not the same position set.
- The like-for-like mixtures are a quality comparison only; a mixture was not timed.
- Model A's gradient data (whole corpus) overlaps the index data of B/E; that is harmless for A (it never reads the index) but means A, B and E did not see the same gradient tokens.
