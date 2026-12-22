# Worker w9 notes — count tail for the two-level shortlist model (EXP-04j / EXP-05d)

Branch `main-io9rgj-w9`. All runs 2026-12-21 22:49 → 2026-12-22 01:40 UTC in one cloud child container
(4 vCPU, 15 GB, no GPU). **Every timing below is "cloud CPU child container, not target hardware"**
(training: 4 threads; decoding: 1 thread, nothing else running).

Setup check: `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69…` (matches); train split 134,705,784 tokens (matches).
`python -m pytest tests -q`: 33 passed (22 existing + 11 new in `tests/test_tail.py`).

## What was built

| File | Content |
|---|---|
| `implementations/escape_tail_lm.py` | `build_tail_table` (unigram / Kneser-Ney bigram as sparse rows + back-off + per-context top-(m+1) list), `tail_q`, `batch_tail` (numba, parallel over the batch), `TailHead` (learned ESCAPE or `fixed_mass=True`). No `[.., V]` tensor is formed in training or evaluation. |
| `implementations/tiny_infer_tail.py` | `generate_tail`: exact greedy decoding, reuses `tiny_infer.step` and `_cands`; never computes a V·d product. |
| `experiments/04j_count_tail.py` | training/evaluation, same split, optimiser, schedule and evaluation as 04g; `tail=unigram|bigram|neural`, `fixed_mass=0|1`. |
| `experiments/05d_cpu_inference_count_tail.py` | per-model decoding benchmark (05b protocol) + check of the engine against PyTorch on the generated sequences. |
| `experiments/05d_ref_neural_tail.py` | 05b's three configs for the neural-tail reference re-trained here. |
| `experiments/05d_same_session.py` | all decoders in one process, interleaved over 7 rounds (see "timing noise"). |
| `tests/test_tail.py` | bigram table = `KneserNey(tok, 2, V).logprob` to 1e-10 on random positions (incl. unseen bigrams/contexts/tokens); table rows sum to 1 (1e-12) and top list is the true top-K; the model's probabilities over the whole vocabulary sum to 1 within 1e-6 and `exact_tok` is the argmax of the full distribution (unigram/bigram × learned/fixed mass); the numba engine reproduces the PyTorch exact greedy token on random models with both branches exercised (same 4 combinations). |

Nothing under `research/` was edited, no existing results file or function was changed.

Exact greedy rule. Learned escape: a tail token wins iff `e + log q(w*|c) − log(1 − Σ_S q) > best candidate logit`, where `w*` is the
first entry of the context's precomputed top list that is not in the shortlist; this is only evaluated when `e > best candidate logit`
(otherwise no tail token can win). It costs m sparse-row lookups (binary search) for the mass and one scan of the top list.
Fixed mass: compared at every token (needs the mass and a log-sum-exp over the m candidates).

## Commands (exact)

```
bash experiments/setup_cloud.sh
# each training run followed by its decoding benchmark, one job at a time:
OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 .venv/bin/python experiments/04j_count_tail.py tail_uni64 tail=unigram "machine=cloud CPU child container (4 vCPU), 4 threads, not target hardware"
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/05d_cpu_inference_count_tail.py tail_uni64 "cloud CPU child container, 1 thread, nothing else running; not target hardware"
… 04j_count_tail.py tail_bi64 tail=bigram                    ; 05d_cpu_inference_count_tail.py tail_bi64
… 04j_count_tail.py tail_bi256 tail=bigram m=256             ; 05d_cpu_inference_count_tail.py tail_bi256
… 04j_count_tail.py tail_bi64_fixedmass tail=bigram fixed_mass=1 ; 05d_cpu_inference_count_tail.py tail_bi64_fixedmass
… 04j_count_tail.py neural64_ref tail=neural                 ; 05d_ref_neural_tail.py neural64_ref
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/05d_same_session.py "cloud CPU child container, 1 thread, nothing else running; not target hardware" 7
```
All other arguments are the defaults: d=128 L=2 m=64 prior=1 tokens=2e7 index_frac=0.8 grad_from=index_frac(0.8) seed=0 lr=3e-3 bs=64 T=128.
All runs completed all 2,441 steps (19,996,672 tokens); none was cut short; no script crashed in a real run
(one smoke-test invocation of 05d was killed by my own 110 s shell timeout and re-run in the background; nothing was changed).

## Results (test split, 321,472 scored tokens; single seed)

| | neural tail (reference, re-run here) | T1 unigram tail | T2 bigram tail | T3 bigram tail, m=256 | T4 fixed list mass, bigram tail |
|---|---|---|---|---|---|
| results file `exp04j_…` | `neural64_ref` | `tail_uni64` | `tail_bi64` | `tail_bi256` | `tail_bi64_fixedmass` |
| bits/token | 5.477 | 6.093 | 5.692 | 5.580 | 5.989 |
| Δ bits/token vs neural tail m=64 | 0 | +0.616 | +0.216 | +0.103 (vs neural m=256 of 04g, 5.421: +0.159) | +0.512 |
| bits/byte | 1.3675 | 1.5214 | 1.4213 | 1.3932 | 1.4953 |
| perplexity | 44.5 | 68.3 | 51.7 | 47.8 | 63.5 |
| top-1, exact greedy | 34.25% | 34.26% | 34.25% | 34.35% | 33.53% |
| top-1, head-only greedy | 34.23% | 34.30% | 34.30% | 34.36% | 34.29% |
| true token in shortlist | 76.49% | 76.49% | 76.49% | 86.43% | 76.49% |
| mean P(ESC) | 0.229 | 0.230 | 0.230 | 0.133 | 0.445 (= 1 − count mass of the list) |
| bits per position, true token in list | 3.528 | 3.532 | 3.532 | 4.241 | 4.141 |
| bits per position, true token in tail | 11.815 | 14.424 | 12.719 | 14.105 | 12.000 |
| bits/token contributed by in-list / tail positions | 2.699 / 2.778 | 2.702 / 3.391 | 2.702 / 2.990 | 3.666 / 1.914 | 3.167 / 2.821 |
| positions where exact greedy token is a tail token (teacher forced) | 0.24% | 1.89% | 1.01% | 0.33% | 6.59% |
| positions where P(ESC) > best candidate (tail must be consulted) | 37.9% | 38.9% | 38.9% | 25.4% | 100% (always compared) |
| step 0: train / held-out bits (leak check) | 6.90 / 6.69 | 6.84 / 6.63 | 6.43 / 6.23 | 6.53 / 6.31 | 6.40 / 6.27 |
| final: train (running mean) / valid-40k bits | 5.53 / 5.43 | 6.14 / 6.05 | 5.74 / 5.65 | 5.63 / 5.54 | 6.03 / 5.96 |
| training wall-clock, 4 threads (tokens/s) | 1,595 s (12.5k) | 794 s (25.2k) | 919 s (21.8k) | 2,966 s (6.7k) | 976 s (20.5k) |
| tail table size | – | 2.3 MB | 56.7 MB (4,530,991 bigrams) | 63.0 MB | 56.7 MB |

The neural-tail reference re-run reproduces `results/exp04g_esc64_prior.json` exactly (5.47662 bits/token, top-1 34.2465%), so the
in-list / tail split in the first column is the split of the reference model itself.

### Decoding speed, single thread, exact greedy (new tokens/s)

Same-session measurement (`results/exp05d_same_session.json`, one process, 9 configs interleaved, 7 rounds; best / median of 7):

| config | best | median | exact for its model? |
|---|---|---|---|
| neural tail m=64, exact (tail on demand) | 5,910 | 5,301 | yes |
| neural tail m=64, tail at every token (full-vocabulary cost) | 3,637 | 3,413 | yes |
| neural tail m=64, head-only | 13,030 | 11,288 | no (approximation) |
| **unigram count tail m=64, exact** | **13,401** | 11,135 | yes |
| **bigram count tail m=64, exact** | **12,081** | 10,676 | yes |
| count-tail model m=64, head-only | 13,662 | 10,855 | no |
| bigram count tail m=64, fixed list mass, exact | 12,202 | 10,336 | yes |
| bigram count tail m=256, exact | 10,066 | 8,757 | yes |
| count-tail model m=256, head-only | 11,168 | 8,948 | no |

Ratios in that session (best / median): bigram-tail exact ÷ neural-tail exact = 2.04 / 2.01; unigram-tail exact ÷ neural-tail exact = 2.27 / 2.10;
bigram-tail exact ÷ neural head-only = 0.93 / 0.95; unigram-tail exact ÷ neural head-only = 1.03 / 0.99; bigram-tail exact ÷ always-full-vocabulary = 3.32 / 3.13.

Per-model runs (`results/exp05d_cpu_inference_<name>.json`, best of 3, the "deliverable" protocol), next to the parent's
5,089 exact / 11,308 head-only for the neural tail (measured on the parent's container, `exp05b_cpu_inference_esc64_prior.json`):

| model | exact greedy | head-only (same engine) | old engine head-only, same weights | old engine, V·d at every token | tail comparisons / token | tail tokens emitted / token | head-only sequences identical to exact |
|---|---|---|---|---|---|---|---|
| neural64_ref (this container) | 5,965 | 13,212 | – | 3,877 | 0.423 (tail evaluations) | – | 73% |
| tail_uni64 | 14,494 | 14,980 | 14,764 | 3,943 | 0.491 | 3.27% | 29% |
| tail_bi64 | 12,100 | 12,853 | 13,389 | 3,728 | 0.493 | 1.27% | 55% |
| tail_bi256 | 9,828 | 10,927 | 11,149 | 3,366 | 0.319 | 0.48% | 76% |
| tail_bi64_fixedmass | 11,010 | – | 12,730 | 3,419 | 1.000 | 14.3% | – |

In every run the engine's 22,400 generated tokens equal the PyTorch model's exact greedy token along the generated sequence (100%).

## Anything suspicious / caveats

1. **Timing noise.** The identical computation (old engine, head-only, m=64) measured 14,764 / 13,389 / 12,730 tokens/s in three
   separate runs, and single rounds inside one run vary by up to ~30% (all rounds are stored in `seconds_all_runs` / `seconds_all_rounds`).
   Differences below ~10% between configs are not resolved; "best of N" is optimistic. That is why the same-session table exists; use its
   ratios, not cross-run differences. This container is also ~15% faster than the parent's (5,965 vs 5,089 exact, 13,212 vs 11,308 head-only
   on the same model), so do not mix the absolute numbers with the parent's.
2. **T1 and T2 are the same trained network.** With a fixed tail, the tail term of the loss is `log P(ESC)` plus a constant, so the
   gradient does not depend on q. Same seed → identical weights (in-list bits, P(ESC), `prior_scale_a` agree to all printed digits). T1/T2
   therefore differ only in the tail table used at evaluation; a better count tail can be swapped in after training without retraining.
   (T4 is different: there q enters the head's normalisation.)
3. **Exact greedy with a count tail is slightly *worse* in top-1 than head-only** (34.25% vs 34.30% for T2, 34.26% vs 34.30% for T1): the
   tail tokens that win the argmax (1–2% of positions, mostly the most frequent token missing from the list) are usually wrong. The neural
   tail's winners are rarer (0.24%) and slightly helpful (34.25% vs 34.23%). All these differences are ≤0.05 points on 321k tokens, i.e. within noise.
4. **Unigram-tail free generation diverges from head-only on 71% of sequences** although only 3.3% of emitted tokens come from the tail:
   one different token changes the rest of the sequence. Not a bug (engine = PyTorch on 100% of tokens).
5. **Fixed list mass is badly calibrated**: the bigram mass of the list averages 0.555 while the true token is in the list 76.5% of the
   time (the list is built from contexts up to 3 tokens, the mass from a bigram). A higher-order count model for the mass would be a fairer
   version of Bengio's scheme; not run.
6. **m=256 training is 3× slower in my implementation** (6.7k tokens/s) because the candidate logits are computed through a
   `[B, T, m, d]` embedding gather (1 GB tensor at m=256). That is an implementation property of `TailHead`, not of the method
   (a `h @ E^T` + gather would be faster for large m but reintroduces the V·d product in training).
7. The unigram fill of the shortlist index (from `escape_lm.build_index`) is ordered by continuation counts while the unigram tail uses raw
   counts; harmless, but it is one reason the top unigram is sometimes outside the list.
8. Tail comparisons happen on 49% of generated tokens versus 39% of teacher-forced positions (the neural model shows the same shift, 42% vs 38%):
   free-running text has flatter heads than real text.
9. Single seed, 2e7 training tokens, one model size. The neural m=256 reference (5.421) is the parent's number from
   `results/exp04g_esc256_prior.json`, not re-run here. Sampling from the count-tail model (which also needs no V·d product) was not implemented or timed.
10. Leak check: at step 0 training loss is ~0.2 bits *above* held-out in every run (same sign and size as in 04g), and final training loss
    stays above the 40k-token validation loss; no sign of a leak. All count statistics come from `train[:int(0.8·N)]`, gradients from `train[int(0.8·N):]`.
11. `(1 − Σ_S q)` is clamped at 1e-300 in the code as a guard; whether the clamp is ever hit on real data was not measured (the full-vocabulary sum-to-one test passes on small random models including the worst case where the shortlist is the top of the count list).

## Honest reading

- **What the count tail costs.** Bigram tail: **+0.216 bits/token** over the neural tail at m=64 (5.692 vs 5.477; +0.054 bits/byte; perplexity 51.7 vs 44.5).
  Unigram tail: **+0.616 bits/token**. Essentially all of it is paid on the 23.5% of positions whose true token is outside the list:
  12.72 (bigram) / 14.42 (unigram) bits per such position against 11.82 for the neural tail; the in-list positions cost the same (3.532 vs 3.528).
  At m=256 the bigram tail gives 5.580, which is still worse than the neural tail at m=64 (5.477) and +0.159 worse than the neural tail at m=256.
  Top-1 accuracy of exact greedy decoding is unchanged (34.25% vs 34.25%).
- **Does exact decoding now run at head-only speed?** Almost. In the same session, exact greedy with the bigram tail ran at 12,081 tokens/s against
  13,030 for neural head-only and 13,662 for the count-tail model's own head-only mode (93% / 88% by best-of-7; 95% / 98% by median), and the unigram
  tail at 13,401 (indistinguishable from head-only within the noise). Against the neural tail's exact decoding (5,910) that is **2.0× (bigram) / 2.1–2.3× (unigram)**.
  The remaining cost is the m binary-search lookups for the list's count mass on the ~49% of tokens where P(ESC) beats the best candidate.
  Training is also faster without the V·d product: 21.8k vs 12.5k tokens/s (1.7×) at m=64.
- **What the learned ESCAPE unit is worth (T4).** Replacing it by the count mass of the list costs **+0.296 bits/token** (5.989 vs 5.692) and
  0.7 points of exact top-1 (33.53% vs 34.25%), and makes the tail win the argmax at 6.6% of positions instead of 1.0%. The learned escape is clearly worth keeping.
- **Is the trade worth it?** It depends on what is being bought, and it should be stated without flattery:
  - If the criterion is *modelling quality* (bits/token), no: the count tail loses 0.22 bits/token and buys nothing a metric of quality sees.
  - If the criterion is *greedy decoding speed at equal top-1*, the count tail gives exactness at head-only speed (2× over exact neural decoding).
    But the neural-tail model decoded head-only already had the same top-1 (34.23%) at the same speed and keeps its better bits/token; the count tail
    turns that approximation into an exact statement about a (slightly worse) model, it does not improve what a user of greedy output observes.
  - What is genuinely new: a model that is a proper distribution over the whole vocabulary in which *training*, *exact argmax* and (by construction,
    untested here) *exact probabilities and sampling* never touch a V·d product, with 1.7× faster training. That matters when the tail product is the
    bottleneck for something other than greedy top-1 (sampling, scoring, larger vocabularies, where V·d grows and the lookup does not), which this batch did not measure.
  - Because the network is independent of q (caveat 2), the 0.22-bit gap is purely a property of the count table and can be attacked without
    retraining: the tail pays 12.7 bits per tail position with a bigram versus 11.8 with the neural tail, so a stronger fixed q (e.g. a
    higher-order Kneser-Ney restricted to the complement of the list, or a class-based count model) has at most ~0.9 bits × 23.5% ≈ 0.21 bits/token
    to recover before it matches the neural tail. That is the natural next experiment; it was not run.
