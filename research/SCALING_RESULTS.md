# SCALING RESULTS

Every scaling relation the project has measured, with its range, its fit, its source and whether it is a constant
factor or something that changes with scale (RESEARCH_DIRECTIVE.md section XII). Written by worker c1 on
2026-12-22 from existing files; **nothing here is a new measurement or a new claim.**

How to read it:

- "Stated" numbers are quoted from `MATHEMATICAL_RESULTS.md` (M-section named) or a worker's notes.
- "Recomputed" numbers are arithmetic on the result files, done by `experiments/c1_scaling_checks.py` and stored
  in `results/c1_scaling_checks.json` (least-squares lines in log10 of the size variable, their rms residual, the
  slopes between neighbouring points). They add the fitting uncertainty the directive asks for; they measure nothing.
- Every extrapolation is labelled. No small-model relation below is evidence about models of useful size.
- Bits, counts and accuracies are hardware-independent. Every timing is a cloud CPU container, not the target
  laptop, and only same-container ratios are used.
- Where MATHEMATICAL_RESULTS.md M20 withdrew or corrected something, the corrected status is given.

## Summary

| # | Relation | Range measured | Fit | Constant factor, or changes with scale? | Status after M20 |
|---|---|---|---|---|---|
| S1 | Count tier (Kneser-Ney order 5): bits/token vs training tokens | 1 M - 117.9 M tokens (2.07 decades), 5 points | -1.24 bits per decade (rms residual 0.03) | Changes with scale: logarithmic in corpus size; the local slope falls from 1.35 to 1.14 across the range | stands |
| S2 | Lossless speculation: tokens per pass vs store tokens | 3,292 - 931 k tokens (2.45 decades), 25 points; second model 1,519 - 492 k | 1.05 + 0.161 log10(N) (rms 0.020); 360M: 1.03 + 0.150 log10(N) (rms 0.014) | Logarithmic in store size: for any store that fits on disk it behaves as a constant factor of about 2 | stands; duplicate-prompt correction pending |
| S3 | Speed advantage of the short-list head vs core width | d = 128 and d = 256 (2 points, one container) | exact / always-tail 1.65x -> 1.22x; head-only / always-tail 3.85x -> 1.84x | Changes with scale in the wrong direction: it shrinks toward 1 as the core grows (output cost grows as d, core cost as d^2) | stands |
| S4 | Two-level model: bits/token vs index tokens | 3.4 M - 107.8 M tokens (1.5 decades), 6 points | -0.444 bit per decade (rms 0.015); count tier -0.946 / -1.010 | Logarithmic in index size, at half the count tier's rate; the two curves converge | stands |
| S5 | Two-level model: bits/token vs core parameters, fixed 20 M tokens | 256 - 791,296 parameters, 5 points | not a line: -0.16, -0.10, +0.03 bit per decade between neighbours | Saturates at this training budget | stands |
| S6 | Bits/token vs training tokens | 20 M and 60 M tokens (2 points per model) | full softmax -0.56 bit, two-level -0.22 bit for 3x the tokens | Unknown: two points; the plain network improves 2.5x faster | stands (WikiText); the TinyStories points are superseded |
| S7 | Dense cost vs parameter count on the laptop (bound) | 1.35e8 - 1e14 parameters (arithmetic) | gap to the 50,000 tok/s GPU budget = N / 1.78e7 | Linear in model size: a proven bound, not a measurement of a method | stands |
| S8 | The "about 8x" on TinyStories | one pair of models | 7.3x in multiply-adds, 7.6-10x measured | A constant factor equal to a vocabulary ratio (50,257 vs 8,192 output tokens), not a scaling relation | WITHDRAWN / unverified |

No relation measured so far is an improvement that grows with model scale. The two that grow with a resource
(S1, S4: memory size; S2: store size) grow logarithmically; the one that depends on model size (S3) shrinks.
Nothing has been measured against context length or sequential depth, on any model above 362 M parameters, or
on the target hardware.

---

## S1. Count tier: quality against corpus size (M13)

- **What:** interpolated Kneser-Ney on WikiText-103 raw, GPT-2 BPE, test = 283 k tokens; test bits/token as the
  training corpus grows.
- **Source:** `results/exp04b_ngram_scaling_gpt2.json` (`experiments/04b_ngram_scaling.py`, `implementations/ngram.py`).
- **Range:** 1 M, 3 M, 10 M, 30 M, 117.9 M training tokens (2.07 decades); order 6 only to 30 M (out of memory at 15 GB).

| Order | Bits/token at 1 M -> 117.9 M | Stated slope | Recomputed slope per decade (rms residual) | Slopes between neighbouring sizes |
|---|---|---|---|---|
| 2 | 9.05 -> 7.53 | - | -0.74 (0.11) | -1.11, -0.91, -0.61, -0.39 |
| 3 | 8.86 -> 6.66 | - | -1.06 (0.08) | -1.31, -1.19, -0.99, -0.81 |
| 4 | 8.83 -> 6.39 | - | -1.18 (0.05) | -1.33, -1.26, -1.13, -1.03 |
| 5 | 8.82 -> 6.25 | -1.24 (M13: 8.82 -> 6.25 over 2.07 decades) | -1.24 (0.03) | -1.35, -1.29, -1.19, -1.14 |
| 6 | 8.81 -> 6.92 (at 30 M) | - | -1.29 (0.02), 4 points | -1.35, -1.30, -1.20 |

- **Kind:** changes with scale, logarithmically: each further bit per token costs about 6.4x more in-domain text
  at order 5. M13 says "no sign of saturation at 1e8 tokens"; the recomputed neighbour slopes show that the order-5
  slope nevertheless declines by about 15% across the range (1.35 -> 1.14 bits per decade), and low orders flatten
  much faster. M13's own caveat ("it usually flattens") is therefore visible inside the measured range.
- **Cost side:** index 46 bytes per training token at full size (5.5 GB); the recomputed bytes per token fall from
  82 at 1 M tokens to 46 at 117.9 M. About 10 random reads per query.
- **Extrapolation in M13 [not a measurement]:** matching SmolLM2-135M's 0.98 bits/byte by counts alone would need
  about 1.4 more decades (about 3e9 tokens, a ~150 GB index) if the slope held.
- **Uncertainty / alternatives:** one corpus, one tokenizer; the slope belongs to in-domain text. M20.10: the
  order-5 figure is 1.38 bits/byte (M13 says 1.37). The audit reproduced all 25 cells.
- **Same law on the 8k BPE (M18 d, S4):** -0.946 (order 4) and -1.010 (order 5) bits per decade over 3.4 M - 107.8 M tokens.

## S2. Lossless speculation: tokens per weight pass against store size (M15, M19)

- **What:** tokens certified per weight pass (the lossless speed ratio if extra verified positions were free) with
  drafts from a store of the model's own answers plus the running context, k = 16, greedy, Dolly prompts.
- **Source:** `results/exp03b_replay_SmolLM2-135M-Instruct.json`, `results/exp03b_replay_SmolLM2-360M-Instruct.json`
  (`scaling`, `scaling_fit`; `experiments/03b_replay.py`).

| Model | Store range | Points | Stated fit | Recomputed fit (rms residual) | Other sources: slope per decade |
|---|---|---|---|---|---|
| SmolLM2-135M | 3,292 - 931,245 tokens (2.45 decades) | 25 (sizes x 3 shuffles) | 1.05 + 0.161 log10(N) | 1.051 + 0.161 log10(N) (0.020) | own answers alone 0.131; human answers 0.065 |
| SmolLM2-360M | 1,519 - 492,004 tokens (2.51 decades) | 25 | 1.03 + 0.150 log10(N) | 1.030 + 0.150 log10(N) (0.014) | own answers alone 0.116; human answers 0.065 |

- **Alternative functional form (stated):** a power law for the accepted length of the own-answer store, L ~ N^0.22
  (360M: N^0.25); recomputed exponents 0.221 and 0.248 with rms residuals of 0.014 and 0.033 in log10 L. The data
  do not separate the two forms over 2.5 decades; M15 gives both extrapolations.
- **Kind:** grows with store size, but logarithmically. At full store 2.06 tokens per pass (135M; about 2.01 after
  the duplicate-prompt correction of M20.7, an estimate) and 1.90 (360M). **Extrapolations [not measurements]:** a
  10x lossless ratio needs an accepted length of about 9: never under the logarithmic law (49 more decades), about
  5e11 self-generated tokens under the power law. In practice a constant factor of about 2 on open-ended chat answers.
- **Against model size (2 points):** at a matched store of about 465 k tokens the 135M model gives 1.98 and the
  360M model 1.90 tokens per pass; the larger model is slightly less predictable from suffix memory. Not a trend:
  two models of one family.
- **Against workload (not a scaling law, but the largest effect measured):** information extraction 3.70, closed QA
  3.24, summarisation 2.43; open QA 1.69, creative writing 1.73 (135M).
- **Wall-clock does not follow the token count on a CPU:** 1.02x (135M) and 0.88x (360M) at k = 16; the marginal
  cost of a verified position is 0.04-0.14 of a pass and rises with model size (0.10-0.13 on the 360M). The GPU
  value is unmeasured.
- **Status:** stands; M20.7 (7 duplicated prompts of 300; 6 for the 360M), M20.10 (the smallest store is 3,292
  tokens; M15 says 3.6 k).

## S3. Speed advantage of the short-list head against core size (M18 c)

- **What:** how much faster the two-level model decodes than the same model computing the full vocabulary tail at
  every token, as the core widens. Same container, same split, same budget (worker w2, runs A and D).
- **Source:** `results/exp05b_cpu_inference_w2_esc64_d128L2_ctrl.json`, `results/exp05b_cpu_inference_w2_esc64_d256L2.json`,
  `results/worker_w2_notes.md`; full-softmax model at d = 256: `results/exp05_cpu_inference_w3_d256L2_dense.json`.

| Core | Core parameters | Exact greedy / always-tail | Head-only / always-tail | Tok/s exact, head-only (cloud CPU, 1 thread) |
|---|---|---|---|---|
| d = 128, 2 layers | 0.40 M | 1.65x | 3.85x | 5,539 / 12,931 |
| d = 256, 2 layers | 1.58 M | 1.22x | 1.84x | 1,896 / 2,859 |

- **Related figures:** a post-hoc 64-candidate shortlist on a full-softmax model is worth 3.28x at d = 128 (worker
  w1, same container, 60 M-token model) and 2.22x at d = 256 (worker w3: 1,292 -> 2,870 tok/s); w3 gives the
  analytic cap at d = 256 as 2.33x (the vocabulary product is 57% of the arithmetic). The "3.4x at d = 128" of
  M16 / D12 is a contended run and is not a like-for-like ratio (M20.3).
- **Kind:** changes with scale, against the method. The output product costs V x d, the core about 12 L d^2
  multiply-adds, so the most any output-layer change can gain is 1 + V / (12 L d). Derived values of that expression
  for V = 8,192 [arithmetic, not measurements; only the two cores above were timed]: 3.67 (d = 128, L = 2),
  2.33 (d = 256, L = 2), 1.67 (d = 512), 1.33 (d = 1,024).
- **What does not change with core size:** how often exact greedy needs the tail (40.6% vs 40.3% of teacher-forced
  positions; it depends on m and on index size).
- **Uncertainty:** two widths, one depth, one seed, cloud timings with 10-25% run-to-run drift (within-run ratios
  are tighter). The relation is what makes bottleneck BN1 a bottleneck; N2, N9 and C5 are attempts to remove its
  assumption (a dense core that runs once per token).

## S4. Index size: the two-level model against raw counts (M18 d)

- **What:** test bits/token as the n-gram index grows, with the core (d = 128, 2 layers, m = 64), the gradient data
  (20 M tokens from the last 20% of the corpus) and the seed fixed.
- **Source:** `results/w4_index_scaling.json`, `results/w4_count_baselines.json`, `results/worker_w4_notes.md`.
- **Range:** 3.37 M, 6.74 M, 13.5 M, 26.9 M, 53.9 M, 107.8 M index tokens (1.5 decades), one seed each; seed noise at
  the largest size 0.004 bit (two seeds).

| Model | Bits/token at 3.4 M -> 107.8 M | Slope per decade, all 6 points (rms residual) | Upper decade only, 4 points |
|---|---|---|---|
| Two-level, m = 64 | 6.151 -> 5.477 | -0.444 (0.015) | -0.488 (0.007) |
| Kneser-Ney order 4 | 7.165 -> 5.723 | -0.946 (0.023) | -0.898 (0.005) |
| Kneser-Ney order 5 | 7.150 -> 5.606 | -1.010 (0.017) | -0.992 (0.008) |

- **Kind:** changes with scale, logarithmically, at about half the rate of raw counts; the two-level curve bends
  (neighbour slopes steepen from about -0.38 to -0.55), so the slope at the large end is somewhat steeper than the
  whole-range fit. The curves converge: the fitted lines cross at 1.7e8-2.0e8 tokens for order 5 and 2.8e8-4.1e8
  for order 4 [EXTRAPOLATION 0.2-0.6 decade past the data, worker_w4_notes.md; M18(d) quotes "near 3e8"].
- **Extrapolation [not a measurement]:** 3.9 bits/token (the level of SmolLM2-135M on this text) by index growth
  alone would take 4.3e11 tokens (all points) or 1.9e11 (upper decade), i.e. 3.2-3.6 decades beyond 1.5 decades of data.
- **Companion relations in the same sweep (recomputed):** true token inside the 64 candidates 66.5% -> 76.5%, +6.6
  points per decade (rms 0.1 point); positions where exact greedy needs the tail 56.5% -> 37.9%, -0.123 per decade;
  index bytes per token 25.2 -> 13.8.
- **For pretrained models (M14):** recall of SmolLM2-135M's argmax inside 64 successors 76.5% (1 M index tokens),
  81.9% (10 M), 83.7% (30 M), 86.6% (126 M): about +4.8 points per decade. M20.10: this series mixes 19,996- and
  49,996-position runs.
- **Alternative explanation of the flat slope (worker w4, not isolated):** coverage, not smoothing; the m = 128 run
  that tests it was pending (graph node V-M128).
- **Uncertainty:** one core size, an under-trained core (0.74 pass over the gradient data), one corpus, WikiText
  overlap caveat (M20.5).

## S5. Core size at a fixed training budget (M18 e, M18 c)

- **What:** test bits/token of the two-level model against the size of its core; same 80% index, m = 64, 20 M tokens.
- **Source:** `results/exp04g_esc64_prior_L0.json`, `..._d64L1.json`, `..._L1.json`, `results/exp04g_esc64_prior.json`, `..._L4.json`.

| Core | Core parameters | Bits/token | Top-1 | Change from the row above |
|---|---|---|---|---|
| none (embeddings only) | 256 | 6.056 | 31.5% | - |
| d = 64, 1 layer | 49,856 | 5.603 | 33.6% | -0.453 |
| d = 128, 1 layer | 198,016 | 5.508 | 34.1% | -0.096 (4.0x the parameters) |
| d = 128, 2 layers | 395,776 | 5.477 | 34.2% | -0.031 (2.0x) |
| d = 128, 4 layers | 791,296 | 5.485 | 34.3% | +0.008 (2.0x) |

- **Fit:** not a line. Recomputed over the four models with a core: -0.106 bit per decade of core parameters (rms
  0.018, 1.2 decades), with neighbour slopes -0.16, -0.10, +0.03: the curve flattens to zero within the range.
- **Second data point on width, at a larger budget (M18 c, worker w2, 30 M tokens, 50% index, same container):**
  d = 128 5.489, d = 256 5.384: 4x the core for -0.105 bit, at 2.9x (exact) and 4.5x (head-only) lower speed.
- **Kind:** saturating at these budgets (0.74 of a pass over the gradient data at 20 M tokens, 0.45 of a pass in the
  30 M-token runs); validation curves were still
  falling, so this is a statement about 20-30 M training tokens, not about core size in general (anomaly AN6;
  workers p1 and p4 run longer budgets).
- **Speed side (M18 h, random-weight timings of the faster engine, one cloud thread):** 39 microseconds per token
  head-only at d = 128, 2 layers; 16 at d = 128, 1 layer; 6.2 at d = 64, 1 layer. Per-token time follows the core's
  multiply-adds; M21 concludes that the 20-microsecond budget is met only by cores of about 0.2 M parameters or less.

## S6. Training tokens (workers w1 and w7)

- **What:** how the same models improve with more gradient tokens.
- **Source (WikiText-103, d = 128, 2 layers):** `results/exp04e_d128L2_dense.json` and `results/exp04e_w1_d128L2_dense_60M.json`
  (full softmax); `results/exp04g_esc64_prior.json` and `results/exp04g_w1_esc64_d128L2_60M_idx80.json` (two-level,
  80% index); `results/worker_w1_notes.md`.

| Model | 20 M tokens | 60 M tokens | Change for 3x the tokens | Per decade (two points) |
|---|---|---|---|---|
| Full softmax | 6.460 | 5.898 | -0.562 | -1.18 |
| Two-level, 80% index | 5.477 | 5.258 | -0.218 | -0.46 |
| Full softmax + whole-corpus Kneser-Ney 5 (second half of test) | 5.49 | 5.27 | -0.21 | - |
| Gap, two-level better than full softmax | 0.98 | 0.64 (0.56 with the 50% index) | - | - |

- **Kind:** unknown. Two points per model give a slope and no residual; w1: "extrapolating beyond 60 M from two
  points would be a guess". What the two points do show: the plain network gains 2.5x faster than the two-level
  model, so the head's advantage narrows with training, and the 60 M-token two-level model re-used its 26.9 M
  gradient tokens about 2.2 times. The in-training validation curves (three points each between 20 M and 60 M
  tokens, a subset of validation under a decaying learning rate; recomputed slopes -0.54 to -0.59 bit per decade
  for the two-level runs and -1.23 for the full softmax) agree in direction and are a trend, not a law.
- **Core contribution over the count tier on the same index:** 0.13-0.25 bit at 20 M tokens, 0.35-0.57 bit at 60 M.
- **TinyStories (worker w7) - SUPERSEDED, contaminated evaluation set (M20.1):** 0.735 -> 0.701 bits/byte from
  20 M to 40 M tokens at d = 128, against 0.709 for d = 256 at 20 M ("doubling the training budget beat quadrupling
  the core"). Kept for the record only; worker p0 re-measures on clean data and worker p1 extends to 80 M and 240 M tokens.

## S7. Dense cost against model size on the target laptop (M3, M4, M21) [PROVEN from measured constants]

- **Source:** `results/hardware_calibration.json` (M0), MATHEMATICAL_RESULTS.md M3, M4, M21.
- **Relation:** a dense pass costs 2N FLOP per token, so the gap to the GPU arithmetic budget at 50,000 tok/s
  (35.7 MFLOP) is N / 1.78e7: 135 M parameters 7.6x over; 360 M 20x; 1 B 56x; 7 B 390x; 100 B 5,600x; 1 T 56,000x;
  100 T 5.6e6 x. At 10,000 tok/s the limits are 9e7 parameters (GPU) and 1.35e6 (one CPU thread).
- **Storage side:** a memory of S bytes on SSD allows about 26.6 kB per token at 50,000 tok/s, i.e. 2.7e-8 of 1 TB,
  2.7e-10 of 100 TB; no dependent SSD read fits inside a token.
- **Kind:** linear in model size; a bound that no batching or speculation changes, not a property of any method.

## S8. The "about 8x" on small models (directive sections XII and XIV)

- **What was reported (M18 i, worker w7):** the tiny two-level model at 0.735 bits/byte against 0.783 for the
  published TinyStories-1M model, decoding 7.6-8.5x faster in the same compiled engine (9.9-10.2x for the 40 M-token
  model, one timing run) with 7.3x fewer multiply-adds per byte.
- **Constant factor or scaling law?** As far as the evidence goes, a constant factor, and not one produced by the
  method: the published model's core costs exactly what ours does (393,216 multiply-adds per token) and the whole
  7.3x is its 50,257 x 64 output product against an 8,192-token vocabulary. Against a 1M-style core with an
  8,192-token output the analytic gap is 1.8x, at unknown quality (M20.2). Within w7's own table the ratio already
  fell as the core grew: 1.9-2.2x for the d = 256 model against the same 1M model.
- **Quality side:** the evaluation set was contaminated (31.8% of its stories verbatim in the train file; the
  reviewer's proxy puts the effect at 0.06-0.11 bits/byte against a claimed margin of 0.048), so "better than the
  published 1M model" is unverified (M20.1).
- **Status:** WITHDRAWN. Independent re-measurement in progress: clean data (worker p0), equal-vocabulary dense
  baselines (worker p4), sample quality (worker q9). Source of the withdrawn figures: `results/exp06_summary.json`,
  `results/worker_w7_notes.md`.

## Measured and found NOT to scale

| Quantity | Against | Values | Source |
|---|---|---|---|
| Weight redundancy beyond quantisation | model size (135 M vs 362 M parameters) | 4-bit entropy 3.26 vs 3.34 bits; 88% of rank for 99% of energy in both | M12, `results/exp02_weight_redundancy_*.json` |
| Tail frequency of exact greedy decoding | core size (0.40 M vs 1.58 M parameters) | 40.6% vs 40.3% | M18(c), `results/worker_w2_notes.md` |
| Shortlist recall of a pretrained model's argmax | model size (135M vs 360M) | 86.6% vs 85.7% at m = 64 | M14 |
| Gain of own-answer over human-answer stores | model size | 2.0x vs 1.8x in slope | M15, M19 |

## Not measured at all

Context length (every tiny model uses 128 tokens); sequential depth or tokens per call on a GPU; any model above
362 M parameters; anything on the target laptop except the hardware constants; energy. The running experiments
that will add scaling data: p1 (training tokens to 240 M), p3 (index size to 400 M tokens on TinyStories), p4 and
p8 (core size at equal vocabulary), n1 (staleness K = 1..32), n6 (fraction of the index kept in RAM), p9 (tokens
per pass against the number of tree nodes).
