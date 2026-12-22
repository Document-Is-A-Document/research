# Worker b1 — a core made of table lookups instead of matrix products (IDEAS_ROUND3 N9 / graph node C2)

Branch `main-io9rgj-b1`. **IN PROGRESS (status log at the end)** — sections marked PENDING are filled as runs finish.
All timings: **cloud CPU child container (4 vCPU Xeon 2.1 GHz with AVX-512, 2 MB L2 per core, 15 GB, no GPU), not target hardware**.
Setup line: `TinyStories CLEAN data identical to the reference`. One seed per model unless stated. Nothing was tuned on the
evaluation set: every choice (estimator, which run to continue) was made on training-loss curves and on a development slice of
the train stream that lies beyond the index and gradient slices (`train[300,000,000 : 300,200,000]`).

## 1. Prior art, read (details and quotes: `results/b1_prior_art.md`)

A sub-agent of this session fetched the papers from arxiv.org and read the bodies (PDF text); I spot-checked its key quotes
against the extracted text (MemoryFormer, LookupFFN, LUT-NN, McCarter & Dronen, MADDNESS: all found verbatim). Semantic Scholar
answered HTTP 429 to every request, so discovery beyond the given list rests on 44 arxiv.org searches (weak recall).

| Work | What is in lookup form | Trained how | Autoregressive LM? | Reported loss vs dense | Speed evidence |
|---|---|---|---|---|---|
| MADDNESS (2106.10860) | one product (last layer), activation-side PQ, K=16, 4-comparison tree encoder, int8 tables | no gradient training | no | "virtually the same" for one classifier layer | measured, 1 thread, batch mode, one layer: up to ~100x vs Eigen |
| LUT-NN (2302.03213) | all convolutions but the first; BERT: the last 6 of 12 layers | k-means init, hard forward / soft backward with a LEARNED temperature (beats annealing 94.4 vs 91.55%) | no | CIFAR-10 -0.9, ImageNet -2.4, GLUE mean 78.5 vs 80.4; converting the first two BERT layers "80% accuracy loss" | measured vs ONNX Runtime / TVM: 1.3-4.2x CNNs; BERT 5.6-6.8x (scope unclear); "centroid search takes the most computation" |
| LookupFFN (2403.07221, ICML 2023) | the feed-forward block = ONE weighted sum of rows of free tables, sign-hash encoder | from scratch | no (RoBERTa masked LM) | log-perplexity 1.74 / 1.81 / 1.88 / 1.94 at 2048 / 1024 / 512 / 256 hash bits vs 1.78 dense (d=512) | FLOPs; one latency: 2.51x vs PyTorch on 32 cores at 32,768 tokens per call, but slower than their own TF+XLA dense baseline (160 vs 123 ms); hashing is 2/3 of the time |
| PECAN (2208.13571) | all layers of CNNs, PQ with L1 distance | from scratch, argmax forward / softmax backward | no | -1 to -4.7 points on CIFAR-10 | operation counts only |
| Look-ups are not (yet) all you need (2207.05808) | all 4 layers of a 30-wide MNIST perceptron, MADDNESS encoder, post hoc with table optimisation and layer-wise fine-tuning | no end-to-end training | no | 96.8% -> 36-85% at 1-16 codebooks; break-even with dense at 2-3 codebooks | not timed. Why it fails (their words): error compounds, the first layers are the most fragile, the non-differentiable hash "appears to be an accuracy bottleneck", conversion "may actually destroy information" that later layers cannot recover |
| Deep Lookup Network (2509.13662) | each scalar product is a 2-D table lookup (not PQ; operation count of the dense net) | STE | no | about level on CNNs | mostly calculated cycles; measured 0.83-0.88x on a phone |
| T-MAC (2407.00088) | WEIGHT-side lookups for 1-4-bit weights, exact | none (existing quantised LLMs) | yes, but not activation-side | identical outputs; the lossy byte-averaging sum costs perplexity 5.96 -> 6.38 | measured vs llama.cpp: 1.1-6.7x end to end |
| Product-key memory (1907.05242), Memory Layers at Scale (2412.09764) | the feed-forward block of 1-3 layers replaced by / augmented with a key-value memory (top-k of product keys) | from scratch | yes | lookups ADD capacity (12 layers + memory beats 24 layers; QA accuracy up); replacing more layers "degrades performance" | GPU words/s (2019); none on CPU |
| NoMAD-Attention (2403.01273), found by search | attention scores only, PQ of cached keys, untrained | none | yes | perplexity 5.80 -> 5.99 at 4 code bits per value, 7.76 at 2, 34.4 at 1 | measured: kernel 8.3x on one thread at 16k context |
| **MemoryFormer (2411.12992, NeurIPS 2024), found by search: the closest work** | Q, K, V and both feed-forward layers of a decoder-only LM = sums of rows of free 256-row tables indexed by the SIGN BITS of chunks of 8 values (1 code bit per input value); only the output head stays dense | from scratch | **yes** | zero-shot accuracy means 0.404 / 0.423 / 0.458 vs 0.375 / 0.389 / 0.435 dense (Pythia-70M/160M/410M sizes); **no perplexity against the dense model** | **FLOP counts only, no wall-clock**; float tables of 16.8 MB per projection at d=512 |

**Already known:** the kernel (K=16, int8 tables) and that it is fast for ONE layer in batch mode; post-hoc conversion without
end-to-end training breaks after one or two layers and the early layers are the fragile ones; end-to-end training with a hard
forward recovers classifiers to within 1-5 points; for transformers, parity of a lookup feed-forward block needs 2-4 code bits per
input value (LookupFFN), and a decoder-only LM with Q, K, V and feed-forward as table sums trains (MemoryFormer) but was never
compared with its dense twin by likelihood or by time; measured CPU gains are far below operation counts and the encoder, not the
row sums, is the main cost; int8 tables are harmless, byte-averaging sums are not.
**Not found in anything read, i.e. what this measurement adds:** (a) likelihood (bits/byte) of a lookup-core autoregressive LM
against the dense model of the same width at equal training tokens; (b) single-thread microseconds per token of such a core in a
compiled engine, one token per call, against the project's fastest dense engine in the same session; (c) the comparison with a
NARROWER dense model at equal measured time (the frontier); (d) prototype (PQ) codes with int8 tables at 0.25-2 code bits per value;
(e) per-product tolerance (feed-forward input, hidden layer, Q/K/V, O) in a causal LM. No novelty is claimed for the mechanism.

## 2. Design as built

**Layer (`implementations/lookup_lm.py`).** A product `y = W x + b` is replaced by product quantisation of its input: `x` is cut into
C sub-vectors of `s = d_in / C` numbers, sub-vector c is replaced by the index `k_c` (4 bits) of its nearest of K = 16 prototypes,
and `y = b + sum_c T[c, k_c]` with `T[c, k] = W[:, block c] P[c, k]` ("prototype x weight"; variant b: T is a free learned array).
`PQ` holds the prototypes; the forward value is always the hard assignment (training = evaluation = deployment, tested).
Estimators (the gradient through the assignment):
- `soft` (LUT-NN's): gradient of the soft assignment `softmax(beta * score)` with a learned inverse temperature (initialised from
  the mean gap between the two nearest prototypes); the chosen prototypes also get the exact gradient.
- `ste` (VQ-VAE's): identity for the input, exact gradient for the chosen prototypes, plus a k-means pull on the prototypes
  (weight 0.25) and a commitment term on the inputs (0.0625), implemented as one autograd function.
- Prototypes are initialised by k-means on the layer's own first batch; prototypes used less than 0.1/16 of the time are moved onto
  recent inputs every 100 steps during the first 30% of training (without this 10-40% of the codes were dead at step 250).
`LookupBlock` = the project's transformer block with any of its four products (QKV, O, f1, f2) in lookup form (QKV shares one
encoding; a dense checkpoint loads into it); `AddTable` = the whole feed-forward block as ONE sum of rows of free tables (variant b),
optionally indexed by pairs of codes (variant a) or trained with int8 fake quantisation and a learned per-output scale (variant c).
`deploy(model, bits)` switches the PyTorch model to "sum of exported table rows" with int8 / int16 / float32 tables, one scale per
output: this is what the engine computes, and what the `int8` quality numbers below are measured with.

**Engine (`implementations/lookup_infer.py`, numba, one thread).** Per product in lookup form: encoding, then C row sums (8 rows
per pass, int8 rows accumulated in int16: exact), then `d_out` multiply-adds for the scale. LayerNorm, GELU, attention over the
KV cache, the short-list head, the tail and its int8 screen are the functions of `tiny_infer_fast.py`, imported unchanged; with no
product in lookup form the engine emits the same tokens as `tiny_infer_fast` (tested). The encoder is the one place where plain
numba loops were not enough: LLVM leaves a 16-iteration loop scalar (its interleaved vector body needs 32 iterations), which cost
45-55 ns per codebook. `_enc_block` is therefore written as LLVM vector IR through a numba intrinsic: one 16-wide fused multiply-add
per input number (four independent partial sums), a pairwise maximum and the lowest set bit of the equality mask: 4-10 ns per
codebook for sub-vectors of 2-8 numbers, 35 ns for 32 (measured beside running jobs). Scores are computed against prototypes minus
their codebook mean (same argmax), which removed almost all numerical near-ties between PyTorch and the engine.

**Training (`experiments/b1_train.py`).** The loop of 06d (same model construction, random streams, optimiser, schedule), with the
loss evaluated by `b1_common.fast_logp`: the same value and gradient (tested to 1e-6; the step-0 loss of the dense d=128 run is
5.198570494494772 bits/token, identical to all digits to worker p0's reference run), but the full-vocabulary product is taken
only at the ~8% of positions whose target is outside the short list: 2.6 instead of 3.9 s per step at d=256. Index = clean
train[:200M], gradient windows from train[200M:260M], evaluation = the clean evaluation stream (all / strict).
**Protocol.** Every run uses the SAME 4e7-token cosine schedule and the same batch stream (seed 0); snapshots at 1e7, 2e7 and 3e7
tokens are evaluated, so runs that could not be finished are compared at equal gradient tokens and equal schedule position
(a snapshot is not a finished model; section 4 says how well snapshot gaps predicted final gaps).

PENDING: results sections 3-8 (dense references, post-hoc route, native route, engine timing and breakdown, frontier, falsifier
verdict, commands, failures).

## Status log (UTC, 2026-12-22)

- 08:13 setup started; 08:30 done (247 tests passed; clean data identical to the reference; index 0.851 GB, 122 s, peak 8.9 GB).
- 08:31 dense d=128 and d=256 reference runs started with the unchanged loss of 06d; restarted 08:39 with the cheaper evaluation
  of the same loss (`fast_logp`).
- 08:45-09:21 estimator pilots (feed-forward block in lookup form, d=256, C=32, 2e7 schedule), stopped at step 500
  (`results/b1_pilots/`): training loss at step 250 / 500: soft 4.117 / 3.844, straight-through 4.160 / 3.853, dense d=256
  4.086 / 3.779, dense d=128 4.148 / 3.851 bits/token.
- 09:26-09:45 exploratory engine timing with random weights on the paused machine (`results/b1_idle_speed_random_weights.txt`).
- 09:22 / 09:57 feed-forward lookup runs on the 4e7 schedule (C=64, soft); the soft estimator costs 4.1 s per step against 2.4
  for the dense model (its [C, N, K] tensors), so at 10:17 the second lane was switched to a straight-through twin
  (`ff_c64_ste`) and the high-rate run (C=128 / 512) was dropped for now.
- 10:18 all-lookup run (`ffatt_c64_ste`) queued behind the dense d=128 run.
