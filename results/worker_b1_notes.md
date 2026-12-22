# Worker b1 — a core made of table lookups instead of matrix products (IDEAS_ROUND3 N9 / graph node C2)

Branch `main-io9rgj-b1`. **STOPPED EARLY, TASK NOT COMPLETE** (see "State at stop").
All timings: **cloud CPU child container (4 vCPU Xeon 2.1 GHz with AVX-512, 2 MB L2 per core, 15 GB, no GPU), not target hardware**.
Setup line: `TinyStories CLEAN data identical to the reference`. One seed. Nothing was tuned on the evaluation set: the choices
made (estimator, which run to keep) used training-loss curves and a development slice of the train stream beyond the index and
gradient slices (`train[300,000,000 : 300,200,000]`).

## State at stop (2026-12-22, 10:32-10:38 UTC)

At 10:30 UTC a message from the parent session (the coordinator; I checked that the sender is this session's parent) asked every
worker to wrap up at once: start nothing new, stop running jobs, record the state, push, end. I did that. The deadline of the task
was 23:00 UTC; about 2 h 20 min of it were used. **The question of the task is NOT answered: no lookup model was trained to the
end, so the falsifier is NOT decided, and there is no timing of a trained lookup model.** What exists:

**Finished and checked**
- Code and tests (section 2): `implementations/lookup_lm.py`, `lookup_infer.py`, `b1_common.py`; `experiments/b1_train.py`,
  `b1_timing.py`, `b1_posthoc_diag.py`, `b1_eval_ckpt.py`, `b1_idle_speed.py`, `b1_table.py`; `tests/test_lookup_lm.py`.
  **`python -m pytest tests -q`: 290 passed** (247 existing + 43 new) at 10:34 UTC, with the final code. The new tests cover:
  sums to 1 over the vocabulary; causality; training forward = evaluation forward = deployed forward (sum of exported int8 /
  int16 / float32 table rows); the engine uses the same table rows as PyTorch and reproduces its hidden states and its exact greedy
  tokens (free-running and teacher-forced); with a dense core the engine emits the tokens of `tiny_infer_fast`; the cheaper
  training loss equals 06d's loss in value and gradient; the gradients of the straight-through estimator.
  NOT exercised on real results: `b1_table.py` (written, never run), the breakdown part of `b1_timing.py` on an idle machine.
- Prior-art reading (section 1, `results/b1_prior_art.md`).
- **Dense reference d=128, 2 layers, 4e7 gradient tokens, seed 0, clean data (`results/b1_dense_d128.json`): 0.723 bits/byte on all 1,888 clean evaluation stories, 0.744 on the strict subset (1,641 stories)** (first token of each story not charged; 3.054 / 3.140 bits/token; top-1 50.5% / 49.4%; true token among the 64 candidates 92.1% / 91.6%; exact greedy needs the tail on 9.9% / 10.6% of positions; development slice 2.715 bits/token; 395,776 core parameters; 6,797 s of training on one thread). For orientation: worker p0's reference for the same model at 2e7 tokens is 0.761 / 0.783; the step-0 training loss of this run equals p0's to all digits.
- Engine speed with RANDOM weights on the paused (idle) machine, one pinned thread, structure only (section 3;
  `results/b1_idle_speed_random_weights.txt`), and kernel micro-benchmarks.

**Partial (files labelled `PARTIAL`, in `results/b1_partial/` and `results/b1_pilots/`; training curves only, no final evaluation)**
- Dense d=256 reference: stopped at step 2,250 of 4,882 (18.4M tokens).
- Feed-forward block in lookup form, d=256, trained from scratch: C=32 pilots (soft and straight-through estimator) to step 500,
  C=64 with the soft estimator to step 500, C=64 with the straight-through estimator only to step < 250.
- One line of a post-hoc diagnosis on a PARTIALLY trained dense d=128 checkpoint (functional test of the script).

**Was running when the stop came:** dense d=256 (46% done), feed-forward lookup C=64 soft (10%), its straight-through twin (5%):
all three stopped. The dense d=128 run was in its final evaluation and was allowed its last two minutes.
**Never started:** the all-lookup model (it was queued for 10:38), the whole post-hoc route on the d=256 model (no-retraining
evaluations, fine-tuning), variants a/b/c, d=512, the second seeds, the one-session timing of trained models with the per-token
breakdown, the frontier table, the verdict.

**Numbers that exist (all from files in this branch; none is an evaluation of a lookup model)**

Training loss, bits/token (running average of the training batches; the batches are the same for every run because the seed
is the same). The learning-rate schedule matters this early: the warm-up is 488 steps on the 4e7-token schedule and 244 steps
on the 2e7-token schedule of the two C=32 pilots, so a run is comparable only with runs on ITS schedule.

| step (tokens) | 4e7 schedule: dense d=128 | dense d=256 | lookup FF d=256, C=64, soft | 2e7 schedule: dense d=128 (worker p0's run, `results/exp06_ts_clean_esc64_prior.json`: same model, seed and data, 06d loss, 3 threads) | lookup FF d=256, C=32, soft | C=32, straight-through |
|---|---|---|---|---|---|---|
| 250 (2.1M) | 4.148 | 4.086 | 4.154 | 4.094 | 4.117 | 4.160 |
| 500 (4.1M) | 3.851 | 3.779 | 3.855 | 3.788 | 3.844 | 3.853 |
| 2,000 (16.4M) | 3.409 | 3.312 | - | - | - | - |
| 4,881 (40M) | 3.178 | - | - | - | - | - |

Development slice, bits/token: dense d=128 2.936 at 16.4M tokens, 2.742 at 32.8M, 2.715 at 40M; dense d=256 2.830 at 16.4M
(0.106 better than d=128 at the same point).

**What the partial evidence suggests, and what it does not show**
- Quality: after 4M tokens the feed-forward-lookup models at d=256 are at or BEHIND the dense d=128 model of the same schedule,
  not near the dense d=256 model: C=64 (soft) 3.855 against 3.851 (d=128) and 3.779 (d=256) on the 4e7 schedule, i.e. 0.076
  bits/token (about 0.018 bits/byte at 4.2 bytes per token) behind d=256; C=32 3.844 (soft) / 3.853 (straight-through) against
  3.788 for the dense d=128 model on the 2e7 schedule, i.e. 0.056-0.065 behind even d=128. More codebooks appear to
  help (C=64 is level with its d=128 reference, C=32 is not), but the two settings ran on different schedules. The gap to d=256 is of the size of the falsifier threshold (0.02
  bits/byte) at 10% of the training; whether it closes or grows is unknown. This is a training-loss observation at step 500,
  on running averages, with one seed: NOT a result, and no evaluation of a lookup model exists.
- Estimator: soft (LUT-NN style) and straight-through were within 0.01 bits/token at step 500 on the same schedule; the soft one
  costs 4.1 s per step against 2.6 for the dense model at d=256 (4 jobs on 4 cores), which is why the remaining runs were being
  switched to straight-through when the stop came. Not settled.
- Speed (random weights, so the tail rate of a trained model is not in it; section 3): with only the feed-forward block in
  lookup form the engine was 1.9-2.05x faster per position than the dense d=256 engine, i.e. AT the 2x line of the falsifier,
  because the attention projections (a third of the dense multiply-adds, 2.1 MB of weights) stay dense; the tail would add the
  same time to both sides and lower the ratio. With all four products in lookup form the d=256 core ran at 0.54-0.83x the
  time of the dense d=128 engine at C=32 and 0.63-1.16x at C=64; the d=512 lookup core at 1.6-1.9x the dense d=128 time, so N9's
  "d=512 lookup at the cost of dense d=128" did not hold in this engine. Whether any of these models reaches the dense d=256
  quality is exactly what was not measured.

**To resume** (nothing outside git is needed except the setup): `bash experiments/setup_tinystories.sh`,
`.venv/bin/python implementations/b1_common.py prepare`, then the commands of section 4; checkpoints are not in git, so every
unfinished run starts again from step 0.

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

## 3. Engine speed with random weights (structure only), and kernels

`experiments/b1_idle_speed.py`, session 2 (09:41-09:45 UTC; the four training jobs paused with SIGSTOP, system busy CPUs 1.01;
one pinned thread; 40 windows of 128 clean evaluation tokens, teacher-forced, 7 interleaved rounds; int8 tables). Microseconds per
processed position with the tail never evaluated, median (best); "tail" = cost of one tail evaluation (always-tail minus never-tail).
Random weights: the core's speed does not depend on the values, the tail RATE of a trained model does and is not in these numbers.
The spread between median and best (up to 1.5x) is the shared host; a proper session needs more rounds and trained models.

| Core (2 layers) | us/position, median (best) | one tail evaluation, us | int8 tables | table bytes touched per token | dense core weights |
|---|---|---|---|---|---|
| dense d=128, `tiny_infer_fast` | 60.8 (40.2) | 155 | - | - | 1.57 MB |
| dense d=128 through the lookup engine | 63.6 (44.3) | 152 | - | - | 1.57 MB |
| dense d=256, `tiny_infer_fast` | 316.2 (287.7) | 155 | - | - | 6.29 MB |
| d=256, feed-forward lookup C=32 | 154.1 (149.6) | 202 | 1.31 MB | 82 KB | 2.10 MB |
| d=256, feed-forward lookup C=64 | 166.1 (141.1) | 192 | 2.62 MB | 164 KB | 2.10 MB |
| d=256, feed-forward lookup C=128, hidden 512 | 219.3 (204.9) | 230 | 8.39 MB | 524 KB | 2.10 MB |
| d=256, all four products C=32 | 49.6 (33.2) | 221 | 2.36 MB | 147 KB | 0 |
| d=256, all four products C=64 | 61.4 (46.6) | 227 | 4.72 MB | 295 KB | 0 |
| d=256, all four C=64, hidden 256 | 74.0 (67.5) | 232 | 6.29 MB | 393 KB | 0 |
| d=256, additive feed-forward table C=32 + attention C=32 | 33.1 (25.4) | 236 | 1.31 MB | 82 KB | 0 |
| d=256, additive C=64 + attention C=64 | 38.5 (32.7) | 225 | 2.62 MB | 164 KB | 0 |
| d=256, additive C=128 + attention C=64 | 45.3 (34.0) | 223 | 3.15 MB | 197 KB | 0 |
| d=256, additive C=128 + attention C=128 | 54.7 (38.8) | 228 | 5.24 MB | 328 KB | 0 |
| d=256, pair-indexed additive C=64 + attention C=64 | 39.3 (33.7) | 245 | 6.29 MB | 147 KB | 0 |
| d=512, all four products C=32 | 115.0 (74.6) | 368 | 4.72 MB | 295 KB | 0 |
| d=512, additive C=64 + attention C=64 | 101.9 (62.6) | 394 | 5.24 MB | 328 KB | 0 |

Readings (all structure-only): (1) feed-forward-only lookup is bounded near 2x by the dense attention projections; (2) the
all-lookup d=256 core is at or below the dense d=128 time for C <= 64 and 4.7-11x faster than the dense d=256 core per position
without the tail; (3) one tail evaluation costs more in a lookup model (190-245 us) than in the dense d=256 model (155-180):
the 2 MB int8 screen pushes the tables out of the 2 MB L2, so at a tail rate of 5-10% the tail would be 10-25 us per token and
a large part of a lookup model's time; (4) none of the tables fits the target laptop's 256 KB L2; they fit its L3.
Session 1 (first encoder, plain loops) is in the same file: the encoder was then the largest cost (all four C=32: 47.9 (43.8)).
Kernels, measured beside running jobs: row sums 0.023-0.028 ns per int8 table entry (0.57 us for 32 rows of 768), float32 tables
0.074, int16 0.069; encoder d_in=256, C=32: 1.56 us with plain loops, 0.31 us with the vector kernel; d_in=1024, C=32: 3.55 ->
1.12 us; d_in=256, C=64: 2.52 -> 0.58 us; d_in=256, C=128: 3.30 -> 0.50 us (same table rows in every test, ties to the lowest index).
Functional test of `b1_timing.py` under load (timings invalid, `results/b1_partial/`): engine decisions equal to PyTorch on 22,400 of
22,400 teacher-forced decisions for the dense d=128 checkpoint in both engines and for an UNTRAINED all-lookup model with int8
tables, 3 of 3 free continuations identical, 0 of 1,310,720 table rows different.
Post-hoc conversion without retraining was only run once, as a functional test, on a PARTIALLY trained dense d=128 checkpoint
(20,000 development tokens, C=16, i.e. 8 numbers per code): dense 3.215 bits/token; feed-forward only +0.53, attention projections
only +0.77, everything +1.00, layer 0 only +0.94, layer 1 only +0.15; calibrating the quantisers one after the other did not help
(+0.52 / +1.27). It agrees with the literature (the first layer is the fragile one) but is not a result on a finished model.

## 4. Commands (as run; every run with `threads=1`, four jobs side by side)

```
bash experiments/setup_tinystories.sh                                # 17 min; "TinyStories CLEAN data identical to the reference"
.venv/bin/python implementations/b1_common.py prepare                # index as shared memory maps
M="machine=cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware"
.venv/bin/python experiments/b1_train.py dense_d128 d=128 L=2 tokens=4e7 seed=0 threads=1 snap=2e7,3e7 "$M"       # finished: 6,797 s of training
.venv/bin/python experiments/b1_train.py dense_d256 d=256 L=2 tokens=4e7 seed=0 threads=1 snap=2e7,3e7 "$M"       # stopped at step 2,250
.venv/bin/python experiments/b1_train.py ff_c64 d=256 L=2 tokens=4e7 seed=0 threads=1 lut=ff C=64 est=soft snap=1e7,2e7,3e7 "$M"      # stopped at step 500
.venv/bin/python experiments/b1_train.py ff_c64_ste d=256 L=2 tokens=4e7 seed=0 threads=1 lut=ff C=64 est=ste snap=1e7,2e7,3e7 "$M"   # stopped before step 250
# planned next, never started:
.venv/bin/python experiments/b1_train.py ffatt_c64_ste d=256 L=2 tokens=4e7 seed=0 threads=1 lut=ff+att C=64 est=ste snap=1e7,2e7,3e7 "$M"
.venv/bin/python experiments/b1_posthoc_diag.py dense_d256 Cs=16,32,64
.venv/bin/python experiments/b1_train.py posthoc_ff_c64 d=256 L=2 tokens=4e7 lut=ff C=64 est=ste init=data/ckpt/b1_dense_d256_tok30000000.pt start_tokens=3e7 kmeans=1 threads=1 "$M"
.venv/bin/python experiments/b1_eval_ckpt.py NAME bits=8            # quality exactly as the engine computes it (int8 tables)
.venv/bin/python experiments/b1_timing.py "<machine>" models=dense_d128,dense_d256,ff_c64_ste,ffatt_c64_ste rounds=11
.venv/bin/python experiments/b1_table.py
```
Training speed (this container, 1 thread per job, 4 jobs): dense d=128 5,900 tokens/s, dense d=256 2,750, feed-forward lookup
C=64 with the soft estimator 1,990.

## 5. Failures and things that looked suspicious

- **Time lost to training throughput.** The loss of 06d costs 3.9 s per step at d=256 on one thread; `fast_logp` (same value and
  gradient) 2.6 s; the first quantiser code used einsums over positions x codebooks (many tiny products), then copies of
  [N, C, K] tensors; the soft estimator still costs 1.5 s per step on top of the dense model at C=64. Three restarts of lookup
  runs came from this (all labelled in `results/b1_pilots/`).
- **Dead codes.** With either estimator 1-40% of the prototypes were unused at step 250 (worst: the hidden-layer quantiser of
  layer 1); moving unused prototypes onto recent inputs every 100 steps brought this to ~0 by step 500.
- **Numerical near-ties in the encoder.** A code can flip between PyTorch and the engine when two prototypes are almost equally
  near; in a random test model this happened once in ~2,000 codes with raw scores and never after subtracting the codebook mean
  from the prototypes. On a trained model the rate is unmeasured (the timing script counts it).
- **The engine through its dense path is 5-10% slower than `tiny_infer_fast`** for the same work (63.6 against 60.8 us median);
  not investigated. It only handicaps the feed-forward-only lookup model.
- **`results/exp06_index_200000000.json`** was rewritten by `setup_tinystories.sh` with the clean index's numbers (850,906,632
  bytes; the committed file holds the old contaminated-data index); I restored the committed file and changed nothing.
- The run-to-run noise of the engine timing was large (median up to 1.5x the best within 7 rounds on the paused machine).
- Estimator pilots were compared on the training loss at steps 250 and 500 only: far too early to rank them.

## Status log (UTC, 2026-12-22)

- 08:13 setup started; 08:30 done (247 tests passed; clean data identical to the reference; index 0.851 GB, 122 s, peak 8.9 GB).
- 08:31 dense d=128 and d=256 reference runs started with the unchanged loss of 06d; restarted 08:39 with the cheaper evaluation
  of the same loss (`fast_logp`).
- 08:45-09:21 estimator pilots (feed-forward block in lookup form, d=256, C=32, 2e7 schedule), stopped at step 500
  (`results/b1_pilots/`): training loss at step 250 / 500: soft 4.117 / 3.844, straight-through 4.160 / 3.853 (the dense
  runs of this container are on the 4e7 schedule and not comparable with these; see the table in "State at stop").
- 09:26-09:45 exploratory engine timing with random weights on the paused machine (`results/b1_idle_speed_random_weights.txt`).
- 09:22 / 09:57 feed-forward lookup runs on the 4e7 schedule (C=64, soft); the soft estimator costs 4.1 s per step against 2.4
  for the dense model (its [C, N, K] tensors), so at 10:17 the second lane was switched to a straight-through twin
  (`ff_c64_ste`) and the high-rate run (C=128 / 512) was dropped for now.
- 10:18 all-lookup run (`ffatt_c64_ste`) queued behind the dense d=128 run.
- 10:30 message from the parent session: wrap up now. 10:32 queue cancelled, the three unfinished runs stopped; 10:34 full test
  suite 290 passed; dense d=128 finished its evaluation; partial files labelled; everything pushed.
