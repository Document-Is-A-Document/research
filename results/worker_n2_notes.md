# Worker n2 — activation-addressed sparse-stream core (IDEAS_ROUND3 N2)

Branch `main-io9rgj-n2`. **Every timing in this file: cloud CPU child container (4 vCPU Xeon 2.1 GHz with AVX-512, 15 GB, no GPU), not target hardware.** All TinyStories numbers are on the **CLEAN** data (setup printed `TinyStories CLEAN data identical to the reference`; train stream 386,421,480 tokens; evaluation set 1,888 stories, 1,500,161 bytes, 359,055 tokens). Nothing was measured on the contaminated files.

STATUS: work in progress — this file is updated after every finished step. Sections marked (pending) have no numbers yet.

## Design as built (decisions where the idea was vague)

Idea N2: a wide residual stream (d = 512–1024) that is exactly k-sparse (k = 16–32), so that every matrix product is a sum of k weight rows addressed by the active units, at the multiply-add cost of a dense d = 128 core.

Code: `implementations/sparse_stream_lm.py` (model, batch kernels, autograd), `implementations/sparse_stream_infer.py` (compiled single-stream decoding), `experiments/n2_train.py` (one training/evaluation script for every arm), `tests/test_sparse_stream.py` (43 tests).

One block (stream width d; "read" = LayerNorm → top-k by value → ReLU, giving k (unit, value) pairs):

| Step | Operation | Multiply-adds |
|---|---|---|
| read 1 | x = read(r) | – (selection over d) |
| queries, keys | k rows of 2·da floats (da = 128, 4 heads of 32) | 2·da·k |
| attention | weights from q·key + a learned relative-position bias; each head's value is the mixture of the cached sparse reads x(τ); top-ka of the mixture per head | – (n·32 per head for scores, n·k scattered adds per head) |
| attention output | H·ka rows of d floats (one d×d matrix per head) | H·ka·d |
| read 2 | x2 = read(r) | – |
| feed-forward in | k rows of dff = 4d floats, then top-kh of the dff hidden units, ReLU | k·dff |
| feed-forward out | kh rows of d floats | kh·d |

With ka = k and kh = 4k − ⌈2·da·k/d⌉ a block costs exactly 12·k·d: **d = 1024, k = 16 (kh = 60) and d = 512, k = 32 (kh = 112) both cost 196,608 multiply-adds per block, 393,216 per token for 2 blocks, the same as the dense d = 128, 2-layer core (12·128² per block).** Output layer: the final read's k rows of the V-column output matrix, read only at the 64 candidates of the two-level head (64·k scalar reads) plus one escape unit; the remaining vocabulary costs k rows of V floats, and only when the escape can win.

Decisions, and why:

1. **Accumulator variant (default) and strict variant.** The idea says "top-k after every sublayer". Read literally the stream itself is truncated to k entries after each write (`strict=1`, implemented and piloted). The default keeps the d-wide stream as a dense accumulator that no matrix product ever reads densely: every consumer sees only its k largest normalised entries. Both variants have the property the idea and the task ask for (every matrix product is a sum of k weight rows); the accumulator costs d additions per write and nothing in multiply-adds, and it keeps the residual path intact for optimisation. Which one goes to stage 1 is decided on the dev slice (below).
2. **Attention width decoupled from stream width.** With d-wide queries/keys/values the attention over the cache would cost 2·n·d per layer (n cached positions), which the repository's multiply-add convention does not count: at d = 1024 that hidden cost would exceed the whole counted budget. Here queries and keys are 128-wide (the same as the dense reference, so the uncounted score cost is the same n·128), and the values are the cached sparse reads themselves, so mixing them costs n·k scattered adds per head instead of n·d.
3. **Values = cached reads, one d×d output matrix per head.** No value projection; the budget goes into H·ka output rows.
4. **Relative-position bias in the attention scores** (H×T learned scalars per layer, n adds per head; stored ×16, see the pilots) and a zero-initialised absolute position embedding: a k-sparse read has no spare capacity to carry position codes. The dense reference keeps its absolute position embedding (it is the unchanged model of `experiments/06d`).
5. **Output layer (final design, `head=hybrid`, chosen in the pilots).** The final read has its own width kf (it feeds nothing but the output layer). The 64 candidates of the two-level head are scored from a candidate matrix with one row per vocabulary entry, read only at the kf active units (64·kf scalar products), the escape unit from one more vector (kf products); with kf = 128 that is (64 + 1)·128 = 8,320 multiply-adds per token, exactly the dense head's (64 + 1)·128. The rest of the vocabulary is scored only when the escape can win: kf rows of 128 floats give a dense 128-vector (LayerNorm), followed by the V × 128 product of the dense model (int8-screened as in `tiny_infer_fast`). Earlier designs, kept in the code: `head=direct` (one V-long output row per unit, k rows summed) and `head=lowrank` (the dense head on the 128-vector).
6. **Training signal.** Default: exact gradients of the forward function (only selected units get gradient, as with ReLU). Two aids that leave the trained model's forward function unchanged: annealing of every k from `anneal`·k down to k over the first 30% of the steps, and **straight-through bands** (`st_read`, `st_out`): the units ranked just below the selected ones are not used in the forward pass but receive the gradient they would receive if passed. A full straight-through estimator (gradient to all d units) would cost a dense d×d backward product per matrix (64× the sparse cost at d = 1024) and was not run.
7. **Equal everything else:** same data split, same two-level head (64 candidates from the 200M-token index, count prior), same optimiser (AdamW 3e-3, β = (0.9, 0.98), weight decay 0.01, 500 warm-up steps, cosine to 5%), batch 64 × 128, same seed, same evaluation code for every arm. `n2_train.py arm=dense` reproduces `06d_tinystories_escape.py` bit for bit (checked on a 146-step run: identical training loss 4.312256118228327 and evaluation 0.9857482839168057 bits/byte).

## Data split and leak check (M17)

index = train[0 : 2e8) (counts only); gradient = train[2e8 : 2e8 + n_grad) (n_grad = 6e7 for the 4e7-token runs); dev = train[380,000,000 : 380,400,000) (held out, the only data used to choose between variants); evaluation set = the fixed 1,888 clean validation stories, reported on all stories and on the strict subset (stories whose first 120 normalised characters do not occur in train).

Before any update, with the same windowed protocol on the first 40k tokens of each slice (bits/token): dense arm — gradient slice 4.831, evaluation set 4.740, dev slice 4.620; sparse d=1024 arm — gradient slice 4.690, dev slice 4.422 (pilots do not read the evaluation set). The gradient slice is not easier than held-out text (a leak of gradient positions into the index would make it easier; M17 saw 3.0 against 6.6): it is 0.09 bits/token harder than the evaluation tokens and 0.2–0.27 harder than the dev slice. The loss of the first training batch (random windows, which include positions with almost no context) is 5.199 (dense) and 5.060 (sparse).

Two things to know about these slices: (1) the dev slice (end of the train file) is easier than the evaluation set for every model (after 1.2e6 tokens of training the dense model scores 4.14 bits/token on the evaluation set and 3.66 on the first 60k dev tokens): the validation file was stripped of every story that occurs in train, the train file only of its own exact repeats, so train-side slices keep near-copies of indexed stories. The gradient slice has the same property, so the count features are somewhat more reliable in training than at evaluation, equally for every arm. (2) The first 40k tokens of the evaluation set are easier than the rest (w7 noted the same).

## Pilots (3.2e6 tokens, dev slice only): how the stage-1 recipe was chosen

Each pilot: 390 steps of 64 × 128 tokens, same seed and batches, scored on the 400k-token dev slice of the train stream (`pilot=1`: the evaluation set is not read). Differences below about 0.02 bits/token are not resolved (one seed; a top-k network is not smooth, so rounding-level changes move the trajectory). **Rule fixed before the runs:** a feature goes into stage 1 if it lowers the dev loss by at least 0.02 bits/token. All pilots at d = 1024, k = 16 unless stated; `experiments/n2_tables.py pilots` prints this table from the result files.

| Run (file `results/n2_<name>.json`) | dev bits/token | vs dense | decision |
|---|---|---|---|
| dense d=128 L=2, same budget (`p1_dense`) | 3.7403 | – | reference |
| **Round 1** | | | |
| sparse, first design (`p1_d1024k16`) | 3.9239 | +0.184 | |
| sparse d=512 k=32, first design (`p1_d512k32`) | 3.8671 | +0.127 | |
| + k annealed from 4k to k over the first 30% (`p1_d1024k16_an4`) | 3.9073 | +0.167 | −0.017: not taken (and fewer units ever active, not more) |
| + per-head gain/bias on the attention mixture, output bias (`p1_d1024k16_aff`) | 3.9228 | +0.182 | −0.001: not taken |
| **Round 2** (everything below has the relative-position bias × 16) | | | |
| relative-position bias × 16 (`p2_rb16`) | 3.8765 | +0.136 | −0.047: taken |
| + lr 6e-3 instead of 3e-3 (`p2_rb16_lr6`) | 3.9054 | +0.165 | +0.029 worse: lr stays 3e-3 |
| + straight-through bands, 4× on the reads, 2× on mixture and hidden layer (`p2_rb16_st`) | 3.8371 | +0.097 | −0.039: taken (1.3× the training time) |
| + final read of 64 units, direct output rows (`p2_rb16_kf64`) | 3.7958 | +0.055 | −0.081 |
| + final read of 64 units, hybrid output (`p2_rb16_hybrid_kf64`) | 3.7415 | +0.001 | −0.054 vs direct: hybrid taken |
| + final read of 128 units, hybrid output (`p2_rb16_hybrid_kf128`) | **3.7157** | **−0.025** | −0.026 vs 64 units: taken |

**Stage-1 recipe:** relative-position bias × 16, hybrid output layer reading 128 units of the final read, straight-through bands, lr 3e-3. The combination hybrid + straight-through was not piloted (no time); each was piloted separately on the same base.

What the three changes that mattered are, and what they cost at decoding time:

1. **Relative-position bias × 16** (`relb_scale=16`). A flaw of my first design, found at 04:48 UTC: the sparse arm's only positional signal is a learned bias per head and relative offset, initialised at 0, and Adam moves a scalar by about the learning rate per step. After the 390 pilot steps the largest bias of the round-1 model was 0.31 (measured), so its attention could not depend on position, while the dense reference has position embeddings in its stream. With the ×16 parameterisation the biases reach 4.1 in the same 390 steps (a "previous token" head, a "self" head, a "3–7 tokens back" head appear). No cost: the engine stores the product. Round-1 numbers are with the handicapped attention and are comparable only among themselves.
2. **A wider final read** (`kf`). The final read feeds nothing but the output layer, so its width is not part of the core: with k = 16 the whole output distribution had to be composed from 16 rows. With kf = 128 the head costs (64 + 1) · 128 = 8,320 scalar multiply-adds per token, exactly the dense head's (64 + 1) · 128.
3. **Hybrid output layer** (`head=hybrid`). The candidates are scored from a matrix with one row per vocabulary entry, read only at (candidate, active unit) entries (64 · kf scalar reads; in training too, so the training cost does not grow with V · kf); the escape from one more vector; the rest of the vocabulary, needed only when the escape can win, from a 128-wide projection of the final read (kf rows of 128 floats) followed by the same V × 128 product the dense model uses. The low-rank tail generalises much better than one V-long row per unit (−0.054 at equal kf).

Not taken into stage 1 and still to be run as information: the strict variant (stream truncated to k entries after every write), d = 256 k = 64, a low-rank output for the candidates too, and the dense reference at lr 6e-3 (fairness check of the learning rate).

Sublayer ablation of the pilot models (first 25.6k dev tokens with ≥ 64 tokens of context; increase in bits/token when a sublayer's write is zeroed):

| Model | bits/token | attention L1 | attention L2 | both attentions | FFN L1 | FFN L2 | all four |
|---|---|---|---|---|---|---|---|
| dense d=128 | 3.369 | +0.453 | +0.042 | +0.481 | +0.152 | +0.018 | +1.117 |
| sparse d=1024 k=16 | 3.554 | +0.292 | +0.110 | +0.282 | +0.040 | +0.013 | +0.533 |
| sparse d=512 k=32 | 3.494 | +0.315 | +0.058 | +0.304 | +0.026 | +0.010 | +0.528 |

Reading (at this very small budget): with every sublayer off the sparse models are *better* than the dense one (4.09 vs 4.49 bits/token: the wide embedding → output-row path is a good bigram model), but their sublayers add half of what the dense sublayers add, and the sparse feed-forward sublayers add almost nothing. Units active at more than half of the positions take 3 of the 16 slots of the later reads and 5–8 of the 16 slots of each second-layer attention head (the mixture of many positions' reads is dominated by frequent units).

## Stage 1 (4e7 tokens) — IN PROGRESS (started 06:04 UTC; sparse arms on 2 threads each)

Arms: sparse d=1024 k=16 (`s1_d1024k16`: kh=60, dff=4096; 25.7M core parameters, 43.8M in all) and sparse d=512 k=32 (`s1_d512k32`: kh=112, dff=2048; 6.6M core, 16.1M in all), both with the recipe of the pilots (relative-position bias ×16, hybrid output with a 128-unit final read, straight-through bands), 393,216 core multiply-adds per token and 8,320 head multiply-adds per token, exactly as the dense d=128 L=2 reference (0.40M core parameters, 1.46M in all). Same data, seed, optimiser, schedule (4,882 steps of 64×128 tokens, lr 3e-3, 500 warm-up steps, cosine).

Evaluations DURING training (mid-schedule, learning rate still high; not final numbers; evaluation set = 1,888 stories, strict subset = 1,686 stories without a near-duplicate opening in train; bits/byte with the convention of the reference table: story tokens 2.., all story bytes):

| Arm | tokens seen | bits/byte, all stories | strict subset | bits/token | dev bits/token | top-1 | exact greedy needs tail |
|---|---|---|---|---|---|---|---|
| sparse d=1024 k=16 | 10.0M | 0.8417 | 0.8649 | 3.5333 | 3.4421 | 46.57% | 11.1% |
| sparse d=512 k=32 | 10.0M | 0.8165 | 0.8393 | 3.4256 | 3.3275 | 47.47% | 10.9% |
| dense d=128 L=2 (reference) | 20.0M | 0.7638 | 0.7850 | 3.2048 | 3.1140 | 48.83% | 9.8% |
| sparse d=1024 k=16 | 20.0M | 0.7999 | 0.8224 | 3.3580 | 3.2631 | 48.13% | 11.1% |
| sparse d=512 k=32 | 20.0M | 0.7641 | 0.7859 | 3.2072 | 3.1072 | 49.35% | 11.1% |

At the half-way point the d=512 k=32 arm is level with the dense reference (+0.0003 bits/byte on all stories, +0.0009 on the strict subset, −0.007 bits/token on the dev slice) and the d=1024 k=16 arm is 0.036 bits/byte behind. Final numbers: pending.

Dead units, at the half-way evaluation (units selected at least once on the 359k evaluation tokens, and exp(entropy) of the usage distribution): in the d=1024 k=16 arm the read that feeds the second layer's attention uses only 38% of its 1,024 units (effective number 79), and the second-layer attention heads select only 25–35% of the units (effective 57–80); every other site of that arm is above 92% (effective 255–734 of 1,024; hidden layers 1,980–2,130 of 4,096). In the d=512 k=32 arm every site is above 96% (effective 156–427 of 512; hidden layers 1,275–1,478 of 2,048). The 390-step pilots did not show the collapse (89–97% at that read): it develops during longer training, in the arm with the fewer active units, despite the straight-through bands.

## Decoding time

PRELIMINARY (pilot checkpoints, 20 prompts × 100 new tokens, best of 2, one thread, training jobs paused with SIGSTOP for the measurement; `results/n2_decode_timing_prelim.json`; cloud CPU, not target hardware; the final measurement on the stage-1 models is pending):

| Model (393,216 core multiply-adds per token each) | exact greedy, µs per new token | core only, µs per position |
|---|---|---|
| dense d=128 L=2, `tiny_infer_fast` | 46.5 | 46.8 (reps differ by 10–20%) |
| sparse d=1024 k=16, float32 rows | 150.3 | 150.4 |
| sparse d=1024 k=16, int8 rows | 99.7 | 118.8 |

Primitive costs in the same session (ns): the three large row gathers of one block 11.1k + 10.7k + 10.8k (float32) or 8.3k + 6.8k + 7.5k (int8); a read (LayerNorm + top-16 of 1024) 1.6k; top-16 of a mixture 0.9k; top-60 of 4096 2.8k; mixing 58 cached reads 1.1k per head.

## Falsifier, caveats, meaning

(pending)

## Log

- 02:41 UTC setup started; 02:57 finished (15 min; index build 110 s, peak 8.86 GB). `results/exp06_index_200000000.json` was rewritten by the setup script with the clean index's size (850,906,632 bytes, 4.25 bytes per token; 1,759,532 / 12,844,709 / 38,573,411 successor entries); I restored the committed file (existing results are not to be changed) and record the clean values here.
- 03:23 UTC the container was rebooted (uptime 0): the dense reference run (at step ~1,250 of 4,882, started with `06d`, which cannot resume) and two pilots were lost. Since then every run goes through `experiments/n2_queue.py` (restart-safe; state saved every 10 minutes) and the dense reference is run with `n2_train.py arm=dense` (bit-identical to `06d`, resumable).
