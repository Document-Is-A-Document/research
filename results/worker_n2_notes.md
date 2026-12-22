# Worker n2 — activation-addressed sparse-stream core (IDEAS_ROUND3 N2)

Branch `main-io9rgj-n2`. **Every timing in this file: cloud CPU child container (4 vCPU Xeon 2.1 GHz with AVX-512, 15 GB, no GPU), not target hardware.** All TinyStories numbers are on the **CLEAN** data (setup printed `TinyStories CLEAN data identical to the reference`; train stream 386,421,480 tokens; evaluation set 1,888 stories, 1,500,161 bytes, 359,055 tokens). Nothing was measured on the contaminated files.

## State at stop (22 Dec 2026, 10:38 UTC)

The task was stopped before completion on a wrap-up message from the coordinating session (received 10:31 UTC; deadline of the task was 08:00 UTC on 23 Dec). Nothing is running. Everything below is measured; nothing is estimated.

**Finished and checked**

- Code: sparse-stream model with exact sparse kernels and gradients (`implementations/sparse_stream_lm.py`), compiled decoding engine with float32 or int8 rows (`implementations/sparse_stream_infer.py`), exact fast training loss for the dense two-level model (`implementations/dense_fast_loss.py`), training/evaluation harness for every arm (`experiments/n2_train.py`), restart-safe job queue, timing script. `tests/test_sparse_stream.py` has 100 tests (exact top-k, multiply-add budget, kernels and gradients against a dense PyTorch reference, causality, probabilities sum to 1, engine reads bit-identical to PyTorch, engine exact greedy tokens = PyTorch for all three output layers with float32 rows, and with int8 rows against the PyTorch model holding the same quantised weights). **Whole suite at stop (10:39 UTC): 194 passed** (94 existing + 100 new).
- Pilots at 3.2e6 tokens on the dev slice (table below) and the stage-1 recipe chosen from them.
- **Stage 1, sparse d=1024 k=16, complete (4e7 tokens, 4,882 steps): 0.7617 bits/byte on all 1,888 clean stories, 0.7838 on the strict subset**; 3.1973 bits/token, dev slice 3.0928 bits/token, top-1 49.62%, exact greedy needs the tail at 11.06% of positions; 14,849 s of training on 2 threads. Dead units: the read feeding the second attention uses 24.9% of its 1,024 units.

**Partial (files are labelled `PARTIAL` in their first field; mid-schedule evaluations, not final numbers)**

- Stage 1, sparse d=512 k=32 (`results/n2_s1_d512k32.json`): stopped at step 4,789 of 4,882 (98% of the schedule), about 5 minutes of training and one evaluation short of its final number. Evaluations at 1e7 / 2e7 / 3e7 tokens: 0.8165 / 0.7641 / 0.7335 bits/byte (strict subset 0.8393 / 0.7859 / 0.7546).
- Stage 1, dense d=128 L=2 reference (`results/n2_dense_d128_40M.json`): stopped between steps 3,000 and 3,250 of 4,882 (the training log reached step 3,000; last saved state: step 2,870). One evaluation, at 2e7 tokens: 0.7638 bits/byte (strict subset 0.7850).
- Decoding time: only the preliminary measurement on pilot checkpoints of the d=1024 arm (dense 46.5 µs per new token; sparse 150.3 µs with float32 rows, 99.7 µs with int8 rows; cloud CPU child container, not target hardware). On a stage-1 checkpoint of the final design only the correctness checks were run (engine = PyTorch exact greedy on 3 prompts; exact = always-tail on every token); the timings of those two dry runs were taken under load and are invalid (`results/n2_decode_timing_dryrun*.json`, labelled).

**Not run**

- The stage-1 gate decision (needs the dense reference's final number at 4e7 tokens) and therefore the falsifier verdict at the prescribed budget.
- The final timing session on the stage-1 models (the d=512 arm was never timed), the int8-row quality evaluation, stage 2 (2e8 tokens: nothing was started), dense d=256 L=2, the information pilots (strict variant, d=256 k=64, dense at lr 6e-3).

**Where the evidence stands.** At the one point where both have a full evaluation (2e7 tokens, mid-schedule), the better sparse arm (d=512, k=32) is level with the dense reference at equal multiply-adds (+0.0003 bits/byte, strict subset +0.0009) and the d=1024 k=16 arm is 0.036 behind; so at the only common evaluation point the falsifier's condition (sparse not at least 0.02 bits/byte better) holds; the verdict at 4e7 tokens was not reached. The compiled sparse path is 2.1× (int8 rows) to 3.2× (float32 rows) slower than the dense engine in the preliminary measurement.

**Resuming.** The saved states are in `data/ckpt/` on this container's disk only (not in git: 6–194 MB each), so they exist only as long as this container does. While it does, `nohup .venv/bin/python experiments/n2_queue.py experiments/n2_queue_stage1.txt > logs/n2_queue_stage1.log 2>&1 &` finishes exactly the two unfinished stage-1 runs (d=512 arm: about 10 minutes; dense reference: about 50 minutes on 2 threads), after which `bash experiments/n2_timing_session.sh stage1 dense_d128_40M s1_d512k32 s1_d1024k16` is the timing session and `experiments/n2_queue_stage2.txt` is stage 2. On a fresh container the runs start from zero (measured here on 2 threads each: 14,849 s for the complete d=1024 run; 16,424 s for the d=512 run up to step 4,789; the dense reference at 1.4–1.6 s per step). The two durations above for finishing the runs are plans, not measurements.

## Design as built (decisions where the idea was vague)

Idea N2: a wide residual stream (d = 512–1024) that is exactly k-sparse (k = 16–32), so that every matrix product is a sum of k weight rows addressed by the active units, at the multiply-add cost of a dense d = 128 core.

Code: `implementations/sparse_stream_lm.py` (model, batch kernels, autograd), `implementations/sparse_stream_infer.py` (compiled single-stream decoding), `experiments/n2_train.py` (one training/evaluation script for every arm), `tests/test_sparse_stream.py` (100 tests).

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

## Stage 1 (4e7 tokens) — STOPPED BEFORE COMPLETION (started 06:04 UTC; one arm complete, two runs unfinished)

Arms: sparse d=1024 k=16 (`s1_d1024k16`: kh=60, dff=4096; 25.7M core parameters, 43.8M in all) and sparse d=512 k=32 (`s1_d512k32`: kh=112, dff=2048; 6.6M core, 16.1M in all), both with the recipe of the pilots (relative-position bias ×16, hybrid output with a 128-unit final read, straight-through bands), 393,216 core multiply-adds per token and 8,320 head multiply-adds per token, exactly as the dense d=128 L=2 reference (0.40M core parameters, 1.46M in all). Same data, seed, optimiser, schedule (4,882 steps of 64×128 tokens, lr 3e-3, 500 warm-up steps, cosine). Each run on 2 threads.

All full evaluations that exist (evaluation set = 1,888 stories, strict subset = 1,686 stories without a near-duplicate opening in train; bits/byte with the convention of the reference table: story tokens 2.., all story bytes). Every row except the last is taken DURING training (learning rate not yet decayed) and is not a final number; `experiments/n2_tables.py curve s1_d1024k16 s1_d512k32 dense_d128_40M` prints them from the result files:

| Arm | tokens seen | bits/byte, all stories | strict subset | bits/token | dev bits/token | top-1 | exact greedy needs tail |
|---|---|---|---|---|---|---|---|
| sparse d=1024 k=16 | 10.0M | 0.8417 | 0.8649 | 3.5333 | 3.4421 | 46.57% | 11.1% |
| sparse d=512 k=32 | 10.0M | 0.8165 | 0.8393 | 3.4256 | 3.3275 | 47.47% | 10.9% |
| dense d=128 L=2 (reference) | 20.0M | 0.7638 | 0.7850 | 3.2048 | 3.1140 | 48.83% | 9.8% |
| sparse d=1024 k=16 | 20.0M | 0.7999 | 0.8224 | 3.3580 | 3.2631 | 48.13% | 11.1% |
| sparse d=512 k=32 | 20.0M | 0.7641 | 0.7859 | 3.2072 | 3.1072 | 49.35% | 11.1% |
| sparse d=1024 k=16 | 30.0M | 0.7734 | 0.7957 | 3.2461 | 3.1432 | 49.15% | 11.1% |
| sparse d=512 k=32 | 30.0M | 0.7335 | 0.7546 | 3.0789 | 2.9717 | 50.64% | 11.1% |
| **sparse d=1024 k=16, FINAL** | **40.0M** | **0.7617** | **0.7838** | 3.1973 | 3.0928 | 49.62% | 11.1% |
| sparse d=512 k=32, final | – | not reached (stopped at step 4,789 of 4,882) | | | | | |
| dense d=128 L=2, final | – | not reached (stopped between steps 3,000 and 3,250 of 4,882) | | | | | |

What these rows say, and what they do not:

- **At 2e7 tokens the d=512 k=32 arm is level with the dense reference** (+0.0003 bits/byte on all stories, +0.0009 on the strict subset, −0.007 bits/token on the dev slice) and the d=1024 k=16 arm is 0.036 bits/byte behind it. This is the only token count at which a sparse arm and the dense reference both have a full evaluation.
- Between the two sparse arms, at equal tokens: d=512 k=32 is better by 0.025 (1e7), 0.036 (2e7) and 0.040 (3e7) bits/byte; at 3e7 tokens it is already 0.028 below the d=1024 arm's final number.
- Smaller checks at equal steps for d=512 k=32 against dense (the same batches; windowed protocol on the first 40k tokens, which is not the full evaluation): at step 3,000 (2.46e7 tokens) evaluation tokens 2.7614 against 2.7688 bits/token, dev tokens 2.6559 against 2.6709; running average of the training loss (factor 0.98 per step) at steps 2,500 / 2,750 / 3,000: 3.3014 / 3.2911 / 3.2559 against 3.3189 / 3.3102 / 3.2780. So up to 2.46e7 tokens the d=512 arm is 0.007–0.022 bits/token ahead of dense on these partial measures (one seed).
- **The stage-1 gate (a sparse arm within 0.02 bits/byte of the dense reference at 4e7 tokens) was not decided:** the dense reference has no number at 4e7 tokens. The complete arm (d=1024 k=16: 0.7617) cannot be compared with a dense number at a different token count.

Dead units (units selected at least once on the 359k evaluation tokens, and exp(entropy) of the usage distribution; `experiments/n2_tables.py usage s1_d1024k16 s1_d512k32`):

- d=1024 k=16, final model: the read that feeds the second layer's attention uses **24.9%** of its 1,024 units (effective number 77), and the second-layer attention heads select 20–24% of the units (effective 56–77). Every other site is at 89.8–100% (first-layer reads 91.7% and 89.8%, effective 216 and 275; first-layer attention heads 90–92%; second-layer feed-forward read 90.9%, effective 297; hidden layers 95.4% and 97.0% of 4,096, effective 2,163 and 2,336; final read 100%, effective 762). The collapse grows with training: 38% of the units at that read at 2e7 tokens, 24.9% at the end; the 390-step pilots did not show it (89–97%).
- d=512 k=32, at 3e7 tokens (unfinished run): every site at 94–100% (effective 155–424 of 512; hidden layers 99.8% and 99.0% of 2,048, effective 1,391 and 1,575). No collapse.

## Decoding time

PRELIMINARY (pilot checkpoints, 20 prompts × 100 new tokens, best of 2, one thread, training jobs paused with SIGSTOP for the measurement; `results/n2_decode_timing_prelim.json`; cloud CPU, not target hardware; the final measurement on the stage-1 models was not run, see below):

| Model (393,216 core multiply-adds per token each) | exact greedy, µs per new token | core only, µs per position |
|---|---|---|
| dense d=128 L=2, `tiny_infer_fast` | 46.5 | 46.8 (reps differ by 10–20%) |
| sparse d=1024 k=16, float32 rows | 150.3 | 150.4 |
| sparse d=1024 k=16, int8 rows | 99.7 | 118.8 |

Primitive costs in the same session (ns): the three large row gathers of one block 11.1k + 10.7k + 10.8k (float32) or 8.3k + 6.8k + 7.5k (int8); a read (LayerNorm + top-16 of 1024) 1.6k; top-16 of a mixture 0.9k; top-60 of 4096 2.8k; mixing 58 cached reads 1.1k per head.

**The final timing session was not run** (`experiments/n2_timing_session.sh`: stage-1 models, dense and sparse interleaved, one thread, every training job paused, best of 3 and a repeat): the project was stopped while the last two stage-1 runs were training. What exists is the table above, with these limits: pilot checkpoints of the first design (direct output layer; top-k selection before the hinted version), the d=1024 k=16 arm only (the d=512 k=32 arm was never timed), best of 2 in one pass. Two dry runs of the timing script were made while training jobs were running; their timings are invalid and are labelled so in the files; their correctness checks are valid: on a stage-1 checkpoint of the d=1024 arm with the final design (hybrid output layer, saved during training) the float32-row engine reproduces PyTorch exact greedy decoding on the 3 prompts checked, and exact decoding (tail only when the escape can win) gives the same tokens as always computing the tail. The int8-row engine's greedy continuations of that checkpoint agree with the float32 ones at 47.6% of the positions and on none of the whole sequences (one changed token changes everything after it); the bits/byte of the model with int8 rows (`quant_eval=1`) was not measured.

## Falsifier, caveats, meaning

**Falsifier** (from the task): the idea fails if the sparse-stream model is "not at least 0.02 bits/byte better than dense d128 L2 at equal multiply-adds".

**Status: not decided at the prescribed budgets** (4e7 tokens: the dense reference is unfinished; 2e8 tokens: not started). **At the only point where both have a full evaluation (2e7 tokens, mid-schedule) the falsifier's condition holds:** the better sparse arm is level with dense (+0.0003 bits/byte; strict subset +0.0009), the other is 0.036 worse. The partial measures up to 2.46e7 tokens put the d=512 k=32 arm 0.007–0.022 bits/token ahead of dense, which at 4.2 bytes per token is 0.002–0.005 bits/byte (unit conversion), a tenth to a quarter of the 0.02 the idea needs.

**Fair-baseline comparison, as far as it was carried out.** Equal: vocabulary and tokenizer (8,192 BPE), the two-level head (64 candidates from the same 200M-token index, 0.851 GB), training tokens, batches and seed, optimiser and schedule, core multiply-adds (393,216 per token) and head multiply-adds (8,320 per token), evaluation code, evaluation on all clean stories and on the strict subset. Timing: same session and interleaved, but preliminary (see above). Not equal, and all of it against the sparse arms: parameters (16.1M and 43.8M against 1.46M), training time (3.4 s and 3.0 s per step against 1.4–1.6 s, 2 threads each), and the work the multiply-add convention does not count (top-k selection over d and 4d values, LayerNorm over d = 512 or 1,024 instead of 128).

**Caveats**

1. Stage 1 is incomplete and stage 2 was not run. Every sparse-against-dense quality statement rests on one full evaluation point (2e7 tokens, taken in the middle of the schedule with the learning rate still high) plus windowed and training-loss measures. One seed. Differences below about 0.02 bits/token are not resolved.
2. The recipe was chosen in 390-step pilots on the dev slice; the combination of hybrid output layer and straight-through bands was not piloted; the learning rate was checked for the sparse arm only (6e-3 was worse), not for the dense reference.
3. The arms differ in more than the stream: the sparse arms use a relative-position bias (the dense reference its absolute position embedding, unchanged from `06d`), a final read of 128 units (wider than k, matched to the dense head's multiply-adds) and a candidate matrix of V × d parameters.
4. Multiply-add parity is by the repository's convention. Uncounted work (selections, LayerNorm, attention scores, mixing) is larger in the sparse arms.
5. Timing: preliminary only (limits listed under "Decoding time"); cloud CPU child container, not target hardware.
6. int8 rows change the greedy output; their effect on bits/byte was not measured.
7. Dead units: the d=1024 k=16 arm ends with 24.9% of the units in use at one read; the straight-through bands did not prevent it and nothing else (re-initialisation, usage penalty) was tried.
8. Train-side slices (dev, gradient) are easier than the evaluation set for every arm (near-copies of indexed stories), so dev numbers are for comparing arms, not for reporting quality.
9. The dense reference was run in two parts (stopped at step 2,441 after its 2e7 evaluation, resumed at 10:15 UTC). A resumed run reproduces the interrupted one: the running training loss at step 2,500 is 3.318887288 in the first part and 3.318887297 after the resume.
10. The states needed to finish the two unfinished runs are on the container's disk only.

**What this means for the project goal** (best quality per unit of decoding time on a CPU). On the evidence collected, N2 does not help:

- Quality at equal multiply-adds: its best configuration matches the dense d=128 model in mid-training instead of beating it.
- Time at equal multiply-adds: the compiled sparse path is 2.1× (int8 rows) to 3.2× (float32 rows) slower per token in the preliminary measurement. Its multiply-adds are reads of k separate rows from matrices far larger than the cache (the three row gathers of one block cost about 11 µs each with float32 rows, while a whole dense token costs 46.5 µs), and selection adds to it. The multiply-add count is therefore not a time model for row-addressed computation; the time-matched dense competitor would be a wider dense model (d=256 L=2 was planned for this and not run).
- Size and training cost: 11× (d=512) to 30× (d=1024) the parameters of the dense model and 1.9–2.5× the training time per step.
- Direction inside the family: narrower and less sparse is better. d=512 k=32 beats d=1024 k=16 by 0.025–0.040 bits/byte at equal tokens, has no dead units and 2.7× fewer parameters. The dense model is the end of that direction, so nothing measured here supports "wider and sparser".
- Untested, and the one thing that could change this: whether the wide sparse model overtakes the dense one with more data (stage 2, 2e8 tokens) or at a larger multiply-add budget.

## Log

- 02:41 UTC setup started; 02:57 finished (15 min; index build 110 s, peak 8.86 GB). `results/exp06_index_200000000.json` was rewritten by the setup script with the clean index's size (850,906,632 bytes, 4.25 bytes per token; 1,759,532 / 12,844,709 / 38,573,411 successor entries); I restored the committed file (existing results are not to be changed) and record the clean values here.
- 03:23 UTC the container was rebooted (uptime 0): the dense reference run (at step ~1,250 of 4,882, started with `06d`, which cannot resume) and two pilots were lost. Since then every run goes through `experiments/n2_queue.py` (restart-safe; state saved every 10 minutes) and the dense reference is run with `n2_train.py arm=dense` (bit-identical to `06d`, resumable).
- 03:43 UTC dense reference started on 2 threads; stopped at 05:35 (state of step 2,441, saved at its 2e7-token evaluation) to give the 4 threads to the two sparse arms.
- 06:04 UTC stage 1 started: both sparse arms, 2 threads each (the d=512 arm was restarted at 06:04, 8 minutes in, to give both arms the same 128-unit final read).
- 10:15 UTC the d=1024 k=16 arm finished (0.7617 bits/byte, strict 0.7838); the dense reference resumed from step 2,441.
- 10:31 UTC wrap-up message from the coordinating session read. 10:34 the job queue and the dense reference were stopped; 10:38 the d=512 k=32 arm was stopped right after its periodic state save (step 4,789 of 4,882). The speculative start of stage 2 in the stage-1 queue file was disabled; stage 2 never ran.
- 10:39 UTC whole test suite: 194 passed.
