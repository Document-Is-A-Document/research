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
4. **Relative-position bias in the attention scores** (H×T learned scalars per layer, n adds per head) and a zero-initialised absolute position embedding: a k-sparse read has no spare capacity to carry position codes. The dense reference keeps its absolute position embedding (it is the unchanged model of `experiments/06d`).
5. **Output layer read directly from the final sparse read** (`head=direct`, V-column matrix with d rows, untied from the input embedding, escape unit as one more column). A low-rank alternative exists (`head=lowrank`) but is not supported by the decoding engine.
6. **Training signal.** Default: exact gradients of the forward function (only selected units get gradient, as with ReLU). Two aids that leave the trained model's forward function unchanged: annealing of every k from `anneal`·k down to k over the first 30% of the steps, and **straight-through bands** (`st_read`, `st_out`): the units ranked just below the selected ones are not used in the forward pass but receive the gradient they would receive if passed. A full straight-through estimator (gradient to all d units) would cost a dense d×d backward product per matrix (64× the sparse cost at d = 1024) and was not run.
7. **Equal everything else:** same data split, same two-level head (64 candidates from the 200M-token index, count prior), same optimiser (AdamW 3e-3, β = (0.9, 0.98), weight decay 0.01, 500 warm-up steps, cosine to 5%), batch 64 × 128, same seed, same evaluation code for every arm. `n2_train.py arm=dense` reproduces `06d_tinystories_escape.py` bit for bit (checked on a 146-step run: identical training loss 4.312256118228327 and evaluation 0.9857482839168057 bits/byte).

## Data split and leak check (M17)

index = train[0 : 2e8) (counts only); gradient = train[2e8 : 2e8 + n_grad) (n_grad = 6e7 for the 4e7-token runs); dev = train[380,000,000 : 380,400,000) (held out, the only data used to choose between variants); evaluation set = the fixed 1,888 clean validation stories, reported on all stories and on the strict subset (stories whose first 120 normalised characters do not occur in train).

(pending: step-0 losses)

## Pilots (3.2e6 tokens, dev slice only)

(pending)

## Stage 1 (4e7 tokens)

(pending)

## Decoding time

(pending)

## Falsifier, caveats, meaning

(pending)

## Log

- 02:41 UTC setup started; 02:57 finished (15 min; index build 110 s, peak 8.86 GB). `results/exp06_index_200000000.json` was rewritten by the setup script with the clean index's size (850,906,632 bytes, 4.25 bytes per token; 1,759,532 / 12,844,709 / 38,573,411 successor entries); I restored the committed file (existing results are not to be changed) and record the clean values here.
- 03:23 UTC the container was rebooted (uptime 0): the dense reference run (at step ~1,250 of 4,882, started with `06d`, which cannot resume) and two pilots were lost. Since then every run goes through `experiments/n2_queue.py` (restart-safe; state saved every 10 minutes) and the dense reference is run with `n2_train.py arm=dense` (bit-identical to `06d`, resumable).
