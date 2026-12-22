# Worker n1 — lagged heavy lane (IDEAS_ROUND3 N1)

Branch `main-io9rgj-n1`. Every timing in this file: **cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware.** All data: CLEAN TinyStories (de-duplicated by `06a0`). STATUS: **in progress** (this file is updated after every finished step).

## Setup (done 02:41–03:12 UTC, 2026-12-22)

- `bash experiments/setup_tinystories.sh` printed: **"TinyStories CLEAN data identical to the reference"** (1,799,248 train stories, 386,421,480 tokens of the 8k BPE; 1,888 evaluation stories, 1,500,161 bytes). 94 existing tests passed.
- The setup overwrote `results/exp06_index_200000000.json` with this container's numbers; I restored the committed file (`git checkout`).
- `experiments/06h_tinystories_gpt2tok.py` (GPT-2 tokens, compact ids): run unchanged on the clean data; its output is saved as `results/n1_gpt2tok_clean.json` and the committed `results/exp06h_tinystories_gpt2tok.json` was left as it was. Clean stream: **391,122,153 train tokens, 29,364 compact ids, evaluation stream 364,018 tokens (1,888 stories), 7 evaluation tokens unknown to the compact vocabulary.** These numbers are identical to the file the parent later put on `main-io9rgj`. Sanity checks I ran: 20 of 20 sampled evaluation stories decode from the compact ids back to the exact story text; the first train story decodes to the start of the clean train file; nothing had to be fixed in the script.
- Successor index over the first 2e8 compact tokens (`escape_lm.build_index`, unchanged): 0.833 GB, 111 s, peak 8.8 GB (`results/n1_index_gpt2c_200000000.json`).

## Design as built (decisions, and why)

**Data split.** Index = `train[:200,000,000]` (compact tokens). Gradient slice = the whole stories from the first story start after the index: positions [200,000,397, 220,000,301), **19,999,904 tokens, 91,451 stories** (the same slice for every run, sampled as random 128-token windows; 40M gradient tokens = 2 passes). Validation slice = the next 1,479 stories (399,828 tokens), used for progress curves; the evaluation set is scored once at the end of a run. Nothing is tuned on the evaluation set.

**Heavy lane.** Published `roneneldan/TinyStories-28M` (GPT-Neo d=512, 8 layers), frozen. Each story is fed on its own from its first token with no leading token (worker w7's convention, under which the published models' bits/byte are defined). The state is the output of the final layer norm = the input of the output projection, stored as float16, one row per stream position. My own batched forward (`implementations/heavy_lane.py`, scaled-dot-product attention; 1.8× faster than the transformers module) agrees with transformers to 7e-5 (values of standard deviation 2.2). The same pass also stores the residual stream after blocks 4 and 6 at the positions that can be a lag source for K = 8, 16, 32 (for a follow-up question, see below).

**Verification of the stored states.** TinyStories-28M on the clean evaluation set, story tokens 2.. charged: **0.4591 bits/byte on all 1,888 stories, 0.4743 on the strict subset (1,641 stories without the near-duplicate flag)**, top-1 65.0%. Recomputed from the stored float16 states through the model's own output projection: identical to 4e-8 bits/byte (`results/n1_teacher_28M_eval.json`). Worker p0's clean table has no 28M row yet (03:30 UTC); w7's number on the contaminated set was 0.461.

**Lag schedule (`n1_common.lag_sources`).** The fast lane reads token x_t and predicts x_p, p = t+1. Blocks of K tokens are counted from the start of each story (the separator that ends a story belongs to it): q = p − story_start, j = q div K.
- **S (synchronous):** the state at the last token of block j−1; staleness p − src = 1..K. K = 1 is "the heavy state of the previous token", the upper reference.
- **P (pipelined):** the state at the last token of block j−2; staleness K+1..2K.
- The first block of a story (S) or the first two (P) have no heavy state. Why per-story blocks: the heavy model treats stories independently, a state from the previous story is useless, and generation of a document from its first token cannot have a heavy state before a block has been emitted. This cold start is part of the cost of the design and is included in rho; with stories of 192 tokens on average it is large for big K (share of scored tokens without any heavy state: S8 3.7%, P8 7.9%, S32 16.2%, P32 33.0%). rho on the tokens that do have a state is reported separately.

**Fast lane.** `escape_lm.Head` unchanged (d=128, L=2, m=64, count prior, context 128) with `input_t = emb(x_t) + pos_t + [W((g − mu)/sigma) + b]·has_state + stale_emb[staleness]` (`implementations/lagged_lm.py`). mu, sigma: fixed per-dimension statistics of the heavy state (a constant affine map). `stale_emb`: one learned vector per staleness value, row 0 = "no heavy state" (my addition: the model cannot otherwise know how old the state is; it costs one vector add per token). All positions of a block get the same projected vector, computed once per block; the per-token arithmetic of the fast lane is that of the plain two-level model. Without a heavy state the class is exactly `escape_lm.Head` (tested: same parameters, same initialisation for the same seed, identical outputs).

**Scale of the projected state (a failure found in a pilot and fixed before the sweep).** With the obvious parametrisation (u = W g, W initialised so that u has the size of a token embedding) one Adam step of size lr on each of the 512 weights of a row moves u by lr·√512: after 500 steps the projected state had rms 0.98 against 0.155 for the token embeddings, it drowned the tokens, and the pipelined K=8 pilot was *worse than the fast lane alone* (training loss 3.829 bits against 3.821 for `fast_s0` at the same step). Worker p5 recorded the same failure for its trunk (injected vector 50× the embeddings, trunk ignored). Fix: u = W g/√512 with W ~ N(0, 0.02²), so that u moves at the rate of a token embedding (`param=scaled`, the default; `param=plain` is the old form). Same pilot with the fix: training loss 3.750 at step 500, validation (first 40k tokens) 3.435 against 3.556, projected rms 0.045. Pilot = pipelined K=8, first 3.5M tokens of the gradient slice, the first 600 steps of the real schedule; decided on training and validation-slice loss only (`results/n1_pilot_param_P8_{plain,scaled}.json`).

**Training.** As `06d`: AdamW lr 3e-3, betas (0.9, 0.98), weight decay 0.01, 500 warm-up steps, cosine to 5%, batch 64 × 128, **40M gradient tokens (4,882 steps), one thread per run**. The loss is computed by `LaggedHead.logp_sparse`: the same numbers as `Head.logp`, but the 29,364 × 128 vocabulary product is evaluated only at the ~8% of positions whose target is outside the short list (tested equal in values and gradients). This made the 15-run plan fit one container: 1.5 s per step on one contended thread, about 2 h per run.

**Scoring.** As `06d` (windows of 128, stride 64, second half scored; every token after the leading separator scored once), on all evaluation stories and on the strict subset. Primary convention: bits of story tokens 2.. / UTF-8 bytes of the stories (the convention of the published-model numbers). `rho(K) = (b_fast − b_K)/(b_fast − b_teacher)`.

## Leak check at step 0 (M17)

Run `fast_s0`, before any update, all three scored the same way on the first 40k targets: gradient slice 4.997 bits/token, validation slice 5.009, evaluation set 4.903. Close; no sign of the index containing gradient data.

## Results so far (07:45 UTC; tables regenerated from the result files by `experiments/n1_report.py` into `results/n1_tables_main.md`)

Bits per byte, story tokens 2.. charged, clean evaluation set; "strict" = the 1,641 stories without the near-duplicate flag. rho = (b_fast − b_K)/(b_fast − b_teacher), 95% interval from a paired bootstrap over evaluation stories.

| Model | staleness | bits/byte all | strict | rho all | rho strict |
|---|---|---|---|---|---|
| TinyStories-28M itself (heavy lane, teacher) | - | 0.4591 | 0.4743 | 1 | 1 |
| Fast lane alone, seed 0 / seed 1 | - | 0.7323 / 0.7330 | 0.7531 / 0.7537 | 0 | 0 |
| S, K=1 (heavy state of the previous token; upper reference) | 1 | 0.5225 | 0.5409 | 0.768 [0.760, 0.776] | 0.761 [0.754, 0.769] |
| S, K=8 | 1-8 | 0.7089 | 0.7291 | 0.086 [0.082, 0.090] | 0.086 [0.082, 0.090] |
| P, K=8 | 9-16 | 0.7293 | 0.7499 | 0.011 [0.008, 0.015] | 0.012 [0.008, 0.015] |

**The falsifier of the section (rho(8) < 0.2) is triggered for the design as specified, in both families: 0.086 (synchronous) and 0.011 (pipelined).** Seed noise of the fast lane alone is 0.0006 bits/byte, 0.2% of the gap.

Inside the S, K=8 model, by staleness (same tokens for the three models): rho = 0.411, 0.150, 0.094, 0.050, 0.025, 0.005, −0.015, −0.039 for staleness 1..8. P, K=8: 0.012..0.017 for staleness 9-12, about 0 for 15-16. The advantage of the heavy model is gone after about four tokens.

Remaining runs (K = 1, 2, 4, 16, 32 in both families, second seed, a no-heavy-information control, and the robustness variants at K = 8: lagged attention memory, output-side projection, intermediate-layer state, fixed-staleness measurement) are in the queue; this section is replaced when they finish.

## Commands so far

```
bash experiments/setup_tinystories.sh                                  # 15 min
.venv/bin/python experiments/06h_tinystories_gpt2tok.py                # 256 s (output kept as results/n1_gpt2tok_clean.json)
# index over the first 2e8 compact tokens: n1_common.cached_index(2e8, 29364)   111 s
.venv/bin/python experiments/n1_teacher_states.py 28M eval threads=3              # 348 s; trunk alone 4,127 tok/s
.venv/bin/python experiments/n1_teacher_states.py 28M grad threads=3 taps=4,6     # 20M positions, about 100 min
.venv/bin/python experiments/n1_teacher_states.py 28M val  threads=3 taps=4,6
.venv/bin/python experiments/n1_train.py fast_s0 fam=none tokens=4e7 n_grad=2e7 seed=0 threads=1
nohup .venv/bin/python experiments/n1_queue.py experiments/n1_jobs_main.txt parallel=4 > logs/n1_queue.log 2>&1 &
```

## New files

`implementations/n1_common.py`, `heavy_lane.py`, `lagged_lm.py`, `lagged_infer.py`; `experiments/n1_teacher_states.py`, `n1_train.py`, `n1_queue.py`, `n1_jobs_main.txt`, `n1_decode_timing.py`, `n1_rho.py`, `n1_estimate.py`; `tests/test_lagged.py` (44 tests: lag schedule against brute force, causality of the whole two-lane pipeline and "nothing newer than the scheduled state reaches the fast lane", probabilities sum to 1, sparse loss == `Head.logp`, own GPT-Neo forward == transformers incl. local attention and block-incremental passes, compiled two-lane decoder == PyTorch greedy for S and P, K = 1, 3, 8). No existing file was changed; nothing under `research/` was touched.
