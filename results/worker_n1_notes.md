# Worker n1 — lagged heavy lane (IDEAS_ROUND3 N1)

Branch `main-io9rgj-n1`. Every timing in this file: **cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware.** All data: CLEAN TinyStories (de-duplicated by `06a0`).

## State at stop (10:33 UTC, 2026-12-22)

Stopped on the coordinator's wrap-up request (message received 10:30 UTC, deadline of the task was 08:00 UTC on 2026-12-23). The task is **not complete**; what exists is listed here exactly.

**Finished and checked**
- Setup on clean data (identical to the reference), GPT-2-compact tokenisation, successor index over the first 2e8 tokens.
- Heavy states of TinyStories-28M for 19,999,904 gradient-slice positions, the validation slice and the evaluation set; they reproduce the model's bits/byte through its own output head to 4e-8.
- Published models on the clean evaluation set, scored in this container: 1M 0.7729, 3M 0.6172, 8M 0.5159, 28M 0.4591 bits/byte (strict subset 0.7892, 0.6330, 0.5312, 0.4743). The 1M and 3M numbers agree with worker p0's table (0.773, 0.617).
- Nine training runs, 40M gradient tokens each, fully evaluated (all 1,888 evaluation stories and the strict subset): fast lane alone seeds 0 and 1; synchronous K = 1, 2, 4, 8; pipelined K = 1, 2, 8. The result table below and `results/n1_tables_main.md` are generated from their result files.
- One decoding-timing session (5 models, 3 interleaved rounds) and the laptop estimate computed from it.
- Tests: the 70 tests of `tests/test_lagged.py` passed after the last change to the implementation files; the whole suite was run again at the stop: see the last line of this section.

**Partial (file name ends in `_PARTIAL.json`, with a `status` field; training curve only, never evaluated; do not use their numbers)**
- `P4_s0` (pipelined K=4) stopped after step 1,500 of 4,882; `S16_s0`, `P16_s0`, `P8mem_s0` (K=8 with lagged attention memory) stopped after step 500 of 4,882.

**Not started** (listed in `experiments/n1_jobs_main.txt`): K=32 in both families; the second seed of a lagged run (P8, S8); the control without heavy information; the robustness variants at K=8 (attention memory for S, intermediate-layer state, output-side projection, richer adapter, state dropout); the fixed-staleness runs (3, 4, 8); the d=256 fast lane. The code and tests for all of them exist; none was run beyond smoke tests.

**Missing against the task brief:** pipelined K=4, K=16 and K=32 in both families, the second seed for one lagged K (only the fast lane alone has two seeds), the repeat of the timing session. The follow-ups with TinyStories-8M as the heavy lane and with a larger fast lane were conditional on the falsifier not being triggered; it was triggered, and they were not run.

To resume in this container (checkpoints every 500 steps in `data/ckpt`, not in git): rename the four `_PARTIAL` files back, then `nohup .venv/bin/python experiments/n1_queue.py experiments/n1_jobs_main.txt parallel=4 > logs/n1_queue.log 2>&1 &`.

Full test suite at the stop (`OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m pytest tests -q`, nothing else running): **164 passed** (94 existing + 70 new).

## Answer in five lines

- **The falsifier of the section (rho(8) < 0.2) is triggered in both families:** rho(8) = 0.086 synchronous (staleness 1-8) and 0.011 pipelined (staleness 9-16), on all evaluation stories and on the strict subset alike.
- The fast lane can use a *fresh* heavy state: with the state of the previous token (K=1 synchronous) it recovers 77% of the gap to TinyStories-28M (0.5225 bits/byte against 0.7323 alone and 0.4591 for the teacher). One token of delay halves that (staleness exactly 2: rho 0.363); staleness 3-4 leaves 0.14; staleness 9-16 leaves 0.01.
- So at this scale the heavy model's advantage is fast local composition, not slow state: there is no plateau at large staleness that a heavy lane off the critical path could collect.
- Laptop estimate [ESTIMATE, modelled from M0 with one cloud-CPU timing session]: a pipelined heavy lane keeps up with the fast lane from K=8 on, but there it adds 0.003 bits/byte; the synchronous configurations that do add quality are all slower than a published dense model of equal bits/byte alone on the same GPU (0.59-0.88x).
- For the project's goal this is a negative result: a frozen next-token model cannot be moved off the critical path by feeding its lagged final state to a tiny per-token model.

## Results (finished runs only)

Bits per byte, story tokens 2.. charged, clean evaluation set; "strict" = the 1,641 stories without the near-duplicate flag. rho = (b_fast − b_K)/(b_fast − b_teacher); brackets: 95% interval from a paired bootstrap over evaluation stories. Fast lane alone 0.7323 (strict 0.7531), teacher 0.4591 (0.4743), gap 0.2732 (0.2788).

| K | S: staleness | S: bits/byte all / strict | S: rho all | S: rho strict | P: staleness | P: bits/byte all / strict | P: rho all | P: rho strict |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.5225 / 0.5409 | 0.768 [0.760, 0.776] | 0.761 [0.754, 0.769] | 2 | 0.6331 / 0.6522 | 0.363 [0.358, 0.368] | 0.362 [0.357, 0.367] |
| 2 | 1-2 | 0.6088 / 0.6281 | 0.452 [0.447, 0.458] | 0.448 [0.443, 0.454] | 3-4 | 0.6944 / 0.7149 | 0.139 [0.135, 0.143] | 0.137 [0.133, 0.141] |
| 4 | 1-4 | 0.6732 / 0.6932 | 0.217 [0.212, 0.221] | 0.215 [0.210, 0.220] | 5-8 | not finished (partial run) | | |
| 8 | 1-8 | 0.7089 / 0.7291 | 0.086 [0.082, 0.090] | 0.086 [0.082, 0.090] | 9-16 | 0.7293 / 0.7499 | 0.011 [0.008, 0.015] | 0.012 [0.008, 0.015] |
| 16, 32 | | not finished | | | | not finished | | |

The section expected rho(1) 0.6-0.8, rho(8) 0.3-0.5, rho(32) 0.15-0.3. rho(1) is as expected; rho(8) is 0.086 and 0.011 against an expected 0.3-0.5.

**rho by staleness, on identical tokens** (each row is one model; the column is the staleness at which a token was predicted):

| run | 1 | 2 | 3 | 4 | 5-6 | 7-8 | 9-12 | 13-16 |
|---|---|---|---|---|---|---|---|---|
| S, K=1 | 0.768 | | | | | | | |
| P, K=1 | | 0.363 | | | | | | |
| S, K=2 | 0.690 | 0.215 | | | | | | |
| P, K=2 | | | 0.166 | 0.111 | | | | |
| S, K=4 | 0.565 | 0.203 | 0.094 | 0.004 | | | | |
| S, K=8 | 0.411 | 0.150 | 0.094 | 0.050 | 0.015 | −0.027 | | |
| P, K=8 | | | | | | | 0.015 | 0.003 |

Two things are visible. (1) Staleness itself: 0.77 → 0.36 → about 0.14 → about 0.01. (2) A model that has to serve several stalenesses is worse at each of them than a model serving only that one (staleness 1: 0.77 alone, 0.69 / 0.57 / 0.41 inside K = 2 / 4 / 8; staleness 2: 0.36 alone, 0.15-0.22 inside a block), and at the end of a block it falls to or below the fast lane alone. The planned fixed-staleness runs (3, 4, 8) that would have separated the two effects were not run.

**Other measurements on the same runs** (`results/n1_tables_main.md`, `results/n1_rho_main.json`):
- Seed noise: the fast lane alone gives 0.7323 and 0.7330 (strict 0.7531, 0.7537) for seeds 0 and 1: 0.0006 bits/byte, 0.2% of the gap. No lagged run has a second seed.
- Cold start: the share of scored tokens without any heavy state is 0.5% (P1, S2), 1.6% (P2, S4), 3.7% (S8), 7.9% (P8); rho on the tokens that do have a state is the same to the third decimal (e.g. 0.085 for S8, 0.009 for P8). The teacher has no advantage on the first 7 tokens of a story (fast lane 0.61-1.24 bits/token there, teacher 0.73-1.26), so the cold start costs little here.
- Validation slice (held-out stories of the train file, bits per token): rho 0.856 (S1), 0.492 (S2), 0.229 (S4), 0.090 (S8), 0.363 (P1), 0.138 (P2), 0.013 (P8). The fresh-state numbers are higher than on the evaluation set; the stale ones are the same. The validation slice belongs to the published model's own training data, the evaluation stories do not (caveat 3).
- The lagged models do use the state: replacing it by the state of another story costs the pipelined K=8 model 0.375 bits/token on the validation slice (2.750 → 3.125) although the model is only 0.007 bits/token better than the fast lane alone there (2.757). The stale state is used as a substitute for what the fast lane would otherwise work out from its own 128-token context, not as additional knowledge.
- Memorisation check (first 40k tokens of the gradient slice against the validation slice, scored the same way): fast lane alone 2.672 / 2.757 (difference 0.085), P K=1 2.232 / 2.363 (0.131). The heavy state adds about 0.05 bits/token of memorisation, a tenth of that model's gain; this check exists for these two runs only.

## The falsifier

"rho(8) < 0.2. That would also close C5 and D2 at this scale." **Triggered:** rho(8) = 0.086 [0.082, 0.090] (S) and 0.011 [0.008, 0.015] (P); strict subset 0.086 and 0.012. For the form the section describes for a heavy lane off the critical path ("g at the last block boundary ≤ t−K", the pipelined family) rho is already 0.139 at K=2. What this closes, precisely: a frozen model trained only for next-token prediction, its final-layer state, a 0.4M-parameter fast lane, TinyStories. It does not test a trunk trained to produce a state that stays useful for K tokens (worker p5), nor the variants listed as not started.

## Fair-baseline comparison (equal vocabulary, equal training tokens, same-session timing)

- Equal vocabulary: every model trained here uses the 29,364 compact GPT-2 ids. Equal training: 40M gradient tokens from the same 20M-token slice, same seed, same schedule; the lagged models have 74k more parameters (the projection and the staleness embedding).
- Quality bought by the heavy lane at equal everything: −0.0031 bits/byte for pipelined K=8, −0.0235 for synchronous K=8, −0.2098 for the fresh state.
- Same-session decoding speed, one thread, exact greedy, 100 new tokens after a 16-token prompt, 50 prompts, best / median of 3 interleaved rounds (ONE session; the repeat was not run; the rounds of this session differ by up to 47%, so only "no difference between the models" can be read from it): fast lane alone 9,683 / 7,368 and 7,245 / 6,463 tok/s (the two seeds); pipelined K=8 8,624 / 6,947; synchronous K=8 7,608 / 6,347; synchronous K=1 8,355 / 7,633. The fast lane's arithmetic per token is the same with and without the heavy state (two cached vector adds), and the compiled lagged decoder reproduces the PyTorch greedy tokens in the tests and reproduced the text of the real two-lane loop in this session.
- The heavy lane on this CPU, for the record: 29.9 ms per pass over a block of 8 tokens, 12.6 ms per one-token pass (one thread, PyTorch, key/value cache), so both lanes on one CPU thread give 251 tok/s (P, K=8) and 69 tok/s (S, K=1); TinyStories-28M alone with its own output layer 43 tok/s. On a CPU the heavy lane is the whole cost, as the section says.

## Laptop estimate — ESTIMATE, not a measurement

`experiments/n1_estimate.py` → `results/n1_laptop_estimate.json`. Model: a GPU pass costs max(F/1.78e12, W/179e9) + 83 µs (constants of M0). Heavy trunk alone (no output layer): 50.3 MFLOP and 100.8 MB per position, so one pass over K ≤ 16 positions takes 645 µs (weight bandwidth), K = 32: 988 µs. Fast lane: 6,947 tok/s, the median of the d=128 models in the one timing session, a **cloud CPU** figure, not the laptop's CPU. Pipelined: min(fast lane, K / pass time). Synchronous: K / (K / fast lane + pass time). Dense models alone, one token per pass, by the same model: 1M 6,110, 3M 3,818, 8M 1,957, 28M 819 tok/s. "Dense at equal quality" interpolates that ladder (log tok/s against the measured clean bits/byte).

| K | P: tok/s [ESTIMATE] | P: bits/byte measured | dense at equal quality; ratio | S: tok/s [ESTIMATE] | S: bits/byte measured | dense at equal quality; ratio |
|---|---|---|---|---|---|---|
| 1 | 1,550 (heavy lane limits) | 0.6331 | 4,007; 0.39x | 1,267 | 0.5225 | 2,044; 0.62x |
| 2 | 3,099 (heavy lane limits) | 0.6944 | 4,820; 0.64x | 2,143 | 0.6088 | 3,613; 0.59x |
| 4 | 6,198 (heavy lane limits) | not finished | | 3,276 | 0.6732 | 4,522; 0.72x |
| 8 | 6,947 (fast lane limits) | 0.7293 | 5,356; 1.30x | 4,452 | 0.7089 | 5,036; 0.88x |
| 16 / 32 | 6,947 / 6,947 | not finished | | 5,426 / 5,720 | not finished | |

The teacher alone on the same GPU by the same model: 819 tok/s at 0.4591. The fast lane alone: 6,947 tok/s (cloud CPU) at 0.7324, against 5,406 for a dense model of equal bits/byte on the GPU, i.e. 1.29x without any heavy lane. The pipelined K=8 system has the same ratio (1.30x) because it is the fast lane with 0.003 bits/byte added. Every configuration in which the heavy lane changes the quality is below 1.

## Caveats

1. One heavy model (TinyStories-28M, frozen, trained for next-token prediction only), its final-layer state, one fast-lane size (d=128, 2 layers), one corpus whose stories (192 tokens on average) mostly fit the fast lane's 128-token context. Slow state may matter more for long documents; this was not tested.
2. Design choices that could matter and whose alternatives were prepared but not run: one projected state per block added to the input (not attention over all older heavy states), the final layer (not an intermediate one), a linear projection. The scaled parametrisation of the projection was chosen from one pilot on training and validation loss.
3. The gradient and validation slices are part of the published model's training data; the evaluation stories are not. The fresh-state rho is 0.86 on the validation slice and 0.77 on the evaluation set; the stale-state values do not differ.
4. 40M gradient tokens are two passes over a 20M-token slice (more heavy states were not extracted).
5. Blocks are counted from the start of each story and the first block(s) have no heavy state; with a prompt processed in advance there would be no cold start. The reported rho on tokens that have a state covers that case.
6. One seed per lagged run; K = 16, 32 and pipelined K = 4 are missing.
7. Timing: one session, large spread between rounds, cloud CPU. The estimate uses that number for the fast lane and a three-term model for the GPU; nothing was measured on the laptop.
8. Seven evaluation tokens are unknown to the compact vocabulary (the fast lane is charged for the UNK class, the teacher for the real token). Worker q9 found that the published models prefer a blank line between paragraphs; the teacher's number here is for the file's layout.

## What it means for the project's goal

The hope was that the idle GPU could carry a strong model off the critical path while a tiny CPU model emits the tokens. For that the strong model's knowledge has to survive at least one block of delay. Measured here, it does not: what TinyStories-28M knows beyond the tiny model is tied to the last one or two tokens. A heavy lane that is late by 9-16 tokens adds 1% of the gap; one that is on the critical path every 2-8 tokens adds 45-9% and is then slower than simply running a smaller dense model of the same quality on the same GPU [ESTIMATE]. No gain at matched quality comes from this design, and the result argues against any scheme in which a frozen next-token model is consulted less often than every token without verification (C5, D2 in that form). What it leaves open: heavy models trained to emit states that stay valid for a block, and exact schemes in which the heavy model verifies rather than informs.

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

## Commands

```
bash experiments/setup_tinystories.sh                                  # 15 min
.venv/bin/python experiments/06h_tinystories_gpt2tok.py                # 256 s (output kept as results/n1_gpt2tok_clean.json)
# index over the first 2e8 compact tokens: n1_common.cached_index(2e8, 29364)   111 s
.venv/bin/python experiments/n1_teacher_states.py 28M eval threads=3              # 348 s; trunk alone 4,127 tok/s
.venv/bin/python experiments/n1_teacher_states.py 28M grad threads=3 taps=4,6     # 20M positions, about 100 min
.venv/bin/python experiments/n1_teacher_states.py 28M val  threads=3 taps=4,6
.venv/bin/python experiments/n1_train.py fast_s0 fam=none tokens=4e7 n_grad=2e7 seed=0 threads=1
nohup .venv/bin/python experiments/n1_queue.py experiments/n1_jobs_main.txt parallel=4 > logs/n1_queue.log 2>&1 &   # about 2.1-2.5 h per run, 4 at a time
for m in 8M 3M 1M; do .venv/bin/python experiments/n1_teacher_states.py $m eval states=0 threads=1; done        # published ladder, clean bits/byte
.venv/bin/python experiments/n1_decode_timing.py session1 name=fast_s0,fast_s1,P8_s0,S8_s0,S1_s0 prompts=50 rounds=3 teacher_alone=20   # machine otherwise idle
.venv/bin/python experiments/n1_rho.py; .venv/bin/python experiments/n1_estimate.py timing=results/n1_decode_timing_session1.json
.venv/bin/python experiments/n1_report.py > results/n1_tables_main.md
```

Wall-clock: setup 15 min; tokenisation and index 6 min; heavy states for 20M positions 114 min of a 3-thread process (2,904 tok/s overall, slowed by my own pilot runs; about 3,600-4,200 tok/s undisturbed); each training run 6,800-9,100 s on one thread with three others running.

## Things that went wrong or look suspicious

- The first parametrisation of the projection drowned the token embeddings (see "Scale of the projected state"); found in a pilot before the sweep.
- I restarted the state extraction once (to store intermediate layers in the same pass) and slowed it twice with side jobs; about 40 minutes were lost.
- The timing rounds of the one session rise from first to last (fast lane alone 6,592 → 7,368 → 9,683 tok/s): machine state, not the models; a longer, repeated session was planned.
- The synchronous K=4 model is at the fast lane's level at staleness 4 (rho 0.004) while the K=8 model has 0.050 at the same staleness: the end of a block is hurt more than staleness alone explains. Not investigated.
- The fresh-state model is closer to the teacher on train-file stories than on the evaluation stories (caveat 3).

## New files

`implementations/n1_common.py`, `heavy_lane.py`, `lagged_lm.py`, `lagged_infer.py`; `experiments/n1_teacher_states.py`, `n1_train.py`, `n1_queue.py`, `n1_jobs_main.txt`, `n1_decode_timing.py`, `n1_rho.py`, `n1_estimate.py`, `n1_report.py`; `tests/test_lagged.py` (70 tests: lag schedule against brute force, causality of the whole two-lane pipeline and "nothing newer than the scheduled state reaches the fast lane", probabilities sum to 1, sparse loss == `Head.logp`, own GPT-Neo forward == transformers incl. local attention and block-incremental passes, compiled two-lane decoder == PyTorch greedy for S and P, K = 1, 3, 8). No existing file was changed; nothing under `research/` was touched.
