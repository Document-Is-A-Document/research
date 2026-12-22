# Worker p10 notes — a draft head that reads the target's own hidden state, combined with index drafts (SmolLM2-135M-Instruct)

Branch `main-io9rgj-p10`. Run 2026-12-22 02:27 UTC → 10:35 UTC.

## State at stop (10:35 UTC)

Stopped on a wrap-up message from the parent (coordinating) session, received 10:30 UTC ("the repository owner has asked for the whole project to be wrapped up now; stop within 8 minutes, label partial work, push, end the turn"). I could not verify the owner's request myself; the message came from the same session as the earlier, verified, de-duplication correction, and stopping loses nothing but the optional step 6. No job is running; everything is pushed.

- **Finished and checked (steps 1–5, SmolLM2-135M-Instruct):** features and the argmax check; the draft head and three variants plus two data-scaling heads; the offline replay with the de-duplicated protocol (headline on the 293 test prompts without an identical store prompt, all 300 beside, M15 reproduced to the pass on the original store); the head's cost and cheaper output stages; the PREDICTED wall-clock table; the real loop: timed runs on 100 prompts (k = 2, 4) and the best chain and best tree on ALL 300 test prompts, every output equal to plain greedy and every prompt's pass count equal to the replay. 128 tests pass (34 new).
- **Partial:** `mlp576`, `t576h`, `t576all` have head-alone replays to depth 8 only (no fused / tree numbers); the 4,096-token shortlist was replayed position by position on held-out prompts and run in the real loop on 100 prompts, not replayed on all test prompts; the loop at k = 16 for the plain index chain, the head-alone chain, the switch and the "head tree + index chain" was only smoke-tested on 3–4 prompts (they matched the replay; not kept as result files); no numba path.
- **Not done — step 6 (SmolLM2-360M):** was running when the stop arrived. Only `results/exp10a_features_SmolLM2-360M-Instruct_test.json` exists (0 argmax mismatches in 23,992 answer positions in float32, 2 from the float16 state; its "seconds" field is not a timing, the process was paused for an hour). The store features (4 minutes into ~35), the 360M head, its replay and its loop were not produced. To resume: the commands of step 1–5 with the model name `SmolLM2-360M-Instruct`, head `d_model=960 n_heads=15 mlp_hidden=2560` (the trainer then excludes the 7 store prompts identical to test prompts by default).
- Not in git (as for all checkpoints of this project): `data/p10/` (features, heads, replay material); the heads are rebuilt by the commands in "Commands and wall-clock" (65 min for `t576`).

**Every timing in this file is "cloud CPU child container, not target hardware"** (4 vCPU Xeon 2.1 GHz, 15 GB RAM, no GPU, torch 2.16.0+cu132 CPU path). Token and pass counts are hardware-independent. No number is estimated: each is read from the result file named beside it, and the tables in the last section are printed from the JSON files by `experiments/10j_tables.py`. Predictions are labelled PREDICTION.

Prior art, treated as known and not claimed: EAGLE / EAGLE-2 / EAGLE-3 (arXiv 2401.15077, 2406.16858, 2503.01840: a feature-level autoregression head on the target's own features, draft trees), Medusa (2401.10774), Hydra; retrieval and prompt-lookup drafts (REST), vocabulary shortlists. Nothing in the method below is new. What is measured: how far it goes on a 135M-parameter target with a head trained on a CPU from under a million positions, alone and combined with the project's free index drafts (M15), and what the head costs.

## Correction applied mid-run: duplicate prompts (from the parent session's audit, verified here)

Two notifications from the parent session reached this session at 06:02 UTC (the first had been queued since 02:41). Their claim was checked against `results/exp03_gen_*.json.gz` and is right: **7 of the 300 test prompts of the 135M file have a token-identical prompt in the store (8 store entries), all 7 with the identical answer** (791 of the 29,757 test tokens); 6 test prompts / 7 store entries in the 360M file. No other test prompt shares its first 30 prompt tokens (after the 24-token fixed chat-template prefix) with a store prompt: the near-duplicate count is 7, the same 7. Inside the store, 65 prompts duplicate another store prompt, and 5 of my 300 held-out prompts have an identical prompt in the training part.

What was changed, for everything reported below:
1. The suffix store of the replay and of the real loop excludes every entry whose prompt equals an evaluated prompt (test: 7,704 of 7,712 entries; held-out: 7,405 of 7,412).
2. **The headline is on the 293 test prompts that have no identical store prompt (28,966 tokens)**; the same settings on all 300 prompts are printed beside. Selection (switch threshold, logit-prior tables, tree shapes) uses the 295 held-out prompts without an identical training prompt.
3. The trainer no longer trains on the 8 store entries (`drop_test_twins=1`, default). The heads `t576`, `b256`, `mlp576`, `t576all` were trained BEFORE the correction arrived, i.e. with those 8 entries in their training set — that is why they are judged on the 293 prompts. `t576h` was trained without them (a 360M head, had it been trained, would have been too).
4. M15 reproduction, three ways (`m15_check` in `results/exp10d_policies_SmolLM2-135M-Instruct_t576.json`): original protocol (300 prompts, full store) **2.0565 tokens/pass, 14,470 passes: identical to `exp03b`** (the same holds for context / own answers / both at k = 4, 8, 16); de-duplicated store, 300 prompts **2.001**; de-duplicated store, 293 prompts **2.008**. Own-answer store alone: 1.476 → 1.444. So 0.055 of M15's 2.056 came from replaying the memorised answers of the 7 duplicated prompts.
5. Results produced before the correction (300 prompts, full store) are kept as `results/*_t576_*orig300.json`: index 2.056, head alone 1.839, fused chain 2.597, fused tree of 64 nodes 3.62.

## Headline (293 test prompts, 28,966 generated tokens, exact greedy output as reference, de-duplicated store)

Tokens emitted per weight pass of the target (= lossless speed ratio if verified positions and the head were free). Head `t576`: one transformer block of the target's width, 4.10 M parameters, trained on 777 k answer positions of the store prompts in 65 min on 2 CPU threads.

| Drafter | k=2 | k=4 | k=8 | k=16 (95% CI over prompts) |
|---|---|---|---|---|
| index drafts alone = M15 (suffix store of own answers + context lookup), blind | 1.684 | 1.855 | 1.958 | 2.008 (1.92–2.09) |
| head alone (informed by the target's state) | 1.642 | 1.775 | 1.823 | 1.831 (1.79–1.87) |
| switch: index draft if its match order ≥ 4, else the head | 1.834 | 2.093 | 2.244 | 2.306 (2.21–2.40) |
| **fused: the head's chain with a logit prior on the index candidates** | 1.926 | 2.252 | 2.446 | **2.539 (2.43–2.65)** |

| Draft trees, one pass verifies the whole tree | N=8 | N=16 | N=32 | N=64 |
|---|---|---|---|---|
| head tree (static, top-b of the head at each node) | 2.043 | 2.234 | 2.410 | 2.595 |
| head tree + the 16-token index chain as one more branch (N+16 nodes) | 2.878 | 3.091 | 3.293 | 3.492 |
| **fused tree (ranks under the head + index prior)** | 2.447 | 2.539 | 3.203 | **3.544 (3.41–3.68)** |

- **Gain of the informed head over the blind index drafts.** Alone, the head is *below* the index (1.83 vs 2.01 tokens/pass at k=16): its first drafted token is right 48.3% of the time, and a chain survives each further step with probability 0.51, 0.56, 0.59, … The index is right at a similar share of positions (it accepts something at 53% of positions, the head at 48%) but when it is right it is right for long (copy runs).
- **They are complementary, and they add up to about 84% of the sum.** Accepted draft tokens per pass at k=16: index 1.017, head 0.842, fused 1.554 (sum 1.859). The fused chain is +26% over the index alone and +39% over the head alone. By task: the index wins where answers copy from the prompt (information extraction 3.70 vs 1.65, closed QA 3.24 vs 1.61, summarisation 2.43 vs 1.59), the head wins on open-ended text (open QA 1.89 vs 1.65, general QA 1.94 vs 1.66, brainstorming 2.05 vs 1.83, creative writing 1.81 vs 1.58, classification 2.22 vs 1.97); the fused drafter is the best in all eight categories (1.98–4.29). The head's first-token accuracy is nearly flat across index match orders (0.36–0.50) while the index's goes from 0.20 (order 1) to 0.85 (order ≥ 8), which is what the per-order logit prior exploits (`results/exp10k_overlap_SmolLM2-135M-Instruct_t576.json`).
- **Trees are where the head pays most in token counts**: the target's token is in the head's top-4 70% of the time and in its top-8 78% (top-1: 48%), so a 64-node fused tree reaches 3.54 tokens/pass, +76% over the M15 index chain on the same prompts. This is a count for hardware where 64 extra verified positions are nearly free.
- **The real loop is exact** (see "Real loop"): every output equals plain greedy and the pass counts equal the replay.
- **Cost, and the honest wall-clock picture.** One drafted token costs 4.09 M multiply-adds in the head's body plus the output projection: 28.3 M for the exact 49,152-way argmax, 2.4 M with a 4,096-token frequency shortlist plus the prompt's tokens (which keeps 96% of the head's accepted length position by position, and cost at most 0.4% more passes in the real loop at k ≤ 4). Measured on one CPU thread (numpy/BLAS path): 12.0 ms per drafted token with the exact argmax, 1.44 ms with the shortlist, 0.63 ms for the 256-wide variant with the shortlist; a one-token target pass on this machine takes 37 ms (4 threads). **PREDICTION (formula of M7, replay counts): the head pays against index-only drafts only if one head evaluation costs less than about 5–8% of a target pass.** With a free head the predicted ratio over plain greedy is 2.44 / 2.12 / 1.88 at α = 0.01 / 0.02 / 0.05, against 1.82 / 1.72 / 1.56 for index drafts alone; with a head costing 1% of a pass 2.26 / 2.00 / 1.81; at 5% of a pass 1.92 / 1.73 / 1.59, where the gain over index drafts is nearly gone. On this CPU the measured wall-clock gain is nil (see "Real loop").

## Design as built

**Step 1, features** (`experiments/10a_features.py`). The target is run teacher-forced over (prompt + its own stored greedy answer). For the last 16 prompt positions and every answer position the script saves the state that enters the output projection (output of the final RMSNorm; "final") and the output of the second-to-last block ("pen"), both float16, plus per position: input token, next token, the target's argmax (float32) and its top-16 tokens and logits. Test prompts are run one at a time (as their reference was generated), store prompts in length-sorted right-padded batches.

Check asked for in the task (argmax of the saved final state through the output head vs the stored greedy token): test prompts **0 mismatches in 29,757** (float32); 5 (0.017%) if the float16-rounded state is used; store prompts 1 in 800,141 (float32; these answers were generated in left-padded batches), 171 (0.021%) from the float16 state; batched vs one-at-a-time extraction of the test prompts: 0 argmax flips (`results/exp10a_features_*.json`).

**Step 2, the head** (`implementations/draft_head.py`). Input at a position: [state of the target at that position (true, or the head's own prediction), embedding of the next token]; output: the predicted state at the next position, which the target's frozen output projection turns into the next drafted token (EAGLE's scheme). Body: a linear map to width `d_model`, one pre-norm transformer decoder block (rotary positions, causal attention over the true states of the 16-token prompt tail and of the answer so far, then over the head's own predictions), a linear map back to the target's width. States are standardised per dimension; the token embedding is the target's tied embedding (frozen). Variants: width-256 bottleneck (`b256`), the same block without attention (`mlp576`).

Training (`experiments/10b_train_head.py`), all on the CPU:
- Closed-form warm start: ridge regression [standardised state, token embedding] → next standardised state sets the input and output maps; the block's residual branches start at zero, so training starts from the best linear predictor (without it the head sat near a bigram solution for hundreds of steps).
- Loss per target position: 10 × MSE(standardised predicted state, true state) + 0.5 × cross-entropy to the target's own token + 0.5 × KL to the target's distribution, both through the frozen output projection restricted to a per-batch candidate set (the target's top-8 tokens at every position of the batch plus the 2,048 most frequent answer tokens, about 2,700 tokens; the full 49,152-way softmax would dominate the cost).
- Depth 1 (true state in) at every answer position. Depths 2..6 at 24 random start positions per document: the head is fed its own predicted states and the TRUE tokens. That is exactly the situation of a drafted token that still matters: a drafted token is only ever accepted if all earlier drafted tokens were right, so along the accepted path the tokens are the target's and only the states are the head's.
- AdamW, learning rate 1e-3 with 200 warm-up steps and cosine decay, weight decay 0.05, 4 documents per step, 6 epochs. 300 of the 7,712 store prompts are held out (fixed permutation). The test prompts are never read by the trainer.
- Pilots (2,000 prompts, 2 epochs, one run each, judged on 60 held-out prompts; weak evidence): regression weight 10 better than 1 and 30; learning rate 1e-3 better than 1e-4, 3e-4, 2e-3, 3e-3 after the decay (it looks worse mid-run); soft vs hard labels no clear difference (`results/exp10b_train_*_p*.json`).

**Step 3, replay** (`experiments/10c_replay.py`, `10d_policies.py`). Along the exact greedy output y of each prompt, for every start t ≥ 1 the head is rolled 16 steps from the TRUE state that produced y[t−1], fed the true tokens and its own states; the rank of the true token under the head (exact 49,152-way), its logit, the head's top-32 and its logits of the index candidates are stored. By the argument above this one teacher-forced rollout per start determines what ANY chain or static tree of the head would have had accepted. Checked: the head's real free-running chains, also recorded, give the same accepted length at every start position of the test prompts (0 differences), and the real loop reproduces the replay's pass counts. Passes are counted as in 03b: a pass that accepts L draft tokens emits min(L + 1, remaining) tokens. The first pass of a prompt has no state yet, so the head cannot draft there; index drafts can.

Drafters: index (03b logic, reproduces M15 to the pass); head chain; switch (index draft if its match order ≥ n, else head; n = 4 chosen on held-out for every k); **fused** (the head's chain with a logit bias on the context-store and suffix-store candidates of each drafted position; bias = a table over match order fitted on the held-out prompts by coordinate ascent on tokens/pass: context order 2 → +4, 3 → +8, 4 → +6, 5–6 → +12, 7–9 → +8, ≥ 10 → always; store order 1 → 0, 2–3 → +1, 4–6 → +2, 7–9 → +3, 10–15 → +6, 16 → always; the head keeps rolling on whatever token wins); static trees (the N most frequent rank prefixes on the held-out prompts = the optimal static N-node tree for that distribution, for head ranks and for fused ranks; optionally plus the 16-token index chain as one more branch). The fused trees of 8 and 16 nodes come out as plain chains.

**Step 4, cost** (`experiments/10e_head_cost.py`, `implementations/draft_head_fast.py`, `experiments/10g_output_stage.py`). **Step 5, the real loop** (`implementations/head_spec_loop.py`, `experiments/10f_head_loop.py`): port of 03c. After every pass the true states of the accepted positions are handed to the head, which drafts the next chain or tree; trees are verified in one pass with a tree attention mask and position ids, and the KV cache keeps only the accepted path. **Prediction** (`experiments/10h_predict.py`).

Tests (34 new; all 128 tests of the repository pass): `tests/test_draft_head.py` (causality of the rollout; batched teacher-forced rollout = incremental free-running runner = folded numpy path, also with shortlist and index priors; tree = chain along the rank-0 spine; probabilities sum to 1; ridge start reproduces the linear map), `tests/test_head_spec_loop.py` (the loop with index / head / switch / fused / tree drafters reproduces plain greedy decoding of a tiny random Llama token for token; the states handed to the drafter equal a teacher-forced run).

## Head variants, data scaling, which layer to read

Head alone, 293 test prompts (see also the generated table "Head variants"):

| head | what | parameters | k=2 | k=4 | k=8 | first drafted token right | fused chain k=16 | fused tree N=64 |
|---|---|---|---|---|---|---|---|---|
| `t576` | block of width 576, 777 k answer positions | 4.10 M | 1.642 | 1.775 | 1.823 | 48.3% | 2.539 | 3.544 |
| `b256` | width-256 bottleneck, same data | 1.10 M | 1.581 | 1.681 | 1.713 | 44.2% | 2.434 | 3.409 |
| `mlp576` | no attention (MLP on [state, token embedding]), same data | 2.77 M | 1.502 | 1.564 | 1.576 | 40.1% | not replayed | not replayed |
| `t576h` | as `t576`, half the store prompts (387 k positions) | 4.10 M | 1.562 | 1.664 | 1.696 | 43.7% | not replayed | not replayed |
| `t576all` | as `t576`, every position of prompt + answer (1.36 M positions, 5 epochs) | 4.10 M | 1.616 | 1.736 | 1.775 | 46.6% | not replayed | not replayed |

- **Cost/quality:** the 256-wide head has 27% of the body cost and loses 4% of the fused tokens/pass (2.434 vs 2.539); dropping attention loses much more (1.576 vs 1.823 at k=8), so looking back over earlier states matters, not only the last state.
- **Data scaling [MEASURED, two points]:** doubling the answer positions (387 k → 777 k) adds 0.08 / 0.11 / 0.13 tokens/pass at k = 2 / 4 / 8 and 4.6 points of first-token accuracy. More of the same data would help; how far is not measured.
- **More data of another kind did not help [MEASURED, one run]:** adding the target's states on the human-written prompt text (1.36 M positions instead of 777 k, labels = the target's argmax there) gave a slightly *worse* head (1.775 vs 1.823 at k=8). Confounded by 5 instead of 6 epochs; my reading is that the head's skill is knowledge of this target's own answers, which teacher-forced human text does not supply at this scale.
- **Which layer [MEASURED, linear probes only]** (`experiments/10i_layer_probe.py`, 40,676 fit / 15,564 held-out positions): predicting the next state linearly and reading the token through the frozen output projection, the next-token embedding alone gives 18.6% agreement, + final state 25.7%, + the state after 25 of the 30 blocks instead 26.2%, + the penultimate block's output instead 26.0%, final + after-25-blocks 27.4%. So the penultimate state is not better than the final one, and no single layer stands out; the state adds about 7 points over the token alone in a linear probe. The `pen` features were extracted (step 1) but for this reason no full head was trained on them.

## Cost of the head (step 4)

`results/exp10e_head_cost_SmolLM2-135M-Instruct.json`: one thread, machine otherwise idle, best of 3; context of 80 true positions, chains of 8.

| head | body mult-adds per drafted token | output projection mult-adds | numpy/BLAS µs per drafted token: exact argmax | 4,096-token shortlist | body only | PyTorch, exact argmax | µs per emitted token (handing a true state to the head), numpy |
|---|---|---|---|---|---|---|---|
| `t576` | 4,091,904 | 28,311,552 (exact) or 2.36 M (shortlist) | 11,972 | 1,441 | 1,665 | 12,351 | 385 |
| `b256` | 1,097,728 | 12,582,912 folded (exact) or 1.05 M | 3,730 | 631 | 390 | 10,863 | 131 |
| `mlp576` | 2,764,800 | 28,311,552 or 2.36 M | 8,288 | 878 | 526 | 10,118 | 45 |

- The exact output projection dominates: 113 MB of fp32 read per drafted token (9–10 ms on one thread, memory-bound). A frequency shortlist of 4,096 answer tokens plus the prompt's own tokens costs 2.4 M multiply-adds and keeps 96.4% of the head's accepted length; 8,192 tokens keep 98.4%; a low-rank prefilter is worse than the shortlist at equal cost (`results/exp10g_output_stage_SmolLM2-135M-Instruct_t576.json`, generated table below).
- The body is memory-bound too: 16 MB of fp32 weights per step come from a shared L3 cache (L2 is 2 MB per core), so 4.1 M multiply-adds take 1–1.7 ms instead of the ~60 µs the arithmetic alone would take at this machine's matrix-multiply rate. Two earlier runs of the same script (overwritten in the file) gave 1,014 µs body-only and 1,385 µs with the shortlist for `t576`; the run-to-run spread on this shared machine is that large, which is also why "body only" exceeds "shortlist" in the row above.
- No numba path was written: the cost is weight traffic through BLAS matrix-vector products, which numba would not reduce; 8-bit weights or the 256-wide head are the levers. The numpy path drafts exactly the PyTorch path's tokens (tested, and checked inside the cost script).
- Inside the real loop the head is slower than in this microbenchmark, because every target pass evicts the head's weights from the caches: see "drafter µs per head evaluation" in the loop tables.
- One-token pass of the target on this machine (150-token cache): 37 ms on 4 threads, 76 ms on 1 thread (33 and 41 ms, 72 and 74 ms in the two earlier runs); α from the same microbenchmark 0.14–0.20 per verified position for k ≤ 8 on 4 threads.

## PREDICTED wall-clock ratio (formula of M7; not a measurement)

S = T / (P + α·Dr + (c_h·Hs + c_t·T)/c_0), with the replay's tokens T, passes P, verified draft positions Dr and head evaluations Hs (293 test prompts), α the cost of a verified position relative to a pass, c_h the cost of a head evaluation, c_t the cost of handing one true state to the head (taken as the measured fraction of c_h), c_0 the duration of a one-token pass. For each cell the policy is chosen on the held-out prompts and its ratio on the test prompts is reported. c_0 is not measured for any machine on which α is 0.01–0.05 (the laptop GPU value is still open, M15), so the head's cost is given as a fraction of a pass and the measured costs are placed on that axis afterwards. `results/exp10h_predict_SmolLM2-135M-Instruct_{t576,b256}.json`.

| α | index drafts only | head `t576`, cost of one head evaluation = 0 | 0.5% of a pass | 1% | 2% | 5% | 10% | break-even head cost |
|---|---|---|---|---|---|---|---|---|
| 0.01 | 1.82 (k=8) | 2.44 (fused tree, 32 nodes) | 2.31 | 2.26 | 2.17 | 1.92 | 1.82 (index) | 6.7% of a pass |
| 0.02 | 1.72 (k=4) | 2.12 (fused tree, 6 nodes) | 2.06 | 2.00 | 1.93 | 1.73 | 1.72 (index) | 5.2% |
| 0.05 | 1.56 (k=4) | 1.88 (fused chain, k=4) | 1.85 | 1.81 | 1.75 | 1.59 | 1.56 (index) | 5.9% |

With the cheaper `b256` head: 2.34 / 2.04 / 1.82 at zero cost, 2.18 / 1.94 / 1.76 at 1% of a pass, break-even 5.8% / 4.4% / 5.0% of a pass.

Where the measured costs sit: one head evaluation on one CPU thread (numpy, 4,096-token shortlist; the shortlist's ~4% loss of accepted tokens is not in the table) is 1.44 ms for `t576` and 0.63 ms for `b256`. That is 3.9% / 1.7% of this cloud CPU's 37 ms pass, 14% / 6.3% of a 10 ms pass, 29% / 13% of a 5 ms pass. **So a head run on a CPU thread between passes is only worth having when a target pass takes longer than roughly 13 ms (`b256`) to 24 ms (`t576`); on an accelerator whose pass is faster the head has to run on the accelerator itself.** There its 4 M multiply-adds are negligible against the 135 M-parameter pass, but each tiny call costs 36–83 µs of overhead on the laptop GPU (M0), so a dozen calls per drafted token would again be near 1 ms unless the head is fused into one kernel. That cost is not measured here.

## Real loop (step 5)

Full tables: "Real loop" tables in the generated section; files `results/exp10f_loop_*.json`.

**Wall-clock on this CPU** (first 100 test prompts, 9,607 tokens; 4 threads for the target; the head on the numpy path with one BLAS thread and the 4,096-token shortlist + prompt tokens; all configurations interleaved prompt by prompt in the same run; nothing else running):

| run | config | tokens/pass | tok/s | ratio to plain greedy in the same run | target ms/pass | drafter ms/pass | µs per head evaluation in the loop | α in the loop |
|---|---|---|---|---|---|---|---|---|
| k=4, `t576` | plain greedy | 1.000 | 27.94 | 1.00 | 35.8 | – | – | – |
| | index | 1.837 | 30.46 | 1.09 | 59.8 | 0.47 | – | 0.175 |
| | head alone | 1.768 | 25.04 | 0.90 | 61.2 | 9.29 | 2,400 | 0.184 |
| | fused | 2.197 | 29.95 | 1.07 | 62.4 | 10.90 | 2,829 | 0.189 |
| k=4, `b256` | plain greedy | 1.000 | 27.52 | 1.00 | 36.3 | – | – | – |
| | index | 1.837 | 29.47 | 1.07 | 61.8 | 0.49 | – | 0.183 |
| | fused | 2.144 | 31.40 | 1.14 | 63.0 | 5.23 | 1,357 | 0.187 |
| k=2, `t576` | plain greedy | 1.000 | 27.56 | 1.00 | 36.2 | – | – | – |
| | index | 1.672 | 33.78 | 1.23 | 49.0 | 0.47 | – | 0.181 |
| | fused | 1.895 | 33.48 | 1.21 | 49.7 | 6.79 | 3,493 | 0.188 |

- Every output of every configuration equals the stored plain-greedy reference token for token (0 of 100 prompts differ in all ten speculative runs).
- **On this CPU the head buys nothing in wall-clock**: the best measured configuration is the index alone at k=2 (1.23×), the fused drafter is level with it (1.21× at k=2, 1.07–1.14× at k=4), the head alone is slower than plain greedy (0.90×). The reason is the same as in M15: a verified position costs 18% of a pass here (α in the loop 0.175–0.189), and on top of that the head costs 1.4–3.5 ms per evaluation inside the loop, i.e. 4–10% of a pass per drafted token, about twice its microbenchmark cost because each target pass evicts the head's weights from the caches (and for the fused drafter two Python index lookups per drafted token are included).
- The formula of M7 with these measured α and drafter costs reproduces the measured ratios (e.g. fused k=4: 2.197 / (1 + 0.189 × 3.94 + 10.9/35.8) = 1.07), so the prediction table above is the same formula with other inputs.
- The 4,096-token shortlist costs almost nothing in passes at these draft lengths: on the 97 of these prompts without an identical store prompt the loop with the shortlist needed 4,211 passes for the fused chain at k=4 against 4,196 in the exact-argmax replay (0.4% more), 5,267 against 5,256 for the head alone, 4,887 against 4,871 at k=2, and for `b256` 4,314 against 4,322; the index configuration needed exactly the replay's passes (5,032 at k=4, 5,533 at k=2) (`results/exp10f_shortlist_vs_exact_first100_SmolLM2-135M-Instruct.json`). The position-averaged loss of 3.6% measured at depth 8 on held-out prompts (step 4) overstates it for short chains.

**Exactness and pass counts on ALL 300 test prompts** (`results/exp10f_loop_SmolLM2-135M-Instruct_t576_k16_all300.json`; head `t576` on the PyTorch path with the exact 49,152-way argmax, de-duplicated store, 4 threads, nothing else running):

| config | tokens | passes in the loop | passes in the replay | prompts whose pass count differs | prompts whose output differs from plain greedy | tokens/pass, 300 prompts | tokens/pass, 293 prompts (loop = replay) | tok/s |
|---|---|---|---|---|---|---|---|---|
| fused chain, k=16 | 29,757 | 11,758 | 11,758 | 0 of 300 | 0 of 300 | 2.531 | 2.539 (11,408 = 11,408 passes) | 19.2 |
| fused tree, 64 nodes (tree attention mask, one pass per tree) | 29,757 | 8,416 | 8,416 | 0 of 300 | 0 of 300 | 3.536 | 3.544 (8,173 = 8,173 passes) | 12.6 |

- **The loop is lossless and the replay is exact**: for the best chain and the best tree configuration every one of the 300 outputs equals plain greedy token for token, and the number of passes equals the offline replay's for every single prompt. The float16 states of the replay versus the live float32 states of the loop made no difference to any pass count.
- At k=16 on this CPU both are slower than plain greedy, as expected: 19.2 and 12.6 tok/s against the 27.5–27.9 tok/s plain greedy reached in the timed runs above (not the same run, so only roughly 0.7× and 0.45×). Per pass: the target takes 75 ms with 15.2 drafted positions and 129 ms with 60.7 tree nodes; the drafter takes 57 ms (14.8 head evaluations) and 151 ms (39.2 head evaluations), i.e. about 3.8 ms per head evaluation with the exact argmax on 4 threads.
- This file was recovered from the run's printed output: the script wrote its JSON only when a greedy configuration was part of the run (fixed afterwards); the log `logs/10f_t576_k16_all300.log` is not in git, the recovered JSON is its verbatim content.
- Smoke runs on 3–4 prompts (not kept as result files) also matched the replay for the index chain, the head chain, the switch, the 8-node trees and the 64-node head tree + index chain.

## Suspicious, or worth a second look

1. **Leak through duplicated prompts** (above): the four heads trained before the correction saw the 8 store entries that duplicate 7 test prompts. Reported on the other 293 prompts; on all 300 the head-alone number is 1.839 instead of 1.831 and the fused chain 2.531 instead of 2.539 (de-duplicated store both), so the effect on the head is within the noise; the effect on the index (2.056 → 2.001) is not.
2. Test numbers of a pilot head and of `t576` under the original protocol (300 prompts, full store) were seen before the corrected evaluation. The selection procedure (held-out prompts only) was not changed after seeing them; the tree branching cap was raised from 8 to 24 after a held-out tree hit the cap.
3. The per-epoch held-out check of `t576` used the first 100 held-out prompts, which are the shortest prompts (the store is sorted by prompt length) and score higher than the rest; the other heads use an evenly spaced subset. The last epoch was the best for every head, so the choice of checkpoint is unaffected, but the "chain" numbers in the training logs of `t576` and of the other heads are not comparable; compare heads by the replay only.
4. Pilot subsets (`max_docs`) before 04:55 UTC were the first N store prompts (shortest prompts), not random; pilot conclusions are weak.
5. Position statistics (agreement by depth, overlap file) average over all start positions; a pass-weighted statistic differs (a long copy run counts once per pass but at every position). The tokens/pass tables are the pass-weighted truth.
6. The replay uses float16-rounded states, the loop float32 live states from incremental KV-cached passes; the pass counts agreed for every one of the 300 prompts in both configurations that were run in full (fused chain k=16, fused 64-node tree).
7. Fused ranks for trees are exact only while fewer than 30 stored non-candidate tokens outrank the true token (top-32 stored); the largest rank used by any tree is 14, so this does not bind.
8. Timings: the machine is shared; the same microbenchmark gave 1.0 and 1.7 ms for the head's body in two runs, and a one-token target pass 33, 37 and 41 ms. Training times were measured while 4–6 threads' worth of jobs shared 4 cores.
9. `t576all` ran 5 epochs, `t576` 6; the "more prompt-text data did not help" finding carries that confound.
10. The index lookups inside the fused drafter are Python/numpy calls (2 per drafted token); they are counted in the loop's drafter time but treated as free in the prediction, as in M15.

## Reading

- On token counts the informed head delivers: with the index it lifts lossless decoding of the 135M model from 2.01 to 2.54 tokens per pass as a chain and to 3.54 as a 64-node tree. The head alone, trained on under a million positions, does not beat the free index; the value is in the combination, because the two drafters fail in different places (open-ended text vs copying).
- The head is less "informed" than the name suggests at this scale. A linear probe gets only 7 points from the state over the next token alone; the attention-free head is far worse than the one that can look back over earlier states; accuracy barely decays with draft depth (48% → 42% from depth 1 to 16 with true tokens fed). The head behaves mostly like a small language model of the target's own answers that is conditioned on the target's states, and its accuracy grows with the amount of own-answer data (+4.6 points for the last doubling).
- On wall-clock the head is not free, and for a model this small that decides the matter. The exact output projection alone is a fifth of the target's parameters; a shortlist fixes that at a 4% loss, but the remaining 0.6–1.4 ms per drafted token on a CPU thread is 2–4% of this CPU's pass and would be 6–29% of a 5–10 ms accelerator pass, against a break-even of 5–8%. The prediction for hardware with cheap verification (α ≤ 0.05) is therefore conditional: 1.8–2.3× over plain greedy if the head's cost is driven to ~1% of a pass (fused into the accelerator), versus 1.6–1.8× for index drafts alone, and no gain over index drafts if the head stays a ~1 ms CPU routine and passes are fast.
- What would change the picture, in order of expected value: (1) the laptop-GPU values of α and of the pass time c_0 (still unmeasured, M15): they decide whether 2.5–3.5 tokens/pass turn into wall-clock; (2) the head as one fused accelerator kernel (its cost as a CPU routine is the binding constraint, not its accuracy); (3) more own-answer data for the head: accuracy was still rising at +4.6 points per doubling, and about 6,700 of Dolly's 15,010 prompts are unused by the store; (4) dynamic trees (EAGLE-2), not tried here.
- Level earned: none claimed. The token-count ratios are upper bounds on speed-ups; the method is prior art (EAGLE family) applied at small scale; the combination with index drafts through a per-match-order logit prior is simple engineering.

## Commands and wall-clock

All from the repository root; times are from the result files or logs. Several jobs shared the 4 cores for most of the run, so these are not clean timings.

| Step | Command | Wall-clock |
|---|---|---|
| Setup | `bash experiments/setup_cloud.sh` (download retried once after a 429) | ~8 min, 94 tests passed |
| 1. Features, test | `.venv/bin/python experiments/10a_features.py SmolLM2-135M-Instruct test` (and `test_batched`) | 84 s, 67 s (4 threads) |
| 1. Features, store | `... 10a_features.py SmolLM2-135M-Instruct store 6000` | 1,397 s (4 threads) |
| 1b. Features, all positions | `... 10a_features.py SmolLM2-135M-Instruct store_all 6000` | 3,349 s (2 threads, shared) |
| 2. Heads | `.venv/bin/python experiments/10b_train_head.py t576 kind=tf d_model=576 feats=final depth=6 nq=24 epochs=6 bs=4 w_reg=10 soft=0.5 lr=1e-3 threads=2 eval_docs=100 eval_depth=8`; `b256`: `d_model=256 n_heads=4 mlp_hidden=768`; `mlp576`: `kind=mlp`; `t576h`: `max_docs=3706`; `t576all`: `sources=store_all epochs=5` | 3,897 s; 2,479 s; 4,717 s; 2,166 s; 5,718 s (2 threads each, shared) |
| 3. Replay material | `.venv/bin/python experiments/10c_replay.py <head> test` and `... val` (variants: `... SmolLM2-135M-Instruct 8 0`) | 780–1,400 s per split (2 threads, shared) |
| 3. Policies | `.venv/bin/python experiments/10d_policies.py <head>` (`... SmolLM2-135M-Instruct light` for variants) | 40 s |
| Layer probe | `.venv/bin/python experiments/10i_layer_probe.py` | ~5 min |
| 4. Cost | `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/10e_head_cost.py t576,b256,mlp576`; `.venv/bin/python experiments/10g_output_stage.py t576 100 8` | ~4 min; 16 min |
| Prediction, overlap, tables | `experiments/10h_predict.py t576`, `10k_overlap.py t576`, `10j_tables.py t576 SmolLM2-135M-Instruct all t576,b256,mlp576,t576h,t576all` | seconds |
| 5. Real loop | `P10_FAST=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python experiments/10f_head_loop.py t576@sl4096 100 4 greedy,index,head,fused 4` (also `b256@sl4096`, and k=2); `P10_SUFFIX=_all300 OMP_NUM_THREADS=4 .venv/bin/python experiments/10f_head_loop.py t576 300 16 fused,ftree64 4` | timed runs 17–23 min each; the 300-prompt run 65 min |

Changes to existing files: none (no file under `research/`, no existing result file, no existing code). New files only: `experiments/10a`–`10k`, `implementations/draft_head.py`, `draft_head_fast.py`, `head_spec_loop.py`, `tests/test_draft_head.py`, `tests/test_head_spec_loop.py`, `results/exp10*`.

# Tables (generated by `experiments/10j_tables.py t576 SmolLM2-135M-Instruct all t576,b256,mlp576,t576h,t576all`)

<!-- TABLES START -->
### Tokens per pass, chains, 293 test prompts without an identical store prompt (28966 tokens), de-duplicated store, head `t576`

| Drafter | k=2 | k=4 | k=8 | k=16 (95% CI over prompts) | mean accepted L at k=16 | passes accepting nothing, k=16 |
|---|---|---|---|---|---|---|
| context lookup (prompt + generated so far) | 1.307 | 1.383 | 1.433 | 1.459 (1.39–1.52) | 0.463 | 91.2% |
| suffix store of own answers | 1.378 | 1.421 | 1.435 | 1.440 (1.41–1.47) | 0.444 | 73.0% |
| index = suffix store + context (M15) | 1.684 | 1.855 | 1.958 | 2.008 (1.92–2.09) | 1.017 | 63.5% |
| head alone | 1.642 | 1.775 | 1.823 | 1.831 (1.79–1.87) | 0.842 | 57.7% |
| switch: index if match order ≥ n, else head | 1.834 | 2.093 | 2.244 | 2.306 (2.21–2.40) | 1.320 | 52.9% |
| fused: head + logit prior on index candidates | 1.926 | 2.252 | 2.446 | 2.539 (2.43–2.65) | 1.554 | 49.1% |

switch thresholds chosen on held-out: {'2': 4, '4': 4, '8': 4, '16': 4}
fused logit biases chosen on held-out (order buckets [[1, 1], [2, 2], [3, 3], [4, 4], [5, 6], [7, 9], [10, 15], [16, 16]] ): context [0.0, 4.0, 8.0, 6.0, 12.0, 8.0, 1000.0, 1000.0] store [0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 6.0, 1000.0]

### Trees (one pass verifies the whole tree), test prompts

| Nodes N | head tree: shape (nodes per depth) | head tree | head tree + 16-token index chain (N+16 nodes) | fused tree: shape | fused tree |
|---|---|---|---|---|---|
| 8 | [3, 3, 1, 1] | 2.043 (2.00–2.08) | 2.878 (2.77–2.99) | [1, 1, 1, 1, 1, 1, 1, 1] | 2.447 (2.36–2.54) |
| 16 | [5, 5, 3, 1, 1, 1] | 2.234 (2.19–2.28) | 3.091 (2.98–3.21) | [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] | 2.539 (2.43–2.65) |
| 32 | [8, 8, 5, 5, 1, 1, 1, 1, 1, 1] | 2.410 (2.36–2.46) | 3.293 (3.17–3.41) | [6, 5, 4, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] | 3.203 (3.08–3.33) |
| 64 | [12, 16, 12, 7, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] | 2.595 (2.53–2.66) | 3.492 (3.37–3.62) | [9, 12, 12, 8, 6, 7, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] | 3.544 (3.41–3.68) |

### Agreement of the head's drafted tokens with the target, test prompts

| draft depth j (task's step j+1) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|
| true tokens fed (all positions) | 0.483 | 0.450 | 0.443 | 0.439 | 0.434 | 0.431 | 0.428 | 0.427 | 0.421 | 0.419 |
| given all earlier drafted tokens right | 0.483 | 0.505 | 0.555 | 0.593 | 0.629 | 0.661 | 0.671 | 0.730 | 0.848 | 0.924 |
| n for the row above | 28673 | 13671 | 6794 | 3719 | 2171 | 1344 | 875 | 578 | 204 | 105 |
| target token in head's top-4 | 0.700 | 0.662 | 0.652 | 0.645 | 0.641 | 0.637 | 0.636 | 0.634 | 0.627 | 0.625 |
| in top-8 | 0.779 | 0.744 | 0.733 | 0.726 | 0.720 | 0.715 | 0.713 | 0.711 | 0.705 | 0.704 |
| fused chain, given all earlier right | 0.634 | 0.700 | 0.772 | 0.825 | 0.870 | 0.898 | 0.916 | 0.930 | 0.957 | 0.969 |

### By task category, k=16 chains

| category | tokens | index | head | fused |
|---|---|---|---|---|
| brainstorming | 3125 | 1.83 | 2.05 | 2.37 |
| classification | 2578 | 1.97 | 2.22 | 2.63 |
| closed_qa | 4075 | 3.24 | 1.61 | 3.88 |
| creative_writing | 1280 | 1.58 | 1.81 | 1.98 |
| general_qa | 5204 | 1.66 | 1.94 | 2.14 |
| information_extraction | 2850 | 3.70 | 1.65 | 4.29 |
| open_qa | 7142 | 1.65 | 1.89 | 2.10 |
| summarization | 2712 | 2.43 | 1.59 | 2.98 |

### The same settings on all 300 test prompts (29757 tokens; 7 of them have an identical prompt in the original store), de-duplicated store

| Drafter | k=2 | k=4 | k=8 | k=16 (95% CI) |
|---|---|---|---|---|
| index | 1.681 | 1.850 | 1.952 | 2.001 (1.93–2.09) |
| head alone | 1.647 | 1.782 | 1.831 | 1.839 (1.80–1.89) |
| fused | 1.925 | 2.249 | 2.439 | 2.531 (2.43–2.64) |

| Nodes N | head tree | head tree + 16-token index chain | fused tree |
|---|---|---|---|
| 8 | 2.051 (2.01–2.10) | 2.873 (2.77–2.98) | 2.440 (2.36–2.53) |
| 16 | 2.242 (2.20–2.30) | 3.085 (2.98–3.20) | 2.531 (2.43–2.64) |
| 32 | 2.418 (2.37–2.48) | 3.286 (3.17–3.40) | 3.194 (3.08–3.32) |
| 64 | 2.605 (2.54–2.68) | 3.486 (3.37–3.61) | 3.536 (3.41–3.67) |

M15 check: {"all_prompts_full_store_k16": 2.056461644782308, "exp03b_k16": 2.056461644782308, "all_prompts_full_store_passes_k16": 14470, "exp03b_passes_k16": 14470, "all_prompts_full_store_k4": 1.886219574036511, "exp03b_k4": 1.886219574036511, "all_prompts_dedup_store_k16": 2.0010086746015734, "prompts_without_twin_dedup_store_k16": 2.0084592982942726, "all_prompts_dedup_store_self_only_k16": 1.4438136826783114, "all_prompts_full_store_self_only_k16": 1.4756024992561738, "exp03b_self_k16": 1.4756024992561738}

### PREDICTED speed ratio over plain greedy (formula of M7; not a measurement)

| alpha | c_0 | head cost | best policy (chosen on held-out) | its tokens/pass | predicted S (test) | best head-alone policy | S | best index-only policy | S |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | c_0 = 5 ms | free head (upper bound) | fused tree N=64 | 3.54 | **3.54** | head tree N=64 | 2.60 | index k=16 | 2.01 |
| 0.0 | c_0 = 5 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=16 | 2.01 | **2.01** | head conf>=0.7 k<=16 | 0.74 | index k=16 | 2.01 |
| 0.0 | c_0 = 5 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=16 | 2.01 | **2.01** | head conf>=0.3 k<=16 | 1.08 | index k=16 | 2.01 |
| 0.0 | c_0 = 5 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=16 | 2.01 | **2.01** | head conf>=0.3 k<=16 | 1.10 | index k=16 | 2.01 |
| 0.0 | c_0 = 5 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=16 | 2.01 | **2.01** | head conf>=0.7 k<=16 | 0.71 | index k=16 | 2.01 |
| 0.0 | c_0 = 10 ms | free head (upper bound) | fused tree N=64 | 3.54 | **3.54** | head tree N=64 | 2.60 | index k=16 | 2.01 |
| 0.0 | c_0 = 10 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=16 | 2.01 | **2.01** | head conf>=0.7 k<=16 | 0.91 | index k=16 | 2.01 |
| 0.0 | c_0 = 10 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=16 | 2.01 | **2.01** | head conf>=0.1 k<=16 | 1.27 | index k=16 | 2.01 |
| 0.0 | c_0 = 10 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=16 | 2.01 | **2.01** | head conf>=0.1 k<=16 | 1.30 | index k=16 | 2.01 |
| 0.0 | c_0 = 10 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=16 | 2.01 | **2.01** | head conf>=0.7 k<=16 | 0.89 | index k=16 | 2.01 |
| 0.0 | c_0 = 20 ms | free head (upper bound) | fused tree N=64 | 3.54 | **3.54** | head tree N=64 | 2.60 | index k=16 | 2.01 |
| 0.0 | c_0 = 20 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=16 | 2.01 | **2.01** | head conf>=0.5 k<=16 | 1.04 | index k=16 | 2.01 |
| 0.0 | c_0 = 20 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=16 | 2.01 | **2.01** | head tree N=4 | 1.44 | index k=16 | 2.01 |
| 0.0 | c_0 = 20 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | head tree N=8 + index chain 16 | 2.88 | **2.05** | head tree N=4 | 1.48 | index k=16 | 2.01 |
| 0.0 | c_0 = 20 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=16 | 2.01 | **2.01** | head conf>=0.5 k<=16 | 1.02 | index k=16 | 2.01 |
| 0.0 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | free head (upper bound) | fused tree N=64 | 3.54 | **3.54** | head tree N=64 | 2.60 | index k=16 | 2.01 |
| 0.0 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=16 | 2.01 | **2.01** | head conf>=0.3 k<=16 | 1.17 | index k=16 | 2.01 |
| 0.0 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, body only (output stage free; e.g. done on the GPU) | head tree N=8 + index chain 16 | 2.88 | **2.31** | head tree N=8 | 1.65 | index k=16 | 2.01 |
| 0.0 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | head tree N=8 + index chain 16 | 2.88 | **2.37** | head tree N=8 | 1.69 | index k=16 | 2.01 |
| 0.0 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=16 | 2.01 | **2.01** | head conf>=0.3 k<=16 | 1.15 | index k=16 | 2.01 |
| 0.01 | c_0 = 5 ms | free head (upper bound) | fused tree N=32 | 3.20 | **2.44** | head tree N=16 | 1.93 | index k=8 | 1.82 |
| 0.01 | c_0 = 5 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=8 | 1.96 | **1.82** | head conf>=0.7 k<=16 | 0.74 | index k=8 | 1.82 |
| 0.01 | c_0 = 5 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=8 | 1.96 | **1.82** | head conf>=0.3 k<=16 | 1.07 | index k=8 | 1.82 |
| 0.01 | c_0 = 5 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=8 | 1.96 | **1.82** | head conf>=0.3 k<=16 | 1.10 | index k=8 | 1.82 |
| 0.01 | c_0 = 5 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=8 | 1.96 | **1.82** | head conf>=0.7 k<=16 | 0.71 | index k=8 | 1.82 |
| 0.01 | c_0 = 10 ms | free head (upper bound) | fused tree N=32 | 3.20 | **2.44** | head tree N=16 | 1.93 | index k=8 | 1.82 |
| 0.01 | c_0 = 10 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=8 | 1.96 | **1.82** | head conf>=0.7 k<=16 | 0.91 | index k=8 | 1.82 |
| 0.01 | c_0 = 10 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=8 | 1.96 | **1.82** | head conf>=0.1 k<=16 | 1.25 | index k=8 | 1.82 |
| 0.01 | c_0 = 10 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=8 | 1.96 | **1.82** | head conf>=0.1 k<=16 | 1.28 | index k=8 | 1.82 |
| 0.01 | c_0 = 10 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=8 | 1.96 | **1.82** | head conf>=0.7 k<=16 | 0.89 | index k=8 | 1.82 |
| 0.01 | c_0 = 20 ms | free head (upper bound) | fused tree N=32 | 3.20 | **2.44** | head tree N=16 | 1.93 | index k=8 | 1.82 |
| 0.01 | c_0 = 20 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=8 | 1.96 | **1.82** | head conf>=0.5 k<=16 | 1.04 | index k=8 | 1.82 |
| 0.01 | c_0 = 20 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=8 | 1.96 | **1.82** | head conf>=0.05 k<=16 | 1.42 | index k=8 | 1.82 |
| 0.01 | c_0 = 20 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=8 | 1.96 | **1.82** | head conf>=0.05 k<=16 | 1.44 | index k=8 | 1.82 |
| 0.01 | c_0 = 20 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=8 | 1.96 | **1.82** | head conf>=0.7 k<=16 | 1.02 | index k=8 | 1.82 |
| 0.01 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | free head (upper bound) | fused tree N=32 | 3.20 | **2.44** | head tree N=16 | 1.93 | index k=8 | 1.82 |
| 0.01 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=8 | 1.96 | **1.82** | head conf>=0.3 k<=16 | 1.16 | index k=8 | 1.82 |
| 0.01 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, body only (output stage free; e.g. done on the GPU) | head tree N=8 + index chain 16 | 2.88 | **1.97** | head tree N=6 | 1.56 | index k=8 | 1.82 |
| 0.01 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | head tree N=8 + index chain 16 | 2.88 | **2.01** | head tree N=8 | 1.59 | index k=8 | 1.82 |
| 0.01 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=8 | 1.96 | **1.82** | head conf>=0.3 k<=16 | 1.15 | index k=8 | 1.82 |
| 0.02 | c_0 = 5 ms | free head (upper bound) | fused tree N=6 | 2.38 | **2.12** | head tree N=8 | 1.77 | index k=4 | 1.72 |
| 0.02 | c_0 = 5 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.72** | head conf>=0.7 k<=16 | 0.74 | index k=4 | 1.72 |
| 0.02 | c_0 = 5 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=4 | 1.85 | **1.72** | head conf>=0.3 k<=16 | 1.07 | index k=4 | 1.72 |
| 0.02 | c_0 = 5 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=4 | 1.85 | **1.72** | head conf>=0.3 k<=16 | 1.09 | index k=4 | 1.72 |
| 0.02 | c_0 = 5 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.72** | head conf>=0.7 k<=16 | 0.71 | index k=4 | 1.72 |
| 0.02 | c_0 = 10 ms | free head (upper bound) | fused tree N=6 | 2.38 | **2.12** | head tree N=8 | 1.77 | index k=4 | 1.72 |
| 0.02 | c_0 = 10 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.72** | head conf>=0.7 k<=16 | 0.91 | index k=4 | 1.72 |
| 0.02 | c_0 = 10 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=4 | 1.85 | **1.72** | head conf>=0.2 k<=16 | 1.24 | index k=4 | 1.72 |
| 0.02 | c_0 = 10 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=4 | 1.85 | **1.72** | head conf>=0.1 k<=16 | 1.27 | index k=4 | 1.72 |
| 0.02 | c_0 = 10 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.72** | head conf>=0.7 k<=16 | 0.89 | index k=4 | 1.72 |
| 0.02 | c_0 = 20 ms | free head (upper bound) | fused tree N=6 | 2.38 | **2.12** | head tree N=8 | 1.77 | index k=4 | 1.72 |
| 0.02 | c_0 = 20 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.72** | head conf>=0.5 k<=16 | 1.03 | index k=4 | 1.72 |
| 0.02 | c_0 = 20 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=4 | 1.85 | **1.72** | head conf>=0.05 k<=16 | 1.40 | index k=4 | 1.72 |
| 0.02 | c_0 = 20 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=4 | 1.85 | **1.72** | head conf>=0.05 k<=16 | 1.42 | index k=4 | 1.72 |
| 0.02 | c_0 = 20 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.72** | head conf>=0.7 k<=16 | 1.01 | index k=4 | 1.72 |
| 0.02 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | free head (upper bound) | fused tree N=6 | 2.38 | **2.12** | head tree N=8 | 1.77 | index k=4 | 1.72 |
| 0.02 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.72** | head conf>=0.3 k<=16 | 1.16 | index k=4 | 1.72 |
| 0.02 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, body only (output stage free; e.g. done on the GPU) | fused k=4 | 2.25 | **1.77** | head conf>=0.05 k<=16 | 1.50 | index k=4 | 1.72 |
| 0.02 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | fused k=4 | 2.25 | **1.80** | head tree N=4 | 1.52 | index k=4 | 1.72 |
| 0.02 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.72** | head conf>=0.3 k<=16 | 1.14 | index k=4 | 1.72 |
| 0.05 | c_0 = 5 ms | free head (upper bound) | fused k=4 | 2.25 | **1.88** | head conf>=0.05 k<=16 | 1.56 | index k=4 | 1.56 |
| 0.05 | c_0 = 5 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.56** | head conf>=0.7 k<=16 | 0.74 | index k=4 | 1.56 |
| 0.05 | c_0 = 5 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=4 | 1.85 | **1.56** | head conf>=0.3 k<=16 | 1.05 | index k=4 | 1.56 |
| 0.05 | c_0 = 5 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=4 | 1.85 | **1.56** | head conf>=0.3 k<=16 | 1.08 | index k=4 | 1.56 |
| 0.05 | c_0 = 5 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.56** | head conf>=0.7 k<=16 | 0.70 | index k=4 | 1.56 |
| 0.05 | c_0 = 10 ms | free head (upper bound) | fused k=4 | 2.25 | **1.88** | head conf>=0.05 k<=16 | 1.56 | index k=4 | 1.56 |
| 0.05 | c_0 = 10 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.56** | head conf>=0.7 k<=16 | 0.91 | index k=4 | 1.56 |
| 0.05 | c_0 = 10 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=4 | 1.85 | **1.56** | head conf>=0.2 k<=16 | 1.21 | index k=4 | 1.56 |
| 0.05 | c_0 = 10 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=4 | 1.85 | **1.56** | head conf>=0.2 k<=16 | 1.23 | index k=4 | 1.56 |
| 0.05 | c_0 = 10 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.56** | head conf>=0.7 k<=16 | 0.88 | index k=4 | 1.56 |
| 0.05 | c_0 = 20 ms | free head (upper bound) | fused k=4 | 2.25 | **1.88** | head conf>=0.05 k<=16 | 1.56 | index k=4 | 1.56 |
| 0.05 | c_0 = 20 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.56** | head conf>=0.7 k<=16 | 1.03 | index k=4 | 1.56 |
| 0.05 | c_0 = 20 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=4 | 1.85 | **1.56** | head conf>=0.1 k<=16 | 1.35 | index k=4 | 1.56 |
| 0.05 | c_0 = 20 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=4 | 1.85 | **1.56** | head conf>=0.1 k<=16 | 1.36 | index k=4 | 1.56 |
| 0.05 | c_0 = 20 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.56** | head conf>=0.7 k<=16 | 1.01 | index k=4 | 1.56 |
| 0.05 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | free head (upper bound) | fused k=4 | 2.25 | **1.88** | head conf>=0.05 k<=16 | 1.56 | index k=4 | 1.56 |
| 0.05 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.56** | head conf>=0.3 k<=16 | 1.14 | index k=4 | 1.56 |
| 0.05 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, body only (output stage free; e.g. done on the GPU) | fused tree N=3 | 2.13 | **1.62** | head conf>=0.05 k<=16 | 1.43 | index k=4 | 1.56 |
| 0.05 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | fused k=4 | 2.25 | **1.65** | head conf>=0.05 k<=16 | 1.45 | index k=4 | 1.56 |
| 0.05 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=4 | 1.85 | **1.56** | head conf>=0.3 k<=16 | 1.12 | index k=4 | 1.56 |
| 0.1 | c_0 = 5 ms | free head (upper bound) | fused k=4 | 2.25 | **1.62** | head conf>=0.05 k<=16 | 1.44 | index k=2 | 1.41 |
| 0.1 | c_0 = 5 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=2 | 1.68 | **1.41** | head conf>=0.7 k<=16 | 0.73 | index k=2 | 1.41 |
| 0.1 | c_0 = 5 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=2 | 1.68 | **1.41** | head conf>=0.5 k<=16 | 1.03 | index k=2 | 1.41 |
| 0.1 | c_0 = 5 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=2 | 1.68 | **1.41** | head conf>=0.3 k<=16 | 1.05 | index k=2 | 1.41 |
| 0.1 | c_0 = 5 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=2 | 1.68 | **1.41** | head conf>=0.7 k<=16 | 0.70 | index k=2 | 1.41 |
| 0.1 | c_0 = 10 ms | free head (upper bound) | fused k=4 | 2.25 | **1.62** | head conf>=0.05 k<=16 | 1.44 | index k=2 | 1.41 |
| 0.1 | c_0 = 10 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=2 | 1.68 | **1.41** | head conf>=0.7 k<=16 | 0.90 | index k=2 | 1.41 |
| 0.1 | c_0 = 10 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=2 | 1.68 | **1.41** | head conf>=0.2 k<=16 | 1.17 | index k=2 | 1.41 |
| 0.1 | c_0 = 10 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | index k=2 | 1.68 | **1.41** | head conf>=0.2 k<=16 | 1.19 | index k=2 | 1.41 |
| 0.1 | c_0 = 10 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=2 | 1.68 | **1.41** | head conf>=0.7 k<=16 | 0.87 | index k=2 | 1.41 |
| 0.1 | c_0 = 20 ms | free head (upper bound) | fused k=4 | 2.25 | **1.62** | head conf>=0.05 k<=16 | 1.44 | index k=2 | 1.41 |
| 0.1 | c_0 = 20 ms | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=2 | 1.68 | **1.41** | head conf>=0.7 k<=16 | 1.02 | index k=2 | 1.41 |
| 0.1 | c_0 = 20 ms | numpy path, body only (output stage free; e.g. done on the GPU) | index k=2 | 1.68 | **1.41** | head conf>=0.2 k<=16 | 1.27 | index k=2 | 1.41 |
| 0.1 | c_0 = 20 ms | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | fused k=2 | 1.93 | **1.40** | head conf>=0.1 k<=16 | 1.29 | index k=2 | 1.41 |
| 0.1 | c_0 = 20 ms | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=2 | 1.68 | **1.41** | head conf>=0.7 k<=16 | 1.00 | index k=2 | 1.41 |
| 0.1 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | free head (upper bound) | fused k=4 | 2.25 | **1.62** | head conf>=0.05 k<=16 | 1.44 | index k=2 | 1.41 |
| 0.1 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, exact 49,152-way argmax, 1 CPU thread (measured) | index k=2 | 1.68 | **1.41** | head conf>=0.3 k<=16 | 1.11 | index k=2 | 1.41 |
| 0.1 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, body only (output stage free; e.g. done on the GPU) | fused k=2 | 1.93 | **1.48** | head conf>=0.1 k<=16 | 1.35 | index k=2 | 1.41 |
| 0.1 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax) | fused k=2 | 1.93 | **1.49** | head conf>=0.1 k<=16 | 1.36 | index k=2 | 1.41 |
| 0.1 | c_0 = this cloud CPU, 4 threads (measured 37.4 ms) | PyTorch path, exact argmax, 1 CPU thread (measured) | index k=2 | 1.68 | **1.41** | head conf>=0.5 k<=16 | 1.10 | index k=2 | 1.41 |

### Head variants: quality (test prompts without an identical store prompt) and cost

| head | trained on | parameters | body mult-adds / drafted token | head alone k=2 | k=4 | k=8 | fused k=16 | fused tree N=64 | µs / drafted token, numpy, 1 thread: exact argmax | 4,096-token shortlist | body only | µs per emitted token (state hand-over) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `t576` | 776,834 positions, 6 epochs | 4,096,320 | 4,091,904 | 1.642 | 1.775 | 1.823 | 2.539 | 3.544 | 11972 | 1441 | 1665 | 385 |
| `b256` | 776,834 positions, 6 epochs | 1,100,096 | 1,097,728 | 1.581 | 1.681 | 1.713 | 2.434 | 3.409 | 3730 | 631 | 390 | 131 |
| `mlp576` | 776,834 positions, 6 epochs | 2,768,640 | 2,764,800 | 1.502 | 1.564 | 1.576 | – | – | 8288 | 878 | 526 | 45 |
| `t576h` | 386,507 positions, 6 epochs | 4,096,320 | 4,091,904 | 1.562 | 1.664 | 1.696 | – | – | – | – | – | – |
| `t576all` | 1,355,211 positions, 5 epochs | 4,096,320 | 4,091,904 | 1.616 | 1.736 | 1.775 | – | – | – | – | – | – |

Target, one pass over 1 + k positions with a 150-token cache (ms): 1 threads: k=0 76.4, k=1 97.6, k=2 111.1, k=4 143.5, k=8 205.0, k=16 169.1; 4 threads: k=0 37.4, k=1 44.5, k=2 51.8, k=4 67.0, k=8 78.8, k=16 85.4

### Cheaper output stages for `t576` (100 held-out prompts, 11165 starts, depth 8; mean leading-correct drafted tokens per start)

| output stage | mult-adds | mean leading correct | % of exact | head's argmax recovered |
|---|---|---|---|---|
| exact | 28.31 M | 1.242 | 100.0% | 100.0% |
| freq1024 | 0.59 M | 0.987 | 79.5% | 79.6% |
| freq1024+prompt | 0.61 M | 1.129 | 90.9% | 83.6% |
| freq2048 | 1.18 M | 1.113 | 89.6% | 85.8% |
| freq2048+prompt | 1.20 M | 1.164 | 93.7% | 88.0% |
| freq4096 | 2.36 M | 1.157 | 93.2% | 90.6% |
| freq4096+prompt | 2.38 M | 1.197 | 96.4% | 92.1% |
| freq8192 | 4.72 M | 1.194 | 96.1% | 95.1% |
| freq8192+prompt | 4.74 M | 1.222 | 98.4% | 96.0% |
| freq16384 | 9.44 M | 1.223 | 98.5% | 97.5% |
| freq16384+prompt | 9.45 M | 1.227 | 98.8% | 97.8% |
| freq26485 | 15.26 M | 1.236 | 99.5% | 98.8% |
| freq26485+prompt | 15.27 M | 1.236 | 99.6% | 99.0% |
| lowrank r=16 M=8 data-aware | 0.80 M | 0.370 | 29.8% | 45.7% |
| lowrank r=16 M=32 data-aware | 0.81 M | 0.575 | 46.3% | 62.5% |
| lowrank r=16 M=128 data-aware | 0.87 M | 0.803 | 64.6% | 75.4% |
| lowrank r=32 M=8 data-aware | 1.60 M | 0.525 | 42.3% | 55.6% |
| lowrank r=32 M=32 data-aware | 1.61 M | 0.736 | 59.3% | 72.0% |
| lowrank r=32 M=128 data-aware | 1.67 M | 0.900 | 72.5% | 84.1% |
| lowrank r=64 M=8 data-aware | 3.19 M | 0.735 | 59.2% | 68.5% |
| lowrank r=64 M=32 data-aware | 3.20 M | 1.030 | 82.9% | 84.6% |
| lowrank r=64 M=128 data-aware | 3.26 M | 1.161 | 93.5% | 93.9% |
| lowrank r=128 M=8 data-aware | 6.37 M | 1.079 | 86.9% | 86.0% |
| lowrank r=128 M=32 data-aware | 6.38 M | 1.180 | 95.0% | 95.6% |
| lowrank r=128 M=128 data-aware | 6.44 M | 1.230 | 99.0% | 98.9% |

### Real loop `exp10f_loop_SmolLM2-135M-Instruct_b256@sl4096_k4.json`: head `b256@sl4096`, k = 4, prompts 0..99, 4 threads, head path numpy (folded); cloud CPU child container 4 threads, not target hardware

| config | tokens | passes | tokens/pass | passes in replay | prompts whose pass count differs from replay | prompts differing from greedy reference | tok/s | ratio to greedy (same run) | target ms/pass | drafter ms/pass | drafter µs per head evaluation | alpha in loop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 9607 | 9607 | 1.000 | – | – | 0 | 27.5 | 1.000 | 36.3 | 0.04 | – | – |
| index | 9607 | 5230 | 1.837 | – | – | 0 | 29.5 | 1.071 | 61.8 | 0.49 | – | 0.183 |
| fused | 9607 | 4480 | 2.144 | – | – | 0 | 31.4 | 1.141 | 63.0 | 5.23 | 1357 | 0.187 |

### Real loop `exp10f_loop_SmolLM2-135M-Instruct_t576@sl4096_k2.json`: head `t576@sl4096`, k = 2, prompts 0..99, 4 threads, head path numpy (folded); cloud CPU child container 4 threads, not target hardware

| config | tokens | passes | tokens/pass | passes in replay | prompts whose pass count differs from replay | prompts differing from greedy reference | tok/s | ratio to greedy (same run) | target ms/pass | drafter ms/pass | drafter µs per head evaluation | alpha in loop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 9607 | 9607 | 1.000 | – | – | 0 | 27.6 | 1.000 | 36.2 | 0.04 | – | – |
| index | 9607 | 5746 | 1.672 | – | – | 0 | 33.8 | 1.225 | 49.0 | 0.47 | – | 0.181 |
| fused | 9607 | 5069 | 1.895 | – | – | 0 | 33.5 | 1.215 | 49.7 | 6.79 | 3493 | 0.188 |

### Real loop `exp10f_loop_SmolLM2-135M-Instruct_t576@sl4096_k4.json`: head `t576@sl4096`, k = 4, prompts 0..99, 4 threads, head path numpy (folded); cloud CPU child container 4 threads, not target hardware

| config | tokens | passes | tokens/pass | passes in replay | prompts whose pass count differs from replay | prompts differing from greedy reference | tok/s | ratio to greedy (same run) | target ms/pass | drafter ms/pass | drafter µs per head evaluation | alpha in loop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 9607 | 9607 | 1.000 | – | – | 0 | 27.9 | 1.000 | 35.8 | 0.04 | – | – |
| index | 9607 | 5230 | 1.837 | – | – | 0 | 30.5 | 1.090 | 59.8 | 0.47 | – | 0.175 |
| head | 9607 | 5435 | 1.768 | – | – | 0 | 25.0 | 0.896 | 61.2 | 9.29 | 2400 | 0.184 |
| fused | 9607 | 4372 | 2.197 | – | – | 0 | 30.0 | 1.072 | 62.4 | 10.90 | 2829 | 0.189 |

### Real loop `exp10f_loop_SmolLM2-135M-Instruct_t576_k16_all300.json`: head `t576`, k = 16, prompts 0..299, 4 threads, head path pytorch; cloud CPU child container 4 threads, not target hardware

| config | tokens | passes | tokens/pass | passes in replay | prompts whose pass count differs from replay | prompts differing from greedy reference | tok/s | ratio to greedy (same run) | target ms/pass | drafter ms/pass | drafter µs per head evaluation | alpha in loop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fused | 29757 | 11758 | 2.531 | 11758 | 0 | 0 | 19.2 | – | 75.5 | 56.55 | 3815 | – |
| ftree64 | 29757 | 8416 | 3.536 | 8416 | 0 | 0 | 12.6 | – | 129.2 | 151.28 | 3860 | – |

### PREDICTION: speed ratio vs cost of one head evaluation (fraction of a target pass); policy chosen on held-out, ratio on test

| alpha | break-even head cost | head cost 0.0 | head cost 0.005 | head cost 0.01 | head cost 0.02 | head cost 0.05 | head cost 0.1 | index only |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.079 | 3.54 (fused tree N=64) | 3.02 (head tree N=32 + index chain 16) | 2.80 (head tree N=16 + index chain 16) | 2.59 (head tree N=8 + index chain 16) | 2.25 (head tree N=8 + index chain 16) | 2.01 (index k=16) | 2.01 |
| 0.01 | 0.067 | 2.44 (fused tree N=32) | 2.31 (head tree N=8 + index chain 16) | 2.26 (head tree N=8 + index chain 16) | 2.17 (head tree N=8 + index chain 16) | 1.92 (head tree N=8 + index chain 16) | 1.82 (index k=8) | 1.82 |
| 0.02 | 0.052 | 2.12 (fused tree N=6) | 2.06 (fused tree N=6) | 2.00 (fused tree N=6) | 1.93 (fused k=4) | 1.73 (fused k=4) | 1.72 (index k=4) | 1.72 |
| 0.05 | 0.059 | 1.88 (fused k=4) | 1.85 (fused k=4) | 1.81 (fused k=4) | 1.75 (fused k=4) | 1.59 (fused tree N=3) | 1.56 (index k=4) | 1.56 |
| 0.1 | 0.074 | 1.62 (fused k=4) | 1.59 (fused k=2) | 1.58 (fused k=2) | 1.54 (fused k=2) | 1.46 (fused k=2) | 1.41 (index k=2) | 1.41 |

<!-- TABLES END -->
