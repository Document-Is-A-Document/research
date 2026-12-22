# Worker p5 — a global trunk that runs once every K tokens + the tiny local decoder

Branch `main-io9rgj-p5`. All timings: **cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware**.
One seed per model. Status: IN PROGRESS (this file is rewritten after every finished step; the last section says what is running).

## Data contamination: what it is, what was done here (read first)

The parent's notice (DATA CONTAMINATION NOTICE in `experiments/tasks/COMMON.md` on `main-io9rgj`, read at 06:02 UTC; three cross-session messages about it reached this session only then) says that 602 of the 1,891 evaluation stories occur verbatim in the raw train file and hence in the n-gram index. **Verified here**: `experiments/06a1_eval_v1_flags.py` re-run on this container's raw files gives the same flags as the parent's `results/tinystories_eval_v1_flags.json` (602 duplicates, 1,289 clean stories with 1,042,199 bytes, 1,133 strict stories with 915,266 bytes).

What follows from it in these notes (the "alternative for work already done on the raw files": no rebuild, no retraining):
- **Every quality number is reported on the CLEAN stories (dup = 0; headline), on the STRICT ones (dup = 0 and near = 0), and on all 1,891 stories labelled "contaminated".** Same convention restricted to the stories of the group (bits of story tokens 2.. / bytes of those stories). Models are re-scored from their checkpoints by `experiments/p5_rescore_clean.py` (the all-stories number must reproduce the training script's stored number, and does); the published models by `experiments/p5_dense_clean_eval.py` (06b's main pass with per-story sums; its all-stories numbers reproduce w7's 0.783 / 0.627 / 0.524, its clean numbers agree with worker p0's "not in train" column 0.776 / 0.620 / 0.515).
- All-stories numbers written before 06:02 UTC (commits up to "interim notes (40M results, ...)") are **contaminated data, superseded**; the result files are kept.
- **Remaining flaw, stated as required:** the models were trained on the raw stream. 11.2% of the stories of the gradient slice train[200M:260M] (40M-token runs) and 12.5% of train[200M:457.9M] (240M-token runs) also occur in the index slice train[:200M] (`results/p5_dev_flags.json`); at those positions the count features contain the target. This teaches every index model here to trust the count prior more than clean text warrants, so it works against all of our models in the comparison with the published ones; it is the same for the tiny model and the trunk models, so comparisons among them are fair. Its size is measured by one extra run (`tiny_40M_graddedup`: the tiny model trained only on gradient stories that are not in the index slice; queued).
- **The dev slice used for every choice is not contaminated by the index**: none of its 1,626 complete stories occurs in the index slice (171 have a copy in train[200M:457.5M], the gradient region of the long runs; the re-scoring also reports dev restricted to the other 1,455 stories).
- **Timing prompts**: the 50 prompts of the 06e protocol are the first 50 evaluation stories, none of which is a duplicate, so the 50-prompt timings stand; the 200-prompt list contained 50 duplicated stories and is now drawn from clean stories only (session s1's 200-prompt numbers are not used).
- Reference numbers on the clean stories, scored here: published 1M 0.7759 (strict 0.7888), 3M **0.6197** (0.6321), 8M 0.5151 (0.5273). The gap between the tiny model at 40M tokens and the 3M model is 0.105 bits/byte on clean stories, not 0.074.

Setup: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"**; 94 existing tests passed; the 200M-token successor index was built in 90 s (0.812 GB, peak RSS 8.86 GB).

## Design as built

Code: `implementations/trunk_lm.py` (model), `implementations/trunk_infer.py` (compiled decoding), `experiments/p5_trunk_train.py`, `experiments/p5_trunk_cpu_inference.py`, `experiments/p5_trunk_diag.py`, `experiments/p5_run_timing.sh`, `tests/test_trunk.py`.

- Blocks of K tokens aligned with the window start. Trunk input for block b: the K token embeddings (the local model's own tied table E, read without gradient) concatenated and mapped by a matrix W_in (K·d → D), plus a block-position embedding. Trunk: pre-norm transformer over block positions (the `Block` of `tiny_lm.py`, D=256, 4 layers, 8 heads), causal, final LayerNorm.
- Injection: the local decoder's input at position t is `E[x_t] + pos[t] + s·P_r·G_{j-1}`, where j is the block of the token being predicted (x_{t+1}), r its place in that block, G_{j-1} the trunk state after blocks 0..j-1 (it has read x_0..x_{jK-1}, all ≤ t), P a matrix D → K·d (one d-vector per place in the block), zero at the start, and s a fixed scale 1/16 = D^-1/2 (why: next section). At r=0 the trunk state already contains the current token; at r=K-1 it is K-1 tokens stale.
- Local decoder: `escape_lm.Head` unchanged (tiny_lm core d=128, 2 layers, 64-candidate shortlist head with count prior, ESCAPE unit, tail). The `Head` object is used as is; only the function producing its hidden states is replaced, so `Head.logp` and every diagnostic of 06d apply literally. Local attention is plain causal attention over the window (T=256 tokens for the trunk models; 128 for the tiny reference).
- K=0 is exactly `escape_lm.Head`; K=1 runs the trunk at every token (a plain larger model under the same head).
- Cost per generated token (multiply-adds, attention over the caches ignored as elsewhere in the repository): `L·12·d² + (Lt·12·D² + 2·K·d·D)/K + 65·d + tail_rate·8192·d`. With d=128, L=2, D=256, Lt=4: local 393k, trunk 3.146M + 0.262M per call = 852k per token at K=4, 459k at K=8.
- Decoding (`trunk_infer.py`): exact greedy. Both networks run through the EXISTING step functions, unchanged (`tiny_infer.step` / `tiny_infer_fast.step_fast`): the local step is given a working copy of the position table whose row t holds `pos[t] + s·P_r·G`, the trunk step a one-row zero "embedding" and a working position table whose row b holds `pos_trunk[b] + W_in[block b]`. The trunk has its own KV cache over blocks and runs once when the last token of a block is known, before the local step of that token. The head code is that of `generate_escape(_fast)`.
- Training loss: `TrunkHead.logp_train` gives the same log-probabilities and gradients as `Head.logp` (tested) but forms the V×d product only at positions whose target is outside the shortlist (7% on TinyStories), and computes the 64 candidate logits with a small compiled kernel instead of gathering a [positions, 64, d] tensor. Same loss, 4.1× faster per step for the tiny model on 4 threads (636 → 155 ms per 8,192 tokens).

## Tests (`tests/test_trunk.py`, 51 tests; whole suite 145 passed)

K=0 equals `Head` bit for bit; every K starts as the tiny model (P=0); training loss and its gradients equal `Head.logp`; the distribution sums to 1 over the vocabulary; **causality**: changing every token after position t leaves the trunk states of complete blocks, the injected vectors, the hidden states and the whole distribution at positions ≤ t unchanged (K=1,2,4,8, with whole and ragged windows), and the injection does react to a token K positions back; **compiled decoding**: both engines reproduce the PyTorch model's exact greedy tokens (K=1,2,4,8; prompts of 1, 5, 8 tokens; escape firing almost always / almost never; with and without the int8 tail screen), their teacher-forced hidden states match PyTorch at every position and differ from the trunk-less pass from the first complete block on; K=0 engines return the tokens of `generate_escape`; re-decoding from any prefix of a greedy continuation continues identically.

## How the trunk's vector has to enter the local decoder (found the hard way; costs nothing at decoding)

The first design added `P_r·G` directly (P zero at the start), with the trunk trained at the local model's learning rate 3e-3 or at 1e-3 / 5e-4, and the trunk reading E with gradient. **All five such runs were worse than the model without a trunk** and were stopped (their curves and step-499 checkpoints are kept: `results/p5_ts_*_aborted.json`). Cause, measured on the step-499 checkpoints (`results/p5_diag_lr_failure.json`): Adam moves every entry of the zero-initialised P by about one learning rate per step whatever the gradient's size, so the injected vector reached rms 1.62 (K=4, 3e-3) against 0.031 for a token embedding and carried no information (dev bits/token 3.994 as trained, 3.995 with the injection zeroed, 3.994 with the trunk states of another window).

Pilots, first 1,000 steps of the 40M-token schedule, identical batches (seed 0, 32 windows of 256 tokens), running training loss in bits/token at steps 250 / 500 / 750 / 1000 and dev loss (first 100k dev tokens) at step 1000:

| Variant (K=4, D=256, 4 layers) | 250 | 500 | 750 | 1000 | dev @1000 |
|---|---|---|---|---|---|
| no trunk, T=256 (`tinyT256_40M`) | 4.078 | 3.820 | 3.652 | 3.548 | 3.677 |
| P zero-init, scale 1, trunk lr 3e-3 (stopped) | 4.214 | 4.176 | – | – | – |
| same, trunk lr 1e-3 (stopped at 1,250) | 4.157 | 4.063 | 3.973 | 3.895 | 4.063 |
| same, trunk lr 5e-4 (stopped) | 4.142 | 4.025 | – | – | – |
| **A: fixed scale 1/16 on the injection, trunk reads E without gradient, trunk lr 1e-3** | 4.082 | 3.814 | 3.636 | 3.528 | **3.645** |
| B: learned scalar gate (starts at 0) on a normally initialised P, otherwise as A | 4.072 | 3.814 | 3.647 | 3.545 | 3.676 |
| C: as A with trunk lr 3e-3 (stopped) | 4.137 | 3.890 | – | – | – |
| D: as A + trunk-only auxiliary loss (weight 0.5; training only) | 4.077 | 3.815 | 3.635 | 3.525 | 3.643 |
| E: as A with scale 1/4 (stopped) | 4.135 | 3.926 | – | – | – |

Variant A is used for every trunk run below (`inj_scale=0.0625 detach_in=1 lr_trunk=1e-3`; the local decoder keeps lr 3e-3 as in 06d). With Adam, the fixed scale is the same as a 16 times smaller learning rate for P alone. The auxiliary loss (D) changed nothing measurable in 1,000 steps and was not used. Not tested: scale 1/16 with gradient into E; scales below 1/16. These choices were made on training loss and the dev slice (the last 400k tokens of the train stream, in neither the index nor the gradient data), never on the evaluation set.

## Results so far (INTERIM, 40M gradient tokens; the long runs and the remaining ablations are still running)

Speed: timing session `s1` (05:36-05:48 UTC, all training jobs stopped with SIGSTOP, everything strictly on one thread including the BLAS behind numba), greedy, 100 new tokens after a 16-token prompt, 50 prompts (all from clean stories), best of 3, two rounds; the range over the two rounds is shown. "Reference engine" = `tiny_infer.step` for ours and the 06f engine for the published models; "fast engine" = `tiny_infer_fast` kernels for ours and the same kernels with the int8-screened output layer for the published models (`experiments/p5_dense_fast_engine.py`, tokens identical to the 06f engine on 50 of 50 prompts).

| Model | bits/byte CLEAN | strict | all (contaminated) | top-1 clean | madds/token | madds/byte | bytes/s reference engine | bytes/s fast engine |
|---|---|---|---|---|---|---|---|---|
| TinyStories-1M (published) | **0.7759** | 0.7888 | 0.7827 | 49.7% | 3,610k | 871k | 4,023-4,260 | 8,583-8,663 |
| TinyStories-3M (published) | **0.6197** | 0.6321 | 0.6269 | 56.9% | 8,006k | 1,932k | 1,847-2,159 | 3,786-3,943 |
| TinyStories-8M (published) | **0.5151** | 0.5273 | 0.5243 | 62.1% | 19,157k | 4,623k | - | - |
| tiny two-level alone, T=128 (`tiny_40M`, exp. 1) | **0.7248** | 0.7424 | 0.7010 | 50.4% | 502k | 120k | 36,447-42,546 | 61,146-76,469 |
| tiny two-level alone, T=256 (`tinyT256_40M`, control) | **0.7288** | 0.7462 | 0.7036 | 50.3% | 496k | 118k | 27,580-37,043 | 70,617-75,853 |
| trunk D=256x4 every K=4 + local d=128 L=2 (`k4_40M`, exp. 2) | **0.7182** | 0.7351 | 0.6929 | 50.8% | 1,346k | 321k | 11,957-13,620 | 14,890-17,573 |
| trunk D=256x4 every K=8 + local d=128 L=2 (`k8_40M`) | **0.7242** | 0.7414 | 0.6986 | 50.4% | 952k | 227k | 18,432-20,547 | 22,467-25,830 |
| plain two-level, FOUR local layers, no trunk, T=128 (`tinyL4_40M`, equal-cost control) | **0.7118** | 0.7292 | 0.6893 | 51.1% | 891k | 212k | not timed yet | not timed yet |

Along the long runs (same 240M-token schedule for all, so equal token counts are comparable; clean / strict bits/byte; learning rate still high at these points):

| Tokens seen | tiny alone (`tiny_240M`) | trunk K=8 (`k8_240M`) | trunk K=4 (`k4_240M`) |
|---|---|---|---|
| 40M | 0.7366 / 0.7544 | 0.7347 / 0.7517 | 0.7285 / 0.7452 |
| 80M | 0.7063 / 0.7236 | 0.7023 / 0.7190 | 0.6957 / 0.7123 |

The trunk's gain grows with training (K=4: 0.0081 at 40M, 0.0106 at 80M; K=8: 0.0019, 0.0040), and so does the width of the channel from the trunk to the local decoder (effective rank of the injection matrix P at 40M / 80M tokens: 25.6 / 39.1 for K=4, 19.9 / 26.9 for K=8, of 256).

- **Equal-cost control: plain depth beats the trunk at 40M tokens.** `tinyL4_40M` is the two-level model with FOUR local layers and no trunk (T=128; 891k multiply-adds per token, about the K=8 trunk model's 952k and two thirds of the K=4 trunk model's 1,346k): **0.7118 clean** (strict 0.7292, all stories 0.6893). That is 0.0130 below the tiny model (12% of the gap to the 3M model), against 0.0066 for the K=4 trunk and 0.0006 for the K=8 trunk. The comparison still mixes window lengths (the trunk models use T=256, which costs the tiny model 0.004); a K=4 trunk run with T=128 is queued to settle that, and the same comparison at 240M tokens is running (`tinyL4_240M` against `k4_240M`; `k8_240M` was paused at 108M tokens to make room, see the last section).
- **Experiment 1 reproduces the reference run**: on all stories 0.70104 bits/byte against w7's 0.70104 (equal to 7 digits; also the last training loss, 3.13671 bits/token), although trained with the cheaper loss: the cheaper loss is the same loss. On clean stories that model scores 0.7248.
- **At 40M tokens the trunk helps little, on clean stories as on all.** K=4: 0.7182 clean, i.e. 0.0066 below the tiny model (6% of the 0.105 between the tiny model and the 3M model) and 0.0106 below the same-setup control without a trunk (0.0111 on strict, 0.0108 on all stories, 0.0111 on the 602 duplicated stories: the gain is the same on memorised and on unseen stories). K=8: 0.7242 (0.0006 below the tiny model, 0.0046 below the control). Longer windows alone do not help the tiny model (0.7288 with T=256 against 0.7248 with T=128 at equal tokens).
- **The trunk costs a factor 2-3 (K=8) to 3-4.4 (K=4) in decoding speed.** In this session the tiny model decodes at 36-43k bytes/s (reference engine) / 61-76k (fast engine); K=4 at 12-14k / 15-18k; K=8 at 18-21k / 22-26k. The trunk's 12.6 MB of weights are streamed from the L3 cache once per call (about 0.7 ms per call in the fast engine), which is why the measured cost is higher than the multiply-add ratio suggests (K=4: 2.7x the tiny model's multiply-adds, 4.1-4.4x its time in the fast engine, 2.7-3.6x in the reference engine).
- This container is slower than w7's for the same code (tiny model 36-43k against 48k bytes/s; 3M model 1.8-2.2k against 2.59k), so only same-session ratios are meaningful: K=8 runs at 8.5-11x the 3M model's bytes/s when both are in the reference-style engines and at 5.7-6.8x when both are in the fast kernels; K=4 at 5.5-7.4x and 3.8-4.6x. Neither is anywhere near the 3M model's quality.
- Compiled decoding is exact on the trained models: for all four models the 100 greedy tokens of both engines equal the PyTorch model's on 5 of 5 prompts, tail-on-demand equals always-tail, the fast engine equals the reference engine, and the K=0 path equals `generate_escape` / `generate_escape_fast`.

**Where the (small) gain comes from** (dev slice, first 150k tokens; `results/p5_diag_k8_40M.json`, `p5_diag_k4_40M.json`, `p5_diag_tinyT256_40M.json`, `p5_where_k4_vs_tinyT256_40M.json`):
- The trained models depend on their trunk, but mostly as a substitute for work the local decoder would otherwise do itself. K=8: 3.014 bits/token as trained, 3.337 with the injected vector zeroed, 3.254 when each window is given the trunk states of another window, against 3.032 for the control without a trunk (net gain 0.018). K=4: 2.989 / 3.786 / 3.416 against 3.032 (net gain 0.043).
- Staleness is not the limit at this budget. Gain over the control by place in the block, K=8: 0.019 / 0.022 / 0.018 / 0.026 / 0.024 / 0.017 / 0.005 / 0.013 bits/token for places 0..7 (place 0: the trunk state includes the previous token; place 7: it is 7 tokens stale); K=4: 0.047 / 0.044 / 0.036 / 0.043.
- The gain sits where the count prior is weak: of K=4's 0.042 bits/token over the control (first 200k dev tokens), 41% comes from the 7.6% of tokens whose true token is not among the 64 candidates (9.74 against 9.97 bits there), 20% from tokens ranked 17th-64th by the count prior, 7% from the 41% of tokens the prior ranks first. By distance from the story start the gain is 0.03-0.07 bits/token everywhere (largest at tokens 16-31).
