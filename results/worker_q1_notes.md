# Worker q1 — surprisal-gated computation: spend the core only where the counts are unsure

Branch `main-io9rgj-q1`. **IN PROGRESS: this file is rewritten as runs finish; sections marked "pending" have no numbers yet.** All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**, one thread. One seed per model. Nothing was tuned on the evaluation set.

Headline numbers are on the **clean** evaluation stories (the 1,289 of w7's 1,891 evaluation stories that are not in the train file; see "Data contamination"); the strict subset and the contaminated all-stories number are beside them in every table of `results/q1_tables.md`.

## Answer so far (10:00 UTC; d=128, 40M gradient tokens; clean stories)

Plain two-level references in this container (bits/byte clean; multiply-adds per token without the tail): no core 0.9611 (8.3k); 1 layer 0.7451 (205k); 2 layers 0.7248 (402k; reproduces w7's run: 0.7010 on all stories, as w7).

**One-layer core: tokens that must run the core, by cheap exit**

| cheap exit | cheap exit alone, bits/byte | for the plain 1-layer model's bits/byte | for +0.005 | for +0.01 | multiply-adds saved (head-only) at equal / +0.005 / +0.01 |
|---|---|---|---|---|---|
| the brief's: token embedding + count features (`g_is`) | 0.956 | 89–90% | 82–84% | 76–80% | 1.26–1.27× / 1.34–1.38× / 1.41–1.48× |
| + trigger features (`g_isE`) | 0.787 | 71–78% | 52–65% | 39–52% | 1.43–1.56× / 1.71–2.07× / 2.08–2.71× |
| + trigger features + small MLP (`g_isEM`) | 0.758 | 25–50% | 8–21% | 1–4% | 1.61–2.43× / 2.65–3.75× / 4.31–4.68× |
| same, with the combined head at full positions (`g_isEMc`) | 0.758 | 17–29% | 6–14% | 1–3% | 2.25–2.92× / 3.09–3.91× / 4.41–4.68× |

(first number of each range: learned gate with a per-token bias; second: threshold on the cheap head's top probability; values interpolated linearly between measured points; the strict subset gives the same fractions within 0.02.)

**Two-layer core** (`g_iiisEM`, static keys/values, trigger + MLP cheap exit; reference = plain 2-layer model, 0.7248): equal bits/byte with 30–42% of the tokens in the core (2.2–2.8× fewer multiply-adds), +0.005 with 22–33% (2.6–3.5×), +0.01 with 15–24% (3.3–4.4×). Its full exit alone is 0.7073, i.e. better than the plain 2-layer model.

1. **With the cheap exit of the brief the core is needed almost everywhere.** The gain of the core is spread over the tokens, not concentrated: the cheap head is above 0.9 confidence on only 5% of tokens although it is right on 41%, and in the 0.5–0.9 band (26% of tokens), where both exits pick the same greedy token 90% of the time, the core still saves 0.45 bit per token. Of the 1.26× at equal bits/byte, 1.14× is the static keys/values (the two-exit model with the core always on costs 180.5k), not skipping.
2. **A gate on cheap features cannot find the tokens that need the core.** Rank correlation between a gate's score and the realised gain of the full exit: 0.28 (top probability) to 0.35 (learned gate); with the stronger cheap exits 0.06–0.14. The learned gate is nevertheless worth having: it reaches the same bits/byte with 0.1–0.25 fewer tokens in the core than the top-probability threshold.
3. **What moves the curve is a better cheap exit**, and two additions that need no attention do most of it: three exponential averages over the context of per-token table rows ("trigger features": rows and adds only), and a small MLP (2·d·128 multiply-adds, what option (i) pays at a skipped position just for keys/values). With both, the cheap exit alone is 0.013 bits/byte behind the plain 1-layer model at one fifth of its multiply-adds, and **a model with no core at all trained the same way (`g_L0EM`) reaches 0.7579**.
4. **The cheap head is not wasted where the core runs**: averaging its scores with the full exit's (the "combined head", chosen weight 0.6, no retraining, 65 multiply-adds) lowers the loss at full positions from 0.7410 to 0.7324.
5. **The trigger features also help the core itself**: a plain 1-layer model with them in its input (`ref_L1F`) reaches 0.7155, better than the plain 2-layer model (0.7248) at half the multiply-adds. A two-exit model on that core is running (`g_isFEM`).
6. The cached summary of the last full state (the brief's optional input) helps the brief's cheap exit a lot (at 30% full tokens 0.785 instead of 0.848) but is dominated by the trigger features and adds little on top of them.
7. **Which tokens go to the core** (`g_isEM`, learned gate at the equal-bits/byte point, 25%): two thirds of the tokens that follow a sentence end, nearly all that follow "the", "The", "But" or a closing quote; almost none after "in", "up", "time", "play", "found". The core is needed where the next token is a content word chosen by the story so far.
8. **Measured decoding (one session, this host, clean prompts, every configuration checked token for token against the reference decoders; `g_isEM`, 1-layer core):** head-only greedy, equal bits/byte: 42.4k tok/s against 23.8k for the plain 1-layer model (1.8×); at +0.005: 72.3k (3.0×); no core: 130k (5.4×, +0.013). **Exact greedy gains much less: 24.7k against 21.1k at equal bits/byte (1.2×), 31.9k at +0.005 (1.5×)**, because once the core is skipped the full-vocabulary tail product (needed on 5–6% of generated tokens, 150–350 µs each on this host) is most of the time. Pass-to-pass variation on this host is ±20–40%.
9. Still running: the brief's options (i) and (ii), d=256, a longer budget, WikiText, the final timing session.

## Status log (UTC, 2026-12-22)

- 02:19 start. `bash experiments/setup_tinystories.sh` finished at 02:35 and printed **"TinyStories data identical to the reference"** (that is the raw, contaminated data: see below); index over 200M tokens built in 111 s, 0.812 GB, peak RSS 8.86 GB.
- 02:45 code + tests written; 03:10 cheap-exit design mini-runs done.
- 03:29 **the container was restarted and came back on a different host** (CPU reported as Xeon 2.80 GHz with 1 MiB L2 per core instead of Xeon 2.10 GHz with 2 MiB L2; kernel build changed). All processes were lost, files survived. The 1-layer reference run was at step ~4,750 of 4,882 and had to be redone. Training steps are 1.5–2.5× slower on the new host and the compiled engine about 3× slower (a 1-layer d=128 step takes ~30–35 µs instead of ~10–14 µs). After this, training saves its full state every 500 steps and resumes (verified: a killed-and-resumed run reproduces the uninterrupted run bit for bit), the queue commits and pushes after every run, and two queues of 2 threads run side by side (measured: 1.2× the throughput of one 4-thread run).
- 06:02 **data contamination notice** from the parent (my turn was interrupted to deliver it; a timing session running at that moment was lost). Applied without rebuild, as `experiments/tasks/COMMON.md` on `main-io9rgj` allows; details below.
- 07:45 d=128 1-layer family done with the brief's cheap exit, with the cached summary, with trigger features and with both.

## Data contamination: what is and is not affected

Checked in this container at the token level (`experiments/q1f_dups.py` → `results/q1_dups.json`): 602 of the 1,891 evaluation stories are identical to a train story (exactly the parent's flags, `results/tinystories_eval_v1_flags.json`), 502 of them inside my index slice; 15.1% of train stories repeat an earlier one; 11.2% of the gradient-slice stories (11.5% of its tokens) also occur in the index slice; 13.0% of my held-out slice lies in stories that are in the index slice.

- **Evaluation (fixed):** every number is computed on the clean stories (dup = 0: 1,289 stories, 1,042,199 bytes; headline), on the strict ones (dup = 0 and near = 0: 1,133 stories, 915,266 bytes) and on all 1,891 (contaminated, for the record only). Same bits/byte convention as the reference table, restricted to the stories of the subset. Runs scored before the notice were re-scored from their saved per-position dumps (`experiments/q1g_rescore.py`), no retraining.
- **Gate thresholds and learned gates (fixed):** chosen on held-out stories of the train stream that do not occur in the index slice (86.8% of the held-out slice).
- **Timing prompts (fixed):** from evaluation stories with dup = 0.
- **Training (not fixed, the remaining flaw):** index = raw train stream [0, 200M), gradient windows from [200M, 260M); 11.2% of the gradient-slice stories have a verbatim copy inside the index, so on those windows the count features contain the target's own continuation. Every model here, plain or two-exit, is therefore taught to trust the counts a little more than clean text warrants, which works against all of them on clean text and may favour the count-heavy cheap exit in training. All comparisons in these notes are between models trained on the same stream in this container; absolute numbers are not comparable with the clean rebuild of worker p0.
- The size of the effect on my models: plain 1-layer 0.7192 on all stories against 0.7451 clean and 0.7628 strict; zero-layer 0.9178 / 0.9611 / 0.9820. The count-heavy model gains more from the memorised stories (0.043) than the 1-layer model (0.026), as the notice predicted.

## What was built

| File | What |
|---|---|
| `implementations/gated_lm.py` | `GatedHead`: the two-level short-list model of `escape_lm.py` with a second, cheap exit. `exits=1` is exactly `escape_lm.Head` (same parameter names, same initialisation for a seed, same log-probabilities and gradients: tested). Fast exact loss: candidate scores from a compiled gather-dot kernel with a hand-written backward pass, tail softmax only where the target is outside the list (the same function as `Head.logp`, 2.4–2.8× faster per step on the first host). Options: keys/values `std` / `static` / `mix`, exit after layer 0 or 1, cached summary (`summ`), trigger features in the cheap exit (`cema`) or in the core's input (`fema`), small MLP in the cheap exit (`cmlp`). |
| `implementations/gated_tools.py` | scoring of a token stream with both exits and all gate features, evaluation subsets, gates (`Gate`), cost model, PyTorch reference decoders used by the tests |
| `implementations/tiny_infer_gated.py` | compiled single-stream engine for the gated model (extends `tiny_infer_fast.py`, which is unchanged): exact greedy decoding, tail on demand, int8-screened tail, all options above |
| `experiments/q1a_train.py` | training (plain and two-exit), resumable, leak check before the first step, final scoring of the evaluation set (clean / strict / all) and of the held-out train slice |
| `experiments/q1b_curves.py` | gates and the compute/quality curve on clean / strict / all |
| `experiments/q1c_decode.py`, `q1_timing.sh` | one timing session, plain and gated models interleaved, training queues paused |
| `experiments/q1d_table.py` | all tables → `results/q1_tables.md`, `results/q1_summary.json` |
| `experiments/q1f_dups.py`, `q1g_rescore.py`, `q1h_wt_overlap.py` | duplicate statistics, re-scoring on clean stories, WikiText test tokens outside 32-token spans that are verbatim in train |
| `tests/test_gated.py` | 62 tests (100–180 s): plain mode equals `escape_lm.Head`; every exit and the gated mixture sum to 1 over the vocabulary; causality of distributions and gate decisions; the compiled engine reproduces the PyTorch model's teacher-forced predictions, gate decisions and free-running exact greedy tokens for every option; the compiled gate scan equals the PyTorch one |

No existing file was changed; nothing under `research/` was touched. `results/tinystories_eval_v1_flags.json` is the parent's file, copied from `origin/main-io9rgj`.

## Design as built

One network, two exits, one short-list head (the same 64 candidates from the count index and the same tied embedding matrix E for candidate scores and for the tail). For a context c:

- **full exit**: hidden state after all L layers, exactly the plain two-level model.
- **cheap exit**: `hc = LN_c(E[token] + pos + D[token] + LEV[order of the longest matched context])`: two table rows and a LayerNorm, no matrix product. `D` (a per-token correction of the shared embedding, zero at start) and `LEV` (4 rows) are the only additions; the cheap exit has its own escape unit and its own five prior scalars. A 6M-token check showed that without `D` and `LEV` the cheap exit's loss pulls the shared embedding and costs the full exit 0.06 bits/token; with them the full exit equals the plain model.
- **gate** g(c) ∈ {cheap, full}: a deterministic function of the cheap head's outputs and the count features only, never of the target, so P(w | c) = P_g(c)(w | c) is a proper distribution (tested: sums to 1, causal). Both exits get the exact log-likelihood at every position in training; the gate is fitted afterwards.
- **exact greedy decoding**: per position, shortlist lookup → cheap hidden state → cheap head → gate; then either the cheap exit's exact-greedy rule or the remaining layers and the full exit's (tail on demand in both, as in `generate_escape_fast`).

**The attention cache** (what a skipped position owes to later positions):

| option | what a skipped position does | multiply-adds at a skipped / full position (d=128) |
|---|---|---|
| (i) 1 layer, standard keys/values | computes its key and value from the embedding, W_kv·LN(x0) | 8.3k + 32.8k / 205k + 8.3k |
| (ii) 2 layers, exit after layer 1 | runs layer 1, computes layer 2's key/value from its output | 8.3k + 197k + 32.8k / 401k + 8.3k |
| (iii) **static keys/values** | nothing: in every layer the key/value of a position is `W_kv·LN_kv(E[token]) + PKV[position]`, a table row per token; the same for full positions | 8.3k / 10d² per layer + 8.3k (172k at 1 layer) |
| (iii, literal) `mix` | layer 2 reads standard keys/values from full positions and static ones from skipped positions; the full exit then depends on the gate pattern | implemented and tested, not run |

Static keys/values make the full exit independent of which earlier positions were skipped (training is one parallel pass, the curve is a post-processing of one scoring pass), remove the W_k, W_v products at full positions too (10d² instead of 12d² per layer), and cost nothing in quality at one layer: the full exit of the static two-exit model is 0.7417 against 0.7451 for the plain standard model.

**Cheap-exit extensions (beyond the brief; off in the brief's configurations):**

- *Cached summary of the last full state* (`summ`): the cheap exit's input also gets `U·hf(t') + AGE[t − t' − 1]`, t' the most recent earlier position that ran the core. One d×d product per FULL position, vector adds at skipped ones. The cheap exit, hence the gate, then depends on earlier gate decisions; the gate is evaluated left to right (still a deterministic function of the context). In training the pattern comes from the model's own top-probability gate scanned without gradient with a random threshold per sequence, so every operating point is trained. `summ=1` lets the cheap exit's loss train the full state (this cost the full exit 0.011 bits/byte), `summ=2` reads it only (no cost).
- *Trigger features* (`cema=3`): `ema_k(t) = λ_k·ema_k(t−1) + B_k[token_t]`, λ = 0.7, 0.9, 0.98, B_k three V×d tables (zero at start), all three added to the cheap exit's input. 3 row reads and 3·d multiply-adds per token, 12 MB of tables at d=128. A fixed-decay bag of the context in the style of FOFE / trigger models; it supplies the long-range information (names, objects of the story) that the count index, limited to 3 tokens, cannot.
- *Small MLP* (`cmlp=H`): `c ← c + W2·gelu(W1·LN(c))` before the cheap exit's LayerNorm, 2·d·H multiply-adds (32.8k at d=128, H=128: what option (i) pays at a skipped position for keys/values).

**Gates** (`q1b_curves.py`): threshold on the cheap head's top probability (`top`), on its entropy, a net on count features only, linear / MLP / MLP + per-token bias (`mlptok`) regressions of the full exit's gain on 17 scalar features of the cheap head and the index, an analysis-only net that also reads the cheap hidden state, and the oracle (the realised gain, not a valid gate). Learned gates are least-squares regressions of log P_full(y) − log P_cheap(y), fitted on even 100k-token chunks of the held-out slice; thresholds for each target fraction come from the odd chunks.

## Leak safety

Index = train[0, 200M); gradient windows from train[200M, 260M); held-out slice = 15 chunks of 100k tokens spread evenly over train[260M, end) (the corpus is not homogeneous along its length: 40k-token slices differ by up to 1 bit/token at initialisation, so a spread slice is used instead of a contiguous one); evaluation set = w7's 1,891 validation stories, of which only the clean ones count. Every run records, before the first update, the training-style loss on gradient windows, held-out windows and index windows: for the 1-layer two-exit model 5.15 / 5.16 / 4.61 bits/token for the full exit (gradient ≈ held-out, index lower, as it must be), and at the end of training 3.21 / 3.20 / 2.80. (The first update itself moves the loss by several tenths of a bit, because Adam's first steps shrink the escape probability from 0.54; this is why 06d's "step 0" rows look like a train/eval mismatch.) The duplicate stories are the exception to this separation, as stated above.

## Results

Tables with every number: `results/q1_tables.md`, generated by `experiments/q1d_table.py`. Summary tables of this section: pending.

## Commands

```
bash experiments/setup_tinystories.sh                         # raw data; "identical to the reference"
.venv/bin/python experiments/q1f_dups.py                      # duplicate statistics + held-out flags (26 s)
nohup bash experiments/q1_queue_mini.sh &                     # 6M-token cheap-exit design runs
nohup bash experiments/q1_queue_main.sh A >> logs/q1_queue_A.log 2>&1 &     # all 40M-token runs and curves, two queues,
nohup bash experiments/q1_queue_main.sh B >> logs/q1_queue_B.log 2>&1 &     #   restartable (the exact arguments are in the script)
nohup bash experiments/q1_timing.sh TAG "machine" plain=... gated=... &     # one timing session, queues paused
.venv/bin/python experiments/q1g_rescore.py                   # clean / strict numbers for runs scored before the notice
.venv/bin/python experiments/q1d_table.py > results/q1_tables.md
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m pytest tests -q
```
