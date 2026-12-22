# Worker q1 — surprisal-gated computation: spend the core only where the counts are unsure

Branch `main-io9rgj-q1`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**, one thread. One seed per model. Nothing was tuned on the evaluation set.

## State at stop (10:32 UTC, 2026-12-22; stopped on the coordinator's wrap-up request, about 9.5 hours before the deadline)

**Finished and checked**
- Code and tests (see "What was built"): two-exit model, fast exact loss, compiled gated engine, gates, scoring on clean / strict / all stories. `tests/` passed in full (156 tests) at 08:08 UTC; three tests were added to `tests/test_gated.py` after that (read-only summary, combined head) and passed when run on their own; the last run of that whole file, after the jobs were stopped (10:35 UTC): **65 passed** in 159 s. The other test files of `tests/` were not re-run after 08:08; nothing they cover was changed.
- Runs with a final evaluation (d=128, 40M gradient tokens, TinyStories raw stream, scored on clean / strict / all): plain references `ref_L0`, `ref_L1`, `ref_L2` (reproduces w7's 40M-token run on all stories to four decimals), `ref_L1F`; two-exit models `g_is` (option (iii), 1 layer, the brief's cheap exit), `g_isS`, `g_isE`, `g_isS2E`, `g_isEM`, `g_L0EM`, `g_iiisEM` (2 layers); combined heads `g_isEc`, `g_isEMc`, `g_iiisEMc`; the curve of each two-exit model; 6M-token design runs `mini_*`.
- Decoding: sessions `s0`, `s1` (short) and `L1` (22 configurations of the 1-layer family), every configuration checked token for token against the reference decoders.
- The data contamination notice is applied to everything above (clean = headline).

**Partial (kept, labelled in the file, not used anywhere in these notes)**
- `results/q1_g_i.json`: option (i) (1 layer, standard keys/values, the brief's cheap exit), training stopped near step 2,500 of 4,882; no evaluation.
- `results/q1_g_isFEM.json`: two-exit model whose core also reads the trigger features, stopped near step 4,000 of 4,882; no evaluation.

**Not started (were queued in `experiments/q1_queue_main.sh`)**
- Option (ii) (`g_ii`: 2 layers, exit after layer 1) and option (iii) at 2 layers with the brief's cheap exit (`g_iiis`). So of the three attention-cache options only (iii) has a measured curve; (i) and (ii) are implemented, tested (engine = PyTorch) and costed, not measured.
- Step 4 of the brief: d=256 (`g256FEM`, `ref256_L2F`) and the longer budget (`g_isEM_80M`).
- WikiText-103 (`wt_*`; only the test-overlap mask was computed: 6.4% of test tokens inside 32-token spans that are verbatim in train).
- A smaller plain model as the alternative way to spend less (`ref_d64L1`), the literal option (iii) with mixed keys/values (`kv=mix`, implemented and tested), decoding timings of the 2-layer and combined-head models, a second seed.

**To continue:** `nohup bash experiments/q1_queue_main.sh A >> logs/q1_queue_A.log 2>&1 &` and the same with `B` (finished runs are skipped; the two partial runs resume from their saved state only in this container, since `data/ckpt` is not in git).

Headline numbers are on the **clean** evaluation stories (the 1,289 of w7's 1,891 evaluation stories that are not in the train file; see "Data contamination"); the strict subset and the contaminated all-stories number are beside them in every table of `results/q1_tables.md`.

## Answer at stop (d=128, 40M gradient tokens; clean stories)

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
5. **The trigger features also help the core itself**: a plain 1-layer model with them in its input (`ref_L1F`) reaches 0.7155, better than the plain 2-layer model (0.7248) at half the multiply-adds. So the fractions above are measured against plain models that are not the best 1-layer model available; a two-exit model on the better core (`g_isFEM`) was stopped before its evaluation, and how many tokens need THAT core is not known (its cheap exit would be about 0.04 bits/byte behind, three times the gap of `g_isEM`).
6. The cached summary of the last full state (the brief's optional input) helps the brief's cheap exit a lot (at 30% full tokens 0.785 instead of 0.848) but is dominated by the trigger features and adds little on top of them.
7. **Which tokens go to the core** (`g_isEM`, learned gate at the equal-bits/byte point, 25%): two thirds of the tokens that follow a sentence end, nearly all that follow "the", "The", "But" or a closing quote; almost none after "in", "up", "time", "play", "found". The core is needed where the next token is a content word chosen by the story so far.
8. **Measured decoding (one session, this host, clean prompts, every configuration checked token for token against the reference decoders; `g_isEM`, 1-layer core):** head-only greedy, equal bits/byte: 42.4k tok/s against 23.8k for the plain 1-layer model (1.8×); at +0.005: 72.3k (3.0×); no core: 130k (5.4×, +0.013). **Exact greedy gains much less: 24.7k against 21.1k at equal bits/byte (1.2×), 31.9k at +0.005 (1.5×)**, because once the core is skipped the full-vocabulary tail product (needed on 5–6% of generated tokens, 150–350 µs each on this host) is most of the time. Pass-to-pass variation on this host is ±20–40%.
9. Not answered (see "State at stop"): whether the same holds at d=256, with a longer budget and on WikiText; options (i) and (ii). My expectation for harder text, not a measurement: the brief's cheap exit would do worse still on WikiText (the counts are right on 34% of tokens there instead of 41–50%, and no core cost 0.58 bit/token in M18e), while trigger features should matter at least as much, since Wikipedia articles are topical; whether a small MLP closes the gap to the core there is open.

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
| `experiments/q1i_combine.py`, `q1j_which_tokens.py`, `q1e_notes.py` | combined head at full positions for a trained model (no retraining), description of the tokens a gate sends to the core, compact tables of these notes (`results/q1_notes_tables.md`) |
| `tests/test_gated.py` | 65 tests (100–180 s): plain mode equals `escape_lm.Head`; every exit and the gated mixture sum to 1 over the vocabulary; causality of distributions and gate decisions; the compiled engine reproduces the PyTorch model's teacher-forced predictions, gate decisions and free-running exact greedy tokens for every option; the compiled gate scan equals the PyTorch one |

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

Every number of this section is on the clean stories unless marked; the strict and the contaminated all-stories values of the same quantities are in `results/q1_notes_tables.md` (compact, generated by `experiments/q1e_notes.py`) and `results/q1_tables.md` (everything, `experiments/q1d_table.py`). None of the conclusions changes on the strict subset.

### R1. References in this container (step 1 of the brief)

| model | multiply-adds per token, head-only | bits/byte clean | strict | all (contaminated) | top-1 clean | exact greedy needs tail |
|---|---|---|---|---|---|---|
| plain two-level, no core (`ref_L0`) | 8.3k | 0.9611 | 0.9820 | 0.9178 | 40.6% | 10.6% |
| plain two-level, 1 layer (`ref_L1`) | 204.9k | 0.7451 | 0.7628 | 0.7192 | 49.5% | 9.0% |
| plain two-level, 2 layers (`ref_L2`) | 401.5k | 0.7248 | 0.7424 | 0.7010 | 50.5% | 9.5% |
| plain 1 layer + trigger features in the core's input (`ref_L1F`; not in the brief) | 205.3k | 0.7155 | 0.7331 | 0.6922 | 50.9% | 9.0% |

`ref_L2` is the same model, initialisation and batches as w7's 40M-token run and reproduces it on all stories to four decimals (0.7010 bits/byte, 2.9762 bits/token, top-1 51.17%, tail on 9.65% of positions), on another host and with the fast loss: the trainer is validated. One layer buys 0.216 bits/byte over no core, the second layer 0.020 more.

### R2. The brief's cheap exit: the curve (step 2, option (iii) at one layer, `g_is`)

Cheap exit alone 0.9561, full exit 0.7417 (the plain standard 1-layer model: 0.7451; static keys/values cost nothing).

| target fraction of tokens in the core | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bits/byte, gate = cheap head's top probability | 0.9561 | 0.9098 | 0.8769 | 0.8475 | 0.8235 | 0.8027 | 0.7841 | 0.7682 | 0.7550 | 0.7447 | 0.7417 |
| bits/byte, learned gate (MLP on 17 cheap features + a bias per token) | 0.9561 | 0.8983 | 0.8615 | 0.8325 | 0.8094 | 0.7903 | 0.7742 | 0.7612 | 0.7515 | 0.7444 | 0.7417 |
| bits/byte, oracle (looks at the target: not a model) | 0.9561 | 0.8349 | 0.7796 | 0.7440 | 0.7207 | 0.7063 | 0.6987 | 0.6960 | 0.6971 | 0.7059 | 0.7417 |
| top-1, top-probability gate | 40.6% | 42.2% | 43.6% | 45.0% | 46.2% | 47.3% | 48.2% | 48.9% | 49.4% | 49.5% | 49.6% |
| multiply-adds per token, head-only | 8.3k | 25.4k | 42.5k | 59.5k | 76.7k | 93.5k | 110.8k | 128.4k | 145.9k | 163.1k | 180.5k |

Thresholds come from held-out train stories; the fraction realised on the clean evaluation stories is within 0.01 of the target. The curve is nearly a straight line between the two exits: no knee. Where the gain sits:

| cheap head's top probability | share of tokens | bits/token cheap | bits/token full | gain of the core | both exits pick the same greedy token |
|---|---|---|---|---|---|
| below 0.5 | 68.5% | 4.97 | 3.82 | 1.15 | 49% |
| 0.5–0.9 | 26.3% | 2.27 | 1.82 | 0.45 | 90% |
| above 0.9 | 5.2% | 0.33 | 0.28 | 0.05 | 99.8% |

"The count index already predicts half of the tokens" is true of top-1 (40.6% for the cheap exit, 49.6% for the full one; the two exits agree on the greedy token for 62% of tokens), but being right is not being sure: only 5% of tokens are predicted with more than 0.9, and in the 0.5–0.9 band the core still lowers the loss by 0.45 bit per token although it changes the greedy token on only 10% of them. In bits/byte nearly every token needs the core; for the greedy token about 40% do.

Gates: the rank correlation between a gate's score and the realised gain of the full exit is 0.28 (top probability), 0.27 (entropy), 0.29 (count features only), 0.30 (MLP), 0.35 (MLP + per-token bias), 0.36 (the same reading the cheap hidden state as well). A gate on count features alone is as good as one on the cheap head's confidence; the per-token bias is what helps (which current token it is says more about the need for context than how confident the cheap head is).

### R3. Stronger cheap exits (beyond the brief), one-layer core

| model | cheap exit | cheap exit alone | full exit | cheap path / full path, multiply-adds |
|---|---|---|---|---|
| `g_is` | the brief's | 0.9561 | 0.7417 | 8.3k / 180.5k |
| `g_isS` | + cached summary of the last full state (training the full state) | 0.9627 with no full position before it; 0.7933 under the pattern of the top-probability gate at 0.5 (57% full) | 0.7531 | 8.3k / 196.9k |
| `g_isE` | + trigger features | 0.7872 | 0.7413 | 8.7k / 180.9k |
| `g_isS2E` | + trigger features + read-only summary | 0.7932 with no full position before it; 0.7799 under the same pattern | 0.7408 | 8.7k / 197.2k |
| `g_isEM` | + trigger features + MLP(128) | 0.7576 | 0.7410 | 41.5k / 213.6k |
| `g_L0EM` | the same cheap exit, no core in the model at all | 0.7579 | – | 41.5k |
| `g_isEMc` | `g_isEM` + combined head at full positions (weight 0.6 from held-out data) | 0.7576 | 0.7324 | 41.5k / 213.6k |

Curves (bits/byte at the target fraction of tokens in the core; learned gate unless marked):

| model | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 1 |
|---|---|---|---|---|---|---|---|---|---|
| `g_is` | 0.9561 | 0.8983 | 0.8615 | 0.8325 | 0.8094 | 0.7903 | 0.7742 | 0.7515 | 0.7417 |
| `g_isS`, top-probability gate in the loop (realised fractions 0, 0.02, 0.15, 0.30, 0.45, 0.57, 0.67, 0.82, 1) | 0.9627 | 0.9053 | 0.8198 | 0.7848 | 0.7695 | 0.7617 | 0.7579 | 0.7543 | 0.7531 |
| `g_isE` | 0.7872 | 0.7743 | 0.7663 | 0.7602 | 0.7552 | 0.7512 | 0.7480 | 0.7434 | 0.7413 |
| `g_isS2E`, top-probability gate in the loop (realised 0, 0.02, 0.13, 0.28, 0.43, 0.56, 0.67, 0.83, 1) | 0.7932 | 0.7972 | 0.7798 | 0.7648 | 0.7558 | 0.7506 | 0.7469 | 0.7426 | 0.7408 |
| `g_isEM` | 0.7576 | 0.7495 | 0.7465 | 0.7444 | 0.7430 | 0.7417 | 0.7411 | 0.7406 | 0.7410 |
| `g_isEMc` | 0.7576 | 0.7486 | 0.7444 | 0.7414 | 0.7392 | 0.7374 | 0.7358 | 0.7337 | 0.7324 |

- **Cached summary.** It moves the brief's cheap exit a long way wherever a full position is recent (0.785 instead of 0.848 at 30% full tokens), which says that much of what the core computes at a token is already in the state of the previous full token. But letting the cheap exit's loss train that state costs the full exit 0.011 bits/byte (0.7531 against 0.7417), so the model never reaches the plain model's bits/byte; with the read-only variant the full exit is intact (0.7408).
- **Trigger features.** Three decaying sums of table rows turn the zero-layer exit from 0.956 into 0.787: most of what the 1-layer core adds on this corpus is "which words has this story used", which a fixed-decay bag supplies without attention. It is not a matter of parameters: one or two extra V×d tables for the previous tokens gave 0.02–0.03 bits/token in the 6M-token check, the three trigger tables 0.50. On top of them the summary adds only 0.002–0.003 bits/byte at equal fraction (and complicates training and decoding), so it is not used further.
- **MLP.** A d→128→d residual MLP on the summed features brings the cheap exit to 0.7576, 0.0125 behind the plain 1-layer model and 0.017 behind its own full exit, at 41.5k multiply-adds. The same exit trained without any core beside it (`g_L0EM`) reaches 0.7579: the cheap exit owes nothing to the core.
- **Combined head.** At a full position the cheap head has been evaluated anyway. Averaging its scores into the full exit's (weight chosen on held-out data; the tail stays the full exit's; the result is one two-level distribution with the same exact-greedy rule) takes the full positions from 0.7410 to 0.7324, so the two-exit model with the core always on is 0.013 better than the plain 1-layer model at 4% more multiply-adds, and equal to it with 17–29% of the tokens in the core.

### R4. Speed-up in multiply-adds per token at equal and near-equal bits/byte (step "in the notes" of the brief)

Reference = the plain standard model of the same depth. First value: head-only cost; second: with the full-vocabulary tail at the measured teacher-forced rate of exact greedy; in brackets the fraction of tokens in the core. **All values are linear interpolations between the two neighbouring measured points of the curve** (target fractions 0.05 apart).

| model | gate | equal bits/byte | +0.005 | +0.01 | +0.02 |
|---|---|---|---|---|---|
| `g_is` vs `ref_L1` (0.7451) | top probability | 1.26× / 1.17× (0.90) | 1.34× / 1.22× (0.84) | 1.41× / 1.26× (0.80) | 1.55× / 1.34× (0.72) |
| | learned | 1.27× / 1.18× (0.89) | 1.38× / 1.24× (0.82) | 1.48× / 1.29× (0.76) | 1.67× / 1.39× (0.66) |
| `g_isE` vs `ref_L1` | top probability | 1.43× / 1.26× (0.78) | 1.71× / 1.41× (0.65) | 2.08× / 1.58× (0.52) | 3.26× / 2.04× (0.31) |
| | learned | 1.56× / 1.34× (0.71) | 2.07× / 1.59× (0.52) | 2.71× / 1.85× (0.39) | 4.70× / 2.35× (0.20) |
| `g_isEM` vs `ref_L1` | top probability | 1.61× / 1.37× (0.50) | 2.65× / 1.88× (0.21) | 4.31× / 2.18× (0.04) | 4.94× / 2.20× (0.00) |
| | learned | 2.43× / 1.73× (0.25) | 3.75× / 2.06× (0.08) | 4.68× / 2.18× (0.01) | 4.94× / 2.20× (0.00) |
| `g_isEMc` vs `ref_L1` | top probability | 2.25× / 1.64× (0.29) | 3.09× / 1.92× (0.14) | 4.41× / 2.14× (0.03) | 4.94× / 2.20× (0.00) |
| | learned | 2.92× / 1.83× (0.17) | 3.91× / 2.05× (0.06) | 4.68× / 2.17× (0.01) | 4.94× / 2.20× (0.00) |
| `g_iiisEM` (2 layers) vs `ref_L2` (0.7248) | top probability | 2.20× / 1.84× (0.42) | 2.63× / 2.09× (0.33) | 3.27× / 2.43× (0.24) | 5.33× / 3.21× (0.10) |
| | learned | 2.81× / 2.16× (0.30) | 3.50× / 2.48× (0.22) | 4.40× / 2.82× (0.15) | 6.74× / 3.40× (0.05) |

Two things bound these numbers. (a) The equal-bits/byte point exists because the two-exit models' full exits are slightly better than the plain standard model of the same depth (0.741 against 0.7451 at one layer in four runs; 0.7073 against 0.7248 at two layers); measured against the model's OWN full exit the fractions are larger (table "against the model's own full exit" in `results/q1_notes_tables.md`: `g_isEM` +0.005 with 21–43% of the tokens, +0.01 with 6–17%). (b) With exact greedy decoding the tail product (1.05M multiply-adds on 9% of teacher-forced positions = 94k per token) does not shrink with the gate and caps every 1-layer speed-up at 2.2×.

### R5. Which tokens the gate sends to the core

`g_isEM`, learned gate at the equal-bits/byte point (25% of the tokens in the core), clean stories (`results/q1_which_g_isEM_mlptok_0.25.json`):

| group of positions | share of tokens | sent to the core | mean gain of the core there, bits/token |
|---|---|---|---|
| the current token ends a sentence (. ! ? or a newline) | 10.1% | 66% | 0.21 |
| cheap head's top probability below 0.1 | 2.1% | 79% | 0.38 |
| ... 0.4–0.5 | 12.8% | 23% | 0.06 |
| ... above 0.9 | 10.8% | 5% | 0.004 |
| the true next token is not among the 64 candidates | 7.8% | 51% | 0.38 |
| the true next token is among the 64 candidates | 92.2% | 21% | 0.04 |
| first 16 tokens of a story | 8.3% | 9–11% | 0.03–0.05 |
| later than 64 tokens into a story | 67% | 25–26% | 0.08–0.09 |

Current tokens after which the core nearly always runs: `."`, `?"`, `!"`, newline, `The`, ` the` (98%), ` But` (97%), ` The` (88%); then ` their` 60%, `.` 57%, ` his` 51%. After ` in`, ` do`, ` time`, ` up`, ` play`, ` put`, ` found`, ` down`, ` smiled`, ` see`, `Once`, `One`: never. The core is needed where a new clause starts or a noun phrase opens, i.e. where the next token is a content word that depends on the story so far; inside phrases the counts, the trigger features and the small MLP are enough.

### R6. Decoding in the compiled engine (step 3 of the brief)

`implementations/tiny_infer_gated.py`: per position, shortlist lookup → cheap hidden state → cheap head → gate → (full positions) remaining layers + full head (+ combined head) → exact-greedy rule with the tail on demand. Exactness: every configuration that was timed was first compared token for token with the PyTorch model (`gated_tools.reference_generate`, which re-runs the whole sequence for every new token) on the first 4 prompts × 100 tokens, plain models with the reference engine `tiny_infer.generate_escape`; all identical (0 differences in the 41 configuration checks of the three recorded sessions `s0`, `s1`, `L1`). The unit tests check the same on random models for every option, teacher-forced and free-running.

Session `L1` (`results/q1_decode_L1.json`; this host after the 03:29 restart, one thread, training queues paused; protocol of 06e: 50 prompts of 16 tokens from clean stories, 100 new tokens; best of 5 runs in each of two passes; tokens/s counts the 100 new tokens against the whole time including the prompt):

| configuration | bits/byte clean (teacher-forced) | tokens in the core: teacher-forced / free-running | exact greedy tok/s, pass 1 / pass 2 | bytes/s, best | tails per new token | head-only tok/s, pass 1 / pass 2 | µs per token after the first: exact / head-only |
|---|---|---|---|---|---|---|---|
| plain, no core (`ref_L0`) | 0.9611 | – | 21,194 / 21,983 | 88,309 | 0.233 | 314,059 / 315,683 | 45.5 / 2.8 |
| plain, 1 layer (`ref_L1`) | 0.7451 | – | 21,130 / 17,977 | 79,368 | 0.039 | 23,847 / 21,570 | 43.3 / 37.9 |
| `g_is`, core always | 0.7417 | 1.00 / 1.00 | 22,904 / 17,649 | 86,490 | 0.046 | 32,981 / 24,848 | 43.1 / 29.7 |
| `g_is`, top-probability gate, equal bits/byte | 0.7447 | 0.90 / 0.90 | 21,351 / 19,490 | 80,627 | 0.046 | 27,246 / 33,422 | 46.4 / 29.3 |
| `g_is`, learned gate, +0.01 | 0.7515 | 0.80 / 0.82 | 19,346 / 21,602 | 82,060 | 0.042 | 20,009 / 32,412 | 45.8 / 30.2 |
| `g_isE`, learned gate, equal | 0.7443 | 0.74 / 0.79 | 17,793 / 24,109 | 90,886 | 0.050 | 31,303 / 33,357 | 40.9 / 29.3 |
| `g_isE`, learned gate, +0.01 | 0.7532 | 0.44 / 0.47 | 24,116 / 18,991 | 90,534 | 0.052 | 28,764 / 36,195 | 41.0 / 27.0 |
| `g_isEM`, core always | 0.7410 | 1.00 / 1.00 | 20,192 / 18,795 | 76,665 | 0.064 | 33,045 / 27,708 | 49.0 / 29.6 |
| `g_isEM`, top-probability gate, equal | 0.7446 | 0.53 / 0.52 | 15,994 / 23,224 | 88,656 | 0.060 | 33,864 / 34,673 | 42.6 / 28.2 |
| `g_isEM`, learned gate, equal | 0.7444 | 0.28 / 0.26 | 20,611 / 24,736 | 95,378 | 0.067 | 42,412 / 35,218 | 39.9 / 22.9 |
| `g_isEM`, learned gate, +0.005 | 0.7495 | 0.09 / 0.06 | 31,928 / 30,283 | 124,537 | 0.057 | 63,081 / 72,264 | 30.9 / 13.2 |
| `g_isEM`, learned gate, +0.01 | 0.7544 | 0.02 / 0.01 | 34,158 / 37,555 | 147,094 | 0.051 | 77,978 / 80,550 | 26.2 / 11.8 |
| `g_isEM`, cheap exit only | 0.7576 | 0 / 0 | 40,554 / 38,841 | 159,240 | 0.051 | 105,549 / 109,942 | 24.2 / 8.5 |
| no core (`g_L0EM`) | 0.7579 | 0 / 0 | 36,907 / 35,428 | 142,550 | 0.058 | 113,139 / 129,902 | 26.8 / 7.2 |

(the full table with the other operating points is in `results/q1_notes_tables.md`; "equal", "+0.005", "+0.01" = the cheapest MEASURED point of the curve within that loss of the plain 1-layer model's clean bits/byte.)

Reading, with the noise in mind (the two passes of one configuration differ by up to 40% on this host; ratios of single numbers are good to about ±25%):

- **Head-only greedy** (tail never evaluated; an approximation that changes few tokens) shows the core being skipped: per generated token after the first, plain 1-layer 37.9 µs; `g_isEM` at equal bits/byte 22.9 µs (1.7×), at +0.005 13.2 µs (2.9×), at +0.01 11.8 µs (3.2×), cheap exit only 8.5 µs (4.5×), no core 7.2 µs (5.3×). In tokens/s (prompt included, best pass): 23.8k → 42.4k (1.8×) → 72.3k (3.0×) → 80.6k (3.4×) → 109.9k → 129.9k (5.4×).
- **Exact greedy gains far less:** 43.3 µs → 39.9 (1.1×) → 30.9 (1.4×) → 26.2 (1.65×) → 24.2 → 26.8; in tokens/s 21.1k → 24.7k (1.2×) → 31.9k (1.5×) → 37.6k (1.8×). With the core gone, the time is the tail: 0.05–0.07 full-vocabulary products per generated token at 150–350 µs each on this host (int8-screened; the 1 MB + 4 MB it reads also evict the tables the cheap path uses). The gate does not reduce the tail rate: tokens that need the tail are the hard ones, and the cheap exit needs it as often as the full one (9.0% against 8.9% of teacher-forced positions).
- The free-running fraction of tokens in the core follows the teacher-forced one within 0.03: greedy text is not systematically easier for the gate.
- The multiply-add ratios of R4 (head-only 2.4× / 3.75× / 4.7× for `g_isEM` with the learned gate) are larger than the measured head-only time ratios (1.7× / 2.9× / 3.2×): the cheap path's 7–8 µs is mostly table rows and the 64 candidate rows, not multiply-adds.
- On the first host (before the restart) the plain 1-layer step was about 3× faster than here (14–16 µs per token head-only against 38–47), so absolute numbers of this session say little about the laptop; only ratios within the session are meaningful.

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
