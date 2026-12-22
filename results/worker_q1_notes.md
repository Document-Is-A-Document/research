# Worker q1 — surprisal-gated computation: spend the core only where the counts are unsure

Branch `main-io9rgj-q1`. **IN PROGRESS** (this file is updated after every finished run). All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.

## Status log (UTC, 2026-12-22)

- 02:19 start. `bash experiments/setup_tinystories.sh` finished at 02:35 and printed **"TinyStories data identical to the reference"**; index over 200M tokens built in 111 s, 0.812 GB, peak RSS 8.86 GB.
- 02:45 code + tests written (see "What was built"); 03:10 cheap-exit design mini-runs done.
- 03:29 **the container was restarted and came back on a different host** (CPU reported as Xeon 2.80 GHz with 1 MiB L2 per core instead of Xeon 2.10 GHz with 2 MiB L2; kernel build changed). All processes were lost, files survived. The 1-layer reference run was at step ~4,750 of 4,882 and had to be redone. Training steps are 1.5–2× slower on the new host and vary by ±20% from minute to minute. After this, training saves its full state every 500 steps and resumes (verified: a killed-and-resumed run reproduces the uninterrupted run bit for bit), and the queue commits and pushes after every run.
- 03:52 main queue restarted (`experiments/q1_queue_main.sh`).
- 04:45 references done: plain two-level d=128, 40M gradient tokens: **no core 0.9178 bits/byte (top-1 41.5%), 1 layer 0.7192 (50.2%)**; the 2-layer reference is still queued (w7: 0.701).
- 04:10 first curve (6M-token model, cheap exit as in the brief: token embedding + count features only): the gain of the core is spread over most tokens. The cheap head is above 0.9 confidence on 5% of tokens and above 0.5 on 32%, although it is right on 41%; skipping the core costs 0.3 bit/token even where the cheap head is 50-60% sure. A gate on cheap features ranks the tokens poorly (rank correlation with the realised gain 0.25-0.33).
- 04:55 two additions to the cheap exit, both without a matrix product at skipped positions (beyond the brief; the brief's own configurations are run as specified): (a) the cached summary of the last full state, `U hf(last full position) + age embedding`; (b) "trigger" features, three exponential averages over the context of per-token table rows. At 6M tokens (b) brings the cheap exit from 3.99 to 3.49 bits/token on the held-out slice, against 3.47 for the plain 1-layer model at that budget.
- 05:30 first 40M-token two-exit model (static keys/values + cached summary, `g_isS`): cheap exit 0.9215 bits/byte without any summary, 0.734 when 57% of the tokens run the core (top-probability gate at 0.5), full exit 0.7265. The cheap exit's loss pulls the full exit 0.007 bits/byte above the plain model, so a read-only summary (`summ=2`) was added.
- 06:02 **data contamination notice** received from the parent (my turn had to be interrupted to deliver it; the timing session that was running then was lost and is redone). Applied without rebuild, as `experiments/tasks/COMMON.md` on `main-io9rgj` allows: every evaluation number is now computed on the **clean** evaluation stories (dup = 0: 1,289 stories, 1,042,199 bytes; headline) and on the **strict** ones (1,133 stories, 915,266 bytes); the all-stories number stays beside them labelled contaminated. Checked in this container at the token level (`experiments/q1f_dups.py` → `results/q1_dups.json`): 602 of the 1,891 evaluation stories are identical to a train story (exactly the parent's flags), 502 of them inside my index slice; 15.1% of train stories repeat an earlier one; **11.2% of the gradient-slice stories (11.5% of its tokens) also occur in the index slice** (the remaining training-side flaw, not removed); 13.0% of my held-out slice lies in stories that are in the index slice, so gates are now fitted and thresholds chosen on the other 86.8% only.
- 06:15 a small MLP in the cheap exit on top of the trigger features (6M-token check): cheap exit 3.41 bits/token on the held-out slice, equal to the full exit of the same model (3.41) and better than the plain 1-layer model at that budget (3.47). 40M-token runs queued.

## Data contamination: what is and is not affected

- **Evaluation (fixed):** every table below gives clean / strict / all; "all" is contaminated and only kept for the record. Numbers quoted in the status log above before 06:02 are all-stories numbers.
- **Gate thresholds and learned gates (fixed):** chosen on held-out stories of the train stream that do not occur in the index slice.
- **Timing prompts (fixed):** from evaluation stories with dup = 0.
- **Training (not fixed):** index = raw train stream [0, 200M), gradient windows from [200M, 260M); 11.2% of the gradient-slice stories have a verbatim copy inside the index, so on those windows the count features contain the target's own continuation. This teaches every model here, plain or two-exit, to trust the counts a little more than clean text warrants, and it favours the count-heavy cheap exit during training. All comparisons in these notes are between models trained on the same stream in this container; absolute numbers are not comparable with the clean rebuild of worker p0 (their two-level d=128 L=2 at 20M tokens: 0.761 clean-set bits/byte).

## What was built

| File | What |
|---|---|
| `implementations/gated_lm.py` | `GatedHead`: the two-level short-list model of `escape_lm.py` with a second, cheap exit. `exits=1` is exactly `escape_lm.Head` (same parameter names, same initialisation for a seed, same log-probabilities and gradients: tested). Fast exact loss: candidate scores from a compiled gather-dot kernel with a hand-written backward pass, tail softmax only where the target is outside the list (same function as `Head.logp`, 2.4–2.8× faster per step). |
| `implementations/gated_tools.py` | scoring of a token stream with both exits and all gate features, gates (`Gate`), cost model, PyTorch reference decoders used by the tests |
| `implementations/tiny_infer_gated.py` | compiled single-stream engine for the gated model (extends `tiny_infer_fast.py`, which is unchanged): exact greedy decoding, tail on demand, int8-screened tail |
| `experiments/q1a_train.py` | training (plain and two-exit), leak check at step 0, final scoring of the evaluation set and of the held-out train slice |
| `experiments/q1b_curves.py` | gates and the compute/quality curve |
| `experiments/q1c_decode.py` | one timing session, plain and gated models interleaved |
| `tests/test_gated.py` | 45 tests: plain mode equals `escape_lm.Head`; every exit and the gated mixture sum to 1 over the vocabulary; causality of distributions and gate decisions; the compiled engine reproduces the PyTorch model's teacher-forced predictions, gate decisions and free-running exact greedy tokens for every option |

No existing file was changed; nothing under `research/` was touched.

## Design as built

One network, two exits, one short-list head (same 64 candidates from the count index, same tied embedding matrix for candidate scores and for the tail). For a context c:

- **full exit**: hidden state after all L layers, exactly the plain two-level model;
- **cheap exit**: `hc = LN_c(E[token] + pos + D[token] + LEV[order of the longest matched context])` — two table rows and one LayerNorm, no matrix product. `D` (a per-token correction of the shared embedding, zero at start) and `LEV` (4 rows) are the only additions; the cheap exit has its own escape unit and its own five prior scalars;
- **gate** g(c) ∈ {cheap, full}: a deterministic function of the cheap head's outputs and the count features only (never the target), so P(w | c) = P_g(c)(w | c) is a proper distribution; both exits are trained at every position.

(Results, tables and reading follow when the runs finish.)
