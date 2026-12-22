# Worker q1 — surprisal-gated computation: spend the core only where the counts are unsure

Branch `main-io9rgj-q1`. **IN PROGRESS** (this file is updated after every finished run). All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.

## Status log (UTC, 2026-12-22)

- 02:19 start. `bash experiments/setup_tinystories.sh` finished at 02:35 and printed **"TinyStories data identical to the reference"**; index over 200M tokens built in 111 s, 0.812 GB, peak RSS 8.86 GB.
- 02:45 code + tests written (see "What was built"); 03:10 cheap-exit design mini-runs done.
- 03:29 **the container was restarted and came back on a different host** (CPU reported as Xeon 2.80 GHz with 1 MiB L2 per core instead of Xeon 2.10 GHz with 2 MiB L2; kernel build changed). All processes were lost, files survived. The 1-layer reference run was at step ~4,750 of 4,882 and had to be redone. Training steps are 1.5–2× slower on the new host and vary by ±20% from minute to minute. After this, training saves its full state every 500 steps and resumes (verified: a killed-and-resumed run reproduces the uninterrupted run bit for bit), and the queue commits and pushes after every run.
- 03:52 main queue restarted (`experiments/q1_queue_main.sh`).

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
