# Worker q5 — speculative pipelined decoding of one stream on several cores

> **07:45 UTC, 2026-12-22 — THIS FILE IS BEING REWRITTEN. Two things invalidate the numbers below:**
> 1. **Contaminated data, superseded** (DATA CONTAMINATION NOTICE, COMMON.md; it reached this worker at 06:05 UTC): the prompts of
>    every table below mixed stories that are verbatim in the train file with clean ones. All hit rates and timings are being
>    re-measured on clean prompts (stories with dup = 0), with strict and memorised beside them. Old files: `results/superseded_contaminated/`.
> 2. **The decoder was not exact.** The first clean runs (06:21-06:38 UTC) failed the equality check: about 1 sequence in 150,000
>    differed from the single-thread engine (3 of 507,522 in a dedicated run of the old decoder,
>    `results/q5_exactness_stress_q5_d128L1_40M_BEFORE_FIX.json`). Cause: the assignment words of a thread have two writers and a
>    parent thread that is late by one cycle could overwrite them between the child's look at the tag and its read of the tokens.
>    Fixed in `implementations/spec_decode.py` (every thread reports the tokens it computed with; the main thread checks them),
>    with a fault-injection regression test. The claim "0 differences in every results file" below was true of those runs and is
>    withdrawn as a statement about the decoder. Old files: `results/superseded_before_exactness_fix/`.
>
> Sections 1-13 below are the text of 05:45 UTC, kept until the rewrite lands.

Branch `main-io9rgj-q5`. **Status: IN PROGRESS — L=1 measured; L=2 and d=256 are training, their entries say PENDING.**

Every timing in this file: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware.**
The container was restarted once (03:29 UTC) and came back on a *different host*: before, "Xeon @ 2.30 GHz, model 167, 2 MB L2 per core, 504 MB L3"; after, "Xeon @ 2.80 GHz, model 85, 1 MB L2 per core, 33 MB L3", shared and much noisier (the same single-thread pass varies by up to ±40% between rounds). **All timings in the tables are from the second host, each table from one session with the training job paused.** Numbers from the first host were development measurements with random weights; they are quoted once, as such, in section 9.

Setup check: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"**. (The setup script rewrites `results/exp06_index_200000000.json` with this machine's build time; I restored the committed file.) 06h (GPT-2 tokens) is not needed by this task and was not run.

## 1. What this is, and the honest statement

More tokens per second for ONE stream by spending the idle cores on guesses: while the main thread computes position t, other threads already compute positions t+1, t+2, … for the tokens the n-gram index proposes. A right guess is kept, a wrong one is thrown away. **The output is exactly the single-thread greedy output** (token for token: checked on every prompt in every round of every timing run, and in the tests against the fast engine, the reference engine and PyTorch). Speculation changes timing only. **The price is energy: every thread of a session spins or works all the time, so CPU-seconds per token go UP by (threads ÷ speed-up).**

Closest prior art, mentioned and not claimed: value prediction and speculative execution in processors (this is a 4-entry speculation window over tokens whose "branch predictor" is the n-gram index); speculative decoding with draft models (which verifies a draft in one batched pass; here the draft is a table lookup and the verification runs concurrently on other cores); lookahead / parallel decoding. What is specific here is engineering: a lock-free hand-over of key/value rows between threads, per layer, cheap enough for a 20–50 µs step.

## 2. Result in short (second host)

| | L=1, d=128 (0.720 bits/byte) | L=2, d=128 | L=2, d=256 |
|---|---|---|---|
| first guess of the index = the model's exact greedy token (greedy continuations, 20,000 positions) | 60.0% | PENDING | PENDING |
| ... 2nd / 3rd / 4th guess | 15.7% / 6.7% / 4.7% | | |
| positions per cycle if a cycle cost one step: chain of 2 / 3 / 4 threads | 1.59 / 1.97 / 2.18 | | |
| 1 thread, fast engine (baseline), new tokens/s best (median) | 30,078 (26,169) | | |
| 2 threads: speed-up best / median / per-prompt minima | 1.28 / 1.23 / 1.38 | | |
| 3 threads | 1.58 / 1.45 / 1.62 | | |
| 4 threads | 1.54 / 1.55 / 1.70 | | |
| CPU-seconds per token, 2 / 3 / 4 threads, × baseline | 1.57 / 1.89 / 2.59 | | |
| outputs identical to the single-thread engine | all 200 prompts, every round | | |

**Added 05:45 UTC (L=1 measured, the rest pending): a better cheap predictor exists, and it is the model itself.** A table that remembers, per context of 8 / 5 / 3 tokens, the token the model chose the last time that context occurred ("last choice", learned while decoding and pre-filled from the model's greedy continuations of 2,000 *training* prompts) guesses the model's exact greedy token 85.0% of the time on the greedy continuations of the 200 evaluation prompts (index order: 60.0%; learned only within those 200 prompts: 78.6%; pre-filled and frozen: 84.3%). A 4-thread chain then commits 3.14 positions per cycle instead of 2.30, and decodes 1.77× (best) / 2.12× (median) / 1.79× (per-prompt minima) the tokens/s of the fast engine on one thread (first session, 6 rounds; the index-order chain in the same session: 1.51 / 1.83 / 1.59). Caveat: this exploits how repetitive greedy TinyStories continuations are; on text the model has not "said before" it falls back to the index order.

Reading (index order): with a 60% first-guess hit rate the ceiling of a 4-thread chain is 2.18× even if speculation were free; on this host about three quarters of that is realised (the rest: threads slow each other by 9–19% when 2–4 cores are busy, the deepest thread starts and finishes later than the main thread, and the tail evaluation is only partly parallel). The fourth thread buys nothing over the third here. "A slightly better cheap predictor" did not materialise: a zero-layer head is not better than the index order (59.5% vs 60.0% after 4·10⁶ training tokens; the fully trained one: PENDING).

## 3. What was built

| File | Content |
|---|---|
| `implementations/spec_decode.py` | the decoder: `SpecDecoder` (session object: threads, shared state), `spec_thread` (the code of every thread: main loop, worker loop, the step with row hand-over), schemes (`chain2-4`, `wide3-4`, `mixed4`, `fork4`, or any tree), cheap predictors (`guesses`), the guess table, the tail on several threads (`_tail`), the hand-off benchmark (`handoff_ns`) |
| `implementations/spec_sim.py` | no threads: `trace_sequence` / `trace_ranks` (where the model's choice sits among the guesses), `expected_tokens` (closed form), `simulate` (replay of the cycle protocol: cycle counts, and with stage times a predicted wall time) |
| `tests/test_spec_decode.py` | 20 tests (section 5) |
| `experiments/q5a_hit_rates.py` | step 1 of the task: hit rates and ideal positions per cycle → `results/q5_hit_rates_<model>.json` |
| `experiments/q5b_spec_timing.py` | step 2: all configurations interleaved, equality check, stage profile, model prediction → `results/q5_spec_timing_<model>.json` |
| `experiments/q5c_tables.py` | the tables of this file from the results files |
| `experiments/q5d_leak_check.py` | step-0 leak check → `results/q5_leak_check.json` |
| `experiments/q5_train_resumable.py`, `q5_train_queue.sh`, `q5_measure.sh` | 06d with checkpoint/resume (the restart killed a 67-minute run), the queue, "wait for a model, pause training, measure, resume" |

Nothing under `research/` was edited; no existing results file and no existing code was changed (`tiny_infer_fast.py` is imported, not modified).

## 4. The design as built

**Scheme.** Every thread ("slot") has a fixed place in a small tree: its parent slot and the rank of the parent's guess it takes. Slot 0 is the main thread. `chain4`: 0←1←2←3 (best guess after best guess); `wide4`: slots 1, 2, 3 take the three best guesses for token t+1; `mixed4`: 0←1←2 plus slot 3 on the second guess for t+1; `fork4`: 0←1, then slots 2, 3 on the two best guesses for t+2.

**One cycle** (base position t: tokens 0..t are final).
1. The main thread opens the cycle (one atomic store of the cycle id), looks up the short list of position t, takes the guesses for token t+1 and publishes them as "assignments" (assumed tokens) to its children. With the guess table (below) it hands out the assignments of *all* slots at once.
2. Every slot, on receiving its assignment: (a) publishes its own children's assignments (guess table, or its own index lookup); (b) does the index lookup of its position (needed after its step); (c) runs the transformer step for its position; (d) scores its 64 candidates and publishes its choice, or "the tail is needed" together with its hidden state.
3. Inside the step, after the first matrix product of layer l (the one that produces query, key and value), a slot publishes its key/value row of that layer (d floats each) and an atomic "layer l published" word. Before the attention of layer l it copies the rows of its ancestors for that layer, waiting if one is not there yet. So the threads go through the layers side by side, each slightly behind its parent (a wavefront), and **a right guess is finished when its parent is finished: it saves the whole step**, not half of it.
4. The main thread, after its own choice, walks down the tree: while a child was given exactly the token just chosen, it waits for that child and takes its choice. Then the next cycle starts at the first position without a final token. Everything else is abandoned: threads check the cycle id after every matrix product (at most ~4d² multiply-adds of stale work).

**Private key/value caches, commit by copying rows.** Each thread owns a full, contiguous KV cache. Rows it lacks are copied in: its ancestors' rows of the current cycle from their published rows, and the rows committed in the previous cycle straight from the rows their slots published then. Published rows are double-buffered by cycle parity, so those stay intact for one whole cycle; a thread validates "the cycle id is still the one I read" *after* copying and only then marks the rows as held. A thread whose own work was accepted keeps its rows (it holds everything up to its own position). The main thread writes the accepted rows to a commit log while it waits for its children; only a thread that missed a whole cycle reads from there. Because every thread runs the kernels of `step_fast` on a cache with exactly the rows the single-thread engine has, in the same order, the floating-point results are bit-identical (tested).

**Synchronisation.** No locks, no queues: one int64 control block; every polled word has one writer and its own cache line; data is written first and then a cycle-tagged word with an atomic store; readers spin on atomic loads with PAUSE. A value read under the tag of cycle c is only used while the main thread is in cycle c, and the main thread leaves a cycle only when it no longer needs anything in flight; so a stale reader can at worst compute garbage that carries a dead tag (argued case by case in the code comments). The main thread never depends on a worker for progress: a child that has not picked its assignment up when the main thread finishes is not waited for (and an optional time limit abandons a child that was descheduled). Atomics, PAUSE, RDTSC and prefetch are llvmlite intrinsics inside numba `nogil` code; the thread function is one numba function whose per-cycle work is inlined closures (a separate function taking ~90 arrays costs ~0.6 µs per call).

**Guess table.** The guesses for a position are a function of its last three tokens (index order). Looking them up is an index lookup (several cache misses in a 0.8 GB structure: 2–3 µs on the second host), and a child cannot start before its parent did that, so the lookups of a chain are serial. The guess table (2¹⁸ 64-bit words: 16-bit tag + three tokens per hashed context, filled from 10⁶ tokens of *training* text before every timed pass and updated while decoding) lets a thread publish its children's guesses after one probe, and lets the main thread hand out the whole chain at once. It is only a source of guesses: a wrong entry costs a wrong guess, never a wrong token. Hit rate in the timed runs: 82–91%.

**Tail.** The full-vocabulary tail is evaluated only for final positions (never speculatively), by the main thread with the other threads helping: each thread has a fixed quarter of the vocabulary and does, on its quarter, the int16 screen product, the masking, the bounds (job 1) and then, given the global lower bound, lists the rows that can still be the maximum and sums exp(logit − bound) (job 2). The main thread evaluates the listed rows exactly and decides "wins"/"loses" from the summed log-sum-exp with a 10⁻⁶ margin inside w8's proven band; undecided cases go to the float32 product and w8's reference formula. The result is w8's `_tail_screened` result (tested on 300 cases × 3 screens × 5 thread settings, including cases inside the rounding band). With the int16 screen (an option w8 built) 2 of 785 tails needed the float32 product; with int8, 14% did.

**Prompt.** Prompt positions are "guesses that are always right": with a chain of n threads the prompt is processed n positions per cycle.

## 5. Exactness: what is tested

`tests/test_spec_decode.py` (20 tests, all pass; the whole suite: see section 11):
- the step is **bit-identical** to `tiny_infer_fast.step_fast` (7 model shapes, with and without hashed memories), and causal (changing tokens after t changes no hidden state at positions ≤ t);
- every scheme × predictor × tail mode (exact / tail always / head only), with the escape firing on none, all and some positions: tokens and tail counts equal to `generate_escape_fast`, which is checked against the reference engine and PyTorch's exact greedy in the same test;
- sequences are independent of what the session decoded before (40 jobs in three orders, prompt lengths 1..T−1, one new token, prompt + new = T), a shorter generation is a prefix of a longer one, sessions restart;
- give-up paths (wait limit of 1 ns), spinning without PAUSE, 3-bit index directory, guess table cold / warmed / tiny (every probe collides);
- real shapes (d=128, L=2, T=128, V=8,192, m=64);
- the chunked products are bit-identical to w8's whole-array products; the tail decision equals w8's (see above);
- the simulator counts exactly the cycles and per-slot acceptances of the real decoder when the latter is run in `strict` mode (5 schemes × 3 predictors × pipelined/serial prompt).

In the timing runs every configuration is compared with the fast engine on all 200 prompts (100 new tokens and 1 new token) in every round: **0 differences** in every results file (`sequences_different`, `all_outputs_identical_to_fast_engine`).

## 6. The expression

Let q_r = P(the model's choice is the predictor's guess of rank r). For a scheme (tree) let π_s = P(every guess on the path from the root to slot s is right). A cycle commits 1 + (number of accepted slots) positions, and since at most one child of a slot can be right,

  **E[positions per cycle] = 1 + Σ_{s>0} π_s**,  π_s = Π_{edges on the path} q_rank(edge)  if guesses are independent.

- chain of n threads: 1 + q₀ + q₀² + … + q₀ⁿ⁻¹ = (1 − q₀ⁿ)/(1 − q₀) → 1/(1 − q₀) as n grows (the limit of M7's lossless-speculation law, reached here with cores instead of batch width);
- wide, n threads: 1 + q₀ + q₁ + … + q_{n−2};  mixed4: 1 + q₀ + q₀² + q₁;  fork4: 1 + q₀ + q₀q₀ + q₀q₁.

A cycle lasts one single-thread token time S (lookup + step + scoring), stretched by κ_n (n busy cores slow each other), plus the time the main thread waits for the deepest accepted slot (it starts δ per level later and copies more rows), plus tails:

  **speed-up(n) = E[positions per cycle] · (S + t̄_tail,1) / (κ_n·S + E[wait] + t̄_tail,n)**.

The brief's "approaches 1/(1 − p/2)" would be the two-thread result if a right guess saved half a step (child allowed to start when the parent is half-way). With the per-layer hand-over the child runs alongside its parent and a right guess saves the whole step: two threads give 1 + p in the ideal, i.e. 1.60 at p = 0.60 instead of 1.43.

Measured against this (L=1 model, greedy continuations, generated tokens only):

| scheme | closed form with the measured q | replay of the protocol on the token traces |
|---|---|---|
| chain2 / chain3 / chain4 | 1.600 / 1.961 / 2.177 | 1.593 / 1.973 / 2.179 |
| wide3 / wide4 | 1.757 / 1.824 | 1.750 / 1.812 |
| mixed4 / fork4 | 2.118 / 2.055 | 2.135 / 2.071 |
| chain6 / chain8 (more threads than this machine has) | 2.386 / 2.461 | 2.360 / 2.412 |

The independence formula is accurate to 1%: right guesses do not come in runs here (P(hit | previous hit) = 58.5%, P(hit | previous miss) = 61.8%). The real decoder's cycle count equals the replay's exactly when it always waits for the right child (test), and is within 0.5% of it in the timed runs (it gave a child up 55 times in 9,991 cycles).

## 7. Measurements

PENDING: complete tables for the three models (from `experiments/q5c_tables.py`).

## 8. What limits the speed-up (L=1, 4-thread chain, best round)

PENDING (filled with the final run).

## 9. What the first host showed (development runs, random weights, NOT in any results file)

Before the restart, on the first host (2 MB L2 per core, 504 MB L3), intermediate versions of the decoder were timed with randomly initialised models of the right shapes (their head-only greedy choice follows the count prior, so the index order is right ~75% of the time: 3.3 positions per cycle with 4 threads), against the fast engine in the same process, 50 prompts, best of 5. These numbers exist only in the session's console output: with every guess right (prompt positions), 4 threads processed positions 2.67× (d=128, L=1), 2.73–2.79× (d=128, L=2) and 3.43–3.89× (d=256, L=2) faster than one; generating with the ~75% hit rate of those random models, 2.06×, 2.35× and 2.95–3.22×. A d=128, L=1 step took 11.1 µs there and 19.5 µs on the second host. They are quoted to show that the result depends on the machine (cache sizes, cost of moving a cache line between cores), not as results.

## 10. Negative results and things that did not help

- **The zero-layer head is not a better predictor than the index order.** A two-level model without transformer layers (embedding + position → LayerNorm → the same 64 candidates with the count prior), trained with the same recipe on 4·10⁶ tokens (`q5_L0_quick`, 0.936 bits/byte, top-1 41.4%), picks the L=1 model's greedy token 59.5% of the time; the index's first candidate does 60.0% (second guesses 16.3% vs 15.7%). Restricting it to the first 4/8/16 candidates changes nothing. The fully trained one (2·10⁷ tokens): PENDING. It costs a table of its own (4 MB) and ~1 µs per guess, so it cannot pay. Reason, as far as the numbers go: with one token and a position as input the head has no context beyond what the 3-token count features already carry (M18(e) saw the same on WikiText: top-1 of the zero-layer model = top-1 of the counts, 31.5%).
- **The model's own head on the bare embedding ("self0")** — no extra training, the layers simply skipped — is far worse: 31.9% (it was never trained for that input). 4-thread chain with it: 1.24× instead of 1.54×.
- **Alternatives at t+1 instead of depth** lose with this hit profile: wide4 1.21×, mixed4 1.51×, fork4 1.47× against chain4 1.54× (best of 9); the counts say why (1.81 / 2.13 / 2.07 against 2.18 positions per cycle). The second guess is right 15.7% of the time, a second level of the first guess 36%.
- **Choosing the scheme per cycle from the index's own confidence** would gain little: the count share of the first candidate is an excellent confidence (first guess right 30% of the time when the share is below 0.2, 51% for 0.2–0.4, 77% for 0.4–0.6, 93% for 0.6–0.8, 99.5% above 0.8), but "chain4 if share ≥ 0.4 else mixed4" gives 2.234 positions per cycle against 2.179 for chain4 always (+2.5%; counted, not built).
- **A fourth thread** on this host: chain4 ≈ chain3 in tokens/s (the fourth slot is right 22% of the time, and four busy cores slow each other by 19% against 11% for three).
- **Software prefetch of the rows another core committed**, **CLDEMOTE of published rows** (first host only; the second has no CLDEMOTE), **prefetching the candidates' embedding rows after the lookup**: no gain within noise. The last one moves 2 µs from the scoring to the lookup and slows the step (32 KB of embedding rows push the step's data out of the first-level cache).
- **Handing out the chunks of the tail product dynamically** (first version): 3–4× slower than one thread. Cause, found by isolating the kernel: my range kernel was not vectorised when its lower bound is a variable (numba/LLVM vectorise `for i in range(lo, hi)` over a 2-D array only for constant `lo`; row views starting at `lo` fix it, 9× faster). I had first blamed the matrix travelling between caches; the isolation test showed otherwise. The final version gives each thread a fixed block anyway.
- **Speculating through the tail** (assume the head candidate, which stands in 87% of tail evaluations, and check later) was considered and not built: while a tail is evaluated on 2 of 4 threads the other two can only run a 2-thread chain; the estimate was a few % for a rollback mechanism.

## 11. Commands, wall-clock, failures

```
bash experiments/setup_tinystories.sh                       # ~12 min on the first host; "TinyStories data identical to the reference"
nohup bash experiments/q5_train_queue.sh > logs/train_queue.log 2>&1 &
    # q5_train_resumable.py NAME d=.. L=.. tokens=.. m=64 prior=1 n_index=2e8 n_grad=6e7 threads=4   (06d with checkpoints)
    #   q5_d128L1_40M  d=128 L=1 4e7 tokens   q5_d128L2_40M  d=128 L=2 4e7   q5_d256L2_20M  d=256 L=2 2e7   q5_d128L0_20M  d=128 L=0 2e7
bash experiments/q5_measure.sh NAME [NSEQ] [ROUNDS]         # waits for the model, pauses training (SIGSTOP), then:
    .venv/bin/python experiments/q5a_hit_rates.py NAME nseq=200 [pred=NAME0]
    .venv/bin/python experiments/q5b_spec_timing.py NAME rounds=9 nseq=200 ref_rounds=2 "machine=..."
.venv/bin/python experiments/q5d_leak_check.py
.venv/bin/python experiments/q5c_tables.py                  # the tables of this file
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m pytest tests -q
```

**Training.** Same recipe as 06d (seed 0, lr 3e-3, batch 64 × 128, index = train[:2·10⁸], gradient windows from train[2·10⁸ : 2.6·10⁸], m=64, prior=1), 4 threads.

| model | tokens | steps | bits/byte (tokens 2.., as w7's table) | top-1 exact | true token in list | greedy needs tail | train wall-clock |
|---|---|---|---|---|---|---|---|
| q5_d128L1_40M (d=128, L=1) | 4·10⁷ | 4,882 | 0.720 | 50.2% | 93.2% | 9.1% | 4,747 s (interrupted, see below) |
| q5_d128L2_40M (d=128, L=2) | 4·10⁷ | 4,882 | PENDING | | | | |
| q5_d256L2_20M (d=256, L=2) | 2·10⁷ | 2,441 | PENDING | | | | |
| q5_d128L0_20M (d=128, L=0; predictor) | 2·10⁷ | 2,441 | PENDING | | | | |
| q5_L0_quick (d=128, L=0; first look) | 4·10⁶ | 488 | 0.936 | 41.4% | 93.2% | | 2 threads, beside another job |

**Leak safety (M17).** Index and gradient data are disjoint by construction (as 06d). Step 0 (`results/q5_leak_check.json`; the untrained model is the count prior, so its loss shows whether the index has seen the windows): gradient split 5.173 bits/token, evaluation stream 5.030, index split 4.616. So training and held-out loss differ by 0.14 bit in the direction opposite to a leak (the evaluation stories are slightly easier), and a leak would be worth 0.41 bit. The training logs print 5.31 / 5.20 (first batch) beside "eval_first40k" 4.74 / 4.69 at step 0: that evaluation number scores only positions with ≥ 64 tokens of context on the first 40k evaluation tokens, which are easier still (4.753 here).

**Failures and fixes.**
- **Container restart at 03:29 UTC**, on a different host. The first L=1 run (06d itself) died at step ~3,250 of 4,882; 06d keeps weights only (step 2,999). I wrote `q5_train_resumable.py` (06d's code plus full-state checkpoints every 250 steps) and resumed L=1 from those weights at step 3,000: learning-rate schedule and batch stream continue exactly, **the AdamW moments restarted from zero** (recorded in the results file under `resumed`). Training loss at step 3,250: 3.278 against 3.266 in the first attempt; final 0.720 bits/byte (w7's L=2 model with the same budget: 0.701). Everything timed before the restart was development work with random weights; nothing from the first host is in a results file.
- Two trainings at once (2 threads each) ran at 7k tokens/s together against ~10k for one with 4 threads on the first host; the queue is sequential since.
- `06d` would have overwritten w7's results files for the same names; all my models are named `q5_*`.
- numba: an inlined function cannot be called with more than 30 positional arguments (Python compiles such calls with *args); the per-cycle work is therefore closures inside one thread function. Unpacking tuples of arrays per call costs reference-count traffic; done once per thread.
- The second host is noisy: a single-thread pass of 200 prompts varies between 13,600 and 29,600 tokens/s across the 9 rounds of one session. Hence three statistics per configuration: best round, median round, and the sum over prompts of each prompt's fastest round ("per-prompt minima": the least disturbed estimate; it favours no configuration, every configuration gets the same treatment).
- The measured timings on the first host could not be repeated (the host is gone); see section 9.

## 12. What the target laptop would need

Nothing beyond numba, which the existing engines already need: atomics, PAUSE, RDTSC and prefetch are emitted through llvmlite, there is **no C extension**. Not tested there: (1) Windows: Python threads + `nogil` numba code are OS-independent; pinning uses `SetThreadAffinityMask` and yielding `SwitchToThread` through code paths written from the documentation and never run; (2) the i5-10300H has 4 cores / 8 hyper-threads: the threads must sit on different physical cores (two spinning threads on one core would halve each other); (3) its 256 KB second-level cache means the weights of even the L=1 model come from the shared 8 MB cache for every thread, and the 0.8 GB index is far outside any cache, as on the second host here (lookups 2–3 µs: the reason for the guess table); (4) what four busy cores cost one another (turbo, shared cache) is the factor that decided 3-vs-4 threads here and must be measured there. The decoder reports all of this itself (`SpecDecoder.stats()`: per-stage times per slot, hand-off, waits).

## 13. Ideas not tried

- A predictor that sees context: the n-gram guess is right 60% of the time and nothing cheap beat it. The previous position's final hidden state is available to the main thread when it guesses token t+1; a small distilled map (previous state, token) → guess could lift the first-level hit rate, but deeper levels would still use the index. A draft model on its own core (the L=1 model drafting for d=256) is classical speculative decoding and would need its own row hand-over.
- Rotating the roles so that the thread that computed the deepest accepted position becomes the next main thread (it already holds every row); the main thread's row copies are ~0.5 µs per accepted position per layer here.
- More threads than 4: counted only (chain6 2.36, chain8 2.41 positions per cycle at this hit rate: diminishing fast).
