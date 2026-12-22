# Worker q5 — speculative pipelined decoding of one stream on several cores

Branch `main-io9rgj-q5`. **Status: STOPPED at 10:33 UTC, 2026-12-22, on the coordinating session's wrap-up request — the two d=128 models (L=1, L=2) are complete on clean prompts with the fixed decoder; the d=256 model is trained but was not measured; the trained zero-layer predictor was not finished. See "State at stop".**

## State at stop (10:33 UTC, 2026-12-22)

The coordinating session asked every worker to stop (project wrap-up). I stopped my jobs at 10:32 UTC, started nothing new, and this is the state.

**Finished and checked** (everything below this section is about these, and all of it is pushed):
- The decoder (`implementations/spec_decode.py`), its simulator and prompt-set helpers (`implementations/spec_sim.py`), 22 tests; **whole suite 116 passed** at 09:42 UTC with the decoder as committed (no change to it since).
- The exactness failure of the first decoder, its cause, the fix, the fault-injection regression test, and the before/after runs (sections 0.2, 5): before the fix 6 of 1.07 million compared sequences differed; **after the fix 0 of 1.74 million** (11 timing sessions and three long runs).
- **L=1 and L=2 (d=128), on clean prompts with the fixed decoder**: hit rates (clean / strict / memorised), five timing sessions each (clean headline, repeat, all 1,011 clean prompts, strict, memorised), long exactness runs, stale-state probe, re-scoring on clean and strict stories, the table-size session for L=1, the step-0 leak check split by contamination class. Every session: outputs identical to the single-thread engine.
- The notes below and Appendix A (generated from the results files by `experiments/q5c_tables.py`).

**Partial** (kept, labelled):
- **d=256, L=2 (`q5_d256L2_20M`): trained, NOT measured.** `results/exp06_ts_q5_d256L2_20M.json` is complete as a training record (all 1,891 stories, i.e. CONTAMINATED: 0.711 bits/byte; it reproduces w7's 0.709 in the tokens-2.. convention). It was not re-scored on clean stories, and there are no hit rates and no timings for it: its training finished at 10:19 UTC (it had been paused for every measurement of the other models) and its measurement chain had not started. The checkpoint exists only in this container (`data/ckpt/`, git-ignored).
- **The trained zero-layer predictor (`q5_d128L0_20M`): training stopped at step 750 of 2,441**; `results/exp06_ts_q5_d128L0_20M.json` carries a `PARTIAL` field. So the task's "hit rates of a zero-layer head" exist only for the small zero-layer model of the superseded mixed prompt set (59.5% against 60.0% for the index order; section 11), not on clean prompts.
- `experiments/q5_measure.sh` gained three environment options (fewer rounds / prompts for a slow model) after its last run; they were syntax-checked, not exercised.

**Was running at stop**: the zero-layer model's training (stopped by me); a waiting script that would have run, after it, `Q5_RED_ROUNDS=5 Q5_ALL_NSEQ=400 Q5_ALL_ROUNDS=3 bash experiments/q5_measure.sh q5_d256L2_20M 100 7 q5_d128L0_20M 1000 100`, then `q5a_hit_rates.py` and `q5b_spec_timing.py` with `pred=q5_d128L0_20M` for the two d=128 models (about 75 minutes in all). None of it started.

Every timing in this file: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware.** The container was restarted once (03:29 UTC) and came back on a *different host*: before, "Xeon @ 2.30 GHz, model 167, 2 MB L2 per core, 504 MB L3"; after, "Xeon @ 2.80 GHz, model 85, 1 MB L2 per core, 33 MB L3", shared and noisy (the same single-thread pass varies by ±20–40% between rounds of one session). **Every number in a results file is from the second host, each file from one session with the training job paused (SIGSTOP) and nothing else running.**

Setup check: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"** (raw files, before the de-duplication fix existed; see 0.1). The setup script rewrites `results/exp06_index_200000000.json` with this machine's build time; I restored the committed file. 06h (GPT-2 tokens) is not needed by this task and was not run.

## 0. Two corrections made during the work — read first

### 0.1 Contaminated data (DATA CONTAMINATION NOTICE, `experiments/tasks/COMMON.md`)

The notice reached this worker at 06:05 UTC. By then the L=1 model had been measured with "the first 200 evaluation stories of at least 40 tokens" as prompts. Of those 200 prompts, 50 came from stories that are verbatim in the train file, and **only 126 were distinct** (TinyStories open alike; a prompt is the separator plus 15 tokens). In addition, the 2,000 training prompts whose continuations pre-filled the learned guess table included 742 candidates equal to an evaluation prompt. All of that is **contaminated data, superseded**; the files are kept in `results/superseded_contaminated/` and the old headline numbers are listed, labelled, in section 15.

What I did (the notice's option without rebuild; models and index unchanged, nothing retrained):
- `results/tinystories_eval_v1_flags.json` (from `origin/main-io9rgj`) flags each of the 1,891 original evaluation stories: `dup` = verbatim in the raw train file, `near` = same first 120 normalised characters as a train story. I recomputed `dup` independently from the local raw files (exact match of the normalised story text): 602 stories, the identical flag vector.
- **Prompt sets** (`implementations/spec_sim.py::eval_story_sets`): **clean** = stories with dup = 0 (1,289 stories, 1,011 distinct prompts) — **the headline everywhere**; **strict** = dup = 0 and near = 0 (1,133 stories, 979 distinct prompts); **memorised** = dup = 1 (602 stories, 523 distinct prompts), reported beside the others and never as a result. A prompt that repeats an earlier prompt of its set is dropped. Unless stated otherwise a run uses the first 200 distinct prompts of a set (182 of the clean 200 are also among the strict 200); one session per model uses all 1,011 clean prompts.
- The training prompts that pre-fill the learned guess table are distinct and exclude every evaluation prompt of any set (`spec_sim.training_prompts`; 742 candidates skipped).
- The checkpoints are re-scored on the clean and the strict stories (`experiments/q5f_rescore_clean.py` → `results/q5_rescore_clean.json`): same windows and conventions as 06d, sums restricted to the stories of a group, divided by the bytes of those stories (1,042,199 clean, 915,266 strict). The "all stories" group reproduces the figures the training script stored (checked in the file).

What remains and is NOT removed by this: **11% of the stories of the gradient slice also occur in the index slice** (COMMON.md). For those training windows the count features are better than they are on new text, so the trained model trusts the counts a little too much; this works against the two-level model. Its size was not measured here. This is the evaluation variant the parent calls "clean-v1" (original evaluation set minus duplicates); numbers are comparable only within it, and the reference table in COMMON.md is contaminated and not quoted.

What the contamination did to this task's numbers (all measured, files named in the sections):

| | clean | strict | memorised | all 1,891 stories (CONTAMINATED) |
|---|---|---|---|---|
| bits/byte, `q5_d128L1_40M` (d=128, L=1) | **0.7483** | 0.7662 | 0.6632 | 0.7223 |
| bits/byte, `q5_d128L2_40M` (d=128, L=2) | **0.7267** | 0.7446 | 0.6492 | 0.7030 |
| step 0 (untrained model = count prior), bits/token | 5.188 | 5.256 | 4.702 | 5.030 |
| index's 1st candidate = the L=1 model's greedy token, greedy continuations | 59.2% | 59.2% | 59.8% | old mixed set: 60.0% |
| the same on real text (teacher-forced) | 59.6% | 59.8% | 61.5% | old mixed set: 60.4% |
| learned table, warm, 1st guess right (L=1) | 73.8% | 73.5% | 72.0% | old mixed set: 85.0% |

So the bits/byte of the models were flattered by 0.02–0.03, the hit rate of the index order hardly at all (a 4-gram index does not memorise a story; the memorised stories are 0.49 bit/token easier for the count prior but its first candidate is the model's choice only 0.6 points more often), and **the learned-table result of 05:45 UTC was inflated by 11 points — by repeated prompts and by training prompts equal to evaluation prompts, not by the index.**

Leak safety (M17), redone (`results/q5_leak_check.json`; the untrained model is the count prior, so its loss shows directly whether the index has seen a window): gradient split 5.173 bits/token, clean evaluation stories 5.188, strict 5.256, index split 4.616, memorised evaluation stories 4.702. Training-side and held-out loss agree to 0.015 bit on clean stories; the old comparison (evaluation stream 5.030, "0.14 bit easier than training") was the contamination showing, and I misread it then as "the evaluation stories are slightly easier".

### 0.2 The decoder was not exact — found by the equality check, fixed, and re-verified

The first runs on clean prompts (06:21–06:38 UTC) **failed the token-for-token check**: 1 of 4,400 compared sequences in one configuration, 1 of 2,800 in another. All earlier runs had passed, by luck: the failure rate was about one sequence in 180,000 (6 of 1.07 million multi-thread sequences compared before the fix; section 5.2). Section 5 has the cause, the fix, the regression test and the before/after runs. Everything timed before the fix is in `results/superseded_before_exactness_fix/` and `results/superseded_contaminated/`; **every number below was measured with the fixed decoder.**

## 1. What this is, and the honest statement

More tokens per second for ONE stream by spending the idle cores on guesses: while the main thread computes position t, other threads already compute positions t+1, t+2, … for the tokens the n-gram index proposes. A right guess is kept, a wrong one is thrown away. **The output is exactly the single-thread greedy output**, token for token; speculation changes timing only. **The price is energy: every thread of a session spins or works all the time, so CPU-seconds per token go UP by (threads ÷ speed-up)** — measured ×1.5 with two threads, ×1.9 with three, ×2.4 with four on the L=1 model, for 1.3×, 1.6× and 1.7× the tokens per second.

Closest prior art, mentioned and not claimed: value prediction and speculative execution in processors (this is a 4-entry speculation window over tokens whose "branch predictor" is the n-gram index); speculative decoding with draft models (which verifies a draft in one batched pass; here the draft is a table lookup and the verification runs concurrently on other cores); lookahead / parallel decoding. What is specific here is engineering: a lock-free hand-over of key/value rows between threads, per layer, cheap enough for a 20–70 µs step.

## 2. Result in short

|  | q5_d128L1_40M | q5_d128L2_40M | q5_d256L2_20M |
|---|---|---|---|
| model: d / layers / gradient tokens | 128 / 1 / 4e+07 | 128 / 2 / 4e+07 | not measured (stopped) |
| bits per byte, clean / strict stories (all stories, CONTAMINATED) | **0.748** / 0.766 (0.722) | **0.727** / 0.745 (0.703) | not measured (stopped) |
| index's 1st guess = the model's exact greedy token, clean / strict / memorised prompts | **59.2%** / 59.2% / 59.8% | **58.9%** / 59.0% / 59.5% | not measured (stopped) |
| ... 2nd / 3rd / 4th guess (clean) | 16.3% / 6.6% / 3.7% | 15.7% / 6.8% / 3.8% | not measured (stopped) |
| positions per cycle if a cycle cost one step, chain of 2 / 3 / 4 threads (clean) | 1.59 / 1.94 / 2.15 | 1.59 / 1.95 / 2.14 | not measured (stopped) |
| learned table (last choice, warm): 1st guess right, clean / strict / memorised; chain4 positions per cycle | 73.8% / 73.5% / 72.0%; 2.59 | 72.1% / 72.1% / 71.0%; 2.54 | not measured (stopped) |
| 1 thread (fast engine), new tokens/s: best / median / per-prompt minima | 29,207 / 20,020 / 30,588 | 11,013 / 8,391 / 11,861 | not measured (stopped) |
| 1 thread, generated bytes/s best | 109,814 | 42,074 | not measured (stopped) |
| 2 threads (chain2, index order): tokens/s best; speed-up best / median / minima | 39,264; **1.34** / 1.60 / 1.42 | 15,019; **1.36** / 1.52 / 1.36 | not measured (stopped) |
| 3 threads (chain3) | 45,608; **1.56** / 1.76 / 1.69 | 16,700; **1.52** / 1.78 / 1.51 | not measured (stopped) |
| 4 threads (chain4) | 49,036; **1.68** / 2.00 / 1.76 | 17,554; **1.59** / 1.88 / 1.61 | not measured (stopped) |
| 4 threads, learned table (chain4 lt) | 44,225; **1.51** / 2.04 / 1.61 | 20,324; **1.85** / 2.16 / 1.85 | not measured (stopped) |
| 4-thread speed-up (chain4), per-prompt minima, in the other sessions: repeat / all prompts / strict / memorised | 1.82 / 1.67 / 1.72 / 1.72 | 1.65 / 1.81 / 1.57 / 1.83 | not measured (stopped) |
| CPU-seconds per token, 2 / 3 / 4 threads, x the 1-thread baseline | 1.49 / 1.92 / 2.38 | 1.47 / 1.98 / 2.51 | not measured (stopped) |
| started speculative+own steps that were used, 2 / 3 / 4 threads | 82.1% / 68.5% / 58.1% | 82.0% / 68.7% / 57.9% | not measured (stopped) |
| outputs identical to the single-thread engine, all timing sessions | yes (5 sessions) | yes (5 sessions) | not measured (stopped) |
| long exactness run: sequences compared / different | 374,070 / 0 | 167,826 / 0 | not measured (stopped) |

Reading.
1. **How often is the next token known before the network runs?** The index's first candidate is the model's exact greedy token 59% of the time (second 16%, third 7%; one of the first three 82%), the same for the L=1 and the L=2 model and on clean and strict prompts. This bounds a chain of 2 / 3 / 4 threads at 1.59 / 1.94 / 2.15 positions per cycle, and any chain at 1/(1−q) = 2.4.
2. **What the cores make of it on this machine**, against w8's fast single-thread engine: 2 threads 1.34–1.36×, 3 threads 1.52–1.56×, 4 threads 1.59–1.68× in the best round of the headline sessions; over all sessions the 4-thread figure is 1.46–1.84 (L=1, six sessions) and 1.56–1.94 (L=2, five sessions), which is this host's noise, not a difference between prompt sets. In tokens per second: 29,200 → 49,000 (L=1) and 11,000 → 17,600 (L=2); in generated bytes per second 110,000 → 184,000 and 42,000 → 67,000.
3. **The price**: CPU-seconds per token ×1.5 with two threads, ×1.9–2.0 with three, ×2.4–2.5 with four. 42% of the steps a 4-thread session starts are thrown away. The fourth thread adds 3–14% tokens per second for a third more CPU time.
4. **Not all of it is speculation** (section 8): on everything but the tail, speculation alone divides the time per position by 1.70–1.75 with four threads; the tail is divided by 2.3–2.4 by splitting its full-vocabulary product over the four threads, which is a different use of the same cores.
5. **A better predictor than the index exists and it is the model's own past output** (section 9): a table of the model's last choice per context is right 72–74% of the time on clean prompts and lifts the 4-thread chain to 2.7 positions per cycle. On the L=2 model that is worth 13% more tokens per second in every session (4 threads: 1.85–2.11× in the best round); on the L=1 model it is worth nothing measurable. The zero-layer head asked for by the task was not measured on clean prompts (State at stop; on the superseded prompt set it was no better than the index order, section 11).
6. **Exactness** (section 5): the decoder as first measured was wrong about once in 180,000 sequences; the equality check of the timing harness caught it on the first clean run. After the fix: 0 differences in 1.74 million compared sequences (11 timing sessions and three long runs), a fault-injection test, and an argument that does not depend on counting.
7. **d=256 was not measured** (State at stop).
8. **This is a statement about one noisy 4-vCPU cloud host** with 1 MB of second-level cache per core. On the first host (2 MB per core; development runs with random weights, section 10) four threads did 2.7–3.9× on positions whose guess is always right. The laptop has to be measured (section 13).

## 3. What was built

| File | Content |
|---|---|
| `implementations/spec_decode.py` | the decoder: `SpecDecoder` (session object: threads, shared state), `spec_thread` (the code of every thread: main loop, worker loop, the step with row hand-over), schemes (`chain2-4`, `wide3-4`, `mixed4`, `fork4`, or any tree), cheap predictors (`guesses`), the guess table and its learned variant, the tail on several threads (`_tail`), the hand-off benchmark (`handoff_ns`) |
| `implementations/spec_sim.py` | no threads: `trace_sequence` / `trace_ranks` / `trace_ranks_learned` (where the model's choice sits among the guesses), `expected_tokens` (closed form), `simulate` (replay of the cycle protocol: cycle counts, and with stage times a predicted wall time), `eval_story_sets` / `training_prompts` (the prompt sets of 0.1) |
| `tests/test_spec_decode.py` | 22 tests (section 5) |
| `experiments/q5a_hit_rates.py` | step 1 of the task: hit rates and ideal positions per cycle by prompt set → `results/q5_hit_rates_<model>.json` |
| `experiments/q5b_spec_timing.py` | step 2: all configurations interleaved, equality check on every output, stage profile, model prediction → `results/q5_spec_timing_<model>[_set-…][_repeat/_allprompts].json` |
| `experiments/q5g_exactness_stress.py` | long equality runs → `results/q5_exactness_stress_<model>*.json` |
| `experiments/q5f_rescore_clean.py` | the checkpoints on clean / strict / all / memorised stories → `results/q5_rescore_clean.json` |
| `experiments/q5d_leak_check.py`, `q5e_stale_state_probe.py` | step-0 leak check; a probe of a context-aware predictor (counts only) |
| `experiments/q5c_tables.py` | every table of this file from the results files |
| `experiments/q5_train_resumable.py`, `q5_train_queue.sh`, `q5_measure.sh` | 06d with checkpoint/resume (the restart killed a 67-minute run), the training queue, "pause training, measure one model, resume" |

Nothing under `research/` was edited; no existing results file and no existing code was changed (`tiny_infer_fast.py` is imported, not modified). `results/tinystories_eval_v1_flags.json` is the parent's file, copied unchanged.

## 4. The design as built

**Scheme.** Every thread ("slot") has a fixed place in a small tree: its parent slot and the rank of the parent's guess it takes. Slot 0 is the main thread. `chain4`: 0←1←2←3 (best guess after best guess); `wide4`: slots 1, 2, 3 take the three best guesses for token t+1; `mixed4`: 0←1←2 plus slot 3 on the second guess for t+1; `fork4`: 0←1, then slots 2, 3 on the two best guesses for t+2.

**One cycle** (base position t: tokens 0..t are final).
1. The main thread opens the cycle (one atomic store of the cycle id), looks up the short list of position t, takes the guesses for token t+1 and publishes them as "assignments" (assumed tokens) to its children. With the guess table (below) it hands out the assignments of *all* slots at once.
2. Every slot, on receiving its assignment: (a) publishes its own children's assignments if the main thread has not (guess table, or its own index lookup); (b) does the index lookup of its position (needed after its step); (c) runs the transformer step for its position; (d) scores its 64 candidates and publishes its choice, or "the tail is needed" together with its hidden state, **and the assumed tokens it computed with**.
3. Inside the step, after the first matrix product of layer l (the one that produces query, key and value), a slot publishes its key/value row of that layer (d floats each) and an atomic "layer l published" word. Before the attention of layer l it copies the rows of its ancestors for that layer, waiting if one is not there yet. So the threads go through the layers side by side, each slightly behind its parent (a wavefront), and **a right guess is finished when its parent is finished: it saves the whole step**, not half of it.
4. The main thread, after its own choice, walks down the tree: while a child was given exactly the token just chosen, it waits for that child, **checks that the child's reported tokens are the committed ones**, and takes its choice. Then the next cycle starts at the first position without a final token. Everything else is abandoned: threads check the cycle id after every matrix product (at most ~4d² multiply-adds of stale work).

**Private key/value caches, commit by copying rows.** Each thread owns a full, contiguous KV cache. Rows it lacks are copied in: its ancestors' rows of the current cycle from their published rows, and the rows committed in the previous cycle straight from the rows their slots published then. Published rows are double-buffered by cycle parity, so those stay intact for one whole cycle; a thread validates "the cycle id is still the one I read" *after* copying and only then marks the rows as held. A thread whose own work was accepted keeps its rows (it holds everything up to its own position). The main thread writes the accepted rows to a commit log; only a thread that missed a whole cycle reads from there. Because every thread runs the kernels of `step_fast` on a cache with exactly the rows the single-thread engine has, in the same order, the floating-point results are bit-identical (tested).

**Synchronisation.** No locks, no queues: one int64 control block; a polled word has its own cache line; data is written first and then a cycle-tagged word with an atomic store; readers spin on atomic loads with PAUSE. A value read under the tag of cycle c is only used while the main thread is in cycle c, and the main thread leaves a cycle only when it no longer needs anything in flight. Threads write only their own buffers, result words and published rows — **with one exception, which was the bug of 0.2: the assignment words of a slot have two possible writers** (its parent thread, and the main thread when it hands out whole paths). They are therefore treated as a hint: what counts is the thread's own report of the tokens it used. The main thread never depends on a worker for progress: a child that has not picked its assignment up when the main thread finishes is not waited for (and an optional time limit abandons a child that was descheduled). Atomics, PAUSE, RDTSC and prefetch are llvmlite intrinsics inside numba `nogil` code; the thread function is one numba function whose per-cycle work is inlined closures (a separate function taking ~90 arrays costs ~0.6 µs per call).

**Guess table.** The guesses for a position are a function of its last three tokens (index order). Looking them up is an index lookup (several cache misses in a 0.8 GB structure: about 2 µs on the second host), and a child cannot start before its parent did that, so the lookups of a chain are serial. The guess table (2¹⁸ 64-bit words: 16-bit tag + three tokens per hashed context, filled from 10⁶ tokens of *training* text before every timed pass and updated on misses) lets a thread publish its children's guesses after one probe, and lets the main thread hand out the whole chain at once. It is only a source of guesses: a wrong entry costs a wrong guess, never a wrong token. Hit rate in the timed runs: 73–77% (index-order table), 87% (learned table).

**Learned table ("last choice").** The same table with three rows for contexts of 8, 5 and 3 tokens (longest asked first), in which the main thread also writes every token the model actually chooses, in front of what was there. Before a timed pass it is filled with the index order as above and with the model's own greedy continuations of 2,000 training prompts; it is reset to that state before every pass, so nothing learned from a timed prompt is carried into the next pass, and within a pass every prompt is distinct. Section 9.

**Tail.** The full-vocabulary tail is evaluated only for final positions (never speculatively), by the main thread with the other threads helping: each thread has a fixed block of the vocabulary and does, on its block, the int16 screen product, the masking, the bounds (job 1) and then, given the global lower bound, lists the rows that can still be the maximum and sums exp(logit − bound) (job 2). The main thread evaluates the listed rows exactly and decides "wins"/"loses" from the summed log-sum-exp with a 10⁻⁶ margin inside w8's proven band; undecided cases go to the float32 product and w8's reference formula. The result is w8's `_tail_screened` result (tested on 300 cases × 3 screens × 5 thread settings, including cases inside the rounding band). **This is a second, independent use of the idle cores and not speculation; section 8 separates the two.**

**Prompt.** Prompt positions are "guesses that are always right": with a chain of n threads the prompt is processed n positions per cycle.

## 5. Exactness

### 5.1 What is tested

`tests/test_spec_decode.py` (22 tests; the whole suite: section 12):
- the step is **bit-identical** to `tiny_infer_fast.step_fast` (7 model shapes, with and without hashed memories), and causal (changing tokens after t changes no hidden state at positions ≤ t);
- every scheme × predictor × tail mode (exact / tail always / head only), with the escape firing on none, all and some positions: tokens and tail counts equal to `generate_escape_fast`, which is checked against the reference engine and PyTorch's exact greedy in the same test;
- sequences are independent of what the session decoded before (40 jobs in three orders, prompt lengths 1..T−1, one new token, prompt + new = T), a shorter generation is a prefix of a longer one, sessions restart;
- give-up paths (wait limit of 1 ns), spinning without PAUSE, 3-bit index directory, guess table cold / warmed / tiny (every probe collides), learned table for every scheme;
- real shapes (d=128, L=2, T=128, V=8,192, m=64);
- the chunked products are bit-identical to w8's whole-array products; the tail decision equals w8's (see section 4);
- the simulator counts exactly the cycles and per-slot acceptances of the real decoder when the latter is run in `strict` mode (5 schemes × 3 predictors × pipelined/serial prompt);
- **fault injection** (new, 5.2): every n-th assignment a thread picks up is computed with one wrong assumed token while its assignment words stay right; the tokens must not change.

In every timing session every configuration is compared with the fast engine on every prompt (100 new tokens and 1 new token) in every round, and `experiments/q5g_exactness_stress.py` decodes all 1,011 distinct clean prompts over and over.

### 5.2 The failure, its cause, the fix

**Failure.** `all_outputs_identical_to_fast_engine: false` in the first two clean sessions: one sequence of `spec:chain4:self0:gt+s16` and one of `spec:chain4:index:lt+s16` differed from the single-thread engine in one round (files in `results/superseded_before_exactness_fix/`). A dedicated run of that decoder (`git show 139b49e:implementations/spec_decode.py`) for 14 minutes: **3 of 507,522 sequences differ** (`results/q5_exactness_stress_q5_d128L1_40M_BEFORE_FIX.json`). The earlier sessions on the mixed prompt set (83,700 multi-thread sequences compared, all identical) had simply not hit it. In all, 6 of 1.07 million sequences compared before the fix differ: 2 of 190,000 in the four clean sessions, 3 of 507,522 in the dedicated run, 1 of 285,102 in a first stress run that exists as console output only, 0 of 83,700 before. "0 differences in every results file", as the notes of 05:45 UTC said, was a true statement about those files and a wrong statement about the decoder.

**Cause.** A record taken at the moment of one event (a temporary instrument in the main thread's acceptance path; console output) shows what happened: cycle 1,175,381, base position 45, the main thread had itself handed out slot 2's assignment in that cycle, slot 2 had computed with the assumed tokens [1241, 411], while its assignment words read [411, 263] under the current tag — and [411, 263] were the committed tokens. So a thread had computed on tokens other than those its assignment showed when the main thread looked. The assignment words of a slot have two writers: the main thread, when the guess table lets it hand out the whole chain at once, and the slot's parent thread otherwise. The sequence below is my reconstruction from the code; it is the only one I found that produces the record ([1241, 411] is what the parent thread would have published one cycle earlier: its own token and its guess for the next position), and the fix that removes it removed the failures:
1. Cycle c−1 ends while the thread of slot 1 is still about to serve it (a thread that has not picked up its assignment is not waited for). It picks the old assignment up late and prepares its guess for its child, slot 2.
2. Cycle c begins; the main thread publishes slot 2's assignment (tokens, then the tag c). Slot 2's thread sees the tag.
3. The late thread of slot 1, still in cycle c−1, writes ITS guess for slot 2 into the same words (tokens, then the tag c−1).
4. Slot 2's thread reads the tokens — the stale ones — and computes its step with them.
5. The thread of slot 1 notices that its cycle is over, starts cycle c, finds that its child's tag is not c (its own stale store), and publishes the correct assignment again, with tag c.
6. The main thread later finds tag c and a last token equal to the token it has just chosen, waits for slot 2 and accepts a result that was computed for another path.
Had step 5 not happened the stale tag would have made the main thread reject the slot; it is the *repair* by the same late thread that hid the damage. The window (between a child's look at the tag and its read of the tokens, a fraction of a microsecond) explains the rate.

**Fix** (`implementations/spec_decode.py`, commit 8b98f5d):
- every thread publishes, in its own result words and under its own "done" tag, the assumed tokens it actually computed with; the main thread accepts a result only if all of them equal the committed tokens (`results_rejected_assumed_tokens_not_the_committed_ones` in `stats()`). The assignment words are no longer evidence of anything. This closes the hole whatever the interleaving: an accepted thread computed on the committed path, and so did each of its ancestors, whose rows it used.
- a thread does not start an assignment, and a parent does not publish to its children, once the cycle is over (two atomic loads); this makes the overwrite itself rare, the check above is what guarantees the result.
- I went through every other shared word again for a second writer (rows, results, commit log, tokens, tail blocks, header): each has one writer, or a compare-and-swap claim; a late thread's writes to its own words always precede its valid ones. The guess table has several writers by design and is only a source of guesses.

**Why the output is exact — the argument after the fix** ("committed" = decided by the main thread):
1. *Tokens.* A thread computes position t+j from its private token array: positions up to t are copies of the committed tokens, positions t+1..t+j are the assumed tokens, which it reports. The main thread uses the result only if the reported tokens equal the committed tokens of t+1..t+j.
2. *Rows of committed positions.* A thread takes them from the commit log (written by the main thread alone, from the rows of accepted threads, and read only after the "committed up to" word covers them) or from the rows accepted threads published in the previous cycle (nobody overwrites those before the cycle after the current one begins; the reader re-reads the cycle id after copying and discards the copy if it changed).
3. *Rows of this cycle's ancestors.* Taken from the ancestor's published rows under the ancestor's own progress word of this cycle. The main thread walks down the tree, so the ancestors of an accepted thread are accepted, hence computed on committed tokens by 1.
4. *Same kernels, same order, same rows*: the hidden state of an accepted position is bit-identical to the single-thread engine's (tested), so are its candidate scores, and the tail is evaluated for committed positions only, by the main thread, with w8's decision (tested).
5. Every word used in 2–4 has one writer, and a late thread's stale writes to its own words precede its valid ones in its own program order; the cycle header is re-validated by each reader; the assignment words, the only ones with two writers, are no longer evidence.

The argument assumes x86 store ordering (data stored before a tagged atomic store is visible to whoever sees the tag) and that the compiler does not move a plain load above the atomic load that guards it. Nothing in numba promises the second; I did not inspect the machine code, and the evidence that it holds with numba 0.68.1 / llvmlite 0.50.0 (LLVM 22.1) is the runs below. A C implementation would mark the guarded data and use acquire/release explicitly.

**Regression test.** `test_a_thread_that_computed_with_other_tokens_than_assigned_is_never_accepted`: with the fault injection the tokens stay exact for 9 scheme/option combinations and results are rejected; run against a copy of the decoder with the check disabled, the same injection produces wrong sequences (4 to 10 of 10), so the test would have caught the bug.

**After the fix.**

| file | decoder | configuration | threads | sequences compared | new tokens | sequences different | results rejected by the path check | positions/cycle |
|---|---|---|---|---|---|---|---|---|
| `q5_exactness_stress_q5_d128L1_40M.json` | fixed | `spec:chain4:index:lt+s16` | 4 | 111,210 | 5,616,105 | **0** | 0 | 2.78 |
| `q5_exactness_stress_q5_d128L1_40M.json` | fixed | `spec:chain4:self0:gt+s16` | 4 | 76,836 | 3,880,218 | **0** | 0 | 1.67 |
| `q5_exactness_stress_q5_d128L1_40M.json` | fixed | `spec:chain3:index:gt+s16` | 3 | 90,990 | 4,594,995 | **0** | 0 | 2.09 |
| `q5_exactness_stress_q5_d128L1_40M.json` | fixed | `spec:mixed4:index:lt+s16` | 4 | 95,034 | 4,799,217 | **0** | 0 | 2.44 |
| `q5_exactness_stress_q5_d128L1_40M_AFTER_FIX_same_settings.json` | fixed | `spec:chain4:index:lt+s16` | 4 | 283,080 | 14,295,540 | **0** | 0 | 2.79 |
| `q5_exactness_stress_q5_d128L1_40M_AFTER_FIX_same_settings.json` | fixed | `spec:chain4:self0:gt+s16` | 4 | 220,398 | 11,130,099 | **0** | 0 | 1.67 |
| `q5_exactness_stress_q5_d128L1_40M_BEFORE_FIX.json` | BEFORE the fix | `spec:chain4:index:lt+s16` | 4 | 293,190 | 14,806,095 | **0** | - | 2.79 |
| `q5_exactness_stress_q5_d128L1_40M_BEFORE_FIX.json` | BEFORE the fix | `spec:chain4:self0:gt+s16` | 4 | 214,332 | 10,823,766 | **3** | - | 1.67 |
| `q5_exactness_stress_q5_d128L2_40M.json` | fixed | `spec:chain4:index:lt+s16` | 4 | 48,528 | 2,450,664 | **0** | 0 | 2.73 |
| `q5_exactness_stress_q5_d128L2_40M.json` | fixed | `spec:chain4:self0:gt+s16` | 4 | 34,374 | 1,735,887 | **0** | 0 | 1.59 |
| `q5_exactness_stress_q5_d128L2_40M.json` | fixed | `spec:chain3:index:gt+s16` | 3 | 40,440 | 2,042,220 | **0** | 0 | 2.09 |
| `q5_exactness_stress_q5_d128L2_40M.json` | fixed | `spec:mixed4:index:lt+s16` | 4 | 44,484 | 2,246,442 | **0** | 0 | 2.41 |

Same two configurations, same duration, same prompts as the before-run: 0 of 503,478 (before: 3 of 507,522; the configuration that failed 3 times in 214,332 sequences: 0 of 220,398). All timing sessions made after the fix are identical in every round (11 sessions). The path check never fired in these runs (`rejected` = 0): with the two guards the overwrite no longer happens often enough to be seen; the check stays as the guarantee.

What I take from this: an equality check over 10⁵ sequences is not evidence of exactness for a lock-free protocol; the argument has to hold word by word, and "one writer per word" has to be literally true.

## 6. The expression

Let q_r = P(the model's choice is the predictor's guess of rank r). For a scheme (tree) let π_s = P(every guess on the path from the root to slot s is right). A cycle commits 1 + (number of accepted slots) positions, and since at most one child of a slot can be right,

  **E[positions per cycle] = 1 + Σ_{s>0} π_s**,  π_s = Π_{edges on the path} q_rank(edge)  if guesses are independent.

- chain of n threads: 1 + q₀ + q₀² + … + q₀ⁿ⁻¹ = (1 − q₀ⁿ)/(1 − q₀) → 1/(1 − q₀) as n grows (the limit of M7's lossless-speculation law, reached here with cores instead of batch width);
- wide, n threads: 1 + q₀ + q₁ + … + q_{n−2};  mixed4: 1 + q₀ + q₀² + q₁;  fork4: 1 + q₀ + q₀q₀ + q₀q₁.

A cycle lasts one single-thread token time S (lookup + step + scoring), stretched by κ_n (n busy cores slow each other), plus the time the main thread waits for the deepest accepted slot, plus tails:

  **speed-up(n) = E[positions per cycle] · (S + t̄_tail,1) / (κ_n·S + E[wait] + E[positions per cycle]·t̄_tail,n)**,

with t̄_tail the mean tail time per position (tails are evaluated for every committed position that needs one, so their cost per cycle grows with the positions per cycle; speculation does not shorten them, the block-parallel product does).

The brief's "approaches 1/(1 − p/2)" would be the two-thread result if a right guess saved half a step (child allowed to start when the parent is half-way). With the per-layer hand-over the child runs alongside its parent and a right guess saves the whole step: two threads give 1 + p in the ideal, i.e. 1.59 at p = 0.59 instead of 1.42.

Measured against this (clean prompts, greedy continuations, generated tokens only):

| model | scheme | closed form with the measured q | replay of the protocol on the token traces |
|---|---|---|---|
| q5_d128L1_40M | chain2 / chain3 / chain4 | 1.592 / 1.942 / 2.149 | 1.591 / 1.940 / 2.152 |
| q5_d128L1_40M | wide3 / wide4 | 1.755 / 1.821 | 1.762 / 1.817 |
| q5_d128L1_40M | mixed4 / fork4 | 2.105 / 2.039 | 2.114 / 2.034 |
| q5_d128L1_40M | chain6 / chain8 (more threads than this machine has) | 2.345 / 2.413 | 2.323 / 2.373 |
| q5_d128L2_40M | chain2 / chain3 / chain4 | 1.589 / 1.936 / 2.140 | 1.589 / 1.947 / 2.144 |
| q5_d128L2_40M | wide3 / wide4 | 1.746 / 1.814 | 1.746 / 1.815 |
| q5_d128L2_40M | mixed4 / fork4 | 2.093 / 2.029 | 2.102 / 2.040 |
| q5_d128L2_40M | chain6 / chain8 (more threads than this machine has) | 2.332 / 2.398 | 2.315 / 2.362 |

The independence formula is accurate to 1% for the index order: right guesses do not come in runs (L=1: P(hit | previous hit) = 58.0%, P(hit | previous miss) = 60.5%). For the learned table they do (76.9% vs 65.0%), and the closed form overestimates the chain by 4%. The real decoder's cycle count equals the replay's exactly when it always waits for the right child (test), and in the timed runs its positions per cycle agree with the replay to 0.5% (it gave a child up 32 times in 10,060 cycles).

## 7. Measurements

All tables: Appendix A (generated by `experiments/q5c_tables.py`; nothing typed by hand). Protocol of 06e: prompt = separator + 15 tokens of an evaluation story, 100 new tokens, exact greedy, batch 1, the clock around the Python loop over the prompts. Every round runs every configuration once (order rotated). Three statistics per configuration because the host is noisy: the best round, the median round, and the sum over prompts of each prompt's fastest round ("per-prompt minima": the least disturbed estimate; every configuration gets the same treatment). The 1-thread baseline of a session is the faster of `fast` (w8's engine as 05e ran it, int8 screen) and `fast16` (the same with w8's int16 screen) in that session.

**Step 1, no threads (hit rates).** Appendix A, "Hit rates" and "Positions committed per cycle". The index's first candidate is the model's exact greedy token 59% of the time on the greedy continuations of clean prompts, for the L=1 and the L=2 model alike (L=1: 59.2 / 16.3 / 6.6% for the first three guesses; L=2: 58.9 / 15.7 / 6.8%); one of the first three 82%. Strict prompts give the same numbers to 0.1 point, memorised prompts 0.6 points more. On real text (teacher-forced) the index's first candidate is the model's choice 59.6% of the time and the true token 41.9% of the time (the model itself: 53.0%). The index's own count share of its first candidate is an excellent confidence signal (first guess right 30% of the time when the share is below 0.2, 99% above 0.8).

**Step 2, threads.** Appendix A, "Timings" (one block per model: every configuration in the clean headline session, the same configurations across the five sessions, predicted against measured, stage times, CPU accounting). Section 2 has the 1 / 2 / 3 / 4-thread lines; section 8 says where the time goes.

**Hand-off.** One word handed between two spinning threads and back: 203–243 ns round trip with PAUSE in the spin loop (best of five runs of 200,000 round trips, in each session), i.e. about 0.1 µs one way; inside the decoder, publish of an assignment → pick-up by a thread that was waiting: 113–396 ns (mean per slot and configuration). Fetching one key/value row of one layer that another core wrote: 0.5–1.0 µs at d=128. Against a step of 20 µs (L=1) or 72 µs (L=2) these are small; what a chain loses is listed in section 8.

**CPU-seconds per token** = threads × wall time ÷ tokens (every thread spins or works all the time). L=1, clean: 34.2 µs on one thread; 50.9 / 65.8 / 81.6 µs with 2 / 3 / 4 threads (×1.49 / ×1.92 / ×2.38). Of the steps the threads start, 82% / 69% / 58% end up in the output; the rest is thrown away, and a fifth of a 4-thread session is spinning (table "where the CPU time of a session goes").

## 8. What limits the speed-up, and how much of it is speculation

A 4-thread session does two different things with the other three cores: it speculates on the next positions, and it splits the full-vocabulary product of a tail evaluation into four blocks. The second is not speculation and would work without it. The main thread's own clock separates them (table "Speculation and the block-parallel tail" in Appendix A; best round of each configuration; µs per committed position, prompt positions included):

| | 1 thread, same code | 2-thread chain | 3-thread chain | 4-thread chain | 4-thread chain, tail on one thread | 4-thread chain, no guess table | 4-thread chain, learned table |
|---|---|---|---|---|---|---|---|
| **L=1 (d=128)**: everything but tails | 24.6 | 17.5 | 15.1 | 14.5 | 16.9 | 17.8 | 15.8 |
| L=1 (d=128): tails | 6.3 | 4.0 | 3.4 | 2.6 | 6.6 | 3.3 | 3.1 |
| L=1 (d=128): total (÷ against 1 thread) | 30.9 | 21.5 (1.44) | 18.4 (1.68) | 17.1 (1.81) | 23.6 (1.31) | 21.2 (1.46) | 18.9 (1.64) |
| **L=2 (d=128)**: everything but tails | 78.5 | 51.7 | 46.4 | 44.8 | 39.1 | 42.8 | 38.5 |
| L=2 (d=128): tails | 8.0 | 5.2 | 4.1 | 3.4 | 7.2 | 3.8 | 3.2 |
| L=2 (d=128): total (÷ against 1 thread) | 86.4 | 56.9 (1.52) | 50.5 (1.71) | 48.2 (1.79) | 46.3 (1.87) | 46.6 (1.86) | 41.7 (2.08) |
| **d=256, L=2** | not measured (stopped) | | | | | | |

So, for the 4-thread chain in index order: **speculation divides the time of everything but the tail by 1.70 (L=1) and 1.75 (L=2); the block-parallel product divides the tail's time by 2.4 and 2.3**; together ÷1.81 and ÷1.79 against one thread of the same code. (These ratios are against the 1-thread decoder; against the fast engine, the baseline of section 2, the same sessions give 1.68 and 1.59 best, 1.76 and 1.61 in per-prompt minima: the 1-thread decoder ran at 0.90–0.95 of the fast engine in these sessions. In a separate interleaved test of the two on a quiet machine they were equal in the median and within ±5% in the best round, which is inside this host's noise; I could not attribute the difference to anything in the code, and aligning or packing the private buffers changed it by ±3% in either direction.)

Why speculation gives 1.7 where the token counts allow 2.29 positions per cycle (L=1 numbers; `stats()` of the best round):
1. **A cycle with four busy threads is longer than a single-thread step.** The main thread's own work per cycle is 28.2 µs instead of 24.3: its step takes 22.9 µs instead of 20.2 (four independent 1-thread decoders at once slow each other by 20%, three by 15%, two by 7%: shared cache and memory traffic, measured in the same session), its lookup plus handing out the assignments 3.2 instead of 1.7, fetching the rows the other threads committed 0.65.
2. **The main thread waits for the deepest accepted thread**: 4.1 µs per cycle. That thread received its assignment 1.4–1.7 µs after the cycle began, copies up to three ancestors' rows per layer and waits 0.4–1.1 µs for them.
3. **The tail is serial per position** and is needed at 4.4% of the positions (5.1% of the generated ones): 143 µs on one thread, 60–68 µs with four blocks (hand-over of two jobs, the survivors' exact evaluation and the decision stay on the main thread).
4. What does *not* cost wall time: thrown-away steps (29% of the CPU time of a 4-thread session) and spinning (19%); they cost energy.

For L=2 the step is 3.5 times longer than for L=1 (71.5 µs: two layers of weights, 1.57 MB, no longer fit this host's 1 MB second-level cache), so the hand-over overheads weigh less, but the main thread waits longer for its children (9.9 µs per cycle) and its own step is 14% slower with four threads busy.

**The model against the measurement.** `spec_sim.simulate` replays the protocol on the token traces with the stage times of the 1-thread decoder of the same session (lookup, step, scoring, tail, row fetch, hand-off) and, in its second variant, the measured slowdown of k busy cores and the measured tail time with k threads. Relative to the 1-thread decoder, chain of 2 / 3 / 4 threads in index order:

| | predicted, 1-thread stage times | predicted, with neighbour slowdown and measured tail | measured, best round | measured, per-prompt minima |
|---|---|---|---|---|
| L=1 (d=128) | 1.40 / 1.59 / 1.70 | 1.49 / 1.71 / 1.86 | 1.44 / 1.67 / 1.79 | 1.50 / 1.78 / 1.86 |
| L=2 (d=128) | 1.49 / 1.76 / 1.91 | 1.47 / 1.86 / 1.90 | 1.52 / 1.69 / 1.77 | 1.50 / 1.66 / 1.77 |
| d=256, L=2 | not measured (stopped) | | | |

The model is within 4% for L=1 and overestimates the 3- and 4-thread chains of L=2 by 7–12%; it overestimates the trees with alternatives (mixed4, fork4, wide4) and the learned table on L=1 by 10–25% (Appendix A): where more threads are busy for more of the cycle, the threads slow each other more than the "k independent decoders" measurement says. The positions per cycle of the model and of the real decoder agree to 0.5% everywhere.

## 9. A better cheap predictor: the model's own last choice

The task asked for the hit rates of "a slightly better cheap predictor (zero-layer head)". The zero-layer head is not better than the index order (section 11). What is better costs nothing to train: **a table of what the model itself chose the last time the same tokens preceded** (section 4, "Learned table").

**Hit rates** (counts, no threads; `q5a` replays the decoder's own table code over the greedy continuations of the 200 distinct prompts of a set, in order, the table carrying over from one prompt to the next as in a session; the training prompts that pre-fill it are distinct and none equals an evaluation prompt):

| predictor (clean prompts unless said) | q5_d128L1_40M: 1st guess right | one of 3 | chain4 positions per cycle | the table knew the context | q5_d128L2_40M: 1st guess right | one of 3 | chain4 positions per cycle | the table knew the context |
|---|---|---|---|---|---|---|---|---|
| index order | 59.2% | 82.1% | 2.15 |  | 58.9% | 81.4% | 2.14 |  |
| last choice, contexts of 3 tokens, empty at the first prompt | 63.2% | 85.1% | 2.23 | 68.8% | 62.2% | 84.1% | 2.21 | 67.5% |
| contexts of 5 / 3 tokens, empty at the first prompt | 65.5% | 85.9% | 2.30 | 68.8% | 64.3% | 85.0% | 2.27 | 67.5% |
| contexts of 8 / 5 / 3 tokens, empty at the first prompt | 66.3% | 86.0% | 2.32 | 68.8% | 65.4% | 85.1% | 2.30 | 67.5% |
| 8 / 5 / 3, pre-filled from 500 training prompts | 70.0% | 88.1% | 2.44 | 72.8% | 68.3% | 87.3% | 2.39 | 71.5% |
| **8 / 5 / 3, pre-filled from 2,000 training prompts** (the `lt` configurations) | 73.8% | 90.8% | 2.59 | 76.7% | 72.1% | 89.7% | 2.54 | 76.0% |
| the same, nothing learned while decoding (`ltfrozen`) | 71.0% | 89.6% | 2.49 | 76.7% | 69.8% | 88.4% | 2.46 | 76.0% |
| 3-token contexts, pre-filled from 2,000 training prompts (`lt1`) | 63.6% | 86.3% | 2.24 | 76.6% | 62.7% | 85.6% | 2.23 | 75.8% |
| STRICT prompts: index order | 59.2% | 82.1% | 2.15 |  | 59.0% | 81.5% | 2.15 |  |
| STRICT prompts: 8 / 5 / 3, pre-filled from 2,000 training prompts | 73.5% | 90.5% | 2.58 | 76.8% | 72.1% | 89.7% | 2.54 | 76.3% |
| MEMORISED prompts: index order | 59.8% | 83.2% | 2.16 |  | 59.5% | 82.5% | 2.14 |  |
| MEMORISED prompts: 8 / 5 / 3, pre-filled from 2,000 training prompts | 72.0% | 90.2% | 2.53 | 77.8% | 71.0% | 89.4% | 2.49 | 77.5% |

So the model's exact greedy token is the first guess 72–74% of the time instead of 59%, one of three guesses 90% instead of 81–82%, and a 4-thread chain would commit 2.5–2.6 positions per cycle instead of 2.15 if a cycle cost one step. Strict prompts give the same; memorised prompts slightly less. Where it comes from: the greedy continuations of *different* prompts repeat each other — 40% of the 5-grams of a continuation already occurred in an earlier continuation of the same 200 prompts (39.5% L=1, 40.3% L=2; strict the same, memorised 43–44%) — and after a repeated context the model nearly always chooses the same token. With this predictor right guesses come in runs (L=1: 76.9% after a hit, 65.0% after a miss; index order: 58.0% and 60.5%), which a chain uses and the independence formula of section 6 overstates by 4%.

**In the decoder** the 4-thread chain commits 2.72 (L=1) and 2.67 (L=2) positions per cycle instead of 2.29 and 2.28, and 69% of the started steps are used instead of 58%. Tokens per second, 4-thread chain, every session (speed-up over the fast engine of the same session: best / median / per-prompt minima):

| model | session | index-order table: speed-up best / median / minima | learned table | learned, frozen | learned, cold | positions per cycle: index / learned |
|---|---|---|---|---|---|---|
| q5_d128L1_40M | clean, headline | 1.68 / 2.00 / 1.76 | 1.51 / 2.04 / 1.61 | 1.53 / 2.14 / 1.71 | 1.46 / 1.96 / 1.57 | 2.29 / 2.72 |
| q5_d128L1_40M | clean, repeat | 1.84 / 1.70 / 1.82 | 1.90 / 1.81 / 1.88 | 1.66 / 1.66 / 1.73 | 1.67 / 1.54 / 1.66 | 2.29 / 2.71 |
| q5_d128L1_40M | clean, all prompts | 1.59 / 1.66 / 1.67 | 1.62 / 1.81 / 1.72 | 1.68 / 1.73 / 1.69 | 1.56 / 1.72 / 1.64 | 2.28 / 2.68 |
| q5_d128L1_40M | strict | 1.67 / 1.52 / 1.72 | 1.69 / 1.55 / 1.70 | 1.73 / 1.54 / 1.72 | 1.64 / 1.45 / 1.60 | 2.27 / 2.69 |
| q5_d128L1_40M | memorised | 1.56 / 1.96 / 1.72 | 1.70 / 2.14 / 1.87 | 1.71 / 1.92 / 1.80 | 1.67 / 1.95 / 1.76 | 2.28 / 2.65 |
| q5_d128L2_40M | clean, headline | 1.59 / 1.88 / 1.61 | 1.85 / 2.16 / 1.85 | 1.83 / 2.22 / 1.85 | 1.85 / 2.01 / 1.80 | 2.28 / 2.67 |
| q5_d128L2_40M | clean, repeat | 1.68 / 1.96 / 1.65 | 1.97 / 2.19 / 1.94 | 1.93 / 2.17 / 1.90 | 1.70 / 2.04 / 1.75 | 2.28 / 2.67 |
| q5_d128L2_40M | clean, all prompts | 1.93 / 1.70 / 1.81 | 2.11 / 2.19 / 2.06 | 2.11 / 2.06 / 2.00 | 2.09 / 2.10 / 2.01 | 2.27 / 2.62 |
| q5_d128L2_40M | strict | 1.56 / 1.82 / 1.57 | 1.92 / 2.07 / 1.85 | 1.90 / 2.06 / 1.85 | 1.88 / 1.94 / 1.79 | 2.28 / 2.66 |
| q5_d128L2_40M | memorised | 1.94 / 1.90 / 1.83 | 2.02 / 2.06 / 1.89 | 2.03 / 2.12 / 1.90 | 2.02 / 2.09 / 1.89 | 2.28 / 2.63 |

Reading. **For the L=2 model the learned table is worth 13% on average: in all five sessions the 4-thread chain is faster with it (per-prompt minima 1.85–2.06 against 1.57–1.83), 1.85–2.11× the fast engine in the best round.** For the L=1 model it is worth nothing measurable: +2% on average over the five sessions and the 15-round session below, the sign changing from session to session (−9% … +9%). The pipeline model predicted +14–15% for both. With a 20 µs step (L=1) the cycle is no longer limited by how many guesses are right but by the main thread's own step, its wait for the deepest thread and the tails, which come per committed position (section 8: the L=1 cycle grows from 39 to 51 µs when it commits 2.72 instead of 2.29 positions); with a 72 µs step (L=2) the extra accepted positions are nearly free.

I suspected the size of the learned table (three rows of 2 MB, written by the main thread at every commit, against one read-mostly row) of slowing the L=1 step through the 1 MB second-level cache, and tested it (`results/q5_spec_timing_q5_d128L1_40M_tablesize.json`, clean prompts, 15 rounds): **smaller tables are not faster**, they only know fewer contexts.

| 4-thread chain, L=1 | entries per row | positions per cycle | speed-up best / median / minima |
|---|---|---|---|
| index-order table | 2¹⁸ | 2.29 | 1.46 / 1.73 / 1.61 |
| index-order table | 2¹⁴ | 2.27 | 1.48 / 1.67 / 1.56 |
| learned table | 2¹⁸ | 2.71 | 1.58 / 1.80 / 1.70 |
| learned table | 2¹⁶ | 2.66 | 1.56 / 1.86 / 1.70 |
| learned table | 2¹⁴ | 2.52 | 1.49 / 1.72 / 1.59 |
| learned table | 2¹² | 2.44 | 1.48 / 1.70 / 1.59 |
| learned table, frozen | 2¹⁴ | 2.41 | 1.49 / 1.74 / 1.62 |
| 3-thread chain, index-order table / learned table | 2¹⁸ | 2.03 / 2.30 | 1.26 / 1.43 / 1.40 and 1.45 / 1.65 / 1.59 |

Caveats, plainly. (1) This predictor is a cache of the model's own outputs; its hit rate is a property of the workload. Greedy TinyStories continuations are about as repetitive as text gets, and the 2,000 training prompts whose continuations pre-fill the table are the same kind of text as the timed prompts (never the same prompt). Empty at the first prompt it reaches 66% within 200 prompts; on text unlike anything the model has produced it falls back to the index order. (2) The numbers of 05:45 UTC for it (85% right, 3.14 positions per cycle, 1.77×) were inflated by repeated prompts and are superseded (0.1, section 15). (3) It never changes the output: a table entry is a guess.

## 10. What the first host showed (development runs, random weights, NOT in any results file)

Before the restart, on the first host (2 MB L2 per core, 504 MB L3), intermediate versions of the decoder were timed with randomly initialised models of the right shapes (their head-only greedy choice follows the count prior, so the index order is right ~75% of the time: 3.3 positions per cycle with 4 threads), against the fast engine in the same process, 50 prompts, best of 5. These numbers exist only in the session's console output: with every guess right (prompt positions), 4 threads processed positions 2.67× (d=128, L=1), 2.73–2.79× (d=128, L=2) and 3.43–3.89× (d=256, L=2) faster than one; generating with the ~75% hit rate of those random models, 2.06×, 2.35× and 2.95–3.22×. A d=128, L=1 step took 11.1 µs there and 20 µs on the second host. They are quoted to show that the result depends on the machine (cache sizes, cost of moving a cache line between cores), not as results; those versions of the decoder also predate the exactness fix.

## 11. Negative results and things that did not help

Speed-ups in this section are (best / median / per-prompt minima) against the fast engine in the clean headline session of each model, 4-thread chain in index order with the guess table and the int16 screen unless said: 1.68 / 2.00 / 1.76 for L=1, 1.59 / 1.88 / 1.61 for L=2.

- **The model's own head on the bare embedding ("self0")** — no extra training, the layers simply skipped — is a far worse predictor than the index order: first guess right 30.1% (L=1) and 26.6% (L=2) of the time. 4-thread chain with it: 1.19 / 1.54 / 1.26 and 1.20 / 1.39 / 1.19.
- **The zero-layer head** (a two-level model without transformer layers as the predictor): NOT MEASURED on clean prompts — the training of the zero-layer model (`q5_d128L0_20M`) was stopped at step 750 of 2,441 when the project was wrapped up. On the superseded mixed prompt set (contaminated, before the fix; section 15) a zero-layer model trained on 4·10⁶ tokens picked the L=1 model's greedy token 59.5% of the time against 60.0% for the index order, and restricting it to the first 4 / 8 / 16 candidates changed nothing; it costs a table of its own and about 1 µs per guess. That is the only evidence here that it is not a better predictor than the index order.
- **Alternatives at t+1 instead of depth** lose with this hit profile. L=1: wide4 1.36 / 1.72 / 1.47, mixed4 1.46 / 1.89 / 1.52, fork4 1.40 / 1.79 / 1.46; L=2: 1.34 / 1.60 / 1.34, 1.57 / 1.90 / 1.54, 1.53 / 1.85 / 1.52. The counts say why (L=1: 1.82 / 2.11 / 2.03 against 2.15 positions per cycle for the chain): the second guess is right 16% of the time, a second level of the first guess 35%.
- **Choosing the scheme per cycle from the index's own confidence** would gain little: the count share of the first candidate is an excellent confidence (L=1, clean: first guess right 30% of the time when the share is below 0.2, 50% for 0.2–0.4, 75% for 0.4–0.6, 92% for 0.6–0.8, 99% above 0.8), but "chain4 if share ≥ 0.5 else mixed4" gives 2.207 positions per cycle against 2.152 for chain4 always (+2.6%; L=2: +1.8%; counted, not built).
- **The fourth thread** buys little: 4 threads against 3, per-prompt minima, in the five sessions of L=1: 1.76 vs 1.69, 1.82 vs 1.60, 1.67 vs 1.53, 1.72 vs 1.53 (strict), 1.72 vs 1.59 (memorised); L=2: 1.61 vs 1.51, 1.65 vs 1.60, 1.57 vs 1.40 (strict), 1.83 vs 1.61 (memorised). That is +3% to +14% tokens per second for a third more CPU time (the fourth slot is right 21% of the time).
- **The guess table (index order)** is what makes the chain work for L=1 (without it 1.36 / 1.82 / 1.51: the lookups of the chain are serial and the thread at depth 3 starts several µs late in a 20 µs step) and makes no difference for L=2 (without it 1.66 / 1.92 / 1.68: a 72 µs step hides a 2–3 µs lookup per level).
- **The int8 screen for the tail** (as 05e ran it) instead of w8's int16 screen: with int8, 220 of 1,015 (L=1) and 332 of 1,027 (L=2) tail evaluations need the float32 product as well, with int16 3 and 6. 4-thread chain with int8: 1.46 / 1.86 / 1.53 (L=1), 1.63 / 1.90 / 1.62 (L=2).
- **The tail on the main thread alone** (`+serialtail`): 1.23 / 1.71 / 1.33 (L=1), 1.65 / 1.77 / 1.58 (L=2); section 8.
- **Not pipelining the prompt** (`+noprompt`; the prompt positions are then processed one per cycle): 1.38 / 1.71 / 1.45 (L=1), 1.59 / 1.72 / 1.58 (L=2). The prompt is 16 of 116 positions.
- **The learned table on the L=1 model**: 19% more positions per cycle, no more tokens per second on this host (section 9).
- **Software prefetch of the rows another core committed**, **CLDEMOTE of published rows** (first host only; the second has no CLDEMOTE), **prefetching the candidates' embedding rows after the lookup**: no gain within noise in development runs (console only, before the fix, mixed prompts). The last one moves 2 µs from the scoring to the lookup and slows the step.
- **Handing out the chunks of the tail product dynamically** (first version): 3–4× slower than one thread. Cause, found by isolating the kernel: my range kernel was not vectorised when its lower bound is a variable (numba/LLVM vectorise `for i in range(lo, hi)` over a 2-D array only for constant `lo`; row views starting at `lo` fix it, 9× faster). I had first blamed the matrix travelling between caches; the isolation test showed otherwise. The final version gives each thread a fixed block.
- **Aligning or packing the threads' private buffers** (as w8 packs the weights): ±3% in either direction in an interleaved test on the quiet machine (console output only; 100 prompts, 12 rounds, per-prompt minima; L=1: aligned 1.004, packed 0.962 of the fast engine against 0.970 as allocated; L=2: 0.925 and 0.949 against 0.898). Not adopted.
- **Speculating through the tail** (assume the head candidate, which stands in most tail evaluations, and check later) was considered and not built: while a tail is evaluated on all four threads nobody can speculate, and the estimate was a few % for a rollback mechanism.

## 12. Commands, wall-clock, failures

```
bash experiments/setup_tinystories.sh                       # ~12 min on the first host; "TinyStories data identical to the reference" (raw files)
git fetch origin main-io9rgj && git show origin/main-io9rgj:results/tinystories_eval_v1_flags.json > results/tinystories_eval_v1_flags.json
nohup bash experiments/q5_train_queue.sh > logs/train_queue.log 2>&1 &
    # q5_train_resumable.py NAME d=.. L=.. tokens=.. m=64 prior=1 n_index=2e8 n_grad=6e7 threads=4   (06d with checkpoints)
    #   q5_d128L1_40M  d=128 L=1 4e7 tokens   q5_d128L2_40M  d=128 L=2 4e7   q5_d256L2_20M  d=256 L=2 2e7   q5_d128L0_20M  d=128 L=0 2e7
bash experiments/q5_measure.sh NAME [NSEQ=200] [ROUNDS=11] [PRED=] [WARM=2000] [STRESS_SECONDS=150]
    # waits for the model, pauses training (SIGSTOP), then, all with the first 200 distinct prompts of a set unless said:
    .venv/bin/python experiments/q5a_hit_rates.py NAME nseq=200 [pred=NAME0]                      # counts, clean / strict / memorised
    .venv/bin/python experiments/q5b_spec_timing.py NAME rounds=11 nseq=200 ref_rounds=2          # clean, all configurations
    .venv/bin/python experiments/q5b_spec_timing.py NAME rounds=7 set=strict    only=<9 configurations>
    .venv/bin/python experiments/q5b_spec_timing.py NAME rounds=7 set=memorised only=<9 configurations>
    .venv/bin/python experiments/q5b_spec_timing.py NAME rounds=7 tag=_repeat   only=<9 configurations>
    .venv/bin/python experiments/q5b_spec_timing.py NAME rounds=5 nseq=100000 tag=_allprompts only=<9 configurations>   # all 1,011 clean prompts
    .venv/bin/python experiments/q5g_exactness_stress.py NAME conf=<4 configurations> seconds=150
    .venv/bin/python experiments/q5e_stale_state_probe.py NAME
    .venv/bin/python experiments/q5f_rescore_clean.py NAME threads=3
# deviations from the chain: the L=2 chain was stopped after its fourth timing session (for a diagnosis that changed nothing);
#   its all-prompts session was then run with rounds=3 and the exactness run, probe and re-scoring by hand with the commands above
.venv/bin/python experiments/q5b_spec_timing.py q5_d128L1_40M rounds=15 nseq=200 ref_rounds=0 tag=_tablesize only=<10 configurations, guess tables of 2^12 .. 2^18 entries>
Q5_SPEC_DECODE_DIR=<directory holding `git show 139b49e:implementations/spec_decode.py` as spec_decode.py> \
    .venv/bin/python experiments/q5g_exactness_stress.py q5_d128L1_40M conf=spec:chain4:index:lt+s16,spec:chain4:self0:gt+s16 seconds=420 tag=_BEFORE_FIX
.venv/bin/python experiments/q5g_exactness_stress.py q5_d128L1_40M conf=<the same two> seconds=420      # fixed decoder; kept as ..._AFTER_FIX_same_settings.json
.venv/bin/python experiments/q5d_leak_check.py threads=1
.venv/bin/python experiments/q5c_tables.py                  # Appendix A
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m pytest tests -q
```

**Software.** Python 3.13.18, numba 0.68.1 (llvmlite 0.50.0, LLVM 22.1), numpy 2.5.5; PyTorch 2.16.0 for training, re-scoring and the tests' references.

**Training.** Same recipe as 06d (seed 0, lr 3e-3, batch 64 × 128, index = train[:2·10⁸], gradient windows from train[2·10⁸ : 2.6·10⁸], m=64, prior=1), 4 threads, raw (not de-duplicated) files. The L=2 model is w7's "same, 40M gradient tokens" recipe and reproduces its all-stories figure (0.701 bits/byte in the tokens-2.. convention). The wall-clock column is elapsed time and includes the pauses for measurements (the training process was stopped with SIGSTOP during every timing session), so it overstates the training time of the L=2 and d=256 models.

| model | gradient tokens | steps | bits/byte clean (strict; all stories, contaminated) | top-1 exact, clean | true token in the short list, clean | greedy needs the tail, clean | train wall-clock |
|---|---|---|---|---|---|---|---|
| q5_d128L1_40M (d=128, L=1) | 4e+07 | 4882 | **0.7483** (0.7662; 0.7223) | 49.5% | 92.2% | 9.0% | 4,747 s |
| q5_d128L2_40M (d=128, L=2) | 4e+07 | 4882 | **0.7267** (0.7446; 0.7030) | 50.5% | 92.2% | 9.5% | 6,471 s |
| q5_d256L2_20M (d=256, L=2) | 2e+07 | 2441 | not re-scored (all stories, contaminated: 0.7109) |  |  |  | 15,429 s |
| q5_d128L0_20M (d=128, L=0) | 2e+07 | 2441 | PARTIAL: training stopped at step 750 of 2441 |  |  |  | 624 s |
| q5_L0_quick (d=128, L=0) | 4e+06 | 488 | not re-scored (all stories, contaminated: 0.9387) |  |  |  | 880 s |

**Wall-clock of the measurements** (second host): one model through `q5_measure.sh`: L=1 about 30 minutes (hit rates 1.3 min; timing sessions 5.4 + 1.9 + 2.0 + 1.9 + 6.3 min; exactness run 10 min; probe and re-scoring 6 min), L=2 about 60 minutes (timing sessions 11.9 + 4.1 + 4.5 + 4.2 + 10.2 min); the two 14-minute exactness runs before and after the fix; the table-size session 3.5 min; `q5d_leak_check.py` 5 min. The whole test suite: **116 passed** (94 existing + 22 of the decoder; 62 s with warm numba caches, about 4 minutes after a change of the decoder), last run 09:42 UTC with the final decoder.

**Failures and fixes.**
- **Container restart at 03:29 UTC**, on a different host. The first L=1 run (06d itself) died at step ~3,250 of 4,882; 06d keeps weights only (step 2,999). I wrote `q5_train_resumable.py` (06d's code plus full-state checkpoints every 250 steps) and resumed L=1 from those weights at step 3,000: learning-rate schedule and batch stream continue exactly, **the AdamW moments restarted from zero** (recorded in the results file under `resumed`). Training loss at step 3,250: 3.278 against 3.266 in the first attempt. Everything timed before the restart was development work with random weights; nothing from the first host is in a results file.
- **The contamination notice** (0.1) arrived three hours into the work through an interrupt; the L=1 measurements made until then are superseded.
- **The exactness failure** (0.2, 5.2): found at 06:27 UTC by the harness's own check, diagnosed with a stress run and a record at the point of rejection, fixed and committed at 07:44 UTC. All measurements were redone afterwards. A first idea of the cause (a collision inside the main thread's publish window) was tested by widening that window 100-fold and refuted before the real sequence was recorded.
- While debugging I launched a chain of commands with a trailing `&` that put a test run in the background unseen; stopped and redone in the foreground (22 passed).
- Two trainings at once (2 threads each) ran at 7k tokens/s together against ~10k for one with 4 threads on the first host; the queue is sequential since.
- `06d` would have overwritten w7's results files for the same names; all my models are named `q5_*`.
- numba: an inlined function cannot be called with more than 30 positional arguments (Python compiles such calls with *args); the per-cycle work is therefore closures inside one thread function. Unpacking tuples of arrays per call costs reference-count traffic; done once per thread.
- The second host is noisy: a single-thread pass of 200 prompts varies between 14,000 and 29,000 tokens/s across the rounds of one session. Hence the three statistics per configuration (section 7), a repeat session and an all-prompts session per model.
- The timings on the first host could not be repeated (the host is gone); see section 10.

## 13. What the target laptop would need

Nothing beyond numba, which the existing engines already need: atomics, PAUSE, RDTSC and prefetch are emitted through llvmlite, there is **no C extension**. Not tested there: (1) Windows: Python threads + `nogil` numba code are OS-independent; pinning uses `SetThreadAffinityMask` and yielding `SwitchToThread` through code paths written from the documentation and never run; (2) the i5-10300H has 4 cores / 8 hyper-threads: the threads must sit on different physical cores (two spinning threads on one core would halve each other); (3) its 256 KB second-level cache means the weights of even the L=1 model come from the shared 8 MB cache for every thread, and the 0.8 GB index is far outside any cache, as on the second host here (lookups ~2 µs: the reason for the guess table); (4) what four busy cores cost one another (turbo, shared cache) decided 3-vs-4 threads here and must be measured there; (5) the protocol relies on x86's ordering of stores (data, then tag) and was only run on x86-64. The decoder reports all of this itself (`SpecDecoder.stats()`: per-stage times per slot, hand-off, waits, rejected results).

## 14. Ideas not tried

- A predictor that sees context beyond a table: `experiments/q5e_stale_state_probe.py` (counts only, not in the decoder) fits a linear map from the final hidden state of an EARLIER position plus the tokens since to the state of the current position, and lets the model's own head rank the candidates on the predicted state. On the greedy continuations of the clean prompts (L=1 model) the first guess is then right 67.8% of the time from the state one position back, 65.2% from two back and 64.9% from three back, against 59.2% for the index order (strict: 67.7 / 65.3 / 64.7 against 59.2; with the true state the head is right 99.3% of the time, the rest are tail tokens); if those guesses were independent a 4-thread chain would commit 2.41 instead of 2.15 positions per cycle. For the L=2 model: 66.1 / 63.8 / 63.4% against 58.9% (2.35 against 2.14). It would cost a d × (lag+1)d product per guess, a quarter of a d=128 one-layer step, and it is below what the learned table gets for one probe, so it was not built. A draft model on its own core (the L=1 model drafting for d=256) is classical speculative decoding and would need its own row hand-over.
- Rotating the roles so that the thread that computed the deepest accepted position becomes the next main thread (it already holds every row); the main thread's row copies are ~0.5 µs per accepted position per layer here.
- Choosing the scheme per cycle from the index's confidence: counted, not built (section 11).
- More threads than 4: counted only (chain6 2.32, chain8 2.37 positions per cycle at this hit rate: diminishing fast; with the learned table 3.03 and 3.26).

## 15. Superseded numbers, kept for the record

**Contaminated data, superseded** (prompt set of 0.1: 200 prompts, 50 from memorised stories, 126 distinct; decoder before the exactness fix). Files: `results/superseded_contaminated/`. L=1 model, second host:

| | value then | value now (clean) |
|---|---|---|
| bits/byte of the L=1 model (tokens 2.. convention, all stories) | 0.720 | 0.746 clean / 0.764 strict |
| index's first guess = the model's greedy token | 60.0% | 59.2% |
| positions per cycle, chain of 2 / 3 / 4 (replay) | 1.59 / 1.97 / 2.18 | 1.59 / 1.94 / 2.15 |
| 1 thread, new tokens/s best (median) | 30,078 (26,169) | 29,207 (20,020) |
| 2 / 3 / 4 threads, speed-up best | 1.28 / 1.58 / 1.54 | 1.34 / 1.56 / 1.68 |
| learned table: first guess right; chain4 positions per cycle in the decoder; speed-up best | 85.0%; 3.14; 1.77 | 73.8%; 2.72; 1.51–1.90 over six sessions |
| stale-state probe, lag 1: first guess right (index order) | 67.9% (60.05%) | lag 1: 67.8% (index order 59.2%) |
| step-0 leak check, "evaluation stream" | 5.030 bits/token, read as "0.14 bit easier than training" | clean stories 5.188 vs gradient split 5.173 |

**Before the exactness fix** (clean prompts, 06:21–06:38 UTC): `results/superseded_before_exactness_fix/`; two of four sessions failed the equality check.

## Appendix A — tables generated by `experiments/q5c_tables.py`

### A.1 The models, re-scored on the clean stories of the original evaluation set (bits per UTF-8 byte)

| Model | d | L | gradient tokens | clean (1,289 stories) | strict (1,133) | all 1,891 stories, CONTAMINATED | memorised (602) | top-1 exact greedy, clean / strict / memorised | greedy needs the tail, clean |
|---|---|---|---|---|---|---|---|---|---|
| q5_d128L1_40M | 128 | 1 | 4e+07 | **0.7483** | 0.7662 | 0.7223 | 0.6632 | 49.5% / 48.5% / 51.9% | 9.0% |
| q5_d128L2_40M | 128 | 2 | 4e+07 | **0.7267** | 0.7446 | 0.7030 | 0.6492 | 50.5% / 49.5% / 52.7% | 9.5% |

Convention: every story token charged, end-of-story separators not, divided by the UTF-8 bytes of the stories of the group (`bits_per_byte_content`; the other two conventions are in the file).

### A.2 Hit rates: is the model's exact greedy token known before the network runs?

**First guess right, by prompt set (greedy continuations: what decoding sees)**

| Model | predictor | clean: 1st | 2nd | 3rd | 4th | any of 3 | P(hit \| prev. hit) | P(hit \| prev. miss) | strict: 1st | any of 3 | memorised: 1st | any of 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q5_d128L1_40M (d=128, L=1) | index | **59.2%** | 16.3% | 6.6% | 3.7% | 82.1% | 58.0% | 60.5% | 59.2% | 82.1% | 59.8% | 83.2% |
| q5_d128L1_40M (d=128, L=1) | prior | **59.2%** | 16.3% | 6.6% | 3.7% | 82.1% | 58.0% | 60.5% | 59.2% | 82.1% | 59.8% | 83.2% |
| q5_d128L1_40M (d=128, L=1) | self0 | **30.1%** | 14.1% | 8.6% | 6.3% | 52.8% | 29.3% | 30.2% | 30.0% | 52.8% | 29.1% | 52.6% |
| q5_d128L1_40M (d=128, L=1) | last3_cold | **63.2%** | 15.4% | 6.5% | 0.0% | 85.1% | 65.5% | 58.8% | 63.3% | 85.0% | 64.5% | 86.5% |
| q5_d128L1_40M (d=128, L=1) | last53_cold | **65.5%** | 14.4% | 6.0% | 0.0% | 85.9% | 68.4% | 59.5% | 65.6% | 85.9% | 66.6% | 87.2% |
| q5_d128L1_40M (d=128, L=1) | last853_cold | **66.3%** | 13.8% | 5.8% | 0.0% | 86.0% | 69.8% | 59.2% | 66.5% | 85.9% | 67.5% | 87.2% |
| q5_d128L1_40M (d=128, L=1) | last853_warm500 | **70.0%** | 13.0% | 5.1% | 0.0% | 88.1% | 73.6% | 61.3% | 70.0% | 88.0% | 70.8% | 89.4% |
| q5_d128L1_40M (d=128, L=1) | last853_warm | **73.8%** | 12.2% | 4.7% | 0.0% | 90.8% | 76.9% | 65.0% | 73.5% | 90.5% | 72.0% | 90.2% |
| q5_d128L1_40M (d=128, L=1) | last853_warm_frozen | **71.0%** | 13.6% | 5.1% | 0.0% | 89.6% | 73.7% | 64.1% | 70.6% | 89.5% | 67.7% | 88.3% |
| q5_d128L1_40M (d=128, L=1) | last3_warm | **63.6%** | 15.9% | 6.7% | 0.0% | 86.3% | 66.2% | 58.8% | 63.5% | 86.0% | 64.4% | 86.7% |
| q5_d128L2_40M (d=128, L=2) | index | **58.9%** | 15.7% | 6.8% | 3.8% | 81.4% | 57.0% | 61.3% | 59.0% | 81.5% | 59.5% | 82.5% |
| q5_d128L2_40M (d=128, L=2) | prior | **58.9%** | 15.7% | 6.8% | 3.8% | 81.4% | 57.0% | 61.3% | 59.0% | 81.5% | 59.5% | 82.5% |
| q5_d128L2_40M (d=128, L=2) | self0 | **26.6%** | 13.0% | 8.1% | 5.9% | 47.7% | 28.6% | 25.6% | 26.9% | 48.1% | 25.6% | 49.1% |
| q5_d128L2_40M (d=128, L=2) | last3_cold | **62.2%** | 15.1% | 6.8% | 0.0% | 84.1% | 63.5% | 59.7% | 62.3% | 84.2% | 62.7% | 85.4% |
| q5_d128L2_40M (d=128, L=2) | last53_cold | **64.3%** | 14.5% | 6.2% | 0.0% | 85.0% | 66.0% | 60.7% | 64.3% | 85.2% | 64.8% | 86.0% |
| q5_d128L2_40M (d=128, L=2) | last853_cold | **65.4%** | 13.9% | 5.9% | 0.0% | 85.1% | 68.0% | 60.1% | 65.4% | 85.3% | 65.7% | 86.1% |
| q5_d128L2_40M (d=128, L=2) | last853_warm500 | **68.3%** | 13.5% | 5.5% | 0.0% | 87.3% | 71.3% | 61.4% | 68.2% | 87.3% | 69.4% | 88.3% |
| q5_d128L2_40M (d=128, L=2) | last853_warm | **72.1%** | 12.7% | 4.9% | 0.0% | 89.7% | 74.8% | 64.9% | 72.1% | 89.7% | 71.0% | 89.4% |
| q5_d128L2_40M (d=128, L=2) | last853_warm_frozen | **69.8%** | 13.3% | 5.3% | 0.0% | 88.4% | 72.1% | 64.0% | 69.9% | 88.5% | 68.3% | 87.6% |
| q5_d128L2_40M (d=128, L=2) | last3_warm | **62.7%** | 15.4% | 7.5% | 0.0% | 85.6% | 64.2% | 60.0% | 62.8% | 85.6% | 62.9% | 85.9% |

**Real text, teacher-forced (the model's choice after the TRUE prefix): here the memorised stories differ**

| Model | set | model's exact choice = true token | index's 1st candidate = true token | index 1st = model's choice | 2nd | 3rd | choice is a tail token | tail evaluated |
|---|---|---|---|---|---|---|---|---|
| q5_d128L1_40M | clean | 53.0% | 41.9% | 59.6% | 15.9% | 6.9% | 1.3% | 7.1% |
| q5_d128L1_40M | strict | 52.6% | 41.6% | 59.8% | 15.9% | 6.8% | 1.3% | 7.3% |
| q5_d128L1_40M | memorised | 51.2% | 41.6% | 61.5% | 15.7% | 7.1% | 1.3% | 9.9% |
| q5_d128L2_40M | clean | 54.3% | 41.9% | 58.2% | 16.2% | 7.2% | 1.3% | 7.1% |
| q5_d128L2_40M | strict | 53.7% | 41.6% | 58.3% | 16.2% | 7.2% | 1.3% | 7.4% |
| q5_d128L2_40M | memorised | 51.7% | 41.6% | 61.0% | 15.8% | 7.0% | 1.4% | 10.3% |

**Where the greedy choice sits in the index's short list, and the tail (greedy continuations)**

| Model | set | 1st | 2nd | 3rd | 4th | in first 8 / 16 / 64 | is a tail token | tail evaluated | 5-grams already seen in an earlier continuation |
|---|---|---|---|---|---|---|---|---|---|
| q5_d128L1_40M | clean | 59.2% | 16.3% | 6.6% | 3.7% | 92.9% / 96.7% / 99.3% | 0.7% | 5.1% | 39.5% |
| q5_d128L1_40M | strict | 59.2% | 16.3% | 6.5% | 3.8% | 92.9% / 96.7% / 99.2% | 0.8% | 5.2% | 39.5% |
| q5_d128L1_40M | memorised | 59.8% | 16.6% | 6.8% | 3.9% | 93.2% / 96.1% / 98.8% | 1.2% | 7.7% | 43.1% |
| q5_d128L2_40M | clean | 58.9% | 15.7% | 6.8% | 3.8% | 92.4% / 96.0% / 99.0% | 1.1% | 5.1% | 40.3% |
| q5_d128L2_40M | strict | 59.0% | 15.7% | 6.9% | 3.8% | 92.6% / 96.1% / 99.0% | 1.0% | 5.2% | 41.2% |
| q5_d128L2_40M | memorised | 59.5% | 16.2% | 6.8% | 3.8% | 92.9% / 96.1% / 98.8% | 1.2% | 8.0% | 44.0% |

**The index's own confidence (count share of its first candidate) against being right (clean prompts)**

q5_d128L1_40M: share 0.00-0.20: 27.0% of positions, first guess right 30.3%; share 0.20-0.40: 33.2% of positions, first guess right 50.0%; share 0.40-0.60: 18.0% of positions, first guess right 74.8%; share 0.60-0.80: 10.1% of positions, first guess right 92.2%; share 0.80-0.95: 8.3% of positions, first guess right 99.3%; share 0.95-1.00: 3.4% of positions, first guess right 99.4%.
  chain4 when the share is at least theta, else mixed4 (counts only; not built): theta 0.0: 2.152, theta 0.3: 2.193, theta 0.4: 2.201, theta 0.5: 2.207, theta 0.6: 2.203, theta 1.01: 2.114 positions per cycle.
q5_d128L2_40M: share 0.00-0.20: 26.5% of positions, first guess right 29.6%; share 0.20-0.40: 33.6% of positions, first guess right 50.3%; share 0.40-0.60: 17.2% of positions, first guess right 72.9%; share 0.60-0.80: 10.1% of positions, first guess right 90.1%; share 0.80-0.95: 8.6% of positions, first guess right 99.0%; share 0.95-1.00: 4.1% of positions, first guess right 99.4%.
  chain4 when the share is at least theta, else mixed4 (counts only; not built): theta 0.0: 2.144, theta 0.3: 2.158, theta 0.4: 2.172, theta 0.5: 2.183, theta 0.6: 2.180, theta 1.01: 2.102 positions per cycle.

### A.3 Positions committed per cycle (generated tokens only; = the speed-up if a cycle cost exactly one single-thread step)

**q5_d128L1_40M, clean prompts** (200 prompts; replay of the protocol on the greedy continuations; in brackets the closed form for independent guesses)

| predictor | chain2 (2 thr) | chain3 (3 thr) | chain4 (4 thr) | wide3 (3 thr) | wide4 (4 thr) | mixed4 (4 thr) | fork4 (4 thr) | chain6 (6 thr) | chain8 (8 thr) |
|---|---|---|---|---|---|---|---|---|---|
| index | 1.591 (1.592) | 1.940 (1.942) | 2.152 (2.149) | 1.762 (1.755) | 1.817 (1.821) | 2.114 (2.105) | 2.034 (2.039) | 2.323 (2.345) | 2.373 (2.413) |
| prior | 1.591 (1.592) | 1.940 (1.942) | 2.152 (2.149) | 1.762 (1.755) | 1.817 (1.821) | 2.114 (2.105) | 2.034 (2.039) | 2.323 (2.345) | 2.373 (2.413) |
| self0 | 1.299 (1.301) | 1.393 (1.391) | 1.414 (1.419) | 1.435 (1.441) | 1.521 (1.528) | 1.522 (1.532) | 1.437 (1.434) | 1.423 (1.429) | 1.425 (1.430) |
| last3_cold | 1.613 (1.632) | 1.994 (2.032) | 2.234 (2.284) | 1.776 (1.786) | 1.843 (1.851) | 2.170 (2.186) | 2.092 (2.129) | 2.460 (2.545) | 2.552 (2.649) |
| last53_cold | 1.636 (1.655) | 2.039 (2.084) | 2.295 (2.364) | 1.789 (1.799) | 1.852 (1.859) | 2.207 (2.228) | 2.135 (2.178) | 2.557 (2.669) | 2.673 (2.799) |
| last853_cold | 1.643 (1.663) | 2.054 (2.104) | 2.319 (2.396) | 1.791 (1.802) | 1.853 (1.860) | 2.220 (2.242) | 2.147 (2.195) | 2.590 (2.718) | 2.711 (2.860) |
| last853_warm500 | 1.678 (1.700) | 2.131 (2.189) | 2.437 (2.532) | 1.816 (1.829) | 1.871 (1.881) | 2.285 (2.319) | 2.223 (2.280) | 2.790 (2.940) | 2.955 (3.139) |
| last853_warm | 1.718 (1.738) | 2.222 (2.283) | 2.588 (2.685) | 1.846 (1.860) | 1.895 (1.908) | 2.367 (2.405) | 2.310 (2.373) | 3.028 (3.201) | 3.259 (3.481) |
| last853_warm_frozen | 1.692 (1.710) | 2.162 (2.213) | 2.490 (2.570) | 1.832 (1.845) | 1.885 (1.896) | 2.312 (2.349) | 2.258 (2.309) | 2.861 (3.004) | 3.054 (3.222) |
| last3_warm | 1.616 (1.636) | 1.999 (2.040) | 2.243 (2.298) | 1.783 (1.795) | 1.851 (1.863) | 2.184 (2.200) | 2.095 (2.142) | 2.479 (2.565) | 2.574 (2.674) |

**q5_d128L1_40M, strict prompts** (200 prompts; replay of the protocol on the greedy continuations; in brackets the closed form for independent guesses)

| predictor | chain2 (2 thr) | chain3 (3 thr) | chain4 (4 thr) | wide3 (3 thr) | wide4 (4 thr) | mixed4 (4 thr) | fork4 (4 thr) | chain6 (6 thr) | chain8 (8 thr) |
|---|---|---|---|---|---|---|---|---|---|
| index | 1.593 (1.592) | 1.942 (1.943) | 2.155 (2.151) | 1.763 (1.756) | 1.818 (1.821) | 2.115 (2.107) | 2.037 (2.040) | 2.328 (2.348) | 2.378 (2.416) |
| last853_cold | 1.646 (1.665) | 2.059 (2.107) | 2.325 (2.400) | 1.792 (1.801) | 1.852 (1.859) | 2.222 (2.243) | 2.154 (2.197) | 2.603 (2.725) | 2.724 (2.869) |
| last853_warm | 1.716 (1.735) | 2.216 (2.276) | 2.581 (2.673) | 1.846 (1.857) | 1.893 (1.905) | 2.361 (2.398) | 2.309 (2.366) | 3.013 (3.180) | 3.240 (3.454) |

**q5_d128L1_40M, memorised prompts** (200 prompts; replay of the protocol on the greedy continuations; in brackets the closed form for independent guesses)

| predictor | chain2 (2 thr) | chain3 (3 thr) | chain4 (4 thr) | wide3 (3 thr) | wide4 (4 thr) | mixed4 (4 thr) | fork4 (4 thr) | chain6 (6 thr) | chain8 (8 thr) |
|---|---|---|---|---|---|---|---|---|---|
| index | 1.600 (1.598) | 1.954 (1.956) | 2.159 (2.170) | 1.767 (1.764) | 1.831 (1.832) | 2.121 (2.122) | 2.053 (2.055) | 2.354 (2.375) | 2.415 (2.448) |
| last853_cold | 1.658 (1.675) | 2.087 (2.130) | 2.360 (2.437) | 1.807 (1.811) | 1.868 (1.873) | 2.245 (2.266) | 2.171 (2.222) | 2.666 (2.784) | 2.800 (2.942) |
| last853_warm | 1.701 (1.720) | 2.187 (2.239) | 2.528 (2.613) | 1.843 (1.852) | 1.894 (1.902) | 2.346 (2.370) | 2.277 (2.334) | 2.929 (3.076) | 3.145 (3.317) |

**q5_d128L2_40M, clean prompts** (200 prompts; replay of the protocol on the greedy continuations; in brackets the closed form for independent guesses)

| predictor | chain2 (2 thr) | chain3 (3 thr) | chain4 (4 thr) | wide3 (3 thr) | wide4 (4 thr) | mixed4 (4 thr) | fork4 (4 thr) | chain6 (6 thr) | chain8 (8 thr) |
|---|---|---|---|---|---|---|---|---|---|
| index | 1.589 (1.589) | 1.947 (1.936) | 2.144 (2.140) | 1.746 (1.746) | 1.815 (1.814) | 2.102 (2.093) | 2.040 (2.029) | 2.315 (2.332) | 2.362 (2.398) |
| prior | 1.589 (1.589) | 1.947 (1.936) | 2.144 (2.140) | 1.746 (1.746) | 1.815 (1.814) | 2.102 (2.093) | 2.040 (2.029) | 2.315 (2.332) | 2.362 (2.398) |
| self0 | 1.254 (1.266) | 1.332 (1.337) | 1.352 (1.355) | 1.382 (1.396) | 1.450 (1.477) | 1.464 (1.466) | 1.361 (1.371) | 1.357 (1.362) | 1.357 (1.362) |
| last3_cold | 1.609 (1.622) | 1.984 (2.009) | 2.214 (2.250) | 1.767 (1.773) | 1.836 (1.841) | 2.152 (2.160) | 2.076 (2.103) | 2.426 (2.493) | 2.516 (2.587) |
| last53_cold | 1.628 (1.643) | 2.027 (2.056) | 2.271 (2.322) | 1.781 (1.788) | 1.845 (1.850) | 2.190 (2.201) | 2.122 (2.149) | 2.514 (2.602) | 2.628 (2.718) |
| last853_cold | 1.636 (1.654) | 2.047 (2.082) | 2.296 (2.361) | 1.784 (1.793) | 1.845 (1.851) | 2.206 (2.220) | 2.138 (2.172) | 2.553 (2.664) | 2.672 (2.793) |
| last853_warm500 | 1.665 (1.683) | 2.103 (2.150) | 2.389 (2.468) | 1.808 (1.818) | 1.864 (1.873) | 2.260 (2.285) | 2.198 (2.242) | 2.703 (2.835) | 2.864 (3.006) |
| last853_warm | 1.703 (1.721) | 2.194 (2.242) | 2.539 (2.617) | 1.835 (1.848) | 1.886 (1.897) | 2.338 (2.368) | 2.284 (2.333) | 2.937 (3.083) | 3.156 (3.326) |
| last853_warm_frozen | 1.682 (1.698) | 2.142 (2.184) | 2.460 (2.523) | 1.823 (1.831) | 1.877 (1.884) | 2.293 (2.317) | 2.236 (2.277) | 2.795 (2.925) | 2.997 (3.121) |
| last3_warm | 1.613 (1.627) | 1.996 (2.021) | 2.230 (2.268) | 1.775 (1.781) | 1.850 (1.856) | 2.165 (2.175) | 2.090 (2.118) | 2.457 (2.520) | 2.548 (2.620) |

**q5_d128L2_40M, strict prompts** (200 prompts; replay of the protocol on the greedy continuations; in brackets the closed form for independent guesses)

| predictor | chain2 (2 thr) | chain3 (3 thr) | chain4 (4 thr) | wide3 (3 thr) | wide4 (4 thr) | mixed4 (4 thr) | fork4 (4 thr) | chain6 (6 thr) | chain8 (8 thr) |
|---|---|---|---|---|---|---|---|---|---|
| index | 1.589 (1.590) | 1.948 (1.937) | 2.146 (2.143) | 1.746 (1.746) | 1.817 (1.815) | 2.101 (2.094) | 2.043 (2.030) | 2.316 (2.335) | 2.366 (2.402) |
| last853_cold | 1.635 (1.654) | 2.049 (2.082) | 2.296 (2.362) | 1.784 (1.792) | 1.847 (1.853) | 2.205 (2.220) | 2.139 (2.172) | 2.554 (2.664) | 2.675 (2.794) |
| last853_warm | 1.700 (1.721) | 2.197 (2.240) | 2.539 (2.614) | 1.834 (1.847) | 1.885 (1.897) | 2.339 (2.367) | 2.290 (2.331) | 2.939 (3.078) | 3.158 (3.319) |

**q5_d128L2_40M, memorised prompts** (200 prompts; replay of the protocol on the greedy continuations; in brackets the closed form for independent guesses)

| predictor | chain2 (2 thr) | chain3 (3 thr) | chain4 (4 thr) | wide3 (3 thr) | wide4 (4 thr) | mixed4 (4 thr) | fork4 (4 thr) | chain6 (6 thr) | chain8 (8 thr) |
|---|---|---|---|---|---|---|---|---|---|
| index | 1.593 (1.595) | 1.952 (1.949) | 2.144 (2.160) | 1.757 (1.757) | 1.826 (1.825) | 2.116 (2.111) | 2.047 (2.046) | 2.338 (2.360) | 2.385 (2.431) |
| last853_cold | 1.637 (1.657) | 2.043 (2.089) | 2.301 (2.373) | 1.788 (1.802) | 1.852 (1.861) | 2.207 (2.233) | 2.131 (2.184) | 2.569 (2.682) | 2.694 (2.815) |
| last853_warm | 1.688 (1.710) | 2.165 (2.215) | 2.494 (2.573) | 1.833 (1.844) | 1.886 (1.894) | 2.317 (2.349) | 2.249 (2.310) | 2.873 (3.009) | 3.076 (3.229) |

### A.4 Timings, q5_d128L1_40M (d=128, L=1), CLEAN prompts: 200 prompts x 100 new tokens, 11 interleaved rounds

Machine: cloud CPU child container (4 vCPU Xeon 2.8 GHz model 85, 1 MB L2/core, 33 MB L3, 15 GB, shared host), training job paused, nothing else running; not target hardware. 1-thread baseline: `fast16`. Outputs identical to the fast engine in every round: **True**.

| configuration | threads | new tokens/s best | median | per-prompt minima | bytes/s best | speed-up best | median | minima | generation only | CPU-s per token (x baseline) | positions/cycle | started steps that were used |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fast` | 1 | 28,431 | 22,094 | 29,149 | 106,895 | 0.97 | 1.10 | 0.95 | 0.97 | 35.2 us (1.03) | 1.00 |  |
| `fast16` | 1 | 29,207 | 20,020 | 30,588 | 109,814 | 1.00 | 1.00 | 1.00 | 1.00 | 34.2 us (1.00) | 1.00 |  |
| `spec:single:index:s16` | 1 | 27,355 | 20,186 | 28,942 | 102,851 | 0.94 | 1.01 | 0.95 | 0.94 | 36.6 us (1.07) | 1.00 | 100.0% |
| `spec:single:index` | 1 | 26,669 | 21,730 | 28,145 | 100,270 | 0.91 | 1.09 | 0.92 | 0.91 | 37.5 us (1.10) | 1.00 | 100.0% |
| `spec:chain2:index:gt+s16` | 2 | 39,264 | 32,081 | 43,337 | 147,625 | 1.34 | 1.60 | 1.42 | 1.34 | 50.9 us (1.49) | 1.63 | 82.1% |
| `spec:chain3:index:gt+s16` | 3 | 45,608 | 35,143 | 51,576 | 171,478 | 1.56 | 1.76 | 1.69 | 1.55 | 65.8 us (1.92) | 2.02 | 68.5% |
| `spec:chain4:index:gt+s16` | 4 | 49,036 | 40,119 | 53,872 | 184,365 | 1.68 | 2.00 | 1.76 | 1.65 | 81.6 us (2.38) | 2.29 | 58.1% |
| `spec:wide3:index:gt+s16` | 3 | 41,401 | 32,446 | 44,824 | 155,661 | 1.42 | 1.62 | 1.47 | 1.42 | 72.5 us (2.12) | 1.78 | 63.0% |
| `spec:wide4:index:gt+s16` | 4 | 39,705 | 34,429 | 44,855 | 149,281 | 1.36 | 1.72 | 1.47 | 1.37 | 100.7 us (2.94) | 1.84 | 49.8% |
| `spec:mixed4:index:gt+s16` | 4 | 42,646 | 37,868 | 46,393 | 160,340 | 1.46 | 1.89 | 1.52 | 1.48 | 93.8 us (2.74) | 2.20 | 56.9% |
| `spec:fork4:index:gt+s16` | 4 | 40,920 | 35,807 | 44,538 | 153,853 | 1.40 | 1.79 | 1.46 | 1.40 | 97.8 us (2.86) | 2.12 | 55.0% |
| `spec:chain2:index:lt+s16` | 2 | 40,501 | 31,350 | 42,057 | 152,274 | 1.39 | 1.57 | 1.37 | 1.39 | 49.4 us (1.44) | 1.75 | 88.0% |
| `spec:chain3:index:lt+s16` | 3 | 38,437 | 37,071 | 43,908 | 144,514 | 1.32 | 1.85 | 1.44 | 1.34 | 78.1 us (2.28) | 2.29 | 77.4% |
| `spec:chain4:index:lt+s16` | 4 | 44,225 | 40,821 | 49,203 | 166,279 | 1.51 | 2.04 | 1.61 | 1.51 | 90.4 us (2.64) | 2.72 | 68.9% |
| `spec:mixed4:index:lt+s16` | 4 | 44,387 | 38,158 | 48,329 | 166,885 | 1.52 | 1.91 | 1.58 | 1.54 | 90.1 us (2.63) | 2.43 | 63.2% |
| `spec:wide4:index:lt+s16` | 4 | 39,060 | 34,548 | 42,520 | 146,859 | 1.34 | 1.73 | 1.39 | 1.35 | 102.4 us (2.99) | 1.91 | 51.5% |
| `spec:fork4:index:lt+s16` | 4 | 43,067 | 38,277 | 49,015 | 161,923 | 1.47 | 1.91 | 1.60 | 1.48 | 92.9 us (2.71) | 2.38 | 62.0% |
| `spec:chain4:index:lt1+s16` | 4 | 44,973 | 38,637 | 49,846 | 169,088 | 1.54 | 1.93 | 1.63 | 1.54 | 88.9 us (2.60) | 2.36 | 60.1% |
| `spec:chain4:index:ltcold+s16` | 4 | 42,766 | 39,166 | 47,977 | 160,790 | 1.46 | 1.96 | 1.57 | 1.44 | 93.5 us (2.73) | 2.44 | 62.0% |
| `spec:chain4:index:ltfrozen+s16` | 4 | 44,691 | 42,792 | 52,256 | 168,031 | 1.53 | 2.14 | 1.71 | 1.52 | 89.5 us (2.61) | 2.60 | 66.2% |
| `spec:chain4:index:s16` | 4 | 39,734 | 36,431 | 46,262 | 149,392 | 1.36 | 1.82 | 1.51 | 1.33 | 100.7 us (2.94) | 2.28 | 58.4% |
| `spec:chain2:index:s16` | 2 | 37,305 | 31,042 | 39,812 | 140,259 | 1.28 | 1.55 | 1.30 | 1.27 | 53.6 us (1.57) | 1.63 | 82.3% |
| `spec:chain4:index:gt` | 4 | 42,750 | 37,245 | 46,812 | 160,730 | 1.46 | 1.86 | 1.53 | 1.43 | 93.6 us (2.73) | 2.28 | 58.1% |
| `spec:chain4:self0:gt+s16` | 4 | 34,894 | 30,892 | 38,658 | 131,193 | 1.19 | 1.54 | 1.26 | 1.16 | 114.6 us (3.35) | 1.55 | 39.5% |
| `spec:chain4:index:gt+s16+serialtail` | 4 | 35,906 | 34,221 | 40,812 | 134,999 | 1.23 | 1.71 | 1.33 | 1.19 | 111.4 us (3.25) | 2.28 | 58.0% |
| `spec:chain2:index:gt+s16+serialtail` | 2 | 33,565 | 27,981 | 35,986 | 126,199 | 1.15 | 1.40 | 1.18 | 1.14 | 59.6 us (1.74) | 1.63 | 82.1% |
| `spec:chain4:index:gt+s16+noprompt` | 4 | 40,352 | 34,195 | 44,495 | 151,717 | 1.38 | 1.71 | 1.45 | 1.45 | 99.1 us (2.90) | 1.87 | 58.2% |
| `reference` | 1 | 15,821 | 15,433 | 16,569 | 59,482 | 0.54 | 0.77 | 0.54 | 0.55 | 63.2 us (1.85) | 1.00 |  |

Head only (tail never evaluated; NOT exact greedy; shows the share of the tail):

| configuration | threads | new tokens/s best | median | speed-up vs fast:headonly best | median | minima |
|---|---|---|---|---|---|---|
| `fast:headonly` | 1 | 40,394 | 27,699 | 1.00 | 1.00 | 1.00 |
| `spec:chain4:index:gt+headonly` | 4 | 51,197 | 43,702 | 1.27 | 1.58 | 1.34 |
| `spec:chain2:index:gt+headonly` | 2 | 41,779 | 36,733 | 1.03 | 1.33 | 1.10 |
| `spec:chain4:index:lt+headonly` | 4 | 55,460 | 49,043 | 1.37 | 1.77 | 1.51 |
| `spec:single:index:headonly` | 1 | 34,105 | 27,635 | 0.84 | 1.00 | 0.90 |

The same configurations by run and prompt set, q5_d128L1_40M: new tokens/s best, speed-up over the 1-thread baseline of the same run (best / median / per-prompt minima), positions per cycle

| configuration | threads | clean (headline run) (200 prompts, 11 rounds) | clean, repeat (200 prompts, 7 rounds) | clean, all distinct prompts (1011 prompts, 5 rounds) | strict (200 prompts, 7 rounds) | memorised (200 prompts, 7 rounds) |
|---|---|---|---|---|---|---|
| `fast` | 1 | 28,431; 0.97 / 1.10 / 0.95; 1.00 | 26,115; 0.93 / 0.90 / 0.95; 1.00 | 24,778; 0.96 / 0.98 / 0.97; 1.00 | 26,944; 0.99 / 0.93 / 0.97; 1.00 | 23,425; 0.93 / 1.04 / 0.96; 1.00 |
| `fast16` | 1 | 29,207; 1.00 / 1.00 / 1.00; 1.00 | 28,187; 1.00 / 1.00 / 1.00; 1.00 | 25,807; 1.00 / 1.00 / 1.00; 1.00 | 27,300; 1.00 / 1.00 / 1.00; 1.00 | 25,088; 1.00 / 1.00 / 1.00; 1.00 |
| `spec:single:index:s16` | 1 | 27,355; 0.94 / 1.01 / 0.95; 1.00 | 28,061; 1.00 / 0.98 / 0.99; 1.00 | 25,201; 0.98 / 0.94 / 0.97; 1.00 | 24,418; 0.89 / 0.90 / 0.91; 1.00 | 24,810; 0.99 / 1.03 / 1.01; 1.00 |
| `spec:chain2:index:gt+s16` | 2 | 39,264; 1.34 / 1.60 / 1.42; 1.63 | 37,831; 1.34 / 1.37 / 1.35; 1.63 | 33,676; 1.30 / 1.35 / 1.41; 1.64 | 37,750; 1.38 / 1.26 / 1.38; 1.63 | 36,178; 1.44 / 1.53 / 1.48; 1.64 |
| `spec:chain3:index:gt+s16` | 3 | 45,608; 1.56 / 1.76 / 1.69; 2.02 | 45,533; 1.62 / 1.52 / 1.60; 2.03 | 39,010; 1.51 / 1.47 / 1.53; 2.03 | 40,016; 1.47 / 1.37 / 1.53; 2.03 | 38,310; 1.53 / 1.73 / 1.59; 2.03 |
| `spec:chain4:index:gt+s16` | 4 | 49,036; 1.68 / 2.00 / 1.76; 2.29 | 51,977; 1.84 / 1.70 / 1.82; 2.29 | 41,014; 1.59 / 1.66 / 1.67; 2.28 | 45,665; 1.67 / 1.52 / 1.72; 2.27 | 39,127; 1.56 / 1.96 / 1.72; 2.28 |
| `spec:mixed4:index:gt+s16` | 4 | 42,646; 1.46 / 1.89 / 1.52; 2.20 | 40,166; 1.43 / 1.55 / 1.57; 2.19 | 40,703; 1.58 / 1.50 / 1.62; 2.19 | 42,232; 1.55 / 1.54 / 1.62; 2.19 | 41,204; 1.64 / 1.99 / 1.75; 2.20 |
| `spec:chain2:index:lt+s16` | 2 | 40,501; 1.39 / 1.57 / 1.37; 1.75 | 41,228; 1.46 / 1.40 / 1.48; 1.75 | 32,888; 1.27 / 1.24 / 1.32; 1.74 | 36,119; 1.32 / 1.19 / 1.40; 1.75 | 36,574; 1.46 / 1.74 / 1.56; 1.73 |
| `spec:chain3:index:lt+s16` | 3 | 38,437; 1.32 / 1.85 / 1.44; 2.29 | 49,550; 1.76 / 1.69 / 1.72; 2.30 | 38,300; 1.48 / 1.54 / 1.49; 2.28 | 40,256; 1.47 / 1.45 / 1.52; 2.27 | 41,667; 1.66 / 1.91 / 1.81; 2.24 |
| `spec:chain4:index:lt+s16` | 4 | 44,225; 1.51 / 2.04 / 1.61; 2.72 | 53,670; 1.90 / 1.81 / 1.88; 2.71 | 41,932; 1.62 / 1.81 / 1.72; 2.68 | 46,180; 1.69 / 1.55 / 1.70; 2.69 | 42,648; 1.70 / 2.14 / 1.87; 2.65 |
| `spec:chain4:index:ltcold+s16` | 4 | 42,766; 1.46 / 1.96 / 1.57; 2.44 | 46,941; 1.67 / 1.54 / 1.66; 2.43 | 40,192; 1.56 / 1.72 / 1.64; 2.56 | 44,660; 1.64 / 1.45 / 1.60; 2.46 | 41,817; 1.67 / 1.95 / 1.76; 2.49 |
| `spec:chain4:index:ltfrozen+s16` | 4 | 44,691; 1.53 / 2.14 / 1.71; 2.60 | 46,843; 1.66 / 1.66 / 1.73; 2.62 | 43,269; 1.68 / 1.73 / 1.69; 2.54 | 47,127; 1.73 / 1.54 / 1.72; 2.61 | 43,011; 1.71 / 1.92 / 1.80; 2.52 |

Every run: outputs identical to the fast engine: clean (headline run): **True**, clean, repeat: **True**, clean, all distinct prompts: **True**, strict: **True**, memorised: **True**.

Predicted (model of the pipeline with the measured stage times) against measured, relative to the 1-thread decoder of the same code:

| configuration | threads | positions/cycle (model / measured) | predicted, 1-thread stage times | predicted, with neighbour slowdown and measured tail time | measured (best) | measured (per-prompt minima) |
|---|---|---|---|---|---|---|
| `spec:chain2:index:gt+s16` | 2 | 1.635 / 1.635 | 1.40 | 1.49 | 1.44 | 1.50 |
| `spec:chain3:index:gt+s16` | 3 | 2.034 / 2.025 | 1.59 | 1.71 | 1.67 | 1.78 |
| `spec:chain4:index:gt+s16` | 4 | 2.290 / 2.286 | 1.70 | 1.86 | 1.79 | 1.86 |
| `spec:wide3:index:gt+s16` | 3 | 1.792 / 1.785 | 1.48 | 1.57 | 1.51 | 1.55 |
| `spec:wide4:index:gt+s16` | 4 | 1.840 / 1.836 | 1.51 | 1.60 | 1.45 | 1.55 |
| `spec:mixed4:index:gt+s16` | 4 | 2.199 / 2.199 | 1.67 | 1.82 | 1.56 | 1.60 |
| `spec:fork4:index:gt+s16` | 4 | 2.123 / 2.123 | 1.63 | 1.77 | 1.50 | 1.54 |
| `spec:chain2:index:lt+s16` | 2 | 1.752 / 1.745 | 1.48 | 1.58 | 1.48 | 1.45 |
| `spec:chain3:index:lt+s16` | 3 | 2.300 / 2.294 | 1.73 | 1.90 | 1.41 | 1.52 |
| `spec:chain4:index:lt+s16` | 4 | 2.718 / 2.715 | 1.89 | 2.13 | 1.62 | 1.70 |
| `spec:mixed4:index:lt+s16` | 4 | 2.434 / 2.428 | 1.79 | 1.98 | 1.62 | 1.67 |
| `spec:wide4:index:lt+s16` | 4 | 1.907 / 1.907 | 1.55 | 1.65 | 1.43 | 1.47 |
| `spec:fork4:index:lt+s16` | 4 | 2.382 / 2.376 | 1.76 | 1.94 | 1.57 | 1.69 |
| `spec:chain4:index:lt1+s16` | 4 | 2.380 / 2.359 | 1.75 | 1.93 | 1.64 | 1.72 |
| `spec:chain4:index:ltcold+s16` | 4 | 2.454 / 2.445 | 1.75 | 1.94 | 1.56 | 1.66 |
| `spec:chain4:index:ltfrozen+s16` | 4 | 2.621 / 2.604 | 1.85 | 2.08 | 1.63 | 1.81 |
| `spec:chain4:index:s16` | 4 | 2.290 / 2.278 | 1.65 | 1.80 | 1.45 | 1.60 |
| `spec:chain2:index:s16` | 2 | 1.635 / 1.628 | 1.37 | 1.46 | 1.36 | 1.38 |
| `spec:chain4:index:gt` | 4 | 2.290 / 2.281 | 1.70 | 1.86 | 1.56 | 1.62 |
| `spec:chain4:self0:gt+s16` | 4 | 1.550 / 1.550 | 1.30 | 1.35 | 1.28 | 1.34 |
| `spec:chain4:index:gt+s16+serialtail` | 4 | 2.290 / 2.281 | 1.70 | 1.55 | 1.31 | 1.41 |
| `spec:chain2:index:gt+s16+serialtail` | 2 | 1.635 / 1.633 | 1.40 | 1.35 | 1.23 | 1.24 |
| `spec:chain4:index:gt+s16+noprompt` | 4 | 1.871 / 1.868 | 1.53 | 1.63 | 1.48 | 1.54 |
| `spec:chain4:index:gt+headonly` | 4 | 2.290 / 2.293 | 2.07 | 1.81 | 1.50 | 1.49 |
| `spec:chain2:index:gt+headonly` | 2 | 1.635 / 1.635 | 1.56 | 1.48 | 1.23 | 1.21 |
| `spec:chain4:index:lt+headonly` | 4 | 2.714 / 2.699 | 2.45 | 2.14 | 1.63 | 1.67 |

Stage times of the 1-thread decoder (us): look 1.92, step 20.16, head 2.75, tail 142.89, row 0.49, clog 0.24, open 0.09; fraction of a layer before its rows are published 0.19.
Hand-off, round trip of one word between two spinning threads: 224 ns with PAUSE (median 243), 207 ns without (median 263); one hand-off is half of that.
Inside the decoder (publish of an assignment -> pick-up by a waiting thread, mean per slot and configuration): 113-396 ns.
Mean time of one tail evaluation by number of threads (us): 1: 143, 2: 92, 3: 78, 4: 68.
k independent 1-thread decoders at once, slowdown of each against one alone: k=1: 1.00, k=2: 1.07, k=3: 1.15, k=4: 1.20.

Where the CPU time of a session goes (best round; threads x wall time = 100%; a slot's time per started step is its lookup + step + scoring; 'used' = the main thread's steps and the accepted ones):

| configuration | threads | steps that were used | steps thrown away | tail work (all threads) | waiting and spinning |
|---|---|---|---|---|---|
| `spec:single:index:s16` | 1 | 78.4% | 0.0% | 20.4% | 1.2% |
| `spec:chain2:index:gt+s16` | 2 | 60.1% | 13.0% | 17.4% | 9.6% |
| `spec:chain3:index:gt+s16` | 3 | 47.7% | 21.7% | 15.4% | 15.2% |
| `spec:chain4:index:gt+s16` | 4 | 40.5% | 28.8% | 12.0% | 18.7% |
| `spec:mixed4:index:gt+s16` | 4 | 42.3% | 32.3% | 12.1% | 13.3% |
| `spec:wide4:index:gt+s16` | 4 | 33.0% | 34.0% | 11.0% | 22.0% |
| `spec:chain2:index:lt+s16` | 2 | 62.5% | 8.6% | 18.3% | 10.5% |
| `spec:chain3:index:lt+s16` | 3 | 49.8% | 14.2% | 15.5% | 20.5% |
| `spec:chain4:index:lt+s16` | 4 | 45.4% | 19.1% | 12.7% | 22.8% |

Speculation and the block-parallel tail are two different uses of the other cores. The main thread's clock per committed position (prompt positions included), best round of each configuration, us:

| configuration | threads | cycle | positions/cycle | everything but tails, per position | tails, per position | total per position | everything but tails: 1 thread / this | tails: 1 thread / this | total: 1 thread / this |
|---|---|---|---|---|---|---|---|---|---|
| `spec:single:index:s16` | 1 | 30.9 | 1.00 | 24.6 | 6.3 | 30.9 | 1.00 | 1.00 | 1.00 |
| `spec:chain2:index:gt+s16` | 2 | 35.2 | 1.63 | 17.5 | 4.0 | 21.5 | 1.40 | 1.59 | 1.44 |
| `spec:chain3:index:gt+s16` | 3 | 37.3 | 2.02 | 15.1 | 3.4 | 18.4 | 1.63 | 1.87 | 1.68 |
| `spec:chain4:index:gt+s16` | 4 | 39.1 | 2.29 | 14.5 | 2.6 | 17.1 | 1.70 | 2.39 | 1.81 |
| `spec:chain4:index:gt+s16+serialtail` | 4 | 53.8 | 2.28 | 16.9 | 6.6 | 23.6 | 1.45 | 0.95 | 1.31 |
| `spec:chain4:index:s16` | 4 | 48.2 | 2.28 | 17.8 | 3.3 | 21.2 | 1.38 | 1.89 | 1.46 |
| `spec:mixed4:index:gt+s16` | 4 | 43.1 | 2.20 | 16.8 | 2.8 | 19.6 | 1.46 | 2.29 | 1.58 |
| `spec:wide4:index:gt+s16` | 4 | 38.9 | 1.84 | 17.9 | 3.3 | 21.2 | 1.37 | 1.92 | 1.46 |
| `spec:chain2:index:lt+s16` | 2 | 36.4 | 1.75 | 16.8 | 4.1 | 20.8 | 1.47 | 1.55 | 1.48 |
| `spec:chain3:index:lt+s16` | 3 | 50.1 | 2.29 | 17.7 | 4.1 | 21.8 | 1.39 | 1.54 | 1.42 |
| `spec:chain4:index:lt+s16` | 4 | 51.2 | 2.72 | 15.8 | 3.1 | 18.9 | 1.56 | 2.03 | 1.64 |
| `spec:chain4:index:ltfrozen+s16` | 4 | 49.1 | 2.60 | 15.3 | 3.5 | 18.8 | 1.60 | 1.80 | 1.64 |

`spec:chain4:index:gt+s16` cycle (best round): 39.1 us for 2.29 positions = own work 28.2 + tails 6.0 + waiting for children 4.1 + commit log 0.4 + rest; cycles by positions committed [3748, 2295, 1406, 2611]; guess-table hit rate 0.73; give-ups 32 (child had not started) + 0 (timeout).
`spec:chain4:index:lt+s16` cycle (best round): 51.2 us for 2.72 positions = own work 37.0 + tails 8.4 + waiting for children 4.1 + commit log 0.4 + rest; cycles by positions committed [2356, 1446, 920, 3748]; guess-table hit rate 0.87; give-ups 15 (child had not started) + 0 (timeout).

### A.5 Timings, q5_d128L2_40M (d=128, L=2), CLEAN prompts: 200 prompts x 100 new tokens, 11 interleaved rounds

Machine: cloud CPU child container (4 vCPU Xeon 2.8 GHz model 85, 1 MB L2/core, 33 MB L3, 15 GB, shared host), training job paused, nothing else running; not target hardware. 1-thread baseline: `fast16`. Outputs identical to the fast engine in every round: **True**.

| configuration | threads | new tokens/s best | median | per-prompt minima | bytes/s best | speed-up best | median | minima | generation only | CPU-s per token (x baseline) | positions/cycle | started steps that were used |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fast` | 1 | 9,562 | 8,185 | 11,018 | 36,529 | 0.87 | 0.98 | 0.93 | 0.87 | 104.6 us (1.15) | 1.00 |  |
| `fast16` | 1 | 11,013 | 8,391 | 11,861 | 42,074 | 1.00 | 1.00 | 1.00 | 1.00 | 90.8 us (1.00) | 1.00 |  |
| `spec:single:index:s16` | 1 | 9,905 | 8,589 | 10,764 | 37,839 | 0.90 | 1.02 | 0.91 | 0.91 | 101.0 us (1.11) | 1.00 | 100.0% |
| `spec:single:index` | 1 | 10,114 | 8,384 | 11,006 | 38,637 | 0.92 | 1.00 | 0.93 | 0.93 | 98.9 us (1.09) | 1.00 | 100.0% |
| `spec:chain2:index:gt+s16` | 2 | 15,019 | 12,761 | 16,130 | 57,377 | 1.36 | 1.52 | 1.36 | 1.39 | 133.2 us (1.47) | 1.63 | 82.0% |
| `spec:chain3:index:gt+s16` | 3 | 16,700 | 14,951 | 17,894 | 63,800 | 1.52 | 1.78 | 1.51 | 1.52 | 179.6 us (1.98) | 2.04 | 68.7% |
| `spec:chain4:index:gt+s16` | 4 | 17,554 | 15,734 | 19,099 | 67,062 | 1.59 | 1.88 | 1.61 | 1.57 | 227.9 us (2.51) | 2.28 | 57.9% |
| `spec:wide3:index:gt+s16` | 3 | 15,062 | 12,690 | 15,254 | 57,540 | 1.37 | 1.51 | 1.29 | 1.39 | 199.2 us (2.19) | 1.77 | 62.1% |
| `spec:wide4:index:gt+s16` | 4 | 14,793 | 13,416 | 15,844 | 56,514 | 1.34 | 1.60 | 1.34 | 1.36 | 270.4 us (2.98) | 1.84 | 49.4% |
| `spec:mixed4:index:gt+s16` | 4 | 17,342 | 15,906 | 18,320 | 66,252 | 1.57 | 1.90 | 1.54 | 1.58 | 230.7 us (2.54) | 2.18 | 56.5% |
| `spec:fork4:index:gt+s16` | 4 | 16,846 | 15,551 | 18,084 | 64,358 | 1.53 | 1.85 | 1.52 | 1.54 | 237.4 us (2.61) | 2.13 | 55.2% |
| `spec:chain2:index:lt+s16` | 2 | 15,584 | 13,467 | 16,536 | 59,536 | 1.42 | 1.60 | 1.39 | 1.42 | 128.3 us (1.41) | 1.74 | 87.2% |
| `spec:chain3:index:lt+s16` | 3 | 18,653 | 16,762 | 19,943 | 71,260 | 1.69 | 2.00 | 1.68 | 1.71 | 160.8 us (1.77) | 2.27 | 76.4% |
| `spec:chain4:index:lt+s16` | 4 | 20,324 | 18,152 | 21,894 | 77,644 | 1.85 | 2.16 | 1.85 | 1.84 | 196.8 us (2.17) | 2.67 | 67.6% |
| `spec:mixed4:index:lt+s16` | 4 | 19,070 | 16,752 | 20,196 | 72,853 | 1.73 | 2.00 | 1.70 | 1.74 | 209.8 us (2.31) | 2.41 | 62.4% |
| `spec:wide4:index:lt+s16` | 4 | 16,268 | 14,170 | 17,305 | 62,150 | 1.48 | 1.69 | 1.46 | 1.49 | 245.9 us (2.71) | 1.90 | 51.3% |
| `spec:fork4:index:lt+s16` | 4 | 17,990 | 16,824 | 19,957 | 68,728 | 1.63 | 2.00 | 1.68 | 1.65 | 222.3 us (2.45) | 2.35 | 61.3% |
| `spec:chain4:index:lt1+s16` | 4 | 20,135 | 17,536 | 21,392 | 76,920 | 1.83 | 2.09 | 1.80 | 1.80 | 198.7 us (2.19) | 2.36 | 59.9% |
| `spec:chain4:index:ltcold+s16` | 4 | 20,351 | 16,883 | 21,388 | 77,745 | 1.85 | 2.01 | 1.80 | 1.83 | 196.6 us (2.16) | 2.42 | 61.7% |
| `spec:chain4:index:ltfrozen+s16` | 4 | 20,177 | 18,597 | 21,965 | 77,081 | 1.83 | 2.22 | 1.85 | 1.80 | 198.2 us (2.18) | 2.59 | 65.8% |
| `spec:chain4:index:s16` | 4 | 18,293 | 16,073 | 19,951 | 69,883 | 1.66 | 1.92 | 1.68 | 1.64 | 218.7 us (2.41) | 2.27 | 58.1% |
| `spec:chain2:index:s16` | 2 | 15,206 | 12,735 | 16,219 | 58,093 | 1.38 | 1.52 | 1.37 | 1.39 | 131.5 us (1.45) | 1.63 | 82.0% |
| `spec:chain4:index:gt` | 4 | 17,970 | 15,902 | 19,231 | 68,652 | 1.63 | 1.90 | 1.62 | 1.60 | 222.6 us (2.45) | 2.28 | 58.0% |
| `spec:chain4:self0:gt+s16` | 4 | 13,179 | 11,684 | 14,152 | 50,346 | 1.20 | 1.39 | 1.19 | 1.15 | 303.5 us (3.34) | 1.48 | 37.7% |
| `spec:chain4:index:gt+s16+serialtail` | 4 | 18,210 | 14,815 | 18,691 | 69,567 | 1.65 | 1.77 | 1.58 | 1.62 | 219.7 us (2.42) | 2.28 | 57.9% |
| `spec:chain2:index:gt+s16+serialtail` | 2 | 15,407 | 12,244 | 16,598 | 58,861 | 1.40 | 1.46 | 1.40 | 1.39 | 129.8 us (1.43) | 1.63 | 82.1% |
| `spec:chain4:index:gt+s16+noprompt` | 4 | 17,535 | 14,414 | 18,690 | 66,990 | 1.59 | 1.72 | 1.58 | 1.80 | 228.1 us (2.51) | 1.86 | 57.8% |
| `reference` | 1 | 5,836 | 5,771 | 6,246 | 22,296 | 0.53 | 0.69 | 0.53 | 0.53 | 171.3 us (1.89) | 1.00 |  |

Head only (tail never evaluated; NOT exact greedy; shows the share of the tail):

| configuration | threads | new tokens/s best | median | speed-up vs fast:headonly best | median | minima |
|---|---|---|---|---|---|---|
| `fast:headonly` | 1 | 12,669 | 10,542 | 1.00 | 1.00 | 1.00 |
| `spec:chain4:index:gt+headonly` | 4 | 21,022 | 17,639 | 1.66 | 1.67 | 1.56 |
| `spec:chain2:index:gt+headonly` | 2 | 15,975 | 13,812 | 1.26 | 1.31 | 1.20 |
| `spec:chain4:index:lt+headonly` | 4 | 23,372 | 20,877 | 1.84 | 1.98 | 1.78 |
| `spec:single:index:headonly` | 1 | 11,138 | 9,798 | 0.88 | 0.93 | 0.91 |

The same configurations by run and prompt set, q5_d128L2_40M: new tokens/s best, speed-up over the 1-thread baseline of the same run (best / median / per-prompt minima), positions per cycle

| configuration | threads | clean (headline run) (200 prompts, 11 rounds) | clean, repeat (200 prompts, 7 rounds) | clean, all distinct prompts (1011 prompts, 3 rounds) | strict (200 prompts, 7 rounds) | memorised (200 prompts, 7 rounds) |
|---|---|---|---|---|---|---|
| `fast` | 1 | 9,562; 0.87 / 0.98 / 0.93; 1.00 | 10,047; 0.93 / 0.99 / 0.93; 1.00 | 8,331; 0.91 / 0.96 / 0.93; 1.00 | 8,987; 0.77 / 0.90 / 0.79; 1.00 | 9,227; 1.00 / 1.00 / 1.00; 1.00 |
| `fast16` | 1 | 11,013; 1.00 / 1.00 / 1.00; 1.00 | 10,766; 1.00 / 1.00 / 1.00; 1.00 | 9,111; 1.00 / 1.00 / 1.00; 1.00 | 11,704; 1.00 / 1.00 / 1.00; 1.00 | 9,226; 1.00 / 1.05 / 0.98; 1.00 |
| `spec:single:index:s16` | 1 | 9,905; 0.90 / 1.02 / 0.91; 1.00 | 9,615; 0.89 / 1.03 / 0.94; 1.00 | 10,146; 1.11 / 1.09 / 1.11; 1.00 | 9,823; 0.84 / 0.95 / 0.90; 1.00 | 8,912; 0.97 / 0.99 / 0.90; 1.00 |
| `spec:chain2:index:gt+s16` | 2 | 15,019; 1.36 / 1.52 / 1.36; 1.63 | 13,867; 1.29 / 1.50 / 1.30; 1.63 | 13,192; 1.45 / 1.44 / 1.41; 1.63 | 14,939; 1.28 / 1.43 / 1.34; 1.63 | 15,815; 1.71 / 1.54 / 1.55; 1.64 |
| `spec:chain3:index:gt+s16` | 3 | 16,700; 1.52 / 1.78 / 1.51; 2.04 | 17,590; 1.63 / 1.84 / 1.60; 2.04 | 17,644; 1.94 / 1.87 / 1.83; 2.03 | 16,772; 1.43 / 1.62 / 1.40; 2.04 | 15,871; 1.72 / 1.78 / 1.61; 2.04 |
| `spec:chain4:index:gt+s16` | 4 | 17,554; 1.59 / 1.88 / 1.61; 2.28 | 18,034; 1.68 / 1.96 / 1.65; 2.28 | 17,609; 1.93 / 1.70 / 1.81; 2.27 | 18,210; 1.56 / 1.82 / 1.57; 2.28 | 17,877; 1.94 / 1.90 / 1.83; 2.28 |
| `spec:mixed4:index:gt+s16` | 4 | 17,342; 1.57 / 1.90 / 1.54; 2.18 | 17,863; 1.66 / 1.96 / 1.67; 2.18 | 17,258; 1.89 / 2.01 / 1.85; 2.18 | 16,701; 1.43 / 1.73 / 1.47; 2.18 | 18,689; 2.03 / 1.91 / 1.82; 2.20 |
| `spec:chain2:index:lt+s16` | 2 | 15,584; 1.42 / 1.60 / 1.39; 1.74 | 15,820; 1.47 / 1.71 / 1.55; 1.74 | 13,420; 1.47 / 1.55 / 1.46; 1.72 | 15,947; 1.36 / 1.47 / 1.33; 1.73 | 14,114; 1.53 / 1.64 / 1.49; 1.73 |
| `spec:chain3:index:lt+s16` | 3 | 18,653; 1.69 / 2.00 / 1.68; 2.27 | 17,834; 1.66 / 1.97 / 1.71; 2.27 | 17,187; 1.89 / 1.98 / 1.83; 2.24 | 20,456; 1.75 / 1.83 / 1.70; 2.27 | 16,265; 1.76 / 1.87 / 1.66; 2.25 |
| `spec:chain4:index:lt+s16` | 4 | 20,324; 1.85 / 2.16 / 1.85; 2.67 | 21,259; 1.97 / 2.19 / 1.94; 2.67 | 19,222; 2.11 / 2.19 / 2.06; 2.62 | 22,433; 1.92 / 2.07 / 1.85; 2.66 | 18,666; 2.02 / 2.06 / 1.89; 2.63 |
| `spec:chain4:index:ltcold+s16` | 4 | 20,351; 1.85 / 2.01 / 1.80; 2.42 | 18,253; 1.70 / 2.04 / 1.75; 2.43 | 19,057; 2.09 / 2.10 / 2.01; 2.49 | 21,994; 1.88 / 1.94 / 1.79; 2.42 | 18,624; 2.02 / 2.09 / 1.89; 2.44 |
| `spec:chain4:index:ltfrozen+s16` | 4 | 20,177; 1.83 / 2.22 / 1.85; 2.59 | 20,776; 1.93 / 2.17 / 1.90; 2.59 | 19,207; 2.11 / 2.06 / 2.00; 2.52 | 22,206; 1.90 / 2.06 / 1.85; 2.59 | 18,734; 2.03 / 2.12 / 1.90; 2.53 |

Every run: outputs identical to the fast engine: clean (headline run): **True**, clean, repeat: **True**, clean, all distinct prompts: **True**, strict: **True**, memorised: **True**.

Predicted (model of the pipeline with the measured stage times) against measured, relative to the 1-thread decoder of the same code:

| configuration | threads | positions/cycle (model / measured) | predicted, 1-thread stage times | predicted, with neighbour slowdown and measured tail time | measured (best) | measured (per-prompt minima) |
|---|---|---|---|---|---|---|
| `spec:chain2:index:gt+s16` | 2 | 1.633 / 1.633 | 1.49 | 1.47 | 1.52 | 1.50 |
| `spec:chain3:index:gt+s16` | 3 | 2.040 / 2.040 | 1.76 | 1.86 | 1.69 | 1.66 |
| `spec:chain4:index:gt+s16` | 4 | 2.284 / 2.283 | 1.91 | 1.90 | 1.77 | 1.77 |
| `spec:wide3:index:gt+s16` | 3 | 1.774 / 1.773 | 1.59 | 1.66 | 1.52 | 1.42 |
| `spec:wide4:index:gt+s16` | 4 | 1.835 / 1.835 | 1.63 | 1.59 | 1.49 | 1.47 |
| `spec:mixed4:index:gt+s16` | 4 | 2.187 / 2.177 | 1.85 | 1.84 | 1.75 | 1.70 |
| `spec:fork4:index:gt+s16` | 4 | 2.129 / 2.129 | 1.81 | 1.80 | 1.70 | 1.68 |
| `spec:chain2:index:lt+s16` | 2 | 1.737 / 1.737 | 1.58 | 1.56 | 1.57 | 1.54 |
| `spec:chain3:index:lt+s16` | 3 | 2.274 / 2.269 | 1.93 | 2.05 | 1.88 | 1.85 |
| `spec:chain4:index:lt+s16` | 4 | 2.668 / 2.667 | 2.15 | 2.19 | 2.05 | 2.03 |
| `spec:mixed4:index:lt+s16` | 4 | 2.407 / 2.406 | 2.00 | 2.01 | 1.93 | 1.88 |
| `spec:wide4:index:lt+s16` | 4 | 1.899 / 1.898 | 1.68 | 1.65 | 1.64 | 1.61 |
| `spec:fork4:index:lt+s16` | 4 | 2.357 / 2.354 | 1.97 | 1.97 | 1.82 | 1.85 |
| `spec:chain4:index:lt1+s16` | 4 | 2.370 / 2.356 | 1.97 | 1.97 | 2.03 | 1.99 |
| `spec:chain4:index:ltcold+s16` | 4 | 2.432 / 2.423 | 1.99 | 2.00 | 2.05 | 1.99 |
| `spec:chain4:index:ltfrozen+s16` | 4 | 2.591 / 2.588 | 2.11 | 2.13 | 2.04 | 2.04 |
| `spec:chain4:index:s16` | 4 | 2.284 / 2.275 | 1.88 | 1.88 | 1.85 | 1.85 |
| `spec:chain2:index:s16` | 2 | 1.633 / 1.633 | 1.48 | 1.46 | 1.54 | 1.51 |
| `spec:chain4:index:gt` | 4 | 2.284 / 2.279 | 1.91 | 1.90 | 1.81 | 1.79 |
| `spec:chain4:self0:gt+s16` | 4 | 1.485 / 1.482 | 1.37 | 1.31 | 1.33 | 1.31 |
| `spec:chain4:index:gt+s16+serialtail` | 4 | 2.284 / 2.280 | 1.91 | 1.74 | 1.84 | 1.74 |
| `spec:chain2:index:gt+s16+serialtail` | 2 | 1.633 / 1.632 | 1.49 | 1.40 | 1.56 | 1.54 |
| `spec:chain4:index:gt+s16+noprompt` | 4 | 1.866 / 1.862 | 1.65 | 1.62 | 1.77 | 1.74 |
| `spec:chain4:index:gt+headonly` | 4 | 2.284 / 2.269 | 2.10 | 1.88 | 1.89 | 1.70 |
| `spec:chain2:index:gt+headonly` | 2 | 1.633 / 1.629 | 1.57 | 1.46 | 1.43 | 1.31 |
| `spec:chain4:index:lt+headonly` | 4 | 2.665 / 2.660 | 2.44 | 2.18 | 2.10 | 1.94 |

Stage times of the 1-thread decoder (us): look 2.73, step 71.50, head 4.31, tail 178.65, row 0.98, clog 0.31, open 0.17; fraction of a layer before its rows are published 0.21.
Hand-off, round trip of one word between two spinning threads: 203 ns with PAUSE (median 217), 230 ns without (median 242); one hand-off is half of that.
Inside the decoder (publish of an assignment -> pick-up by a waiting thread, mean per slot and configuration): 116-357 ns.
Mean time of one tail evaluation by number of threads (us): 1: 179, 2: 112, 3: 98, 4: 81.
k independent 1-thread decoders at once, slowdown of each against one alone: k=1: 1.00, k=2: 1.08, k=3: 1.03, k=4: 1.14.

Where the CPU time of a session goes (best round; threads x wall time = 100%; a slot's time per started step is its lookup + step + scoring; 'used' = the main thread's steps and the accepted ones):

| configuration | threads | steps that were used | steps thrown away | tail work (all threads) | waiting and spinning |
|---|---|---|---|---|---|
| `spec:single:index:s16` | 1 | 89.8% | 0.0% | 9.2% | 1.0% |
| `spec:chain2:index:gt+s16` | 2 | 67.2% | 15.2% | 8.4% | 9.3% |
| `spec:chain3:index:gt+s16` | 3 | 56.2% | 26.6% | 7.0% | 10.3% |
| `spec:chain4:index:gt+s16` | 4 | 47.3% | 34.7% | 5.5% | 12.5% |
| `spec:mixed4:index:gt+s16` | 4 | 45.8% | 34.5% | 5.2% | 14.5% |
| `spec:wide4:index:gt+s16` | 4 | 39.2% | 40.0% | 5.0% | 15.9% |
| `spec:chain2:index:lt+s16` | 2 | 71.0% | 9.6% | 7.3% | 12.1% |
| `spec:chain3:index:lt+s16` | 3 | 58.2% | 18.8% | 7.8% | 15.2% |
| `spec:chain4:index:lt+s16` | 4 | 54.7% | 26.2% | 5.9% | 13.2% |

Speculation and the block-parallel tail are two different uses of the other cores. The main thread's clock per committed position (prompt positions included), best round of each configuration, us:

| configuration | threads | cycle | positions/cycle | everything but tails, per position | tails, per position | total per position | everything but tails: 1 thread / this | tails: 1 thread / this | total: 1 thread / this |
|---|---|---|---|---|---|---|---|---|---|
| `spec:single:index:s16` | 1 | 86.4 | 1.00 | 78.5 | 8.0 | 86.4 | 1.00 | 1.00 | 1.00 |
| `spec:chain2:index:gt+s16` | 2 | 92.9 | 1.63 | 51.7 | 5.2 | 56.9 | 1.52 | 1.55 | 1.52 |
| `spec:chain3:index:gt+s16` | 3 | 103.1 | 2.04 | 46.4 | 4.1 | 50.5 | 1.69 | 1.95 | 1.71 |
| `spec:chain4:index:gt+s16` | 4 | 110.1 | 2.28 | 44.8 | 3.4 | 48.2 | 1.75 | 2.33 | 1.79 |
| `spec:chain4:index:gt+s16+serialtail` | 4 | 105.5 | 2.28 | 39.1 | 7.2 | 46.3 | 2.01 | 1.11 | 1.87 |
| `spec:chain4:index:s16` | 4 | 106.0 | 2.27 | 42.8 | 3.8 | 46.6 | 1.83 | 2.11 | 1.86 |
| `spec:mixed4:index:gt+s16` | 4 | 105.9 | 2.18 | 45.5 | 3.1 | 48.6 | 1.73 | 2.53 | 1.78 |
| `spec:wide4:index:gt+s16` | 4 | 105.6 | 1.84 | 53.9 | 3.7 | 57.6 | 1.46 | 2.16 | 1.50 |
| `spec:chain2:index:lt+s16` | 2 | 94.9 | 1.74 | 50.3 | 4.4 | 54.6 | 1.56 | 1.82 | 1.58 |
| `spec:chain3:index:lt+s16` | 3 | 103.0 | 2.27 | 41.0 | 4.4 | 45.4 | 1.92 | 1.82 | 1.91 |
| `spec:chain4:index:lt+s16` | 4 | 111.1 | 2.67 | 38.5 | 3.2 | 41.7 | 2.04 | 2.52 | 2.08 |
| `spec:chain4:index:ltfrozen+s16` | 4 | 108.9 | 2.59 | 38.6 | 3.5 | 42.1 | 2.03 | 2.31 | 2.05 |

`spec:chain4:index:gt+s16` cycle (best round): 110.1 us for 2.28 positions = own work 90.6 + tails 7.8 + waiting for children 9.9 + commit log 1.2 + rest; cycles by positions committed [3703, 2361, 1461, 2548]; guess-table hit rate 0.72; give-ups 1 (child had not started) + 0 (timeout).
`spec:chain4:index:lt+s16` cycle (best round): 111.1 us for 2.67 positions = own work 90.3 + tails 8.4 + waiting for children 10.1 + commit log 1.0 + rest; cycles by positions committed [2473, 1530, 1013, 3607]; guess-table hit rate 0.84; give-ups 5 (child had not started) + 0 (timeout).

### A.6 Long exactness runs (experiments/q5g_exactness_stress.py): all distinct prompts of the set, over and over, every sequence compared

| file | decoder | configuration | threads | sequences compared | new tokens | sequences different | results rejected by the path check | positions/cycle |
|---|---|---|---|---|---|---|---|---|
| `q5_exactness_stress_q5_d128L1_40M.json` | fixed | `spec:chain4:index:lt+s16` | 4 | 111,210 | 5,616,105 | **0** | 0 | 2.78 |
| `q5_exactness_stress_q5_d128L1_40M.json` | fixed | `spec:chain4:self0:gt+s16` | 4 | 76,836 | 3,880,218 | **0** | 0 | 1.67 |
| `q5_exactness_stress_q5_d128L1_40M.json` | fixed | `spec:chain3:index:gt+s16` | 3 | 90,990 | 4,594,995 | **0** | 0 | 2.09 |
| `q5_exactness_stress_q5_d128L1_40M.json` | fixed | `spec:mixed4:index:lt+s16` | 4 | 95,034 | 4,799,217 | **0** | 0 | 2.44 |
| `q5_exactness_stress_q5_d128L1_40M_AFTER_FIX_same_settings.json` | fixed | `spec:chain4:index:lt+s16` | 4 | 283,080 | 14,295,540 | **0** | 0 | 2.79 |
| `q5_exactness_stress_q5_d128L1_40M_AFTER_FIX_same_settings.json` | fixed | `spec:chain4:self0:gt+s16` | 4 | 220,398 | 11,130,099 | **0** | 0 | 1.67 |
| `q5_exactness_stress_q5_d128L1_40M_BEFORE_FIX.json` | BEFORE the fix | `spec:chain4:index:lt+s16` | 4 | 293,190 | 14,806,095 | **0** | - | 2.79 |
| `q5_exactness_stress_q5_d128L1_40M_BEFORE_FIX.json` | BEFORE the fix | `spec:chain4:self0:gt+s16` | 4 | 214,332 | 10,823,766 | **3** | - | 1.67 |
| `q5_exactness_stress_q5_d128L2_40M.json` | fixed | `spec:chain4:index:lt+s16` | 4 | 48,528 | 2,450,664 | **0** | 0 | 2.73 |
| `q5_exactness_stress_q5_d128L2_40M.json` | fixed | `spec:chain4:self0:gt+s16` | 4 | 34,374 | 1,735,887 | **0** | 0 | 1.59 |
| `q5_exactness_stress_q5_d128L2_40M.json` | fixed | `spec:chain3:index:gt+s16` | 3 | 40,440 | 2,042,220 | **0** | 0 | 2.09 |
| `q5_exactness_stress_q5_d128L2_40M.json` | fixed | `spec:mixed4:index:lt+s16` | 4 | 44,484 | 2,246,442 | **0** | 0 | 2.41 |
