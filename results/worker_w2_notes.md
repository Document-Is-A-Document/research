# Worker w2 notes — two-level shortlist output layer on a 4x larger core (d=256, 2 layers)

Branch `main-io9rgj-w2`. Written 2026-12-22 UTC. **Every timing below is from a cloud CPU child container (4 vCPU, ~15 GB RAM, no GPU), not target hardware.** Decoding timings: 1 thread, idle machine. Training: 4 threads.

## Setup check

- `bash experiments/setup_cloud.sh`: ~11 min, 21 tests passed.
- `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69fc7cbd7f1a41d1268147df5ce6ebde981fcbba5abfdd7592` (matches).
- Train split 134,705,784 tokens (matches). Numbers are therefore comparable with the parent's data.

## Commands and wall-clock

| Run | Command | Wall-clock |
|---|---|---|
| A train | `OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 .venv/bin/python experiments/04g_escape_softmax.py w2_esc64_d256L2 d=256 L=2 m=64 prior=1 lr=2e-3 tokens=3e7 index_frac=0.5 grad_from=0.5 machine="cloud CPU child container, not target hardware"` | index 90 s; training 3,797 s (7,909 tok/s); about 66 min in total with the final evaluations. 22:13–23:18 UTC |
| A timing | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/05b_cpu_inference_escape.py w2_esc64_d256L2 "cloud CPU child container, 1 thread, idle machine, not target hardware"` | ~3 min |
| B | `.venv/bin/python experiments/w2_count_baseline.py 0.5` (new script; builds order 4, frees it, then order 5) | 56 s + 91 s |
| C train | as A with `w2_esc256_d256L2 ... m=256 ...`, **tokens=3e7 (full budget, not reduced)** | index ~90 s; training 4,167 s (~7,200 tok/s); 23:25–00:37 UTC |
| C timing | as A timing with `w2_esc256_d256L2` | ~3 min |
| D (extra, not in the task) | as A with `w2_esc64_d128L2_ctrl d=128` (everything else identical), then its 05b timing | training 3,021 s (~9,900 tok/s), 00:53–01:47 UTC; timing ~3 min |

Core, seed, learning rate and token budget were not changed: d=256, L=2, seed=0, lr=2e-3, tokens=3e7 (3,662 steps × 64 × 128 = 29,999,104 tokens trained). Core parameters 1,577,984. Index = first 50% of train (67,352,892 tokens, 1.03 GB of arrays); gradient training on the second 50% (67,352,892 tokens available, 45% of it seen once).

## Key numbers (WikiText-103 test, 321,472 positions scored; one seed)

| Model | Test bits/token | bits/byte | Top-1 exact greedy | Top-1 head-only | True token in shortlist | Mean P(ESC) | Greedy needs tail, teacher-forced |
|---|---|---|---|---|---|---|---|
| A: two-level head, m=64, d=256 | 5.384 | 1.344 | 34.29% | 34.25% | 75.2% | 0.247 | 40.3% |
| C: two-level head, m=256, d=256 | 5.368 | 1.340 | 34.32% | 34.31% | 85.4% | 0.144 | 27.1% |
| B: Kneser–Ney order 4, same 50% index | 5.901 | — | — | — | — | — | — |
| B: Kneser–Ney order 5, same 50% index | 5.814 | — | — | — | — | — | — |

Validation (281,216 positions): A 5.366 bits/token, top-1 34.67%; C 5.348, top-1 34.70%.
Validation curve on the first 40,000 validation tokens: A 6.85 → 5.38 (20.5 M) → 5.29 (30 M); C 6.63 → 5.35 → 5.27. Still falling at the end; neither model is converged.
Learned prior: A scale a = 0.877, offsets by context order 0..3 = −2.67, −0.21, −0.10, +0.12; C a = 0.859, offsets −1.71, −0.15, +0.05, +0.26.

Single-thread decoding (greedy, KV cache, 16-token prompt + 112 new tokens, 200 test prompts, best of 3; **cloud CPU child container, 1 thread, idle machine, not target hardware**):

| Model | Exact greedy (tail on demand) | Always tail (same model, same outputs) | Head-only (never tail) | Tail evaluations per new token, exact | Exact vs always-tail | Head-only vs always-tail | Head-only sequences identical to exact |
|---|---|---|---|---|---|---|---|
| A: m=64 | 1,896 tok/s | 1,556 tok/s | 2,859 tok/s | 0.448 | 1.22× | 1.84× | 47% |
| C: m=256 | 2,399 tok/s | 1,438 tok/s | 2,711 tok/s | 0.202 | 1.67× | 1.89× | 95% |

Exact-greedy outputs were identical to always-tail on all 200 prompts in both runs.

## Answers to the parent's questions

1. **Bits/token and top-1 at d=256:** 5.384 bits/token and 34.29% (m=64); 5.368 and 34.32% (m=256).
2. **Tokens/s:** m=64: 1,896 exact, 2,859 head-only. m=256: 2,399 exact, 2,711 head-only.
3. **How often exact greedy needs the tail:** m=64: 40.3% of teacher-forced test positions, 44.8% of free-running generated tokens. m=256: 27.1% teacher-forced, 20.2% free-running.
4. **What the core adds over count-only baselines on the same index:** 0.52 bit over order 4 and 0.43 bit over order 5 at m=64 (0.53 / 0.45 at m=256).

## Reading of the numbers

- **The core now contributes more than at d=128.** The parent's d=128 model beat its order-5 count baseline by 0.13 bit; here the margin is 0.43 bit. This comparison is confounded: the index here is 50% of the corpus instead of 80% (weaker counts: order 5 scores 5.81 here against 5.61 on 80%), the budget is 30 M instead of 20 M tokens, and the learning rate differs. Control run D (last section) removes those confounds: on identical data and budget the d=128 core beats order 5 by 0.32 bit and the d=256 core by 0.43 bit.
- **Absolute quality moved little against the parent's d=128 result** (5.38 vs 5.48 bits/token; top-1 34.3% vs 34.2%), with 4× the core parameters and a smaller index. Top-1 accuracy is essentially flat. The like-for-like gain of the 4× core is 0.105 bit and 0.6 point of top-1 (control run D). How this compares with a full softmax on the same core depends on w3's number; I do not have it.
- **Speed: the output layer is no longer the dominant cost at d=256.** Head-only decoding takes about 350 µs/token here, and that is almost all core. Removing the tail entirely buys only 1.84–1.89× over the same model evaluating the tail at every token; at d=128 the parent measured 3.07–3.65×. The shortlist head's speed advantage shrinks as the core grows, because core cost grows as d² and the tail as d.
- **m=256 is the better operating point at this size, on every measure taken.** Slightly lower loss (−0.016 bit, below the ~0.03 one-seed resolution, so call it equal), the tail needed half as often in free-running decoding (20% vs 45%), exact greedy 27% faster (2,399 vs 1,896 tok/s), and head-only decoding almost faithful (95% of sequences identical to exact, vs 47%). Head-only is 5% slower than at m=64 (2,711 vs 2,859). With m=256, exact greedy reaches 88% of head-only speed, so the approximate mode is hardly worth using.
- **Head-only at m=64 is a weaker approximation here than at d=128:** 47% of 112-token continuations identical to exact, against the parent's 73%. Teacher-forced top-1 is nearly unchanged (34.25% vs 34.29%), so the divergence is in which token is picked, not in accuracy.
- **Tail frequency did not fall with the larger core:** 40.3% at m=64 against the parent's 42% at d=128. A stronger core does not make the escape test fire less often; a larger shortlist does.

## Failures, fixes, things that look suspicious

- **Timings are not comparable with the parent's d=128 numbers.** Different container, 4× the core work. Use only the same-machine ratios (exact or head-only against always-tail) across containers.
- `always_tail` differs between A and C (1,556 vs 1,438 tok/s, 8%) although the work is nearly the same (C has a larger head). Part of that is the larger head, part may be machine noise; treat differences under ~10% between separate timing runs with caution.
- The 40,000-token validation subset reads ~0.08 bit lower than the full validation split (5.29 vs 5.37 for A). The curve is for trend only.
- One seed per model. Differences under ~0.03 bit are not resolved.
- Training was faster than the task expected (~7,900 tok/s against 3,000–4,000), so the full 3e7 budget was used for A and C.
- No script crashed. `experiments/w2_count_baseline.py` is new; no shared code was changed. `KneserNey.logprob` returns a `(logprob, hit)` tuple, which the one-line recipe in the task does not unpack; the script does.
- The worker process restarted once at about 00:45 UTC, after runs A–C were pushed. It killed the first attempt of control run D at step 0; D was started again from scratch. No result of A, B or C was affected.

## Extra: control run D — the same experiment at d=128 on this machine (not in the task)

Reason: the parent's d=128 reference differs from run A in index fraction (0.8 vs 0.5), budget (20 M vs 30 M), learning rate and container, so A against that reference does not isolate the effect of core size. Run D is run A with `d=128` and nothing else changed (name `w2_esc64_d128L2_ctrl`; core 395,776 parameters; index first 50%, gradients on the second 50%, seed 0, lr 2e-3, 29,999,104 tokens, m=64, prior on). Files: `results/exp04g_w2_esc64_d128L2_ctrl.json`, `results/exp05b_cpu_inference_w2_esc64_d128L2_ctrl.json`. Timings: **cloud CPU child container, 1 thread, idle machine, not target hardware** (same container as A and C).

| Model (m=64, same data, same budget, same machine) | Core params | Test bits/token | bits/byte | Top-1 exact | Needs tail (teacher-forced) | Exact greedy | Always tail | Head-only | Head-only seqs identical |
|---|---|---|---|---|---|---|---|---|---|
| D: d=128 | 0.40 M | 5.489 | 1.371 | 33.68% | 40.6% | 5,539 tok/s | 3,359 tok/s | 12,931 tok/s | 69% |
| A: d=256 | 1.58 M | 5.384 | 1.344 | 34.29% | 40.3% | 1,896 tok/s | 1,556 tok/s | 2,859 tok/s | 47% |
| A relative to D | 4.0× | −0.105 bit | | +0.61 point | same | 0.34× | 0.46× | 0.22× | |

Validation for D: 5.472 bits/token, top-1 34.11%. Tail evaluations per new token in free-running exact greedy: 0.450 (A: 0.448).

Reading:
- **On identical data, budget and machine, quadrupling the core buys 0.105 bit/token and 0.6 point of top-1, and costs 2.9× in exact-greedy speed and 4.5× in head-only speed.** At 30 M training tokens this is a poor trade. Both models are under-trained (curves still falling), and a larger core usually needs more data to show its advantage, so this says nothing about the trade at convergence.
- **Over the count-only baselines on the same index:** the d=128 core adds 0.41 bit over order 4 and 0.32 over order 5; the d=256 core 0.52 and 0.43. The index still supplies most of the quality; the 4× core adds a quarter to a third more on top of what the small core adds.
- **The speed advantage of the head shrinks with core size, measured on one machine:** head-only against always-tail is 3.85× at d=128 and 1.84× at d=256; exact against always-tail is 1.65× and 1.22×.
- **How often the tail is needed is independent of core size here** (40.6% vs 40.3% teacher-forced; 0.450 vs 0.448 free-running).
- **Calibration against the parent's container:** the parent's d=128 model (80% index, 20 M tokens) timed 5,089 exact / 3,100 always-tail / 11,308 head-only; D times 5,539 / 3,359 / 12,931 here. Different checkpoints, so this is only a rough indication that this container is on the order of 10% faster.
