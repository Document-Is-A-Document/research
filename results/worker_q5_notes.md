# Worker q5 — speculative pipelined decoding of one stream on several cores

Branch `main-io9rgj-q5`. **Status: IN PROGRESS — L=1 measured; L=2 and d=256 are training, their sections say PENDING.**

Every timing in this file: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware.**
The container was restarted once (03:29 UTC) and came back on a *different host*: before, "Xeon @ 2.30 GHz, model 167, 2 MB L2 per core, 504 MB L3"; after, "Xeon @ 2.80 GHz, model 85, 1 MB L2 per core, 33 MB L3", shared and much noisier (the same single-thread pass varies by up to ±40% between rounds). **All timings in the tables are from the second host, each table from one session with the training job paused.** Numbers from the first host were development measurements with random weights; they are quoted once, as such.

Setup check: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"**. (The setup script rewrites `results/exp06_index_200000000.json` with this machine's build time; I restored the committed file.)

## What this is, and the honest statement

More tokens per second for ONE stream by spending the idle cores on guesses: while the main thread computes position t, other threads already compute positions t+1, t+2, … for the tokens the n-gram index proposes. A right guess is kept, a wrong one is thrown away. **The output is exactly the single-thread greedy output** (token for token, checked on every prompt in every round of every timing run, and in the tests against the fast engine, the reference engine and PyTorch). Speculation changes timing only. **The price is energy: every thread of a session spins or works all the time, so CPU-seconds per token go UP by (threads ÷ speed-up).** On the L=1 model, 4 threads gave 1.54–1.70× the tokens/s of one thread for 2.6× the CPU-seconds per token; 3 threads gave 1.45–1.62× for 1.9×.

Closest prior art, mentioned and not claimed: value prediction and speculative execution in processors (this is a 4-entry speculation window over tokens whose "branch predictor" is the n-gram index); speculative decoding with draft models (which verifies a draft in one batched pass; here the "draft" is a table lookup and the verification runs concurrently on other cores); lookahead / parallel decoding schemes. What is specific here is engineering: a lock-free hand-over of key/value rows between threads, per layer, cheap enough for a 20–50 µs step.

## Result in short (second host; L=1 so far)

| | L=1, d=128 (0.720 bits/byte) | L=2, d=128 | L=2, d=256 |
|---|---|---|---|
| first guess of the index = the model's exact greedy token | 60.0% | PENDING | PENDING |
| ... 2nd / 3rd / 4th guess | 15.7% / 6.7% / 4.7% | | |
| positions per cycle if a cycle cost one step: chain of 2 / 3 / 4 threads | 1.59 / 1.97 / 2.18 | | |
| 1 thread, fast engine (baseline), new tokens/s best (median) | 30,078 (26,169) | | |
| 2 threads: speed-up best / median / per-prompt minima | 1.28 / 1.23 / 1.38 | | |
| 3 threads | 1.58 / 1.45 / 1.62 | | |
| 4 threads | 1.54 / 1.55 / 1.70 | | |
| CPU-seconds per token, 2 / 3 / 4 threads, × baseline | 1.57 / 1.89 / 2.59 | | |
| outputs identical to the single-thread engine | all 200 prompts, every round | | |

(the rest of this file is being written; the complete tables are produced by `experiments/q5c_tables.py`)
