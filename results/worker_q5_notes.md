# Worker q5 — speculative pipelined decoding of one stream on several cores

Branch `main-io9rgj-q5`. **Status: IN PROGRESS (this file is updated after every finished step; numbers marked TBD are not measured yet).**

Every timing in this file: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware.**
The container was restarted once (03:29 UTC) and came back on a *different host*: before, "Xeon @ 2.30 GHz, model 167, 2 MB L2 per core, 504 MB L3"; after, "Xeon @ 2.80 GHz, model 85, 1 MB L2 per core, 33 MB L3", shared and much noisier (the same single-thread pass varies by ±20–40% between rounds). **All timings reported below are from the second host, each table from one session.** Numbers from the first host were development measurements with random weights; they are quoted once, as such, in "What the first host showed".

Setup check: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"**. (The setup script rewrites `results/exp06_index_200000000.json` with this machine's build time; I restored the committed file.)

## What this is, in one paragraph

More tokens per second for ONE stream by spending the idle cores on guesses: while the main thread computes position t, other threads already compute positions t+1, t+2, … for the tokens the n-gram index (or a cheap predictor) proposes. When a guess was right its work is kept, otherwise it is thrown away. **The output is exactly the single-thread greedy output** (token for token, tested on every prompt of every timing run); speculation changes timing only. The price is energy: every thread of a session spins or works all the time, so CPU-seconds per token go UP by (threads ÷ speed-up). Closest prior art, mentioned and not claimed: value prediction and speculative execution in processors (the wavefront here is a 4-wide reorder window over tokens with a "branch predictor" that is the n-gram index); speculative decoding with draft models (Leviathan et al.; Chen et al.), which verifies a draft in one batched pass instead of in parallel threads; "lookahead"/parallel decoding schemes. What is specific here is only the engineering for a model whose step is 20–50 µs: lock-free hand-over of key/value rows per layer between threads.

(the rest of this file is being written)
