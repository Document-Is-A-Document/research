### rho(K), both families (seed 0, final-layer state added to the input)

Fast lane alone 0.7324 bits/byte (strict 0.7531); heavy model 0.4591 (strict 0.4743); the gap that rho measures is 0.2732 (0.2788).

| K | S: staleness | S: bits/byte all / strict | S: rho all [95% CI] | S: rho strict [95% CI] | P: staleness | P: bits/byte all / strict | P: rho all [95% CI] | P: rho strict [95% CI] |
|---|---|---|---|---|---|---|---|---|
| 1 | 1-1 | 0.5225 / 0.5409 | 0.768 [0.760, 0.776] | 0.761 [0.754, 0.769] | 2-2 | 0.6331 / 0.6522 | 0.363 [0.358, 0.368] | 0.362 [0.357, 0.367] |
| 2 | 1-2 | 0.6088 / 0.6281 | 0.452 [0.447, 0.458] | 0.448 [0.443, 0.454] | 3-4 | 0.6944 / 0.7149 | 0.139 [0.135, 0.143] | 0.137 [0.133, 0.141] |
| 4 | 1-4 | 0.6732 / 0.6932 | 0.217 [0.212, 0.221] | 0.215 [0.210, 0.220] |  | not finished |  |  |
| 8 | 1-8 | 0.7089 / 0.7291 | 0.086 [0.082, 0.090] | 0.086 [0.082, 0.090] | 9-16 | 0.7293 / 0.7499 | 0.011 [0.008, 0.015] | 0.012 [0.008, 0.015] |
| 16 |  | not finished |  |  |  | not finished |  |  |
| 32 |  | not finished |  |  |  | not finished |  |  |

### The same runs: tokens with and without a heavy state, validation slice, use of the state

| run | tokens 2.. without a heavy state | rho on the tokens that have one | rho on the validation slice (bits/token) | top-1 (fast lane alone 51.1%) | train time, s (1 thread) |
|---|---|---|---|---|---|
| P1_s0 | 0.5% | 0.363 | 0.363 | 55.9% | 9133 |
| P2_s0 | 1.6% | 0.139 | 0.138 | 52.8% | 8773 |
| P8_s0 | 7.9% | 0.009 | 0.013 | 51.0% | 7423 |
| S1_s0 | 0.0% | 0.768 | 0.856 | 62.1% | 7432 |
| S2_s0 | 0.5% | 0.452 | 0.492 | 57.3% | 8768 |
| S4_s0 | 1.6% | 0.216 | 0.229 | 53.8% | 8767 |
| S8_s0 | 3.7% | 0.085 | 0.090 | 52.0% | 7419 |

### rho by staleness (identical tokens for the three models; bits per token of story tokens 2..)

Each cell: rho = (fast - lagged)/(fast - heavy) on the evaluation tokens predicted at that staleness in that run.

| run | 1 | 2 | 3 | 4 | 5-6 | 7-8 | 9-12 | 13-16 | 17-24 | 25-32 | 33-48 | 49-64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1_s0 |  | 0.363 |  |  |  |  |  |  |  |  |  |  |
| P2_s0 |  |  | 0.166 | 0.111 |  |  |  |  |  |  |  |  |
| P8_s0 |  |  |  |  |  |  | 0.015 | 0.003 |  |  |  |  |
| S1_s0 | 0.768 |  |  |  |  |  |  |  |  |  |  |  |
| S2_s0 | 0.690 | 0.215 |  |  |  |  |  |  |  |  |  |  |
| S4_s0 | 0.565 | 0.203 | 0.094 | 0.004 |  |  |  |  |  |  |  |  |
| S8_s0 | 0.411 | 0.150 | 0.094 | 0.050 | 0.015 | -0.027 |  |  |  |  |  |  |

### Where the heavy model's advantage sits (position of the token in its story)

| token index in story | tokens | fast lane alone, bits/token | heavy model, bits/token | difference |
|---|---|---|---|---|
| 1-1 | 1,888 | 0.695 | 0.924 | -0.229 |
| 2-3 | 3,776 | 0.608 | 0.734 | -0.125 |
| 4-7 | 7,552 | 1.241 | 1.260 | -0.018 |
| 8-15 | 15,104 | 2.341 | 2.016 | 0.326 |
| 16-31 | 30,208 | 2.750 | 1.888 | 0.862 |
| 32-63 | 60,399 | 2.983 | 2.110 | 0.872 |
| 64-127 | 118,430 | 3.200 | 1.873 | 1.328 |
| 128-255 | 106,857 | 3.363 | 1.888 | 1.476 |
| 256-99999 | 16,027 | 3.036 | 2.265 | 0.771 |

### Seed noise

Fast lane alone: fast_s0 (seed 0): 0.7324 all / 0.7531 strict; fast_s1 (seed 1): 0.7330 all / 0.7537 strict.

### Decoding speed, one CPU thread, cloud CPU child container, NOT target hardware

| session | model | bits/byte | fast lane alone on the clock: tok/s best / median of rounds | bytes/s best | tail evaluations per token | heavy passes | ms per heavy pass (1 CPU thread) | both lanes on this one CPU thread, tok/s |
|---|---|---|---|---|---|---|---|---|
| session1 | fast_s0 (none, K=1) | 0.7323 | 9,683 / 7,368 | 36,739 | 0.039 | 0 | - | 9,683 |
| session1 | fast_s1 (none, K=1) | 0.7330 | 7,245 / 6,463 | 27,266 | 0.045 | 0 | - | 7,245 |
| session1 | P8_s0 (P, K=8) | 0.7293 | 8,624 / 6,947 | 32,209 | 0.050 | 648 | 29.9 | 251 |
| session1 | S8_s0 (S, K=8) | 0.7089 | 7,608 / 6,347 | 28,568 | 0.056 | 700 | 29.6 | 234 |
| session1 | S1_s0 (S, K=1) | 0.5225 | 8,355 / 7,633 | 31,885 | 0.055 | 5749 | 12.6 | 69 |
| session1 | heavy model alone (PyTorch, own forward, key/value cache, full output layer) | | 43.1 | | | | | |

### Laptop throughput: ESTIMATE (modelled from the constants of M0; nothing here was measured on the laptop)

Fast lane rate used: 6,947 tok/s (median over the d=128 models of n1_decode_timing_session1.json (median of rounds; cloud CPU, 1 thread, exact greedy)).

Dense published models alone on the GPU, one token per pass [ESTIMATE]: 1M 6,110 tok/s, 3M 3,818 tok/s, 8M 1,957 tok/s, 28M 819 tok/s, 33M 634 tok/s.

Published models, measured clean bits/byte (this container) and estimated tok/s alone on the GPU: 28M: 0.4591 bits/byte, 819 tok/s; 8M: 0.5159 bits/byte, 1,957 tok/s; 3M: 0.6172 bits/byte, 3,818 tok/s; 1M: 0.7729 bits/byte, 6,110 tok/s.

Fast lane alone: 0.7324 bits/byte at 6,947 tok/s on one CPU thread (cloud CPU measurement); a dense model of equal bits/byte alone on the GPU: 5,406 tok/s [ESTIMATE, interpolated].

Heavy lane TinyStories-28M (alone on the GPU: 819 tok/s [ESTIMATE]). 'dense, equal quality' = tok/s [ESTIMATE] of a published-style dense model of the same measured bits/byte alone on the same GPU; ratio = two-lane tok/s / that.

| K | heavy pass, microseconds | P: tok/s (limited by) | P: bits/byte measured (rho) | P: dense, equal quality; ratio | S: tok/s | S: bits/byte measured (rho) | S: dense, equal quality; ratio |
|---|---|---|---|---|---|---|---|
| 1 | 645 | 1,550 (heavy lane (GPU)) | 0.6331 (0.363) | 4,007; 0.39x | 1,267 | 0.5225 (0.768) | 2,044; 0.62x |
| 2 | 645 | 3,099 (heavy lane (GPU)) | 0.6944 (0.139) | 4,820; 0.64x | 2,143 | 0.6088 (0.452) | 3,613; 0.59x |
| 4 | 645 | 6,198 (heavy lane (GPU)) | - | - | 3,276 | 0.6732 (0.217) | 4,522; 0.72x |
| 8 | 645 | 6,947 (fast lane (CPU)) | 0.7293 (0.011) | 5,356; 1.30x | 4,452 | 0.7089 (0.086) | 5,036; 0.88x |
| 16 | 645 | 6,947 (fast lane (CPU)) | - | - | 5,426 | - | - |
| 32 | 988 | 6,947 (fast lane (CPU)) | - | - | 5,720 | - | - |

