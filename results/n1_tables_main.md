### rho(K), both families (seed 0, final-layer state added to the input)

Fast lane alone 0.7324 bits/byte (strict 0.7531); heavy model 0.4591 (strict 0.4743); the gap that rho measures is 0.2732 (0.2788).

| K | S: staleness | S: bits/byte all / strict | S: rho all [95% CI] | S: rho strict [95% CI] | P: staleness | P: bits/byte all / strict | P: rho all [95% CI] | P: rho strict [95% CI] |
|---|---|---|---|---|---|---|---|---|
| 1 | 1-1 | 0.5225 / 0.5409 | 0.768 [0.760, 0.776] | 0.761 [0.754, 0.769] |  | not finished |  |  |
| 2 |  | not finished |  |  |  | not finished |  |  |
| 4 |  | not finished |  |  |  | not finished |  |  |
| 8 | 1-8 | 0.7089 / 0.7291 | 0.086 [0.082, 0.090] | 0.086 [0.082, 0.090] | 9-16 | 0.7293 / 0.7499 | 0.011 [0.008, 0.015] | 0.012 [0.008, 0.015] |
| 16 |  | not finished |  |  |  | not finished |  |  |
| 32 |  | not finished |  |  |  | not finished |  |  |

### The same runs: tokens with and without a heavy state, validation slice, use of the state

| run | tokens 2.. without a heavy state | rho on the tokens that have one | rho on the validation slice (bits/token) | top-1 (fast lane alone 51.1%) | train time, s (1 thread) |
|---|---|---|---|---|---|
| P8_s0 | 7.9% | 0.009 | 0.013 | 51.0% | 7423 |
| S1_s0 | 0.0% | 0.768 | 0.856 | 62.1% | 7432 |
| S8_s0 | 3.7% | 0.085 | 0.090 | 52.0% | 7419 |

### rho by staleness (identical tokens for the three models; bits per token of story tokens 2..)

Each cell: rho = (fast - lagged)/(fast - heavy) on the evaluation tokens predicted at that staleness in that run.

| run | 1 | 2 | 3 | 4 | 5-6 | 7-8 | 9-12 | 13-16 | 17-24 | 25-32 | 33-48 | 49-64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P8_s0 |  |  |  |  |  |  | 0.015 | 0.003 |  |  |  |  |
| S1_s0 | 0.768 |  |  |  |  |  |  |  |  |  |  |  |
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

