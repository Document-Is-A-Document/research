# MATHEMATICAL RESULTS

Every statement carries one label:

- **[PROVEN]** — follows by arithmetic/identity from stated premises.
- **[MEASURED]** — measured on the target laptop; source file named.
- **[ESTIMATE]** — engineering estimate, not measured.
- **[HYPOTHESIS]** — unverified.
- **[SPECULATIVE]** — possibility only.

## M0. Measured hardware constants [MEASURED]

Source: `benchmarks/hardware_calibration.py` → `results/hardware_calibration.json` (2026-12-21, i5-10300H, GTX 1650 Ti, torch 2.6.0+cu124, numpy 2.5.5).

| Symbol | Quantity | Value |
|---|---|---|
| P_gpu | GPU fp32 matmul rate (4096², sgemm) | 1.78 × 10¹² FLOP/s |
| P_gpu16 | GPU fp16 matmul rate | 0.41 × 10¹² FLOP/s (4.4× slower than fp32: no tensor cores) |
| B_gpu | GPU memory read bandwidth | 179 GB/s |
| τ_gpu | GPU call overhead, tiny op: async / with result read back | 36 µs / 83 µs |
| P_cpu | CPU fp32 large matmul, 4 cores | 3.15 × 10¹¹ FLOP/s |
| P_cpu,1 | CPU in-cache 1024×256 matvec (one stream) | 2.7 × 10¹⁰ FLOP/s (19 µs per call) |
| P_cpu,8 | same, 8 positions batched | 5.4 × 10¹⁰ FLOP/s |
| B_ram | DRAM read bandwidth, 8 threads | 23 GB/s (1 thread copy: 11 GB/s) |
| R_ram | DRAM random 8-byte reads from a 1 GiB table, 1 thread | 3.2 × 10⁷ /s (31 ns each) |
| B_ssd | SSD sequential read, unbuffered | 1.33 GB/s |
| I_1 | SSD random 4 KiB reads, queue depth 1 | 8.6 × 10³ /s (116 µs each) |
| I_q | SSD random 4 KiB reads, 8–32 threads | ≥ 4.9 × 10⁴ /s (lower bound: the Python harness, not the drive, saturates here) |

## M1. The two-resource throughput bound [PROVEN]

Let a system emit tokens of one stream at rate r. Let F be the mean floating-point operations per emitted token and W the mean bytes per emitted token that must be read from beyond the CPU cache (DRAM, VRAM or SSD). Then

  r ≤ min( P / F , B / W ).

Hardware only charges for F and W. All of Tracks A–H are ways of reducing F, W, or both.

## M2. A dense autoregressive model is memory-bound by construction [PROVEN]

A dense N-parameter model at b bits/weight, one token per pass: F = 2N, W = Nb/8. Its arithmetic intensity is F/W = 16/b FLOP per byte. The machine's balance points are P_gpu/B_gpu = 10 FLOP/byte and P_cpu/B_ram = 14 FLOP/byte. For b ≥ 2 the model's intensity (≤ 8) is below both balance points, so **single-stream dense decoding leaves compute idle and is limited by bandwidth**. This is why batch-over-positions methods (speculation, diffusion) gain speed on the same weights.

## M3. Largest dense model at 10,000 tok/s on this laptop [PROVEN from M0]

Per-token budgets at r = 10⁴ (100 µs): GPU 178 MFLOP and 17.9 MB; CPU one-stream 2.7 MFLOP, CPU batched 5.4–31 MFLOP, DRAM 2.3 MB, 3,200 random DRAM reads, 0.86 serial SSD reads, ≥ 4.9 parallel SSD page reads.

| Regime | Bound | Max dense parameters |
|---|---|---|
| GPU, one token per pass, 4-bit weights | W ≤ 17.9 MB | 36 M (and τ_gpu = 83 µs already consumes 83% of the 100 µs budget) |
| GPU, k→∞ tokens per pass (any speculation/parallel scheme) | F ≤ 178 MFLOP | 89 M |
| CPU, one stream, weights in cache | F ≤ 2.7 MFLOP | 1.35 M |
| CPU, positions batched | F ≤ 5.4–31 MFLOP | 2.7–15 M |

Consequences:

1. **[PROVEN]** No scheme in which every emitted token receives a full dense pass through more than ~9 × 10⁷ parameters can reach 10,000 tok/s on this machine, however the passes are batched. At realistic utilisation (30–50%) the limit is 3–4 × 10⁷.
2. **[PROVEN, conditional]** Exact acceleration (Track A) of a model larger than that cannot reach O1. The condition is that certifying a token of a dense network requires evaluating the network at that position (node H6: no cheaper certificate is known; this is a working assumption, not a theorem).
3. Therefore O1 with non-trivial intelligence requires changing the function being computed: F and W per token must be decoupled from total stored capacity (Tracks C, F, G).

Upper bounds on exact decoding speed of real models on this GPU (compute bound P_gpu/2N, 100% utilisation, unlimited tokens per pass): 135M params → 6,600 tok/s; 360M → 2,470; 1B → 890; 7B → 127 (and 7B does not fit in 4 GB above ~3 bits/weight).

## M4. Multi-terabyte models: dense evaluation is impossible, sparse access is forced [PROVEN from M0]

A model stored in S bytes on the SSD, evaluated densely, takes ≥ S/B_ssd per token: S = 2 TB → **1,504 s per token**. At rate r the system may read at most I/r pages per token:

| Rate | Pages/token (measured I_q ≥ 4.9×10⁴) | Bytes/token | Fraction of a 2 TB model |
|---|---|---|---|
| 10 tok/s | 4,900 | 20 MB | 1.0 × 10⁻⁵ |
| 100 tok/s | 490 | 2.0 MB | 1.0 × 10⁻⁶ |
| 10,000 tok/s | 4.9 | 20 kB | 1.0 × 10⁻⁸ |

A serially dependent chain of disk lookups is limited by I_1: 116 µs per hop, so at 10,000 tok/s there is time for **less than one** dependent SSD read per token; disk lookups must be issued in parallel and ahead of need.

**Conclusion [PROVEN]:** a multi-TB parameter set can only "operate efficiently" here if each token touches ≤ 10⁻⁵ of it. That excludes dense networks and coarse mixtures of experts and admits only address-then-read structures (hash tables, keyed memories, indexes, extremely fine-grained expert banks).

## M5. RAM-resident memory budget [PROVEN from M0]

R_ram/r = 3,200 random reads per token at 10,000 tok/s on one thread. A 20 GB table (e.g. 2 × 10¹⁰ one-byte parameters) can therefore be consulted ~10³ times per token at full rate. Capacity of such a memory is bounded by RAM, not by compute.

## M6. What a 10⁹-fold improvement can honestly mean [PROVEN arithmetic + caveat]

Take the baseline "dense evaluation of a 2 TB model on this laptop" = 1,504 s/token (M4). A system emitting at 10⁴ tok/s is 1.5 × 10⁷ times faster in wall-clock per token. Reaching 10⁹ on this metric needs either a ~130 TB dense baseline or ~660,000 tok/s. **The ratio is produced by the choice of baseline and is meaningful only if the fast system matches the baseline's output quality** — which is exactly the open scientific question (nodes C1, F3). No efficiency level is claimed in this project without a matched-quality measurement.

## M7. Lossless speculation law [PROVEN under stated model]

One verification pass over k drafted positions costs c(k) = c₀(1 + αk), where α is the marginal cost of an extra position relative to a one-token pass. If L of the k drafts are accepted, the pass yields L + 1 final tokens (the model's own token at the first mismatch is always gained). With draft cost c_d per pass:

  S = E[L + 1] / (1 + αk + c_d/c₀).

With independent per-token acceptance probability p: E[L] = p(1 − pᵏ)/(1 − p), so S → 1/(1 − p) as k → ∞ and α, c_d → 0. Lossless 10× needs p ≥ 0.9; 100× needs p ≥ 0.99. S can never exceed the compute bound of M3. α and E[L] are measured in EXP-03.

## M8. Parallel sampling identity [PROVEN]

Sampling a set S of positions independently from their marginals given context c differs from the true joint by exactly the conditional total correlation:

  KL( p(x_S | c) ‖ ∏_{i∈S} p(x_i | c) ) = Σ_i H(x_i | c) − H(x_S | c) = TC(x_S | c).

So positions can be committed in one parallel step without distribution error iff they are conditionally independent given what is already fixed; tokens with zero conditional entropy always qualify. Parallel generation is therefore limited by the dependency structure of the text, not by hardware. This is the same quantity that limits M7: both reward **low-surprisal tokens**.

## M9. Output-layer arithmetic [PROVEN]

A full softmax costs V·d multiply-adds: V = 50,257, d = 256 gives 12.9 M — nearly five times the entire one-stream CPU budget of M3 (2.7 MFLOP). **For any core small enough to meet O1 on the CPU, the vocabulary projection is the dominant cost and must be eliminated.** A shortlist of m candidates costs m·d (m = 64: 16 k, 785× less). The error is the probability mass outside the shortlist; greedy decoding is unchanged iff the argmax is inside it (node E3, measured in EXP-04).

## M10. Storage lower bound for large-model knowledge [ESTIMATE]

If knowledge is stored at about 2 bits per parameter (empirical law of Allen-Zhu & Li, not a theorem), a 10¹²-parameter model (2 TB at fp16) carries up to ~2 × 10¹² bits ≈ 250 GB. That exceeds this machine's RAM tenfold, so even an ideal compressor leaves the knowledge on SSD, and M4 applies.

## M11. Status of the grand-challenge targets after first-principles analysis

| Target | Verdict | Basis |
|---|---|---|
| 10⁴ tok/s by exact acceleration of a ≥ 10⁸-parameter dense model | **Impossible on this hardware** | M3 |
| 10⁴ tok/s from a dense model of ≤ ~10⁶ (CPU) / ≤ ~4×10⁷ (GPU) active parameters | Physically allowed | M3 |
| 10⁴ tok/s from small core + sparse memory (≤ 3×10³ RAM reads, ≤ 5 SSD pages per token) | Physically allowed; intelligence unknown | M3–M5 |
| Dense multi-TB model at interactive rates | **Impossible on this hardware** | M4 |
| Multi-TB sparse-access memory at interactive rates | Physically allowed up to ~5 pages/token at 10⁴ tok/s | M4 |
| 10⁹-fold efficiency | Arithmetically reachable only against a ≥ 100 TB dense baseline; scientifically empty without matched quality | M6 |

Results that depend on experiments are appended below as they are obtained.

## M12. Trained weights carry little redundancy beyond their marginal distribution [MEASURED, one model]

Source: `experiments/02_weight_redundancy.py` → `results/exp02_weight_redundancy_SmolLM2-135M-Instruct.json` (211 matrices, 134.5 M parameters, 497 s).

| Quantiser bits b | Order-0 entropy (bits/weight) | zstd-19 on symbols | Relative MSE | Gap to Gaussian R(D) |
|---|---|---|---|---|
| 2 | 1.86 | 1.95 | 0.157 | 0.51 |
| 3 | 2.58 | 2.65 | 0.060 | 0.52 |
| 4 | 3.26 | 3.30 | 0.023 | 0.48 |
| 6 | 4.74 | 4.79 | 0.004 | 0.58 |
| 8 | 6.45 | 6.53 | 0.001 | 1.28 |

- Entropy coding of quantised weights saves about 19% at 4 and 8 bits; a general-purpose context compressor finds nothing more. Lossless zstd on fp16 reaches 12.3 of 16 bits.
- Not low-rank: 88% of the rank is needed to keep 99% of the energy (61% for 90%). A rank-r factorisation of a square matrix only saves storage below 50% rank.
- Same-role matrices in adjacent layers are uncorrelated (|r| ≤ 0.017). The one structure found is a weakly shared residual-stream subspace: top-32 singular subspaces of adjacent layers overlap 0.18–0.29 against 0.056 for random subspaces.
- Excess kurtosis 2.4 (heavy tails), which is why the simple uniform quantiser sits ~0.5 bit above the Gaussian bound; that half bit is the most a better quantiser could recover on this evidence.

**Consequence [ESTIMATE]:** post-hoc compression of weights as numbers (Track B: entropy coding, seeds, low-rank, sharing) is worth roughly 1.2–1.3× on memory traffic for this model, not orders of magnitude. Large gains must come from changing what is computed, not from re-encoding the same weights. Limits: one 135 M model; the 360 M model and the PRNG-basis fit (node B2) were not run.
