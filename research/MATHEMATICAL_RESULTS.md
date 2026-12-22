# MATHEMATICAL RESULTS

Every statement carries one label:

- **[PROVEN]** — follows by arithmetic/identity from stated premises.
- **[MEASURED]** — measured, source file named. M0 was measured on the target laptop. Everything from M12 on was measured in cloud CPU containers (stated in each section): counts, probabilities and bits are hardware-independent, timings are NOT target-hardware measurements.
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

## M13. Count-based n-gram tier: quality vs corpus size [MEASURED, hardware-independent]

Source: `experiments/04b_ngram_scaling.py` → `results/exp04b_ngram_scaling_gpt2.json` (interpolated Kneser–Ney, WikiText-103 raw, GPT-2 BPE, 117.9 M training tokens, test = 283 k tokens, 4.55 bytes/token). Implementation `implementations/ngram.py`, checked against a dictionary reference in `tests/test_ngram.py`. Run in the cloud session; these are counts and probabilities, not timings.

| Training tokens | order 2 | order 3 | order 4 | order 5 | order 6 | table bytes (order 5) |
|---|---|---|---|---|---|---|
| 1 M | 9.05 | 8.86 | 8.83 | 8.82 | 8.81 | 81 MB |
| 3 M | 8.52 | 8.23 | 8.20 | 8.17 | 8.17 | 222 MB |
| 10 M | 8.05 | 7.61 | 7.54 | 7.50 | 7.49 | 651 MB |
| 30 M | 7.76 | 7.14 | 7.00 | 6.93 | 6.92 | 1.7 GB |
| 117.9 M | 7.53 | 6.66 | 6.39 | 6.25 | not run (out of memory at 15 GB) | 5.5 GB |

(test bits/token; order-5 perplexity at full size = 76.3 per BPE token, 1.37 bits/byte.)

- **Scaling law:** at order 5 the loss falls by ≈1.24 bits/token per decade of corpus (8.82 → 6.25 over 2.07 decades), with no sign of saturation at 10⁸ tokens. Orders above 4 add < 0.15 bit at this size: only 29% of test 5-grams were seen in training.
- **Cost of that knowledge:** the uncompressed sorted-key index holds 46 bytes per training token. One query costs at most 2 lookups per order (≈10 random DRAM reads with hash tables), i.e. ~0.3% of the M5 budget of 3,200 reads/token at 10,000 tok/s.
- **Consequence [ESTIMATE]:** a count tier is nearly free in compute but poor in bits: 6.25 bits/token here, against 4.19 bits/token for the 135 M-parameter SmolLM2 on the same text with its own tokenizer (M14; different tokenizer, 4.26 bytes/token, so 0.98 vs 1.37 bits/byte). Extrapolating 1.24 bits/decade, matching that model (0.98 bits/byte ≈ 4.47 bits per GPT-2 token, 1.78 bits below the count tier) by counts alone would need ~1.4 more decades: about 3×10⁹ tokens of in-domain text and a ~150 GB index at 46 bytes/token, if the slope held (it usually flattens, so this is a lower estimate). This is the honest size of the "memory instead of computation" trade for raw counts: physically allowed by M4/M5, but ~500× more bytes than the 270 MB (fp16) dense model it would replace, and only in-domain.

## M14. n-gram successor lists as a softmax shortlist: measured recall [MEASURED, hardware-independent]

Source: `experiments/04c_shortlist.py` → `results/exp04c_shortlist_*.json`. Index: order-4 successor lists over WikiText-103 train (SmolLM2 tokenizer, 125.7 M tokens; longest matching context first, then shorter contexts, then frequent unigrams). Scored on 49,996 test positions against the full 49,152-way output of the pretrained models.

| Shortlist size m | argmax inside (135M) | argmax inside (360M) | true token inside | model probability mass inside (135M) | frequency-only list, argmax inside |
|---|---|---|---|---|---|
| 1 | 37.7% | 37.7% | 34.5% | 25.4% | 4.2% |
| 16 | 77.6% | 76.8% | 69.4% | 57.6% | 23.1% |
| 64 | 86.6% | 85.7% | 79.9% | 68.3% | 47.9% |
| 256 | 92.1% | 91.6% | 87.1% | 77.3% | 55.1% |
| 1024 | 95.7% | 95.4% | 92.6% | 85.0% | 66.3% |

Recall of the 135M model's argmax at m = 64 against index size: 76.5% (1 M tokens), 81.9% (10 M), 83.7% (30 M), 86.6% (126 M): about +4.8 points per decade.

- **Verdict on node E3 as stated:** refuted for a pretrained general model. Restricting the softmax to 64 n-gram successors changes 13% of greedy decisions; even 1,024 candidates change 4%. The M9 saving (785× fewer output multiply-adds at m = 64) is therefore not available losslessly from counts alone.
- The list is far better than a frequency list (86.6% vs 47.9% at m = 64), so context-keyed candidates carry real information; the gap that remains is the neural model disagreeing with corpus statistics (the models are general chat models, not WikiText-specialised). The in-domain case, a core trained on the same corpus, is measured in EXP-04e.
- **Gating (node H4):** where the n-gram tier is confident (longest context ≥ 3 tokens, top successor share ≥ 0.8; 18.9% of positions) its first candidate equals the 135M model's argmax only 59% of the time, although it is right about the actual next token 75% of the time versus 63% for the model at those positions. Skipping the core on "confident" count predictions is not lossless at any threshold tested; it is a different (domain-adapted) predictor, not a shortcut to the same one.

**M12 replication on SmolLM2-360M [MEASURED]** (`results/exp02_weight_redundancy_SmolLM2-360M-Instruct.json`, 225 matrices, 361.8 M parameters): 4-bit entropy 3.34 bits (saves 16.5%), 8-bit entropy 6.45, lossless fp16 zstd 12.28 of 16 bits, 88% of rank for 99% of energy, adjacent-layer correlation |r| ≤ 0.017, excess kurtosis 3.7. Same picture as the 135M model: M12 now rests on two models of one family.

## M15. Lossless speculation with free suffix-match drafts: measured acceptance and its scaling [MEASURED]

Sources: `experiments/03a_generate.py` (greedy outputs), `experiments/03b_replay.py` → `results/exp03b_replay_SmolLM2-135M-Instruct.json` (offline replay; token and pass counts, hardware-independent), `experiments/03c_speculative_loop.py` → `results/exp03c_loop_SmolLM2-135M-Instruct.json` (the real loop; timings are **cloud CPU, not target hardware**). Model SmolLM2-135M-Instruct, fp32, greedy, ≤128 new tokens, Dolly-15k prompts, seed 0. Test: 300 prompts, 29,757 generated tokens. Store: 7,712 disjoint prompts (288 prompts longer than ~215 tokens were not generated) = 931 k tokens of the model's own answers, or 588 k tokens of the human answers to the same prompts. `implementations/suffix_store.py`, 11 unit tests.

Tokens emitted per weight pass (= lossless speed ratio if verifying extra positions were free, α = 0), draft length k = 16:

| Draft source | tokens/pass | mean accepted L |
|---|---|---|
| none (plain greedy) | 1.00 | 0 |
| human answers (588 k tokens) | 1.23 | 0.23 |
| prompt + generated context (prompt lookup) | 1.45 | 0.45 |
| model's own answers (931 k tokens) | 1.48 | 0.48 |
| own answers + context | **2.06** (95% CI 1.96–2.15 over prompts) | 1.07 |
| own + human + context | 2.05 | 1.06 |

- **Self-generated beats human text [MEASURED]:** accepted length 0.48 vs 0.24, and the slope with store size is twice as steep (+0.13 vs +0.065 accepted tokens per decade of store tokens). Adding the human store on top of the self store adds nothing.
- **Scaling law [MEASURED over 3.6 k – 931 k tokens, 2.4 decades]:** for own answers + context, tokens/pass = 1.05 + 0.161·log₁₀(store tokens). A power-law fit to the self-store accepted length gives L ∝ N^0.22. Extrapolations (not measurements): a 10× lossless ratio needs L ≈ 9; the logarithmic law never gets there (49 more decades), the power law needs ~5×10¹¹ self-generated tokens, about 70 years of this model generating at 250 tok/s. **Self-distilled draft stores do not open a route to 10× on open-ended chat answers.** This agrees with the logarithmic growth reported for human-corpus stores (REST, SSSD; see PRIOR_ART.md).
- **By task:** information extraction 3.70, closed QA 3.24, summarisation 2.43 (answers copy from the prompt); open QA 1.69, creative writing 1.73.
- **Decision fraction (node H1):** with the best store the model still has to be consulted on 48.6% of tokens, and 63% of passes accept nothing. Generated text of this model is not "decision-sparse" with respect to suffix memory at this store size.
- **Unverified emission (nodes D3, E1):** emitting the stored successor without a model pass is not exact at any threshold with useful coverage: match order ≥ 16 and unanimous successors covers 4.5% of tokens at 97.1% precision; order ≥ 12 with ≥ 8 unanimous matches was 116/116 correct but covers 0.39% of tokens.
- **The real loop is exact [MEASURED]:** on 100 test prompts (9,607 tokens) the speculative loop reproduced the plain greedy output token for token for every prompt (0 of 100 differ), with 2.064 tokens/pass, equal to the replay.
- **Wall-clock, cloud CPU only (4 threads, Xeon 2.1 GHz; not the laptop):** plain greedy 28.3 tok/s; own answers + context, k = 16: 28.7 tok/s (1.02×); context only: 34.6 tok/s (1.22×). The marginal cost of a verified position was α ≈ 0.04–0.14 of a one-token pass, so on a CPU long drafts cost as much as they save; with the measured counts the best policy at α = 0.1 is k = 2 (1.42× predicted), at α = 0.05 k = 4 (1.58×). This is M2 in practice: a CPU is compute-bound, so extra positions are not free. The GPU value of α on the GTX 1650 Ti is still unmeasured (laptop task).
- **Level earned:** none claimed. The measured token-count ratio (2.06) is an upper bound on the lossless speed-up; the only wall-clock number so far is 1.0–1.2× on a cloud CPU.

## M16. Tiny core ± hashed n-gram memory, and a 10,000 tok/s CPU data point [MEASURED, small scale]

Sources: `experiments/04e_core_memory.py` → `results/exp04e_*.json`; `experiments/05_cpu_inference.py` → `results/exp05_cpu_inference_d128L2_min18.json`. WikiText-103, 8,192-token byte-level BPE (4.00 bytes/token), pre-norm transformer d = 128, context 128, tied embeddings, **20 M training tokens each (15% of one epoch), trained on a cloud CPU**. Memory = 4 tables (n = 2…5) of 2¹⁸ rows × 128 floats, addressed by a hash of the last n tokens. Same seed, same optimiser, same token budget for every row. One seed each: differences below ~0.03 bit are not resolved.

| Model | Core params | Memory params | Core FLOP/token | Test bits/token | bits/byte | After interpolation with the count tier (2nd half of test) |
|---|---|---|---|---|---|---|
| Count tier alone (Kneser–Ney 5-gram, 135 M tokens) | 0 | 6 GB index | ~10 reads | 5.53 | 1.38 | 5.75 on that half |
| Dense, 2 layers | 0.40 M | 0 | 0.79 M | 6.46 | 1.61 | 5.49 |
| Dense, 4 layers | 0.79 M | 0 | 1.57 M | 6.39 | 1.60 | 5.46 |
| 2 layers + input memory | 0.40 M | 134 M | 0.79 M | 6.22 | 1.55 | 5.48 |
| 2 layers + output memory | 0.40 M | 134 M | 0.79 M | 6.15 | 1.54 | 5.45 |
| 2 layers + input and output memory | 0.40 M | 268 M | 0.79 M | 6.20 | 1.55 | not computed (out of memory) |

- **Node C1 passes its falsifier at this scale:** at equal core FLOPs and equal training tokens, hashed memory lowers the loss by 0.24 (input) to 0.31 (output) bits/token; doubling the core's depth and FLOPs buys 0.07. Using both memories is not additive.
- **But the count tier absorbs the gain (node G3):** once each model is interpolated with the count tier (weight chosen on the first half of the test set, reported on the second half), all four land within 0.04 bit of each other (5.45–5.49). At this scale the hashed tables learn what counts already know. The count tier alone (5.53–5.75) beats every neural model here, and the mixture beats the count tier by only 0.26–0.30 bit.
- **These models are weak and under-trained.** 1.54–1.61 bits/byte against 0.98 for SmolLM2-135M (M14). Nothing here says how the comparison goes for well-trained cores; that needs the GPU (NEXT_ACTIONS section 3).
- **Shortlist recall in-domain (node E3):** for these cores the order-4 successor shortlist contains the model's argmax 91.8–94.5% of the time at m = 64 and 97.0–98.0% at m = 256 (vocabulary 8,192), higher than for the pretrained models of M14.

**Measured single-thread CPU decoding (EXP-05; cloud Xeon 2.1 GHz, one thread, a training job on the other cores; NOT the laptop).** Model: 2 layers + input memory (6.22 bits/token). Greedy, KV cache, 112 new tokens after a 16-token prompt, 200 prompts, numba engine checked against PyTorch.

| Output layer | new tokens/s | Next-token top-1 accuracy (teacher-forced, 20,092 positions) | Same choice as full softmax |
|---|---|---|---|
| Full softmax over 8,192 | 3,688 | 29.5% | 100% |
| Shortlist, m = 16 | 13,124 | 30.4% | 84.7% |
| Shortlist, m = 64 | 12,670 | 29.9% | 93.5% |
| Shortlist, m = 256 | 10,146 | 29.7% | 97.4% |
| Shortlist, m = 1,024 | 5,890 | 29.6% | 99.0% |

- **First measured crossing of 10,000 tok/s in this project:** one CPU thread, 12,670 tok/s at m = 64, 3.4× the full-softmax speed of the same model on the same machine, as M9 predicted (replacing the 8,192 × 128 output product removed 71% of the per-token time). The shortlist index is 1.3 GB in RAM and costs 3 binary searches per token.
- **Quality caveats, all of them:** the outputs are not the same as with the full softmax (6.5% of teacher-forced choices differ at m = 64; free-running sequences diverge after 28 tokens on average). Top-1 accuracy is not lower (29.9% vs 29.5%; the +0.4 point is about 2 standard errors), but that is partly because the count tier is the better predictor here: its own first candidate is right 34.4% of the time. Top-1 accuracy is also not a full quality measure. The model is a 0.4 M-parameter core at 1.55 bits/byte; this is a speed point for a weak model, not a fast strong model.
- **Level:** 3.4× tokens/s at equal top-1 accuracy on this model = Level 1 on the metric "single-stream CPU tokens/s of a tiny in-domain LM", provisional until re-timed on the laptop. It says nothing about models of useful quality.

## M17. A two-level output layer whose head is the n-gram successor shortlist [MEASURED, small scale]

Sources: `implementations/escape_lm.py`, `experiments/04g_escape_softmax.py` → `results/exp04g_*.json`; `experiments/05b_cpu_inference_escape.py` → `results/exp05b_*.json`; count baseline `results/exp04g_count_baseline.json`. Engine `implementations/tiny_infer.py::generate_escape`, checked against PyTorch in `tests/test_tiny_infer.py`.

**Definition.** For context c let S(c) be the m successor candidates from the count index (order-4 successor lists, longest context first, as in M14). With hidden state h and tied embeddings E:

  P(w | c) = softmax over S(c) ∪ {ESC} of [ E_w·h + a·log share(w | c) + b_order(w) ]   for w ∈ S(c),
  P(w | c) = P(ESC | c) · softmax over V \ S(c) of [ E_w·h ]                         for w ∉ S(c).

This is a proper distribution over the vocabulary (an adaptive softmax whose head cluster depends on the context), so its bits/token are directly comparable with a full softmax. a and the four b are 5 learned scalars. **Exact greedy decoding [PROVEN]:** every tail token has probability ≤ P(ESC), so if the best candidate's probability is ≥ P(ESC) it is the argmax and the V·d tail product is not needed. The head costs (m+1)·d multiply-adds (8,320 at m = 64, d = 128) against 1,048,576 for the full product.

**Training-set leak, found and fixed.** If the index contains the positions the network is trained on, each training position's count features include its own target; training loss fell to 3.0 bits while held-out stayed at 6.6. All results below use an index built from the first 80% of the corpus (107.8 M tokens) and gradient training only on the remaining 20% (26.9 M tokens).

**Results** (same 0.4 M-parameter core, d = 128, 2 layers, 20 M training tokens, one seed; WikiText-103 test, 321 k tokens; timings on one cloud CPU thread, NOT the laptop):

| Model | Test bits/token | bits/byte | Top-1 accuracy | Decoding, new tokens/s |
|---|---|---|---|---|
| Full softmax, same core (M16) | 6.46 | 1.61 | 29.5% (measured on the input-memory variant) | 3,688 (input-memory variant) |
| Count tier only, order 4, same 80% index | 5.72 | 1.43 | — | not timed |
| Count tier only, order 5, same 80% index | 5.61 | 1.40 | — | not timed |
| Full softmax core interpolated with a 5-gram tier on the whole corpus (M16) | 5.49 (second half of test) | 1.37 | — | — |
| Two-level head, m = 64, no count prior | 5.99 | 1.49 | 26.3% | 4,744 exact; 10,663 head-only |
| **Two-level head, m = 64, with count prior** | **5.48** | **1.37** | **34.2%** | **5,089 exact; 11,308 head-only** |

- **Against the same core with a full softmax:** 0.98 bit/token better, +4.7 points of top-1 accuracy, and 1.38× (exact greedy) to 3.07× (head-only) faster on the same machine and engine. Better and faster at once, because the index supplies information and removes the largest matrix product.
- **Against the count tier alone on the same index:** 0.25 bit better than order 4, 0.13 better than order 5. So most of the gain over the plain network is the index; the 0.4 M-parameter core contributes the last 0.13–0.25 bit. **Correction (worker w1):** the 5.48 here is over the whole test set while M16's mixture figure (5.49) is over its second half, which is harder (by 0.28 bit for this model family); on identical positions the two-level model is somewhat WORSE than the mixture (measured at 60 M tokens in M18(b): 0.03–0.13 bit behind). The earlier sentence "one model reaches what the mixture reaches" was too generous.
- **Without the count prior** the structure alone is worth 0.47 bit over the full softmax (the model learns which tokens are plausible from set membership), but top-1 accuracy drops to 26.3%: the prior is what ranks the candidates.
- **Exact decoding cost:** the escape test fires on 42% of free-running generated tokens (37.9% of teacher-forced test positions; m = 64, with prior), so exact greedy saves 58% of the tail products: 5,089 vs 3,100 tok/s for the same model computing the tail every time (1.64×), identical outputs on 200 prompts. Head-only decoding (never computing the tail) reaches 11,308 tok/s; its teacher-forced top-1 accuracy is 34.23% vs 34.25% exact, and 73% of free-running 112-token continuations are identical to exact greedy.
- **Memory cost:** the index is 1.8 GB of RAM (successor lists with shares for 107.8 M tokens) and 3 binary searches per token.
- **What this is not:** a strong model. 1.37 bits/byte is far from SmolLM2-135M's 0.98 on the same text, the core is tiny and trained for 20 M tokens on a CPU, one seed, one corpus. Whether the two-level head keeps its advantage as the core grows is the open question (NEXT_ACTIONS section 2).
- **Level:** Level 1 on "single-stream CPU tokens/s of a tiny in-domain LM at equal or better quality" (3.07× head-only with better loss and accuracy than the full-softmax baseline; 1.38× exact), provisional until timed on the laptop.

**Variants** (same core, same split, 20 M tokens, one seed; timings on one cloud CPU thread with the machine otherwise idle, NOT the laptop):

| Variant | Test bits/token | Top-1 | True token in head | Exact greedy needs tail (test positions) | tok/s exact | tok/s head-only |
|---|---|---|---|---|---|---|
| m = 64, prior (main result) | 5.477 | 34.2% | 76.5% | 37.9% | 5,089 | 11,308 |
| m = 256, prior | 5.421 | 34.3% | 86.4% | 25.3% | 4,102 | 6,324 |
| m = 64, prior, + hashed input memory (4 × 2¹⁸ rows) | 5.605 | 33.4% | 76.5% | 37.5% | 7,163 | 11,819 |
| m = 64, no prior | 5.987 | 26.3% | 76.5% | 47.6% | 4,744 | 10,663 |

- A larger head (m = 256) buys 0.06 bit and fewer tail evaluations, but its head costs 4× more and the candidate loop is slower: fewer tokens/s than m = 64 in both modes.
- Hashed input memory on top of the index makes the model worse (5.605 vs 5.477; training loss was lower, 5.33 vs 5.56 at 16 M tokens): with only 27 M gradient tokens the tables overfit, and the index already supplies what they would learn (consistent with M16).
- Further variants (m = 16, core sizes L = 0, 1, 4, d = 64) and the worker runs (longer training, d = 256, index-size scaling, context cache) are in the next section when finished.

## M18. What the two-level shortlist model does and does not scale to [MEASURED by parallel worker sessions]

Eight worker sessions, each in its own cloud container (4 vCPU, no GPU), ran the experiments below on 2026-12-21/22; their notes with exact commands are `results/worker_w*_notes.md`. Every timing is a cloud CPU container, NOT the laptop, and containers differ by up to ±20%, so only same-container ratios are compared. Prior art: the head is Bengio et al.'s short list (PRIOR_ART.md 10b); nothing here is claimed as a new idea.

**(a) Run-to-run noise (w4).** Seeds 0, 1 and 2 of the main configuration: 5.477, 5.482 and 5.483 bits/token (standard deviation 0.0036). With m = 128 instead of 64: 5.434 (−0.043), coverage of the true token 81.8% instead of 76.5%: five more points of coverage buy only 0.04 bit, so coverage is not what limits the model. Differences ≥ 0.03 bit are real at this scale.

**(b) Longer training, d = 128 (w1), 60 M tokens.** Index on the first 50% of the corpus, gradient on the second 50%.

| Model | Test bits/token | Top-1 | tok/s, 1 thread |
|---|---|---|---|
| Full softmax (gradient on the whole corpus) | 5.898 | 30.9% | 4,497 |
| Count tier on the 50% index, order 4 / 5 | 5.901 / 5.814 | — | — |
| Full softmax interpolated with the order-4 / order-5 count tier of the same 50% index (weight from the first half of test) | 5.331 / 5.268 | — | needs the full softmax |
| Two-level head, m = 64 (index on the first 50%) | 5.334 | 34.6% | 6,509 exact; 12,808 head-only |
| Two-level head, m = 64, index on the first 80%, gradient on the last 20% (27 M tokens, seen about twice) | 5.258 | 35.4% | 7,620 exact; 15,327 head-only |

On identical positions (second half of the test set, mixture weight fitted on the first half): two-level 5.474 (50% index) and 5.429 (80% index); full softmax + order-4 / order-5 count tier of the same index 5.442 / 5.387 (50%) and 5.374 / 5.300 (80%); full softmax + order-5 tier of the whole corpus 5.273; full softmax alone 5.976.

- Against the bare full softmax the two-level head is 0.56–0.64 bit better at 60 M tokens (0.98 at 20 M): the gap shrank because the plain network improved faster, and is still large. Its core now adds 0.35–0.57 bit over the count tier on the same index (0.13–0.25 at 20 M).
- **Against a simple mixture of the full-softmax model with a count tier on the same data it is slightly worse: 0.03–0.06 bit behind the order-4 mixture, 0.09–0.13 behind the order-5 mixture, 0.16–0.20 behind the whole-corpus order-5 mixture.** The honest claim is "roughly mixture quality at 1.5–1.7× the exact decoding speed (2.9–3.4× head-only) and +3.7 to +4.5 points of top-1 accuracy", not "better than both".
- The 80/20 split does not overfit at 60 M tokens (training loss stays above validation loss) and beats the 50/50 split by 0.08 bit: a larger index is worth more than more distinct gradient data here.
- Timing caveat (w1): the same arithmetic measured 3,605 and 4,271 tok/s 100 minutes apart in one container; only within-run ratios are stable (exact vs always-tail 1.78–1.81×, head-only 3.55–3.59×).

**(c) Larger core, d = 256, 2 layers, 1.58 M core parameters, 30 M tokens (w2, w3).** Same seed, learning rate and budget for both.

| Model | Test bits/token | Top-1 | tok/s, 1 thread |
|---|---|---|---|
| Full softmax, gradient on whole corpus / on second half only | 5.682 / 5.688 | 32.2% | 1,292 |
| Full softmax interpolated with a 5-gram tier on the whole corpus (second half of test) | 5.175 | — | — |
| Count tier on the 50% index, order 4 / 5 | 5.901 / 5.814 | — | — |
| Two-level head, m = 64 / m = 256 (index 50%) | 5.384 / 5.368 | 34.3% | 1,896 / 2,399 exact; 2,859 / 2,711 head-only |

- Restricting gradient data to half the corpus costs the baseline nothing measurable (0.006 bit), so the comparison is clean.
- The core's contribution over counts grows with the core: 0.43–0.52 bit over the count tier here, against 0.13–0.25 at d = 128.
- Same-container control (w2): d = 128 with the identical split, learning rate and 30 M tokens scores 5.489 bits/token, so quadrupling the core buys 0.105 bit and +0.6 point of top-1 and costs 2.9× in exact and 4.5× in head-only decoding speed. Tail frequency does not depend on core size (40.6% vs 40.3%), only on m.
- **The speed advantage shrinks as the core grows.** Core cost grows as d², the output product as d: at d = 256 the shortlist is worth 2.2× at most (1,292 → 2,870 tok/s on an existing model) and the two-level model 1.2–1.9× over computing its own tail every time. No output-layer change reaches 10,000 tok/s at this width on one CPU thread.

**(d) Index-size scaling (w4).** d = 128, L = 2, m = 64, 20 M gradient tokens from the last 20% of the corpus; only the index changes, from 3.4 M to 107.8 M tokens (1.5 decades).

| Index tokens | Two-level bits/token | Count tier order 4 | Order 5 | True token in head |
|---|---|---|---|---|
| 3.4 M | 6.151 | 7.165 | 7.150 | 66.5% |
| 13.5 M | 5.921 | 6.537 | 6.508 | 70.6% |
| 53.9 M | 5.641 | 5.994 | 5.925 | 74.5% |
| 107.8 M | 5.477 | 5.723 | 5.606 | 76.5% |

Slopes per decade of index: two-level −0.44 (rms residual 0.015), count tier −0.95 (order 4) and −1.01 (order 5). **The two-level model gains half as much per decade as raw counts**: the core supplies what a small index lacks, so the two curves converge (naive extrapolation: they meet near 3×10⁸ tokens). Reaching 3.9 bits/token (the level of SmolLM2-135M on this text, M14) by index growth alone would take 3.6 more decades, about 4×10¹¹ tokens of in-domain text [EXTRAPOLATION, not a measurement; slopes usually flatten]. **A bigger index does not turn the tiny model into a strong one.**

**(e) Core-size ablation (parent session), same index, 20 M tokens, m = 64.**

| Core | Core params | Test bits/token | Top-1 | head-only tok/s (reference engine) |
|---|---|---|---|---|
| none (embeddings only, L = 0) | 256 | 6.056 | 31.5% | 169,195 |
| d = 64, 1 layer | 49,856 | 5.603 | 33.6% | 58,654 |
| d = 128, 1 layer | 198,016 | 5.508 | 34.1% | 34,214 |
| d = 128, 2 layers | 395,776 | 5.477 | 34.2% | 11,308 (timed with another job running) |
| d = 128, 4 layers | 791,296 | 5.485 | 34.3% | 4,448 |
| Count index alone, greedy from counts | 0 | 5.72 (order-4 tier) | 31.5% | ~2.8 M (lookup path only) |

One layer of width 64 already takes most of what the network adds (0.45 of the 0.58 bit between no core and two layers); more depth adds nothing at this training budget. Other variants: m = 16 gives 5.594 bits; a Kneser–Ney smoothed prior feature instead of the raw share (`prior=2`) gives 5.440 (−0.037, small but above noise).

**(f) Count-model tail: exact decoding with no vocabulary product at all (w9).** Replacing the neural tail by a Kneser–Ney bigram renormalised outside the list costs 0.216 bit at m = 64 (5.692 vs 5.477; the loss is entirely on the 23.5% of positions whose token is in the tail, 12.7 vs 11.8 bits each) and 0.16 bit at m = 256 (5.580). Exact greedy decoding then runs at head-only speed: 12,081 tok/s against 5,910 for the neural tail in the same session (2.0×), and training is 1.7× faster. A unigram tail costs 0.62 bit. Fixing the list mass to the count model's mass instead of learning the escape (Bengio's original form) costs 0.30 bit at equal tail (5.989 vs 5.692; an earlier version of this line said 0.51, which also swapped the tail). That arm is also mis-specified as a test of Bengio's form: it takes the list's mass from a bigram while the list comes from 3-token contexts.

**(g) Context cache in the head (w6).** Up to 16 of the 64 slots filled with tokens that followed the current token or 2-gram earlier in the 128-token window, plus five cache features with learned scalar weights (9 new scalars in all): 5.321 bits/token (−0.156 vs 5.477). Adding a recent-token source: 5.304 (seed 0) and 5.306 (seed 1), against 5.477 and 5.482 for the baseline on the same seeds, i.e. −0.173 and −0.177, far above the seed spread (0.002–0.006). Candidates alone and features alone are each worth about 0.074 bit and add up. A model-free check bounds what a window cache can add to coverage: the index list misses the true token on 23.6% of positions and on only 5.0% is that token present earlier in the window. No decoding path or timing exists yet for the cache head.

**(h) Faster exact engine (w8).** `implementations/tiny_infer_fast.py`: no allocation per token, column-form products, polynomial erf/exp, bucket-directory lookups, and an int8-screened full-vocabulary product with a proven error bound (the selected token is bit-identical to the float32 product's). Same tokens as the reference engine in all 537,600 benchmark tokens and 50 new tests. With random weights of the right shapes: d = 128, 2 layers head-only 69 → 39 µs/token (26,000 tok/s); d = 128, 1 layer 30 → 16 µs (62,000 tok/s); d = 64, 1 layer 14 → 6.2 µs (161,000 tok/s); full softmax at d = 128 273 → 125 µs (2.2×). Timings of the trained models with this engine: `results/exp05e_fast_engine_real_models.json`.

**(i) Comparison against published dense models on TinyStories (w7). WARNING (M20): the evaluation set used here was contaminated (32% of its stories occur verbatim in the train file and hence in the index) and the speed factor is the published models' vocabulary; every number in this subsection is superseded and the claims are UNVERIFIED until the clean re-run (worker p0).** Same evaluation bytes for every model (1,891 validation stories, 1.5 MB); bytes/s because tokenizers differ; the published models were re-implemented in the same compiled engine and verified against PyTorch.

| Model | Core / total params | Index | bits/byte | bytes/s, same engine | multiply-adds per byte |
|---|---|---|---|---|---|
| Count tier order 5 (200 M tokens) | 0 | 2.65 GB | 0.815 | — | — |
| TinyStories-1M (published) | 0.40 M / 3.75 M | — | 0.783 | 4,730–4,866 | 865 k |
| TinyStories-3M (published) | 1.58 M / 8.28 M | — | 0.627 | 2,588–2,590 | 1,918 k |
| TinyStories-8M / -28M / -33M (published) | 6.3 M / 25 M / 28 M | — | 0.524 / 0.461 / 0.467 | 715 / 242 / 183 | 4.6 M / 12.2 M / 16.0 M |
| Same core as ours, full softmax, 20 M tokens | 0.40 M / 1.46 M | — | 0.831 | 16,936 | 341 k |
| **Two-level, d = 128, 2 layers, 20 M tokens** | 0.40 M / 1.46 M | 0.81 GB | **0.735** | 36,799–40,335 exact | 118 k |
| Two-level, same, 40 M tokens | 0.40 M / 1.46 M | 0.81 GB | 0.701 | 48,201 exact | 119 k |
| Two-level, d = 256, 2 layers, 20 M tokens | 1.58 M / 3.71 M | 0.81 GB | 0.709 | 9,289–10,497 exact | 421 k |

- **The two-level tiny model, trained for under an hour on a CPU, is better than the published 1M model (0.735 vs 0.783 bits/byte; 0.701 with 40 M tokens) while decoding 7.6–8.5× faster in the same engine (9.9–10.2× for the 40 M-token model, one timing run) and using 7.3× fewer multiply-adds per generated byte.** It does not reach the 3M model (0.627).
- On this corpus the head covers the true token 93% of the time and exact greedy needs the tail on only 5–9% of tokens, so exact decoding is within 3–19% of head-only speed.
- **Caveats that bound the claim:** (1) most of the factor is the published models' 50,257-token output layer (89% of the 1M model's arithmetic); a 1M-style core with an 8,192-token output would be about 1.8× ours analytically, not 7.3×, and its quality is unknown. On an equal vocabulary the measured comparison is against our own same-core full-softmax model: 2.2–2.4× faster and 0.096 bits/byte better, with that baseline under-trained. (2) The model carries a 0.81 GB index, 54× the 1M model's weights. (3) Context is 128 tokens against the whole story. (4) One seed; no equal-quality pair, ours sits between the 1M and 3M models. (5) Doubling the training budget beat quadrupling the core.
- **Level:** Level 1 (≥ 2×) on "decoding speed at equal or better bits/byte than the nearest published dense model on TinyStories": 7.3× in multiply-adds per byte, 7.6–10× measured in the same engine on a cloud CPU. The 10× of Level 2 is touched by one timing run of one configuration and is not claimed.

**Summary of M17–M18.** A count index read through a short-list output layer makes a sub-million-parameter core much better than the same core with a plain softmax and several times faster (in quality it is about level with, or slightly behind, simply mixing that plain model with a count tier; the gain over the mixture is speed), and on an easy corpus that is enough to beat a published 1M-parameter model at 7–10× its speed. The advantage belongs to tiny cores on in-domain text: it shrinks as the core grows (output cost ∝ d, core cost ∝ d²), index growth is worth only 0.44 bit per decade, and the quality reached (1.33–1.37 bits/byte on WikiText-103; between the 1M and 3M models on TinyStories) is far from a model of useful general ability.

## M19. Lossless speculation replicated on SmolLM2-360M [MEASURED by worker w5]

`results/worker_w5_notes.md`, `results/exp03*_SmolLM2-360M-Instruct*.json`. 300 test prompts (23,992 tokens), store of 4,999 prompts (492 k tokens of own answers). Every M15 finding replicates: tokens per pass with own answers + context 1.90 (95% CI 1.80–2.02; the 135M model at a comparable store size: 1.98); own answers accept 1.8× what human answers do (0.398 vs 0.224); scaling +0.150 tokens/pass per decade of store (0.161 for 135M); unverified emission never exact with useful coverage; the real loop reproduced greedy on 100/100 prompts for k = 16 and k = 4 with pass counts equal to the replay. On the cloud CPU the larger model makes speculation worse in wall-clock: 0.88× with the store at k = 16, 1.15× with context only (α ≈ 0.10–0.13 per verified position).


## M20. Corrections after the independent audit of 2026-12-22 (research/AUDIT_SESSION2.md)

An independent reviewer re-derived the session-2 claims from the result files and the code. The arithmetic of M13-M19 reproduced (15+ headline numbers; small mismatches listed at the end), the candidate lists and evaluation windows are causal and score every token once, and the two-level model is a proper distribution. The following claims do NOT stand as written. Status of each fix in brackets.

1. **TinyStories evaluation was contaminated [fix in place: `experiments/06a0_tinystories_dedup.py`; clean re-baseline: worker p0].** [MEASURED] 320,241 of 2,119,489 train stories (15.1%) repeat an earlier train story; 6,601 of 21,990 validation stories (30.0%) occur verbatim in the train file, 602 of the 1,891 used as the evaluation set (31.8%; 502 of them inside the indexed first 200 M tokens). An n-gram index stores such stories exactly, a 1-3 M-parameter network cannot: the leak is one-sided. A proxy estimate by the reviewer puts its effect at 0.06-0.11 bits/byte on the whole evaluation set, as large as or larger than the margins claimed (0.048 against the published 1M model). The "93% of true tokens in the head" and "tail needed on 5-9% of tokens" are inflated for the same reason. Also, 11% of the stories in the gradient slice had a copy in the index slice: the M17 training leak, in part. **Every TinyStories number in M18(i), D16 and the w7 files is superseded; "better than the published 1M model" is UNVERIFIED.** After de-duplication 1,799,248 train stories and 15,389 validation stories remain; 1,700 of the latter share their first 120 normalised characters with a train story (near-duplicates or formulaic openings: kept, flagged, and reported separately).
2. **The TinyStories speed factor was a vocabulary factor [fair opponent: worker p4].** The published 1M model's core costs exactly what ours does (393,216 multiply-adds per token); the whole 7.3x is its 50,257 x 64 output product. Against a 1M-style core with an 8,192-token output the analytic gap is 1.8x, below Level 1, at unknown quality. Calling a 0.40 M-parameter core plus a 0.81 GB index a "smaller model" (objective O4) was wrong: it is 54x more bytes.
3. **Speed comparisons that were not like-for-like [clean re-measurement: worker a1].** M17's 1.38x and 3.07x divide by a full-softmax figure (3,688 tok/s) from a different process and a different model, timed under contention; the same-container figures are w1's 1.45x (exact) and 2.85x (head-only, which is approximate). "10,500 tok/s exact" is the best of 5 rounds of a partly contended run (median 9,672), in 8k-BPE tokens; in the GPT-2-token unit of OBJECTIVE.md that is about 9,250 tok/s. Rounds within one "idle" session vary by up to 26%. The 3.4x of M16 is a post-hoc shortlist with no loss defined. The engine speed-up of M18(h) is over the project's own first engine.
4. **Mixture comparison** (already corrected in M17 and M18(b)): on identical positions the two-level head is 0.03-0.13 bit behind a plain mixture of the full-softmax model with the same count tier; at d = 256 the like-for-like comparison was not made and the available numbers suggest it loses by more than 0.1 bit.
5. **WikiText-103 test shares long verbatim passages with train [to be reported: worker a1].** 6.4% of test tokens lie inside spans of 32 or more tokens that occur verbatim in train (8.7% in the first half of test, 4.0% in the second; a property of the standard split). This favours an index over a small network, and it explains part of the anomaly that the first half of test is 0.28-0.44 bit easier for index-based models but only 0.12 for the network. Headline WikiText numbers must also be given on the tokens outside these spans.
6. **M18(f):** the learned escape is worth 0.30 bit, not 0.51 (corrected in place).
7. **M15/M19:** 7 of the 300 Dolly test prompts (2.7% of tokens) have a token-identical prompt, with the identical answer, in the store (6 for the 360M run): replay of memorised responses. The reviewer estimates 2.06 -> about 2.01 tokens per pass, inside the stated interval [ESTIMATE until rerun: worker a1].
8. **Framing that was missing:** on the same index the count model alone scores 5.61 bits/token at lookup speed; at 20 M training tokens the 0.4 M-parameter network buys 0.13 bit over it for a slowdown of two orders of magnitude (0.35-0.57 bit at 60 M tokens, M18(b)).
9. **Statistical resolution:** one seed almost everywhere; "differences >= 0.03 bit are real" rests on two pairs of seeds; many variants were compared on the test split.
10. Small arithmetic corrections: the M17 index is 1.49 GB (not 1.8); Kneser-Ney order 5 on GPT-2 BPE is 1.38 bits/byte (not 1.37); input-memory gain 0.235 bit; human-answer accepted length 0.233; smallest store in the M15 fit 3,292 tokens; the M14 recall-vs-index-size series mixes 19,996- and 49,996-position runs.

**Level status after the audit: no breakthrough level is claimed.** The Level-1 statements in M16, M17, M18 and DISCOVERIES are withdrawn until (a) the same-process, interleaved, median-based timing against a full-softmax model of the same dense core at equal vocabulary, and (b) the clean TinyStories comparison against equal-vocabulary dense baselines, exist. What stands: the bounds M0-M11; the count-tier scaling M13; shortlist recall on pretrained models M14; ~2 tokens per pass of lossless speculation, exact, logarithmic in store size, on two models (M15, M19, subject to item 7); hashed memory vs counts M16; the two-level head's bits/token on WikiText (M17, M18 a-g, subject to item 5) and its qualitative limits; the exactness and relative speed of the faster engine.

## M21. Reverse-engineering 50,000 tokens/s on the target laptop [PROVEN from M0 unless marked]

The directive of 2026-12-22 (RESEARCH_DIRECTIVE.md) sets 50,000 useful tokens/s single-user, i.e. **20 microseconds per token**. Budgets per token from the measured constants M0:

| Resource | Rate (M0) | Budget per token at 50k tok/s | What it allows |
|---|---|---|---|
| GPU fp32 arithmetic | 1.78e12 FLOP/s | 35.7 MFLOP | a dense pass through <= 17.8 M parameters per emitted token, at 100% utilisation, however batched |
| GPU memory traffic | 179 GB/s | 3.58 MB | one-token-per-pass dense weights <= 3.6 MB |
| GPU call round trip | 83 us (36 us async) | 0.24 call (0.56 async) | **at least 4.2 tokens must be emitted per synchronous GPU call** (>= 21 if the call overhead is to stay under 20% of the budget): single-token GPU decoding cannot reach the target at any model size |
| CPU, one stream, weights in cache | 2.7e10 FLOP/s | 0.55 MFLOP | a dense core of <= 0.27 M parameters per token on one thread |
| CPU, 4 cores, large batched products | 3.15e11 FLOP/s | 6.3 MFLOP | <= 3.2 M parameters per token, only if work is batched over many tokens |
| DRAM bandwidth | 23.3 GB/s | 466 kB | 1.9e-5 of a 24 GB resident memory per token |
| DRAM random reads, 1 thread | 3.2e7 /s | 636 reads | a few hundred table lookups per token |
| SSD sequential | 1.33 GB/s | 26.6 kB | 2.7e-8 of a 1 TB store per token; 2.7e-10 of 100 TB |
| SSD random 4 KiB, parallel | >= 4.9e4 /s | ~1 page | about one page per token, issued ahead of need |
| SSD dependent read | 116 us per hop | 0.17 hop | **no dependent SSD read fits inside a token: disk reads must be requested >= 6 tokens before they are needed** |
| Energy [ESTIMATE, not measured] | ~100 W system | ~2 mJ | - |

Gap of existing dense models to the GPU arithmetic budget alone (2N FLOP per token, perfect batching assumed): 135 M parameters 7.6x over; 360 M 20x; 1 B 56x; 7 B 390x; 100 B 5,600x; 1 T 56,000x; 10 T 560,000x; 100 T 5.6e6 x. Storage: 1 T parameters at one byte each is 1 TB, read once sequentially in 752 s; 100 T is 100 TB.

**Consequences.**
1. **[PROVEN]** No scheme that gives every emitted token a dense pass through more than 1.8e7 parameters reaches 50,000 tok/s on this GPU; on one CPU thread the limit is 2.7e5 parameters. Path A (exact execution of existing models of 1e8 parameters and more) cannot reach the target on this hardware by any batching or speculation: the arithmetic alone is 7.6x to 5.6e6 x over budget. Path A remains worth pursuing for factors of 2-10 on real models, not for the target.
2. **[PROVEN]** A model with 1e11-1e14 stored parameters can meet the budget only if each token touches at most ~3e-8 (1 TB) to ~3e-10 (100 TB) of them from disk and ~2e-5 of what is in RAM, through address-then-read structures, with disk addresses known at least 6 tokens ahead. This is Path D's envelope. Measured so far: a count index costs ~3-10 reads per token (inside the budget) but its knowledge is worth only 0.44-1.0 bit per decade of size (M13, M18 d).
3. **[PROVEN]** The GPU is usable at 50,000 tok/s only by architectures that emit many tokens per call (>= 4, realistically 20-100): parallel or block-wise generation, or a heavy network off the per-token critical path (the lagged/trunk designs under test: p5, n1). Its ceiling is a ~1.8e7-parameter dense-equivalent per token.
4. **[MEASURED, cloud CPU]** Single-thread CPU engines of this project already run at 16-40 us per token for 0.05-0.4 M-parameter cores (M18 h): the 20 us budget is met only by cores of about 0.2 M parameters or less. Everything such a system knows beyond that must come from lookups or from computation amortised over many tokens.
5. The target therefore decomposes into three independent deficits, each a research branch: (i) quality per multiply-add of the per-token core (Path C: sparse-stream cores n2, gated computation q1, context mixing n7, large vocabulary q2); (ii) quality per byte read of a memory touched at 1e-5 or less per token (Path D: index scaling p3, neural keys n3, topic paging n6, soft index n4, writing to memory q6); (iii) heavy computation amortised over many tokens or moved off the critical path (Path C/B: trunk p5, lagged heavy lane n1, distillation p6). Path A (p7, p9, p10) bounds what can be had without changing the model.

## M22. Clean re-measurements after the audit (workers a1, p0; merged 2026-12-22 06:10 UTC) [MEASURED, cloud CPU containers, not target hardware]

Everything here replaces the corresponding numbers in M15-M19. Sources: `results/worker_a1_notes.md`, `results/a1_*.json`, `results/exp06_summary_clean.json` (p0, interim), `results/worker_p0_notes.md`. All checked against the JSON files before recording.

**(a) WikiText-103, all models on the SAME 321,472 test tokens; "clean" = outside the 32-token spans that occur verbatim in train (6.38% of test; one whole test article, *The Hustler (film)*, is also a train article, the rest is text shared between sibling Wikipedia articles).** d = 128, 2 layers, 0.40 M core parameters, 2e7 gradient tokens, index = first 80% of train, gradient data = last 20% for both networks, seed 0. Bits/token:

| Test tokens | Two-level | Full softmax, same core | Count tier 4 | Count tier 5 | Full softmax + tier 4 | Full softmax + tier 5 |
|---|---|---|---|---|---|---|
| all | 5.477 | 6.516 | 5.723 | 5.606 | 5.462 | 5.361 |
| clean | 5.618 | 6.538 | 5.880 | 5.813 | 5.587 | 5.531 |
| inside the spans | 3.391 | 6.187 | 3.421 | 2.566 | 3.629 | 2.850 |

Margins of the two-level model on clean tokens (95% paired block bootstrap; one training seed each): +0.920 [0.88, 0.96] over the same core with a full softmax; +0.261 / +0.195 over the count tiers of order 4 / 5; **-0.031 [-0.041, -0.021] and -0.087 [-0.097, -0.078] against the plain mixtures** with tier 4 / 5. No M17/M18 conclusion changes sign on clean tokens: mixture quality or slightly worse, without the vocabulary product. The copied passages were worth 0.14 bit to the two-level model and 0.02 to the plain network. The two-level retraining reproduced the M17 run to eight digits (training is deterministic across containers).

**(b) The learned escape is worth 0.015 bit, not 0.30 (and not 0.51).** With the list mass taken from the order-4 count model that supplies the list (which is Bengio et al.'s construction), fixed mass scores 5.707 (bigram tail) / 5.605 (order-4 tail) against 5.692 / 5.589 with the learned escape: 0.015 [0.011, 0.019] bit (0.020 on clean tokens). The earlier 0.30 came from a mis-specified arm (list mass from a bigram: 0.555 where the true token is in the list 76.5% of the time). Bengio's original short-list model built from this index scores 5.605: 0.119 better than the order-4 count model alone, 0.128 behind the two-level model with a neural tail (5.477). What the project's variant adds over the 2000 design is therefore the neural tail (0.11 bit over an order-4 count tail, at the price of the vocabulary product on 38% of tokens) and 0.015 bit from the learned escape. **D13 is withdrawn in its earlier form.**

**(c) Like-for-like timing: 1.3-1.45x exact, 2.6-2.9x head-only (approximate).** One process, one verified thread (affinity, 1 OS thread, CPU/wall 0.996), 15 interleaved rounds, same core shape and vocabulary on both sides, same engine on both sides. Tokens/s best / median:

| Decoder | Reference engine | Faster engine (int8 screen) |
|---|---|---|
| Full softmax | 3,348 / 3,007 | 6,075 / 4,875 |
| Two-level, exact greedy | 4,492 / 3,856 | 8,650 / 6,810 |
| Two-level, head-only (APPROXIMATE) | 9,607 / 8,218 | 20,856 / 13,947 |
| Count-only greedy (no network; 32.7% top-1) | ~1.8e6 | |

Ratios two-level exact / full softmax: 1.28 (free-running, medians), 1.43 (teacher-forced on identical text), 1.40 / 1.45 with the faster engine. Faster engine / reference: 1.6-1.8x on both models. Head-only reproduces 99.8% of exact greedy decisions teacher-forced and 73% of 112-token free continuations. **"10,500 tok/s exact" is replaced by 6,800-7,100 (median) / 8,650 (best) for the two-level WikiText model in an idle one-thread process.** No Level-1 (2x) exact speed-up over an equal-vocabulary baseline exists on this evidence.

**(d) Dolly prompt duplicates removed.** Tokens per weight pass at draft length 16, own answers + context: **2.00** [1.93, 2.09] for SmolLM2-135M (was 2.06) and **1.87** [1.78, 1.98] for -360M (was 1.90). Unverified emission at "order >= 16 and unanimous" drops from 4.5% of tokens at 97.1% precision to 2.0% at 93.0%: most of it was duplicated prompts replaying stored answers.

**(e) TinyStories on de-duplicated data (p0, interim; rebuilt evaluation set of 1,888 stories, 1.50 MB; "strict" = the 1,641 stories that do not share their first 120 normalised characters with a train story).** Bits per UTF-8 byte, first token not charged:

| Model | Multiply-adds per token | All | Strict |
|---|---|---|---|
| Count tier, Kneser-Ney order 4 / 5 (200M tokens) | lookups | 0.919 / 0.886 | 0.942 / 0.912 |
| Published TinyStories-1M | 3.61 M (0.39 M core + 3.22 M output layer) | 0.773 | 0.789 |
| Published 3M | 8.01 M | 0.617 | 0.633 |
| Published 8M | 19.2 M | 0.516 | 0.531 |
| Published 28M | 50.9 M | 0.459 | 0.474 |
| Published 33M | 66.9 M | 0.468 | 0.484 |
| **Ours: two-level, d = 128, 2 layers, 64 candidates, 20M gradient tokens, seed 0** | 0.50 M (0.39 M core) | **0.761** | **0.783** |

Ours minus the published 1M model: -0.012 / -0.007 bits/byte (about level); ours minus 3M: +0.144 / +0.150. Contamination effect measured on the OLD evaluation set by splitting it: on its 602 in-train stories our model scored 0.669 and on the 1,289 others 0.759 (published 1M: 0.798 / 0.776); the copies were worth 0.113 bits/byte to our model relative to the 1M model on the copied stories and 0.035 on the whole old set; for the count tier of order 5 the same figures are 0.268 and 0.082; for the published models at most 0.025. **Reading: at equal core cost (0.39 M multiply-adds) our 2-layer core with the index is level with the published 8-layer d = 64 core with its full 50k output layer; the whole multiply-add advantage (7.2x per token) is the output layer.** Pending in p0: second seed, 40M tokens, same-core full softmax, same-session timings; p4 supplies equal-vocabulary dense opponents.

**(f) Prior-art verdicts for the round-2 ideas (worker r1, `results/prior_art_round2.md`, about 47,000 words; searches logged):** every one of the nine ideas is published at least in parts; the certified int8 screen is already published (Song & Shah, arXiv:2612.18824 App. G.2; CertEx); speculative pipelined decoding is published as Predictive Pipelined Decoding (arXiv:2307.05908); a memory-restricted output layer that is "more accurate and faster than the same model with its full output layer on one CPU core" is reported post hoc by van den Bosch (arXiv:2612.28930, 17 Dec 2026). No close match was found in 58 searches only for KL distillation through a short-list head. [SECONDARY: produced by a worker's searches; the 2026 identifiers have not been re-opened by the parent.]

**Level status: none claimed.** The strongest surviving statements are (1) exact lossless speculation at 2.0 / 1.87 tokens per weight pass (token counts; wall-clock gain awaits the laptop GPU), and (2) the short-list head as a way to remove the vocabulary product at mixture-level quality, 1.3-1.45x exact on one CPU thread.

## M23. Where the large published models' advantage sits, token by token (EXP-08, parent session) [MEASURED, hardware-independent]

Published TinyStories-1M / 3M / 8M / 28M / 33M scored teacher-forced on the 1,888 clean evaluation stories: 360,241 scored tokens, the same GPT-2 token for every model (totals reproduce p0's clean table to eight digits: 0.77291, 0.61716, 0.51590, 0.45911, 0.46830 bits/byte). Scripts `experiments/08a_gap_score.py`, `08b_gap_analysis.py`, `08c_gate_ceiling.py`; results `results/exp08a_*.json`, `exp08b_gap_analysis.json`, `exp08c_gate_ceiling_*.json`.

**(a) The gap is concentrated in hindsight and diffuse in foresight.** g = bits saved by the large model on the token that occurred. "Outcome oracle" picks tokens by g (needs the answer). "KL oracle" picks by KL(P_large || P_small): it needs the large model's output at every token and is the ceiling for any gate that predicts where the large model would differ. "Small-model gates" use only the small model: its entropy, or a small network on its entropy, top-4 probabilities, margin and position, trained to predict the KL on the first half of the stories. Columns 5-8: share of tokens on which the large model must be used to stay within 0.02 bits/byte of using it everywhere (second half of the stories, 944 stories; columns 2-4 on all stories).

| Small -> large | bits/byte | Large better on | Half / 80% / all of the net gap sits in (outcome oracle) | Outcome oracle | KL oracle | Small-model entropy / learned gate | Random |
|---|---|---|---|---|---|---|---|
| 1M -> 28M | 0.773 -> 0.459 | 80.7% of tokens | 9.4% / 21.1% / 34.8% of tokens | 29% | 58% | 72% / 71% | 93% |
| 3M -> 28M | 0.617 -> 0.459 | 73.4% | 5.8% / 12.7% / 19.8% | 15% | 45% | 62% / 60% | 87% |
| 8M -> 28M | 0.516 -> 0.459 | 64.9% | 2.4% / 4.8% / 6.9% | 4% | 21% | 36% / 34% | 66% |

Share of the gap closed when the large model is used on 20% of the tokens: outcome oracle 0.78 / 1.00 / 1.65; KL oracle 0.56 / 0.60 / 0.64; small-model entropy 0.40 / 0.42 / 0.43; learned gate 0.40 / 0.43 / 0.45; random 0.20. A learned function of the small model's confidence is no better than its entropy.

**Reading.** Per-token switching between a small and a large model cannot reach a factor 2 at near-matched quality from a 1M- or 3M-class small model, even with a perfect predictor of where the large model would differ (58% / 45%), and the small model's own confidence needs the large model on 60-72% of the tokens. Only when the small model is already 8M-class (0.057 bits/byte behind) does a realisable gate get to a third of the tokens. And per-token switching does not spare the large model from reading every token. This is the published-model version of CE-M14-GATE (count confidence does not identify skippable positions); it does not cover two exits trained jointly with their gate (worker q1).

**(b) Greedy agreement, and what a draft model can be worth** (teacher-forced on human-written text; on the target's own greedy text agreement is a few points higher: worker p7 reports 64-65% for 1M and 75-76% for 3M against 28M):

| Draft -> target | Top-1 agreement | Target's choice in the draft model's top 2 / 4 / 8 | Tokens per target pass, drafts of 4 / 8 / 16 |
|---|---|---|---|
| 1M -> 28M | 60.1% | 73.5 / 83.1 / 89.4% | 2.25 / 2.42 / 2.47 |
| 3M -> 28M | 70.3% | 83.3 / 91.3 / 95.5% | 2.71 / 3.13 / 3.28 |
| 8M -> 28M | 78.1% | 90.0 / 95.9 / 98.3% | 3.17 / 3.94 / 4.36 |
| 28M -> 33M | 80.4% | 91.7 / 96.9 / 98.7% | 3.31 / 4.23 / 4.80 |

Two models of equal quality (28M, 33M) agree on only 80% of greedy choices: a single-draft scheme tops out near 5 tokens per pass on such text however good the drafter is; more needs several candidates per position (tree drafts).

**(c) The advantage grows with the amount of context.** Gap in bits/token by position of the token in its story, 1M -> 28M: 0.21 (tokens 1-8), 0.88 (8-32), 1.27 (32-96), 1.48 (96-192), 1.67 (192+); 8M -> 28M: 0.03, 0.15, 0.25, 0.26, 0.30.

**(d) By token type** (1M -> 28M): ordinary word starts are 70.8% of tokens and hold 85% of the gap; capitalised word starts 7.6% / 6.6%; word continuations 6.9% / 3.6%; punctuation and other 14.7% / 5.2%. The larger model's advantage is word choice throughout the story, not a few identifiable hard spots.

Layout caveat (worker p7, measured on the old evaluation set only, not yet merged): the published models write paragraph breaks as two newlines while the text files have one; in their own layout they score about 0.02 bits/byte better (1M 0.764 instead of 0.783). The ratios and concentrations above do not depend on it; the clean table of M22(e) should be read with it ("level with the 1M model" = within 0.01-0.02 either way).

**(e) What a LENIENT verifier would add (proxy, `experiments/08d_lenient_acceptance.py`, `results/exp08d_lenient_acceptance.json`).** Exact greedy speculation accepts a drafted token only if it is the target's best token. If the target instead accepts the draft model's token whenever it gives it at least tau times the probability of its own best token (tau = 1 is exact), tokens per target pass with 16-token drafts and the target's log-probability given up per token (teacher-forced on human text; no text was generated, so output quality is NOT measured here) are:

| Draft -> target | tau = 1 (exact) | 0.7 | 0.5 | 0.3 | 0.1 |
|---|---|---|---|---|---|
| 1M -> 28M | 2.47 | 2.74 (0.010 bit) | 3.03 (0.037) | 3.52 (0.102) | 4.72 (0.293) |
| 3M -> 28M | 3.29 | 3.84 (0.012) | 4.44 (0.040) | 5.46 (0.104) | 7.81 (0.266) |
| 8M -> 28M | 4.36 | 5.43 (0.013) | 6.59 (0.041) | 8.38 (0.097) | 11.57 (0.210) |
| 28M -> 33M | 4.80 | 6.07 (0.012) | 7.41 (0.040) | 9.41 (0.092) | 12.57 (0.188) |

A draft model with about 70% exact agreement (the 3M model here; worker p7's agreement-trained tiny model is at 68-70%) would go from 3.3 to 4.4-5.5 tokens per pass at tau = 0.5-0.3. Lenient ("typical") acceptance is published (Medusa; lenience in Leviathan et al. 2023; judge decoding); the open question for this project is the quality of the text it produces, measured by generation (EXP-08f).

## M24. Equal bits per byte did not mean equal stories: sample-quality audit (worker q9, merged 2026-12-22 09:10 UTC) [MEASURED; graders are model instances, not people]

Source: `results/worker_q9_notes.md`, `results/q9_*.json` (checked against the files). Our two-level model (d = 128, 2 layers, 4e7 tokens; its index and tokenizer are from the raw train file) and the same core with a full softmax, against the published 1M and 3M models. 150-token continuations of clean prompts, plain ancestral sampling at T = 1.0 and 0.7; blind grades 1-5 by two independent sets of model instances (agreement: weighted kappa 0.90-0.93); plausibility = bits/byte that TinyStories-28M gives the sample.

| | Ours, two-level | Ours, full softmax | TinyStories-1M | TinyStories-3M |
|---|---|---|---|---|
| bits/byte on 1,289 clean stories (in brackets: published models in the blank-line layout they write themselves) | 0.725 | 0.767 | 0.776 (0.756) | 0.620 (0.595) |
| blind grade, T = 1.0 (grader 1 / grader 2), 45 clean prompts | 2.44 / 2.52 | 2.55 / 2.63 | 2.82 / 2.87 | 3.57 / 3.50 |
| blind grade, T = 0.7 | 3.51 / 3.48 | 3.59 / 3.57 | 3.75 / 3.76 | 4.17 / 4.11 |
| bits/byte TinyStories-28M gives the samples, T = 1.0 / 0.7 (lower = more plausible) | 1.352 / 0.818 | 1.324 / 0.829 | 1.253 / 0.787 | 0.909 / 0.557 |

1. **In next-token prediction the two-level model is 0.03-0.05 bits/byte ahead of TinyStories-1M on clean stories; in what it writes it is behind**: paired win rate against 1M 0.26 [0.18, 0.35] (grader 2: 0.28), mean difference -0.31 grade points, mostly grammar and consistency with the prompt; against 3M the win rate is 0.07.
2. **The bits the index buys do not show in the samples.** The same core with a full softmax needs 0.042 bits/byte more and its samples are graded the same or slightly better. The core decides the quality of generated text; the short-list layer is an inference-cost and bits/byte device.
3. The plausibility measure and the blind grades correlate at -0.88 (T = 1.0) and -0.84 (T = 0.7): bits/byte of samples under a strong published model is a cheap check that ranks models as the grades do.
4. Our samples fall behind in the second half of the continuation (after about token 75), i.e. as the model's own output fills the context; the 128-token window is at most a small part of it.
5. With both sides truncated to 64 candidates (head-only sampling for ours, top-64 for 1M) the difference is within noise at T = 1.0 and small at T = 0.7: the head-only path does not cost sample quality.
6. The published models score about 0.02 bits/byte better in their own paragraph layout (two newlines) than in the text files' layout (one): every reference number for them in the file layout is that much too high (also found by worker p7).

**Consequence for the project's method:** teacher-forced bits/byte rewards local predictability, which is exactly what an n-gram index adds. From here on a comparison between models of different construction needs a sample-based check next to bits/byte (plausibility under TinyStories-28M / -33M at fixed temperature).

## M25. A large model as critic of a small one: exact speculative sampling and lenient vetoes (EXP-08e/f/g, parent session) [MEASURED, hardware-independent]

Published TinyStories models, de-duplicated data. Scripts `experiments/08e_sampling_acceptance.py`, `08f_critic_generation.py`, `08g_veto_likelihood.py`; results `results/exp08e_*.json`, `exp08f_*.json`, `exp08g_*.json`.

**(a) Exact speculative sampling accepts as often as exact greedy verification.** Speculative sampling keeps the target's distribution exactly and accepts a drafted token with probability 1 - TV(P_draft, P_target). 3M drafting for 28M, teacher-forced on the clean evaluation stories: 0.691 at temperature 1.0, 0.703 at 0.7, 0.705 at 0.5, against a greedy agreement of 0.703; tokens per target pass with 16-token drafts 3.17 / 3.29 / 3.31 (greedy: 3.28). Along text generated at T = 0.7 by the veto sampler of (b) (150 unseen prompts, 150 tokens; the context is model-written text, as in real decoding): 0.61 for the 1M draft model, 0.73 for the 3M. **The project's greedy speculation results carry over to ordinary sampling without loss** (not yet measured for the project's own tiny draft model).

**(b) Veto sampler: the draft model samples every token; the critic accepts it if P_critic(x) >= tau x its own best probability, otherwise draws from its own distribution.** Text generated at T = 0.7 from 150 unseen prompts (strict subset), 150 new tokens, judged by a third model that took no part (TinyStories-33M: bits/byte it gives the continuation; lower = more plausible; worker q9 found this measure to track blind grades at r = -0.84 to -0.88):

| Sampler | Judge bits/byte [95%] | Tokens taken from the draft model | Tokens per critic pass (16 / 8-token drafts) | distinct-2 |
|---|---|---|---|---|
| 28M alone, T = 0.7 / 0.6 / 0.5 | 0.295 [0.284, 0.305] / 0.261 / 0.230 | - | 1 | 0.915 / 0.911 / 0.907 |
| 1M alone | 0.849 [0.831, 0.867] | all | - | 0.882 |
| 3M alone | 0.557 [0.542, 0.572] | all | - | 0.894 |
| 1M drafts, 28M vetoes, tau = 0.3 / 0.1 / 0.03 / 0.01 | 0.251 / 0.270 / 0.310 / 0.367 | 60% / 66% / 71% / 77% | 2.47 / 2.88 / 3.39 / 4.12 | 0.902 / 0.889 / 0.886 / 0.879 |
| 3M drafts, 28M vetoes, tau = 0.3 / 0.1 / 0.03 / 0.01 | 0.238 / 0.249 / 0.280 / 0.322 | 73% / 79% / 84% / 88% | 3.60 / 4.50 / 5.74 / 6.82 (k = 8: 4.04 at tau = 0.1, 5.42 at 0.01) | 0.903 / 0.900 / 0.898 / 0.897 |
| Medusa-style typical acceptance, 1M / 3M drafts | 0.268 / 0.245 | 65% / 78% | 2.82 / 4.33 | 0.891 / 0.905 |

Down to tau = 0.03 the vetoed text is judged at least as plausible as the critic's own T = 0.7 samples while the small model writes 71-84% of the tokens; the draft models alone are far off (0.56 / 0.85). The vetoed text is also slightly less varied: at equal distinct-2 (about 0.90-0.905) the critic alone sits near T = 0.5 (0.230), so the 3M-drafted text at tau = 0.3-0.1 is about 0.01-0.02 bits/byte less plausible than the critic at matched variety, and 0.05 at tau = 0.03 (distinct-2 is a coarse measure; one random stream).

**(c) The same sampler as a probability model** (its exact next-token distribution is q(x) = P_S(x)[x in A] + (1 - P_S(A)) P_L(x), A = {x : P_L(x) >= tau max P_L}); bits/byte on the clean evaluation stories at temperature 1, same tokens as M22(e):

| | Draft model | Critic | tau = 1 | 0.3 | 0.1 | 0.03 | 0.01 |
|---|---|---|---|---|---|---|---|
| 3M -> 28M: bits/byte (acceptance) | 0.617 | 0.459 | 0.502 (0.51) | 0.509 (0.62) | 0.515 (0.70) | 0.522 (0.77) | 0.530 (0.83) |
| 1M -> 28M | 0.773 | 0.459 | 0.489 (0.41) | 0.496 (0.50) | 0.503 (0.57) | 0.515 (0.64) | 0.528 (0.70) |

As a distribution the veto sampler gives up 0.03-0.07 bits/byte against the critic and keeps 55-90% of the critic's advantage over the draft model. **Exact speculative sampling dominates it up to its own acceptance** (0.69 at zero cost for the 3M draft model, where a veto at tau = 0.1 costs 0.055); leniency only buys the range above that (0.77-0.83 acceptance for 0.06-0.07 bits/byte).

**Reading.** (1) A critic that only vetoes keeps the text at the critic's level while a model 9-28 times smaller writes most of it; tokens per critic pass rise from 2.5-3.6 (exact) to 3.4-6.8 (lenient). This is the published family of speculative sampling, typical acceptance and judge decoding (r1's report, idea 7); nothing here is new as a mechanism. (2) It answers the GPU's tokens-per-call problem (M21), not its arithmetic: the critic still reads every token, so at 50,000 tok/s it can have at most 1.8e7 parameters, and its weights are streamed once per call, so a critic of B bytes needs B <= 3.58 MB x (tokens per call): at 5 tokens per call 18 MB (4.5 M fp32 parameters, 9 M fp16), at 7 tokens 25 MB. (3) For a general-purpose critic that fits this laptop's 2.9 GB of free VRAM (about 3e9 parameters at 4-6 bits) the arithmetic bound is about 300 tok/s and the one-token-per-pass traffic bound about 90 tok/s (community-measured: 44 tok/s for a 3B model on a GTX 1650): drafts that are accepted 3-6 at a time are what moves a real model from the traffic bound toward the arithmetic bound, a factor of up to about 3-7 on this GPU [PREDICTION from M0 constants and these acceptance rates, not a measurement].

## M26. Tree-shaped free drafts on SmolLM2: 2.5-2.9 tokens per pass, ceiling near 4 (worker p9, merged 2026-12-22 10:20 UTC) [MEASURED token counts; timings cloud CPU, not target hardware]

Source: `results/worker_p9_notes.md`, `results/p9_tables.md`. De-duplicated store (M22(d)); 300 Dolly test prompts; trees cross-fitted between the two halves of the prompts; the real loop with a tree attention mask is exact (output equals plain greedy on 100 prompts for both models; pass counts equal the replay).

| Tokens per weight pass | SmolLM2-135M | SmolLM2-360M |
|---|---|---|
| single 16-token chain (M22(d)) | 2.001 | 1.867 |
| tree of 16 nodes | 2.503 [2.41, 2.62] | 2.315 [2.21, 2.45] |
| tree of 64 nodes | 2.910 [2.79, 3.06] | 2.632 [2.49, 2.79] |
| tree of 256 nodes | 3.221 | 2.873 |
| limit of unlimited nodes with 16 candidates per position | 4.27 | 3.58 |

A 16-node tree gives 1.25x the chain's tokens per pass, 64 nodes 1.45x / 1.41x, 256 nodes 1.61x / 1.54x; each doubling adds about 0.2 tokens per pass and the increment shrinks; at 23-27% of positions none of the drafter's 16 candidates is the model's token. Every node is paid for: 6.7 verified positions per emitted token at 16 nodes and 22 at 64 (the 16-token chain: 7.4). Predicted wall-clock ratio to plain greedy where an extra verified position costs a fraction alpha of a pass [PREDICTION, alpha not measured on the target GPU]: 2.36x at alpha = 0.005, 2.16x at 0.01, 1.96x at 0.02, 1.67x at 0.05 (the chain alone: 1.88, 1.82, 1.72, 1.56). Measured on the cloud CPU (alpha = 0.04-0.3): 1.05-1.13x for 16 nodes, 0.69-0.80x for 64. With trees a bigger store is worth 0.27-0.47 tokens per pass per decade instead of 0.15, and a smaller model's answers serve as store text almost as well as the model's own. **Free-drafter speculation on open chat answers stays a 2-3x technique in passes and about 2x in time; it does not lead to 10x.** The allocation rule was published four days earlier (CalTree-LR, arXiv:2612.31111; Goose App. D.10), with 2.51 tokens per pass at budget 16 on Qwen2.5-1.5B [worker r3, SECONDARY].

**M25 (d) Mixture target (added at wrap-up; `results/exp08e_sampling_acceptance_*.json`, per-token probabilities of EXP-08a).** Exact speculative sampling against q = lambda P_draft + (1 - lambda) P_critic is exact for q and accepts with probability 1 - (1 - lambda) TV. Measured 1 - TV at temperature 1, teacher-forced on the clean evaluation stories: 1M -> 28M 0.570, 3M -> 28M 0.691, 8M -> 28M 0.782, 28M -> 33M 0.811 (greedy agreement: 0.601, 0.703, 0.781, 0.804). Bits/byte of q on the same stories (critic alone 0.4591):

| Draft -> critic | lambda = 0.1 | 0.2 | 0.3 | 0.5 | 0.7 |
|---|---|---|---|---|---|
| 3M -> 28M: bits/byte (acceptance) | 0.4571 (0.722) | 0.4605 (0.753) | 0.4663 (0.784) | 0.4840 (0.845) | 0.5114 (0.907) |
| 1M -> 28M | 0.4603 (0.613) | 0.4691 (0.656) | 0.4810 (0.699) | 0.5134 (0.785) | 0.5611 (0.871) |
| 8M -> 28M | 0.4528 (0.804) | 0.4517 (0.826) | 0.4525 (0.847) | 0.4586 (0.891) | 0.4707 (0.935) |

With the 3M draft model the mixture costs 0.001 bits/byte at acceptance 0.75 and 0.025 at 0.845, where the veto rule of (c) costs 0.063 at 0.77: the mixture target dominates the veto rule by about a factor of 9. With the 8M draft model the mixture is better than the critic alone up to lambda = 0.5 (acceptance 0.89, about 9 tokens per critic pass for long drafts). This is the published "speculative cascade" (Narasimhan et al.); not measured with the project's own tiny draft models (worker m1 was stopped before any measurement).

## M27. State at stop (2026-12-22, wrap-up requested by the owner at about 10:30 UTC)

All 25 running worker sessions were told to stop, pushed a "State at stop" section in their notes between 10:31 and 10:50 UTC, and were archived (none had unpushed work). **Everything in this section is WORKER-REPORTED and was NOT checked by the parent session against the result files** (the checked results are M22-M26). Each line names the notes file to read before the number is used.

| Worker | What it reports | Notes |
|---|---|---|
| p0 | Clean TinyStories table complete; two-level seed 1 = 0.761 / 0.783 (seed 0: 0.761 / 0.783); two-level head about 1.5x faster than a full softmax at equal vocabulary | `results/worker_p0_notes.md`, `results/reference_table_clean.md` |
| p1 | Two-level d=128 L=2 at 80M tokens: 0.692 / 0.711 bits/byte (clean / strict), final; the 240M run was stopped at 160M tokens (0.669 / 0.689 mid-run) | `results/worker_p1_notes.md` |
| p2 | The context-cache head is the only single change worth more than 0.002 bits/byte; a combination gives -0.015 on one seed | `results/worker_p2_notes.md` |
| p3 | 40M gradient tokens reach 0.725 at index order 4; more gradient tokens beat more index | `results/worker_p3_notes.md` |
| p4 | Equal-vocabulary dense baseline d=128 L=8: run finished or partly re-scored (its messages differ); read the notes | `results/worker_p4_notes.md` |
| p5 | A trained trunk every K tokens adds at most about 0.01 bits/byte at 40M tokens; long runs partial | `results/worker_p5_notes.md` |
| p6 | Distillation from a published model at 40M tokens (its messages give two different figures); read the notes | `results/worker_p6_notes.md` |
| p7 | Tiny agreement-trained draft model for TinyStories-28M: 3.1-3.2 tokens per pass on unseen prompts, 4.9 with a 128-node tree; real loop identical to plain greedy on all 500 prompts; 1.96-2.94x on a cloud CPU | `results/worker_p7_notes.md` |
| p8 | d=96 L=1 is the smallest core at least as good as TinyStories-1M in bits/byte; timings not measured | `results/worker_p8_notes.md` |
| p10 | Hidden-state draft head for SmolLM2-135M: results in the notes; 360M replication not run | `results/worker_p10_notes.md` |
| q1 | A two-exit model gated by count statistics matches the plain 2-layer model at 2.2-2.8x fewer multiply-adds | `results/worker_q1_notes.md` |
| q2 | Word-level BPE caps at 48k tokens; a 16k phrase vocabulary slightly beats 8k at the cheap end, one seed | `results/worker_q2_notes.md` |
| q5 | Speculative pipelined decoder exact after a fix (0 of 1.74M sequences differ); d=256 not measured | `results/worker_q5_notes.md` |
| q6 | Writing new text into the index beats fine-tuning at 1e5 tokens and gets most of its gain at 1e6-1e7 tokens for about 0.3% of the CPU cost | `results/worker_q6_notes.md` |
| n1 | Large-model state delayed by K tokens: share of the gap recovered 0.77 (K = 1), 0.086 (K = 8), 0.011 (9-16 tokens late); K = 4, 16 partial, 32 not run | `results/worker_n1_notes.md` |
| n2 | Sparse-stream core: d=512 level with dense at 2e7 tokens, d=1024 behind by 0.036; stage 1 incomplete | `results/worker_n2_notes.md` |
| n3 | Neural-key index worse than its non-neural control on two seeds (falsifier triggered) | `results/worker_n3_notes.md` |
| n4 | Soft index from a teacher gains 0.016-0.030 bit/token over the hard index (falsifier triggered) | `results/worker_n4_notes.md` |
| n6 | A topic-selected 5% of the index beats the whole index: 5.399 against 5.491 bits/token with 141 MB instead of 1,304 MB of RAM | `results/worker_n6_notes.md` |
| n7 | Context-mixing head with no matrix product: 5.30 bits/token on WikiText-103 at 196k-326k tok/s exact on one cloud CPU thread (count-level quality); a second form with cache 5.085 | `results/worker_n7_notes.md` |
| v1 | At d = 256 the two-level model is 0.18-0.27 bit behind a plain mixture (0.01-0.12 at d = 128); the pass-time step between 2 and 4 positions is real; the training/evaluation loss gap is the scoring convention | `results/worker_v1_notes.md` |
| x1 | Copy drafts on two code-edit tasks: token-exact, 2.97-3.23x on a cloud CPU; control and quiet-machine runs not done (partial) | `results/worker_x1_notes.md` |
| b1 | Lookup-table core: stopped before any lookup-core result (dense reference only) | `results/worker_b1_notes.md` |
| m1 | Speculative cascades with tiny draft models: stopped before any measurement | `results/worker_m1_notes.md` |
| r2 | Laptop kit final (`laptop/README.md`); its validation files are cloud runs, not target hardware | `results/worker_r2_notes.md` |
