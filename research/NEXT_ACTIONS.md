# NEXT ACTIONS (ordered by information gain per hour)

## 1. EXP-02 — weight redundancy (minutes)

`.venv/Scripts/python.exe experiments/02_weight_redundancy.py` (135M) and again with `models/SmolLM2-360M-Instruct` as argument.
Read the `summary` block. Decision rule:
- quantised entropy within ~0.3 bit of the Gaussian rate-distortion bound, zstd finds nothing beyond order-0, ≥50% of rank needed for 99% energy, adjacent-layer correlation ≈ 0 → null hypothesis B1 holds: mark B2/B3 refuted post-hoc, A4 gain = b/H (small). Record in FAILED_APPROACHES.md.
- otherwise: exploit whatever structure appears.

## 2. EXP-03 — decision sparsity and lossless speculation (1–2 h, GPU)

Model: SmolLM2-360M-Instruct, fp32, chat template, greedy, max 128 new tokens. Prompts: dolly-15k (instruction + context, context truncated). Split: 200 held-out test prompts, up to 8,000 store prompts.

- 03a: (i) single-stream KV-cache greedy baseline on test prompts, timed → baseline tok/s; (ii) batched greedy generation on store prompts → self-distilled token store (record tok/s and total time = preprocessing cost). Human store = dolly human `response` to the same store prompts. Store documents = last 16 prompt tokens + answer, separated by a sentinel id.
- 03b (CPU only): replay speculative decoding on the known greedy outputs. For each configuration (store source ∈ {context only, human, self, self+context}; store size 10⁴…10⁶ tokens; k ∈ {4,8,16,32}) compute passes, mean accepted length E[L], speed ratio T/passes at α=0, decision fraction f_d = passes/T, per Dolly category. Fit E[L] vs log10(store size). Also precision of "emit without verifying" when match order ≥ n₀ and successors unanimous (nodes D3/E1).
- 03c (GPU): real speculative loop (feed [x_t, d_1..d_k], accept the matching prefix, crop the KV cache), compare to baseline token-for-token, wall-clock tok/s; measure α = marginal cost per extra position for k = 0…64.
- Outcome to record: lossless speed-up level (expected Level 1, 2–3×), the slope of E[L] per decade of store, and the store size a 10× lossless gain would need.

## 3. EXP-04 — tiny core + hashed n-gram memory (several hours, GPU training)

Data: WikiText-103 raw, GPT-2 BPE (`tokenizers`), standard train/valid/test. Report bits/token and bits/byte.
Models, all trained with the same token budget:
- dense transformer baselines at ~1M, ~4M, ~16M non-embedding parameters;
- the same ~1M and ~4M cores with input memory (hashed 2…6-gram rows added to the token embedding) and output memory (hashed rows added to the final hidden state); table sizes 2¹⁶…2²⁴ rows;
- count-based n-gram tier alone and interpolated (node G3).
Measurements: held-out loss vs (FLOP/token, bytes touched/token); table-size sweep (does gain saturate?); core-size × memory-size interaction (node F3); shortlist recall of the full-softmax argmax for m = 16…256 (node E3); gating the core by count-tier confidence (node H4); numba single-thread CPU inference tok/s for the best configuration, with quality stated beside it.
Falsifier for C1: gain from memory < 0.1 bit/token at the 4M core, or flat beyond 2²⁰ rows.

## 4. Baselines still missing

- A tuned runtime baseline (llama.cpp via a prebuilt `llama-cpp-python` wheel, GGUF of the same SmolLM2 models) for honest "strong baseline" tok/s on this laptop.
- Energy (no wattmeter: use `nvidia-smi --query-gpu=power.draw` plus an estimate for CPU, labelled as estimate).

## 5. Prior art

`research/PRIOR_ART.md` — nine topics: retrieval/n-gram speculative decoding; memory-augmented LMs; lookup-table inference; hierarchical/patch generation; parallel generation and its theory; compression limits; computation elimination; consumer-hardware throughput baselines; SSD-backed inference. Two specific novelty questions: (A) self-generated draft stores and their scaling; (B) hashed n-gram memory + n-gram-successor shortlist softmax.

## 6. Later, if C1 is supported

Disk-resident table prototype (node G1), teacher distillation into core+memory (F1), recurrent core ablation (C4), write-to-memory continual learning (G4).
