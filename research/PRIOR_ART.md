# PRIOR_ART.md — verified literature pass

Verification pass run 2026-12-21/22. Target hardware for the project: i5-10300H (4C/8T), GTX 1650 Ti 4 GB, 24 GB RAM, NVMe SSD.

**Legend**
- **[V]** title, authors, date and quoted number confirmed against the arXiv API record (abstract) during this pass.
- **[V-body]** number taken from the paper body (arXiv HTML) during this pass, not from the abstract.
- **[S]** secondary, vendor or community source only (press, vendor blog, GitHub/HF thread). Treat numbers as claims.
- **[U]** UNVERIFIED: could not confirm the ID, year or number in this pass. Do not cite as fact.

All "x speedup" figures are the authors' own, on their own baselines and hardware (almost always a datacenter GPU), unless stated.

---

## 1. Retrieval / n-gram draft speculative decoding (lossless)

**Foundations**
- **Fast Inference from Transformers via Speculative Decoding** — Leviathan et al., 2022 (ICML 2023), arXiv:2211.17192 [V]. Draft-then-verify sampling that provably preserves the target distribution. The 2–3x figure usually quoted is from the body [U as a number here].
- **Accelerating LLM Decoding with Speculative Sampling** — Chen et al., 2023, arXiv:2302.01318 [V]. 2–2.5x on Chinchilla 70B in a distributed setup; independent derivation of the same rejection scheme.
- **SpecTr** — Sun et al., 2023, arXiv:2310.15141 [V]. Optimal-transport view of multi-draft verification; (1−1/e)-optimal acceptance; 2.13x wall-clock, 1.37x over plain speculative decoding.
- **A Theoretical Perspective for Speculative Decoding** — Yin et al., 2024, arXiv:2411.00841 [V]. Markov-chain abstraction; theoretical limits on acceptance and speedup.
- **Speculative Decoding: Performance or Illusion?** — Liu et al., Dec 2025, arXiv:2601.11580 [V]. First systematic study on vLLM: verification by the target dominates cost; large gap between measured and theoretical upper-bound speedups.

**Model-free drafts (context, n-gram, retrieval)**
- **LLMA / Inference with Reference** — Yang et al., 2023, arXiv:2304.04487 [V]. Copies spans from in-context references and verifies in parallel; >2x where output overlaps the reference.
- **Prompt Lookup Decoding** — Saxena, Nov 2023, github.com/apoorvumang/prompt-lookup-decoding [V, repo README]. n-gram string match against the prompt as the draft; 2–4x on input-grounded tasks, ~2.4x average on summarisation/context-QA (Mistral-7B, A100).
- **PLD+** — Somasundaram et al., 2024, arXiv:2412.01447 [V]. Uses attention/hidden-state artifacts to pick the copy span for input-guided tasks.
- **REST: Retrieval-Based Speculative Decoding** — He et al., 2023, arXiv:2311.08252 [V; V-body]. Suffix-array datastore of a *human* corpus; 1.62–2.36x on 7B/13B. Datastore-size table (CodeLlama-7B, HumanEval, The Stack): 0.9 GB → 27 GB gives mean tokens/step 1.96 → 2.65 and speedup 1.83x → 2.36x; retrieval 0.2 → 0.7 ms.
- **ANPD (Adaptive N-gram Parallel Decoding)** — Ou et al., 2024, arXiv:2404.08698 [V]. Context-adaptive n-gram drafter; up to 3.67x.
- **The N-Grammys** — Stewart et al., 2024, arXiv:2411.03786 [V]. Learning-free batched n-gram drafts taken from model weights and context; target token is often in the n-gram top-k. No headline number in abstract.
- **Token Recycling** — Luo et al., 2024, arXiv:2408.08696 [V]. Stores candidate tokens seen during decoding in an adjacency matrix; ~2x with <2 MB extra storage.
- **SAM-Decoding** — Hu et al., 2024, arXiv:2411.10666 [V]. Suffix automaton over a corpus plus the live sequence; exact longest-suffix match in O(1) amortised; 18%+ faster than other retrieval SD on Spec-Bench.
- **SuffixDecoding** — Oliaro et al., 2024 (v3 2025), arXiv:2411.04975 [V; V-body]. Global suffix tree over *previous inference outputs* plus a per-request tree; up to 5.3x on agentic workloads. Mean accepted tokens/step: 6.2–7.8 on AgenticSQL/SWE-Bench but only 1.75 on open-ended Spec-Bench. Tree of 20K entries / 572M tokens = 6.15 GB, ~12 µs lookup per speculated token.
- **SSSD: Simply-Scalable Speculative Decoding** — Marzollo et al., 2024, arXiv:2411.05894 [V; V-body]. Suffix-array datastore (512M tokens ≈ 4 GB per sub-index, 13–18 GB used) that is "continuously updated with the model's own outputs"; up to 2.9x latency reduction.
- **CREST** — Ho et al., 2024, arXiv:2408.04678 [V]. Compacts the REST datastore: same accepted length with 10.6–13.5x less storage.
- **DReSD** — Gritta et al., 2025, arXiv:2502.15572 [V]. Dense retrieval drafts: 87% higher acceptance rate, 65% longer accepted spans, 19% faster than REST.
- **RASD** — Quan et al., 2025, arXiv:2503.03434 [V]. Fuses a retrieval tree with a draft-model tree. A search snippet says acceptance length grows with datastore size [U for the curve].
- **CopySpec** — Dumitru et al., 2025, arXiv:2502.08923 [V]. Copies repeated spans from chat history; up to 3.08x on redundant second turns.
- **READER** — Divilkovskiy et al., 2025, arXiv:2508.09072 [V]. Short-term trie plus long-term suffix-array datastore; up to 6.13x single-prompt.
- **Goose** — Jin et al., Apr 2026, arXiv:2604.02047 [V]. Context n-gram matches vs prior-forward-pass statistics differ ~6x in acceptance rate; anisotropic trees give 1.9–4.3x lossless.
- **Trajectory-Retrieval SD (TLAR)** — Dai & Dong, Oct 2026, arXiv:2610.07350 [V]. Retrieves from the model's *own current trajectory* for long chain-of-thought; reuse is trajectory-specific.
- **CalTree-LR (Frequencies Rank, Probabilities Allocate)** — Wang et al., Dec 2026, arXiv:2612.31111 [V]. n-gram counts rank continuations correctly but misallocate the draft budget; 29-parameter calibrator trained on replays of target outputs gives 2.6–6.5% more tokens per verification pass than SSSD.
- **An Empirical Study of SD on Software Engineering Tasks** — Li et al., Apr 2026, arXiv:2604.26469 [V]. Benchmarks model-free and model-based SD on repository-level and agentic tasks.

**Model-based drafts (context for comparison)**
- **Draft & Verify** (arXiv:2309.08168), **Medusa** (2401.10774), **EAGLE / EAGLE-2 / EAGLE-3** (2401.15077, 2406.16858, 2503.01840), **Lookahead Decoding** (2402.02057; 1.8x on MT-bench), **Sequoia** (2402.12374), **Spec-Bench survey** (2401.07851) — all [V] for existence.

**Semi-parametric / copy generation (not lossless)**
- **NEST** — Li et al., 2024, arXiv:2405.19325 [V]. Token-level retrieval plus span copying with approximate verification; 1.8x on Llama-2-Chat 70B. Changes the output distribution.
- **Copy Is All You Need (CoG)** — Lan et al., 2023, arXiv:2307.06962 [V]. Generation as phrase copy-and-paste from an indexed corpus; better quality than a token LM on WikiText-103.
- **Infini-gram** — Liu et al., 2024, arXiv:2401.17377 [V]. Suffix-array ∞-gram over 5 trillion tokens; 47% next-token accuracy alone. **Infini-gram mini** — Xu et al., 2025, arXiv:2506.12229 [V]. FM-index at 44% of corpus size.

**SPECIFIC QUESTION A — self-distilled datastore and its scaling.** Prior work exists on both halves, but not the clean combination.
- *Datastore from the model's own generations:* SuffixDecoding (previous inference outputs), SSSD (live update with own outputs), CalTree-LR (replays of target greedy outputs, 1024 completions), TLAR (current trajectory). SSSD reports "up to a 35% increase in correct token predictions when using model-generated data" versus dataset text (Fig. 5c, Qwen3-14B, MT-Bench) [V-body].
- *Scaling with size:* REST gives the only exact table found (human corpus): +0.69 tokens/step over a 30x size increase, i.e. about +0.14 per doubling. SSSD says speedup grows "approximately logarithmic" in accumulated tokens: 1.1–1.23x cold start, 1.4–1.8x after ~1,000 conversations. SuffixDecoding Fig. 8 varies the tree from 256 to 10,000 outputs: speedup rises, acceptance rate roughly flat; no numbers in text.
- REST's limitations section proposes an LLM-generated datastore but does not test it.

**Gap / what is NOT established.** No paper found reports an acceptance-length-vs-size law for a datastore built *only* from the target model's own generations, at 10^9–10^12 tokens, on open-ended text. All evidence points to logarithmic growth and to large gains only on repetitive (agentic, code-edit, SQL) workloads; on open-ended chat, retrieval drafts accept ~1.7–2.7 tokens per step. Nothing is reported for sub-1B targets or for laptop CPUs, where verification cost and retrieval latency trade off differently. Lossless SD cannot exceed (accepted tokens per pass) × (target single-pass rate), so it does not by itself reach 10,000 tok/s.

---

## 2. Memory / lookup-augmented LMs (parameters decoupled from per-token compute)

**Hashed n-gram tables next to a neural core**
- **Strategies for Training Large Scale Neural Network Language Models (RNNME)** — Mikolov, Deoras, Povey, Burget, Černocký, ASRU 2011, pp. 196–201 [S: MSR and BUT records]. RNN jointly trained with a hash-based maximum-entropy n-gram model; ~10% relative WER reduction vs a 4-gram trained on 400M tokens. "Direct connections" wording not re-read in the PDF [U for that detail].
- **LookupLM** — Huang et al., 2021, arXiv:2104.04552 [V]. Extra embedding table keyed by the previous n-gram, scaled to ~1B parameters at constant FLOPs; gain "comparable to scaling up the baseline by 6.2x" FLOPs; long-tail WER −23.4%.
- **N-Grammer** — Roy et al., 2022, arXiv:2207.06366 [V]. Latent n-gram embeddings from clustered token embeddings; beats Transformer and Primer on C4.
- **N-gram Is Back (residual learning)** — Li et al., 2022, arXiv:2210.14431 [V]. Neural LM fits the residual of an n-gram LM; n-gram is swappable for domain adaptation.
- **Byte Latent Transformer** — Pagnoni et al., 2024, arXiv:2412.09871 [V; V-body]. Hash n-gram embeddings for byte n-grams n=3..8, 500,000 hashes each.
- **SCONE: Scaling Embedding Layers in Language Models** — Yu et al., 2025, arXiv:2502.01637 [V]. Contextual n-gram embeddings learned by a side model, served from off-accelerator storage; a 1B accelerator-resident model beats a 1.9B baseline at about half the FLOPs.
- **Engram: Conditional Memory via Scalable Lookup** — Cheng et al. (DeepSeek), Jan 2026, arXiv:2601.07372 [V]. Hashed n-gram tables with contextual gating, scaled to 27B parameters; beats iso-parameter, iso-FLOPs MoE (MMLU +3.4, BBH +5.0, HumanEval +3.0); U-shaped allocation law between MoE and memory.
- **Scaling Embeddings Outperforms Scaling Experts (LongCat-Flash-Lite)** — Liu et al., Jan 2026, arXiv:2601.21204 [V]. 68.5B-parameter model, ~3B activated, >30B parameters in embeddings; paired with speculative decoding for speed.
- **Chorus n-gram module study (Bigger Model or Bigger Table?)** — Kocur, Nov 2026, arXiv:2611.34725 [V]. Hashed bigram/trigram tables as large as the backbone make a model equal to a plain one 1.34x its size at 16M and 1.16–1.20x at 107–349M; "each added parameter replaces at most about a third of a backbone parameter"; proper LR tuning of the baseline cuts the gain by 34–54%.
- **N-gram PLE (Many Sites, Rich Gates)** — Tarjan, Dec 2026, arXiv:2612.13575 [V]. Per-layer n-gram-keyed embeddings with hidden-state gates: +5.4 points on an 11-task average over a dense 1B base vs +0.7 for an equal-size Engram; prototype shows the tables "can live on SSD".
- **Byte Language Models** — Wang et al., Oct 2026, arXiv:2610.05978 [V]. Byte Transformers with hash embeddings beat subword models as size scales; 3.4x more accepted speculative tokens than subword models.
- **Community: Qwen3.8-Flash-Next GGUF thread** — HF discussion #23, Aug–Sep 2026 [S]. Users page a per-layer n-gram/PLE table (~27 GiB; figures inconsistent in thread) from NVMe via mmap: 3–4 tok/s generation before tuning, 8–10 tok/s after, on i9-12900HK + 16 GB GPU.

**Learned key-value memories**
- **kNN-LM** — Khandelwal et al., 2019, arXiv:1911.00172 [V]. Interpolates LM with nearest-neighbour datastore; WikiText-103 perplexity 15.79 (−2.9) with no training. **Efficient kNN-LM** (2109.04212, up to 6x faster) and **RetoMaton** (2201.12431, saves up to 83% of searches) [V].
- **Large Memory Layers with Product Keys** — Lample et al., 2019, arXiv:1907.05242 [V]. Product-key lookup; a 12-layer model with memory beats a 24-layer baseline and is twice as fast.
- **Memory Layers at Scale** — Berges et al. (Meta), 2024, arXiv:2412.09764 [V]. Up to 128B memory parameters, 1T training tokens, base models up to 8B.
- **Mixture of a Million Experts (PEER)** — He, 2024, arXiv:2407.04153 [V]. Product-key retrieval over >1M single-neuron experts; better performance-compute trade-off than dense FFW.
- **UltraMem** (Huang et al., 2024, arXiv:2411.12364; 20M memory slots) and **UltraMemV2** (2025, arXiv:2508.18756; parity with 8-expert MoE, 2.5B activated of 120B total) [V].
- **Pretraining with Hierarchical Memories** — Pouransari et al. (Apple), 2025, arXiv:2510.02375 [V]. A 160M model plus an 18M memory fetched from a 4.6B bank matches a regular model >2x its size; memories scaled past 21B.
- **Memory Decoder** — Cao et al., 2025, arXiv:2508.09874 [V]. Pretrained plug-in memory replacing kNN retrieval; −6.17 perplexity average on three domains.
- **LLM in a Flash** — Alizadeh et al. (Apple), 2023, arXiv:2312.11514 [V]. Sparsity-aware loading from flash; models up to 2x DRAM, 4–5x (CPU) and 20–25x (GPU) faster than naive loading.
- **Hash Embeddings** (Svenstrup et al., 2017, arXiv:1709.03933) and **fastText subword n-grams** (Bojanowski et al., 2016, arXiv:1607.04606) [V] — origin of hashed n-gram bucket embeddings.

**Shortlist / candidate softmax**
- **On Using Very Large Target Vocabulary for NMT** — Jean et al., 2014/2015, arXiv:1412.2007 [V]. Decodes over a small candidate subset of the target vocabulary.
- **Vocabulary Manipulation for NMT** — Mi et al., 2016, arXiv:1605.03209 [V]. Per-sentence candidate vocabulary from translation tables; +1 BLEU over Jean et al.
- **Vocabulary Selection Strategies for NMT** — L'Hostis, Grangier, Auli, 2016, arXiv:1610.00072 [V]. CPU decoding time cut by up to 90%.
- **Speeding Up NMT Decoding by Shrinking Run-time Vocabulary** — Shi & Knight, ACL 2017, aclanthology.org/P17-2091 [S: ACL record]. Word-alignment candidates give 2x on GPU; LSH works on CPU, not GPU.
- **Schwenk-style shortlist** (neural LM over the most frequent words, back-off n-gram for the rest; ~2007) [S: lecture notes; primary paper not fetched, U for ID].
- **Adaptive softmax** (Grave et al., 2016, arXiv:1609.04309), **FGD** (Zhang et al., 2018, arXiv:1806.04189), **L2S / Learning to Screen** (Chen et al., 2018, arXiv:1810.12406; 20.4x softmax speedup at 98.9% P@1), **Deep Networks with Large Output Spaces** (Vijayanarasimhan et al., 2014, arXiv:1412.7479), **SLIDE** (Chen et al., 2019, arXiv:1903.03129) [V].
- **VocabTrim** — Goel et al., 2025, arXiv:2506.22694 [V]. Prunes the *drafter's* output vocabulary in speculative decoding; +16% speedup for Llama-3.2-3B.
- **Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input** — Sun, Dec 2026, arXiv:2612.23074 [V]. Scores K lexicon candidates with a causal LM instead of the full vocabulary (IME setting).

**SPECIFIC QUESTION B — hashed n-gram tables + tiny core + n-gram-successor shortlist softmax.**
- Part (i), hashed n-gram tables feeding a small neural core, is heavily occupied: RNNME (2011), LookupLM (2021), N-Grammer, BLT, SCONE, Engram, LongCat-Flash-Lite, Chorus, N-gram PLE, and it is shipping in open-weight models in 2026.
- Part (ii), a reduced output set, is old in NMT (candidates from alignments or co-occurrence) and in ASR (frequency shortlist); in LLMs only screening methods (L2S, FGD) and drafter-vocabulary pruning (VocabTrim) were found.
- **No work found combines them**, i.e. uses the n-gram successor list of the current context as the per-step candidate set so that a hashed-table LM computes its softmax over ~64 tokens. Two web searches and two arXiv API queries returned nothing; this is absence of evidence from a limited search, not proof of novelty. Closest: Shi & Knight (alignment candidates), L2S (learned context clusters → candidate sets), The N-Grammys (target token is often in n-gram top-k, used for drafting not for the softmax).

**Gap / what is NOT established.** Input-side n-gram memory is established and gives bounded returns (Chorus: ≤ ~1/3 backbone parameter per table parameter; equivalent to a 1.16–1.34x larger model). Nobody reports the *output-side* cost in a tiny-core regime, where a 32k–150k-way softmax can dominate per-token compute, nor the recall of n-gram successor lists against a neural LM's top-1/top-p as a function of list length and table size. SSD-resident tables are shown only as a prototype (N-gram PLE) and in community threads; no tokens/s for table paging on a 4-core laptop.

---

## 3. Multiplication-free / lookup-table inference

- **MADDNESS: Multiplying Matrices Without Multiplying** — Blalock & Guttag, 2021, arXiv:2106.10860 [V]. Learned hash encoders plus table lookups; "often runs 100x faster than exact matrix products and 10x faster than current approximate methods" when one matrix is known ahead of time.
- **Bolt** — Blalock & Guttag, 2017, arXiv:1706.10283 [V]. Fast vector quantisation; approximate dot products up to 10x faster.
- **LUT-NN** — Tang et al., 2023, arXiv:2302.03213 [V]. Differentiable centroid learning plus table lookup; FLOPs ≤16x, latency ≤6.8x, model size ≤7x lower on vision/speech/NLP models (not LLMs).
- **Stella Nera** — Schönleber et al., 2023, arXiv:2311.10207 [V]. MADDNESS hardware accelerator: 161 TOp/s/W at 0.55 V, 25x better than conventional MatMul accelerators; 92.5% CIFAR-10.
- **PECAN** — Ran et al., 2022, arXiv:2208.13571 [V]. Product-quantised content-addressable network, multiplication-free variant. No headline number in abstract.
- **Look-ups Are Not (Yet) All You Need** — McCarter & Dronen, 2022, arXiv:2207.05808 [V]. Negative-leaning result: replacing whole networks with MADDNESS-style lookups loses too much accuracy.
- **DeepGEMM** — Ganji et al., 2023, arXiv:2304.09049 [V]. LUT kernels for 2-bit CPU inference; up to 1.74x over 8-bit QNNPACK on x86.
- **Fast Feedforward Networks** — Belcak & Wattenhofer, 2023, arXiv:2308.14711 [V]. Tree-structured conditional execution; up to 220x faster than feedforward layers; 1% of neurons keeps 94.2% of ViT performance.
- **UltraFastBERT (Exponentially Faster Language Modelling)** — Belcak & Wattenhofer, 2023, arXiv:2311.10770 [V]. Uses 12 of 4095 neurons per layer (0.3%); 78x CPU speedup of the feedforward part over an optimised baseline. Encoder only; attention untouched.
- **T-MAC** — Wei et al., 2024, arXiv:2407.00088 [V]. LUT-based kernels for low-bit LLMs on CPU: up to 4x throughput vs llama.cpp; BitNet-b1.58-3B at 30 tok/s on one core and 71 tok/s on eight cores of an M2 Ultra, 11 tok/s on Raspberry Pi 5.
- **bitnet.cpp** — Wang et al., 2024/2025, arXiv:2410.16144 and 2502.11880 [V]. Lossless ternary kernels for BitNet b1.58 on CPU.
- **LUT Tensor Core** (Mo et al., 2024, arXiv:2408.06003), **LUT-DLA** (Li et al., 2025, arXiv:2501.10658; 1.4–7.0x power efficiency), **T-MAN** (Wei et al., 2025, arXiv:2511.11248; 3.1x decoding on NPUs), **Vec-LUT** (Li et al., 2025, arXiv:2512.06443) [V] — LUT kernels and accelerators for low-bit LLMs.
- **LUT-LLM** — He et al., Nov 2025, arXiv:2511.06174 [V]. First FPGA accelerator running a 1B+ LLM with vector-quantised, memory-based computation (activation-weight co-quantisation). Headline speed/energy numbers not captured [U].
- **FairyFuse** — Zuo et al., Apr 2026, arXiv:2604.20913 [V]. Multiplication-free ternary CPU inference with fused AVX-512 masked add/sub and no table lookups; argues VPSHUFB LUT kernels suffer indirect accesses.
- **RegLUT** — Tran & Do, Dec 2026, arXiv:2612.08817 [V]. Shows on Apple M1 a 4-bit multiply kernel "can beat the best batched LUT kernel on every weight shape"; fixes it with register-blocked L1-sized tables.
- **MLP Cache** — Yang et al., Dec 2026, arXiv:2612.02874 [V]. Post-hoc cache replaces 24–28% of MLP calls in cached layers of Qwen3.5-9B; 1.20x faster decoding with 1.2 GiB cache, 1.38x with ~8 GiB (−3 points accuracy).
- **Weightless networks:** **ULEEN** (Susskind et al., 2023, arXiv:2304.10618; MNIST at 14.3M inferences/s on FPGA), **Differentiable Weightless NNs** (Bacellar et al., 2024, arXiv:2410.11112), **Deep Differentiable Logic Gate Networks** (Petersen et al., 2022, arXiv:2210.08277) [V]. WiSARD original (Aleksander et al., 1984) [U, not fetched].

**Gap / what is NOT established.** No work shows a PQ/MADDNESS-style LUT replacement of full LLM matmuls on a commodity CPU at preserved generation quality; LUT-LLM needs an FPGA and UltraFastBERT is an encoder. For low-bit LLMs, LUT kernels give ≤ ~4x over llama.cpp and are now contested by plain SIMD kernels (FairyFuse, RegLUT). Weightless/logic-gate networks are demonstrated on MNIST/CIFAR-scale classification only. Table lookups are memory-bandwidth and cache bound, the same wall as dense decode.

---

## 4. Hierarchical / patch-level generation

- **Hierarchical Multiscale RNN** — Chung, Ahn, Bengio, 2016, arXiv:1609.01704 [V]. Learns latent boundaries and updates higher layers only at boundaries.
- **Hourglass (Hierarchical Transformers Are More Efficient LMs)** — Nawrot et al., 2021, arXiv:2110.13711 [V]. Downsample/upsample token stack; better enwik8 efficiency.
- **Efficient Transformers with Dynamic Token Pooling** — Nawrot et al., 2022, arXiv:2211.09761 [V]. Learned variable-length segments; faster and more accurate than fixed pooling. No headline number in abstract.
- **MegaByte** — Yu et al., 2023, arXiv:2305.07185 [V]. Global patch model plus local byte model for million-byte sequences; claims improved decoding parallelism. Specific generation-speed figure not in abstract [U].
- **SpaceByte** (Slagle, 2024, arXiv:2404.14408) and **MrT5** (Kallini et al., 2024, arXiv:2410.20771) [V] — dynamic byte patching / token deletion.
- **Block Transformer** — Ho et al., 2024, arXiv:2406.02657 [V]. Global block decoder plus local token decoder; "10–20x inference throughput compared to vanilla transformers with equivalent perplexity" (batched GPU throughput).
- **Better & Faster LLMs via Multi-token Prediction** — Gloeckle et al., 2024, arXiv:2404.19737 [V]. 4-token heads; up to 3x faster inference via self-speculation; +12% HumanEval at 13B.
- **Patch-Level Training** — Shao et al., 2024, arXiv:2407.12665 [V]. Halves training cost; inference stays token-level.
- **Byte Latent Transformer** — Pagnoni et al., 2024, arXiv:2412.09871 [V; V-body]. Entropy-based dynamic patches, up to 8B parameters; "up to 50% fewer flops at inference" at average patch size 6–8 bytes.
- **Large Concept Models** — LCM team (Meta), 2024, arXiv:2412.08821 [V]. Autoregression over SONAR sentence embeddings; 1.6B and 7B models. No throughput claim in abstract.
- **Hierarchical Autoregressive Transformers** — Neitemeier et al., 2025, arXiv:2501.10322 [V]. Byte + word level, up to 7B; matches subword models, more robust.
- **H-Net (Dynamic Chunking)** — Hwang et al., 2025, arXiv:2507.07955 [V]. Learned end-to-end chunking; nearly 4x data efficiency on DNA.
- **Set Block Decoding** — Gat et al. (Meta), 2025, arXiv:2509.04185 [V]. Fine-tuned Llama-3.1 8B / Qwen-3 8B sample several future tokens per pass; 3–5x fewer forward passes at equal quality.
- **Continuous Autoregressive Language Models (CALM)** — Shao et al., Oct 2025, arXiv:2510.27688 [V]. Autoencoder packs K tokens into one vector (>99.9% reconstruction); K-fold fewer generative steps.
- **PHOTON** — Ichikawa et al., Dec 2025, arXiv:2512.20687 [V]. Hierarchical latent streams with bounded local decoders; up to 10^3x higher throughput *per unit memory* (a memory-normalised metric, not raw tok/s).
- **ConceptMoE** — Huang et al., Jan 2026, arXiv:2601.21420 [V]. Token-to-concept merging at ratio R; at R=2, prefill up to 175% and decoding up to 117% faster.
- **Next Concept Prediction (ConceptLM)** — Liu et al., Feb 2026, arXiv:2602.08984 [V]. Discrete-latent concept prediction, 70M–1.5B; quality gains, no speed claim.
- **Fast Byte Latent Transformer** — Kallini et al., May 2026, arXiv:2605.08044 [V]. Estimated memory-bandwidth cost >50% lower than BLT on generation.
- **Scratchpad Patching** — Zheng et al., May 2026, arXiv:2605.09630 [V]. At 16 bytes/patch: 16x smaller KV cache and ~3–4x less inference compute than byte-level baseline.
- **Hierarchical Latent Prediction for LMs** (Shi et al., Aug 2026, arXiv:2608.05806) and **Going Deeper With Memories** (Khadangi, Nov 2026, arXiv:2611.05255) [V, existence only].

**Gap / what is NOT established.** Throughput gains are 2–20x and are mostly batched-GPU throughput or FLOP counts; none is a single-stream CPU measurement. The local decoder still runs once per token or byte, so per-token cost has a floor set by the local model plus the output softmax. Quality parity is shown on perplexity and zero-shot tasks at ≤8B; nothing shows hierarchical models holding reasoning/coding quality at patch sizes that would give 100x.

---

## 5. Parallel / non-autoregressive generation

**Models**
- **D3PM** — Austin et al., 2021, arXiv:2107.03006 [V]. Discrete diffusion with structured transition matrices.
- **SEDD** — Lou, Meng, Ermon, 2023, arXiv:2310.16834 [V]. Score-entropy discrete diffusion; perplexity 25–75% lower than prior diffusion LMs; beats GPT-2.
- **MDLM** — Sahoo et al., 2024, arXiv:2406.07524 [V]. Simplified masked diffusion objective. **Discrete Flow Matching** — Gat et al., 2024, arXiv:2407.15595 [V].
- **LLaDA** — Nie et al., 2025, arXiv:2502.09992 [V]. 8B masked diffusion LM competitive with LLaMA3 8B in in-context learning. **Dream 7B** — Ye et al., 2025, arXiv:2508.15487 [V].
- **Mercury** — Inception Labs, 2025, arXiv:2506.17298 [V]. Mercury Coder Mini 1,109 tok/s and Small 737 tok/s on H100 (Artificial Analysis).
- **Mercury 2** — Inception, 24 Feb 2026 [S: vendor]. 1,009 tok/s on NVIDIA Blackwell, 1.7 s end-to-end; "reasoning" diffusion model.
- **Gemini Diffusion** — Google DeepMind, May 2025 [S: vendor page]. 1,479 tok/s sampling speed excluding 0.84 s overhead.
- **DiffusionGemma** — Google, 2026 [S: vendor blog]. Open-weight 26B MoE (4B active): 1000+ tok/s on one H100, 700+ tok/s on an RTX 5090; Google states quality is below standard Gemma 4.
- **Continuous Latent Diffusion LM (Cola DLM)** — Guo et al., May 2026, arXiv:2605.06548 [V]. ~2B hierarchical latent diffusion matched against AR and LLaDA.

**Fewer steps**
- **Jacobi decoding (Accelerating Transformer Inference for Translation via Parallel Decoding)** — Santilli et al., 2023, arXiv:2305.10427 [V]. Fixed-point iteration, exact for greedy; up to 38% speedup, ~2x with more parallel resources.
- **CLLMs** — Kou et al., 2024, arXiv:2403.00835 [V]. Consistency-distilled Jacobi decoding; 2.4–3.4x.
- **SDTT (Self-Distillation Through Time)** — Deschenaux & Gulcehre, 2024, arXiv:2410.21035 [V]. 32–64x fewer steps; at least 32 tokens generated simultaneously.
- **Di4C** (Hayakawa et al., 2024, arXiv:2410.08709), **Duo / The Diffusion Duality** (Sahoo et al., 2025, arXiv:2506.10892), **EDLM** (Xu et al., 2024, arXiv:2410.21357; 1.3x), **ReMDM** (Wang et al., 2025, arXiv:2503.00307) [V].
- **DLM-One** — Chen et al., 2025, arXiv:2506.00290 [V]. One-step continuous diffusion LM: ~500x wall-clock speedup over its multi-step teacher (small benchmark tasks).
- **Fast-dLLM** — Wu et al., 2025, arXiv:2505.22618 [V]. KV cache plus confidence-aware parallel decoding for LLaDA/Dream; up to 27.6x throughput.
- **EB-Sampler** — Ben-Hamu et al., 2025, arXiv:2505.24857 [V]. Entropy-bounded unmasking; 2–3x fewer steps at equal quality. **Self-Speculative Masked Diffusions** — Campbell et al., 2025, arXiv:2510.03929 [V]; ~2x fewer passes.

**Theory**
- **Li & Cai, 2025, arXiv:2505.21400** [V]. v1 title "A convergence theory for diffusion language models: an information-theoretic perspective"; current title "Breaking AR's Sampling Bottleneck: Provable Acceleration via Diffusion Language Models". KL sampling error decays as 1/T and scales linearly with the mutual information between tokens; matching upper and lower bounds up to constants; covers T < L.
- **Theoretical Benefit and Limitation of Diffusion LM** — Feng et al., 2025, arXiv:2502.09622 [V]. Near-optimal *perplexity* in a number of steps independent of length, but for low *sequence error rate* "the required sampling steps must scale linearly with sequence length".
- **Optimal Inference Schedules for Masked Diffusion Models** — Chen, Cong, Li, 2025, arXiv:2511.04647 [V]. Exact characterisation of expected divergence for any schedule; new upper and lower bounds; says Li–Cai bounds are not tight for many classes.
- **Parallelism, Critical Windows, and Separations among dLLMs** — Chen & Wang, Sep 2026, arXiv:2609.20539 [V]. Forward passes scale with dual total correlation for uniform/Gaussian diffusion; Θ̃(√d) vs Ω̃(d) separation against masked diffusion for a constructed family.
- **Serial Depth of Adaptive Parallel Sampling** — Wen et al., Aug 2026, arXiv:2608.25505 [V]. Sharp lower bounds on rounds for a KL budget, valid for all deterministic value-adaptive rules and for learned predictors; depths range from log log n to linear in n.
- **Masked Diffusion as Random Sequential Adsorption** — Baule, Nov 2026, arXiv:2611.07845 [V]. Exactly solvable model for Markov data; error is set by a metric derived from inter-token mutual information; optimal schedules are geodesics.
- **How Much Dependency Can a Marginal Rule See?** — Asadov et al., Nov 2026, arXiv:2611.31990 [V]. The loss of a parallel commit is the conditional total correlation of the committed set; marginal-only predictors are off by ~1 bit (0.74–1.17).
- **Walk Fast but Be Careful** — Bansal et al., Jun 2026, arXiv:2606.22976 [V]. Lowest-entropy unmasking is not uniformly better than random; bisection samplers take logarithmically many steps and are exact for random walks.
- **Train for the Worst, Plan for the Best** — Kim et al., 2025, arXiv:2502.06768 [V]; **Ren et al.**, 2024, arXiv:2410.03601 [V] (first KL bound for τ-leaping).
- "Zhao and Cai 2026" and "Dmitriev et al. 2026" (total-correlation step bounds), cited inside 2608.25505 per a search snippet [U].

**Gap / what is NOT established.** The fastest reported diffusion LMs run ~1,000–1,500 tok/s on H100/Blackwell-class GPUs and 700+ tok/s on an RTX 5090; nothing is reported on a 4 GB GPU or a laptop CPU. Theory now gives matching lower bounds: the error of sampling a set in parallel equals its conditional total correlation, and sequence-level correctness needs steps linear in length in the worst case. No measurement of the total correlation of natural text at scale converts these bounds into an achievable tokens-per-pass figure for reasoning or code.

---

## 6. Compression limits

- **Physics of Language Models Part 3.3: Knowledge Capacity Scaling Laws** — Allen-Zhu & Li, 2024, arXiv:2404.05405 [V]. Models "can and only can store 2 bits of knowledge per parameter, even when quantized to int8"; 7B stores ~14B bits. Synthetic knowledge datasets.
- **How Much Do Language Models Memorize?** — Morris et al., 2025, arXiv:2505.24832 [V]. GPT-style capacity ≈ 3.6 bits per parameter, 500K–1.5B parameter models.
- **Language Modeling Is Compression** — Delétang et al., 2023, arXiv:2309.10668 [V]. Chinchilla 70B compresses ImageNet patches to 43.4% and LibriSpeech to 16.4% of raw size.
- **BitNet b1.58** — Ma et al., 2024, arXiv:2402.17764 [V]. Ternary weights trained from scratch match FP16 at equal size and tokens. **BitNet b1.58 2B4T** — 2025, arXiv:2504.12285 [V]; 2B model, 4T tokens. **BitNet a4.8** — arXiv:2411.04965 [V].
- **GPTQ** — Frantar et al., 2022, arXiv:2210.17323 [V]. 3–4 bits with negligible loss on 175B models.
- **AQLM** — Egiazarian et al., 2024, arXiv:2401.06118 [V; V-body via PV-Tuning/QTIP tables]. Additive quantisation; Llama-2-7B WikiText-2 perplexity 6.64 at 2.02 bits (FP16 5.12).
- **PV-Tuning** — Malinovskii et al., 2024, arXiv:2405.14852 [V; V-body]. Llama-2-7B: 5.84 at 2.02 bits, 8.28 at 1.02 bits; 70B: 3.78 at 2.07 bits, 5.52 at 1.14 bits (FP16 3.12).
- **QTIP** — Tseng et al., 2024, arXiv:2406.11235 [V; V-body]. Trellis-coded quantisation: Llama-2-7B 5.86 at 2 bits, 5.28 at 3, 5.17 at 4; decode 188 tok/s for 2-bit 7B on RTX 6000 Ada (FP16 55.9 tok/s).
- **CALDERA** (Saha et al., 2024, arXiv:2405.18886; low-rank + low-precision), **NestQuant** (Savkin et al., 2025, arXiv:2502.09720; W+KV+A at 4 bits, perplexity 6.6 vs 6.14), **ParetoQ** (Liu et al., 2025, arXiv:2502.02631; learning transition between 2 and 3 bits), **OneBit** (2402.11295), **STBLLM** (2408.01803) [V].
- **SeedLM** — Shafipour et al. (Apple), 2024, arXiv:2410.10714 [V]. Weights as PRNG seeds plus coefficients; better than SOTA at 3–4 bits on Llama 3 70B; ~4x FPGA speedup at 4 bits.
- **Sub-1-bit:** **LittleBit** (Lee et al., 2025, arXiv:2506.13771; down to 0.1 bits per weight, Llama2-13B under 0.9 GB, 0.1 BPW beats prior methods at 0.7 BPW), **NanoQuant** (Chong et al., Feb 2026, arXiv:2602.06694; post-training sub-1-bit, Llama2-70B compressed 25.8x), **BTC-LLM** (2506.12040), **UltraSketchLLM** (2506.17255; 0.5 bit) [V]. Absolute quality at these rates is far below FP16.
- **Lossless:** **ZipNN** (Hershcovitch et al., 2024, arXiv:2411.05239; often 33%, sometimes >50% smaller), **DFloat11** (Zhang et al., 2025, arXiv:2504.11651; 30% smaller, bit-identical outputs), **NeuZip** (2410.20650), **Huff-LLM** (2502.00922), **ZipLLM** (2505.06252; cross-model dedup) [V].
- **Tensor / low-rank:** **Tensorizing Neural Networks** (Novikov et al., 2015, arXiv:1509.06569; FC layer up to 200,000x, whole VGG up to 7x), **TensorGPT** (2307.00526; embeddings only), **CompactifAI** (Tomut et al., 2024, arXiv:2401.14109; −93% memory with quantisation, −70% parameters, 2–3% accuracy drop), **LASER** (Sharma et al., 2023, arXiv:2312.13558) [V].

**Gap / what is NOT established.** Usable post-training floors sit near 2 bits per weight (perplexity +14% at 7B, +21% at 70B); ~1 bit costs +62–77% perplexity; sub-1-bit results exist but without evidence of preserved reasoning/coding. The 2 and 3.6 bits-per-parameter capacity figures are for memorisation on synthetic or random data, not a bound on useful capability per bit. Lossless coding saves ~30% only. Nothing supports a ≥100x size reduction at preserved capability; a 2.8T-parameter model (1.4 TB at 4 bits) would still be ~700 GB at 2 bits per weight.

---

## 7. Computation elimination

- **Deja Vu** — Liu et al., 2023, arXiv:2310.17157 [V]. Predicts input-dependent sparse heads/neurons; OPT-175B latency >2x lower than FasterTransformer, >6x vs Hugging Face.
- **ReLU Strikes Back** — Mirzadeh et al. (Apple), 2023, arXiv:2310.04564 [V]. ReLU-fied LLMs; up to 3x less inference computation.
- **ProSparse** — Song et al., 2024, arXiv:2402.13516 [V]. 89.32% activation sparsity on LLaMA2-7B at comparable quality. **CATS** (2404.08763; ~15% latency gain at 50% sparsity), **R-Sparse** (2504.19449; 43% end-to-end gain at 50% sparsity), **Polar Sparsity** (2505.14884; up to 2.2x batched), **Spark Transformer** (You et al., 2025, arXiv:2506.06644; 8% of FFN neurons active, 2.5x fewer FLOPs, 1.79x CPU decode) [V].
- **PowerInfer** — Song et al., 2023, arXiv:2312.12456 [V]. Hot/cold neuron split across GPU/CPU; up to 11.69x over llama.cpp on an RTX 4090. **PowerInfer-2** — Xue et al., 2024, arXiv:2406.06282 [V]; 47B model at 11.68 tok/s on a smartphone.
- **LLM in a Flash** — arXiv:2312.11514 [V] (see topic 2).
- **CALM: Confident Adaptive Language Modeling** — Schuster et al., 2022, arXiv:2207.07061 [V]. Per-token early exit; potential speedup up to 3x.
- **LayerSkip** — Elhoushi et al. (Meta), 2024, arXiv:2404.16710 [V]. Early-exit training plus self-speculative verification; 2.16x summarisation, 1.82x coding.
- **AdaInfer** (Fan et al., 2024, arXiv:2403.02181; 17.8% of layers pruned on average), **Mixture-of-Depths** (Raposo et al., 2024, arXiv:2404.02258; up to 50% faster per step) [V].
- **KnapSpec** (Cha et al., Feb 2026, arXiv:2602.20217; up to 1.47x) and **ConfLayers** (Amer et al., Apr 2026, arXiv:2604.14612; ~1.4x per search snippet [U for number]) [V] — layer-skipping self-speculation.
- **The Diminishing Returns of Early-Exit Decoding in Modern LLMs** — Wei et al., Mar 2026, arXiv:2603.23701 [V]. Early-exit potential falls across newer model generations; MoE and SSMs have less than dense transformers.
- **Cascades / routing:** **FrugalGPT** (Chen et al., 2023, arXiv:2305.05176; up to 98% cost reduction at matched quality), **RouteLLM** (Ong et al., 2024, arXiv:2406.18665; >2x cost reduction), **Language Model Cascades** (Gupta et al., 2024, arXiv:2404.10136), **Faster Cascades via Speculative Decoding** (2405.19261), **Tandem Transformers** (2402.08644; 1.16x) [V].

**Gap / what is NOT established.** Every verified technique yields 1.2–3x on generation, or up to ~12x only against an out-of-memory baseline. None compounds to orders of magnitude, and the 2026 evidence says early exit is getting weaker in modern models. Sparsity results rely on custom kernels and mostly on ReLU-retrained models; no result on a 4-core AVX2 CPU with a 4 GB GPU.

---

## 8. Throughput baselines on consumer hardware

**Measured, consumer**
- **GTX 1650 4 GB laptop (Ryzen 7 4800H, 16 GB)** — github.com/akilito446/edge-llm-lab [S: measured, llama.cpp b11669, CUDA, all layers on GPU]. Qwen2.5-3B Q4_K_M: 44.1 tok/s decode, 178.2 tok/s prefill (median of 3, 128 tokens).
- **llama.cpp CUDA scoreboard** — github.com/ggml-org/llama.cpp/discussions/15013 [S: community llama-bench]. Llama-2-7B Q4_0, tg128: GTX 1660 6 GB 41.4 t/s; GTX 1060 6 GB 28.2 t/s; Quadro P1000 4 GB 14.0 t/s; RTX A1000 6 GB laptop 39.0 t/s; RTX 5090 300.4 t/s (fastest). No GTX 1650 / 1650 Ti row found.
- **SmolLM2-135M** — llama.cpp, one CPU thread, Apple M4 Max, Q4_0: ~504 tok/s decode, ~1,250 tok/s prefill [S: go-wasmcontainers/gpu issue #59, Nov 2026]. MetriLLM: 241 tok/s on M4 MacBook Air (F16); 39.3 tok/s on Intel i5-5300U laptop (runtime not stated) [S]. CPU-only VM, llama.cpp server, Q4_K_M: 28.6 tok/s median [S].
- **Llama 3.2 3B, CPU only** — geerlingguy/ai-benchmarks [S: measured]. Intel N150 (4 cores) 9.06 tok/s; Raspberry Pi 5 4.6–4.9 tok/s; RTX 4090 334.7 tok/s.
- **BitNet-b1.58-3B on CPU** — T-MAC, arXiv:2407.00088 [V]. 30 tok/s on one core, 71 tok/s on eight cores (M2 Ultra); 11 tok/s on Raspberry Pi 5.
- **2-bit Llama-2-7B on a workstation GPU** — QTIP, arXiv:2406.11235 [V-body]. 188 tok/s at batch 1 on RTX 6000 Ada.
- **DiffusionGemma on RTX 5090** — 700+ tok/s [S: vendor]. Highest single-stream consumer-GPU figure found for a non-trivial model.
- **The Brain That Goes Quiet** — Jo, Jun 2026, arXiv:2606.12154 [V]. 1B-class model streams at 226–237 tok/s on an 8 GB-GPU laptop; "131 tok/s" is an end-to-end figure for a precomputed knowledge store, not general generation.
- **Pipeline-Native Transformers / cflow** — Poperszky, Aug 2026, arXiv:2608.23841 [V]. States single-token CPU decode is bandwidth bound (~50 GB/s vs ~1 TFLOP/s); 30.9B MoE at 5.94 tok/s on a 32-vCPU server vs llama.cpp 4.75.

**Estimates only (not measurements)**
- TinyLlama 1.1B on GTX 1650: 30–50 tok/s (SitePoint) and 60–70 tok/s (InsiderLLM) [U: both labelled estimates]. Qwen2.5-0.5B on M1: 95.6 t/s (llamaperf, page not retrievable) [U].
- Any llama.cpp figure for the i5-10300H itself: none found [U].
- An 8.5M-parameter model at ~3,922 tok/s on one edge-CPU core (attributed by a search snippet to Pearl-Chat, arXiv:2610.22529; the fetched abstract was truncated before any such number) [U].

**Non-consumer references**
- **Taalas HC1** (Feb 2026) [S: vendor plus press tests]. Llama 3.1 8B hard-wired in silicon: ~17,000 tok/s per user claimed (16,960 quoted), 15,000–16,000 observed in the public demo; aggressive 3–6-bit quantisation with a visible quality cost.
- **Cerebras** [S]. >2,600 tok/s on Llama 4 Scout (2025, Artificial Analysis); 981 tok/s on Kimi K2.6 (May 2026). gpt-oss-120B figures of 2,700–3,000 tok/s conflict between sources [U].
- **Groq** 600–840 tok/s on Llama 3.3 70B [U: aggregator only]. **SambaNova** 1,000 tok/s on Llama 3 8B (2024) [S].
- **Mercury / Mercury 2 / Gemini Diffusion**: 1,109, 1,009 and 1,479 tok/s (see topic 5).

**Has anyone credibly reported 10,000 tok/s single-stream on a laptop for a non-trivial model?** No. The only ≥10k tok/s single-stream reports found are Taalas HC1 (custom ASIC, 8B) and toy models. The best laptop/consumer figures are ~500 tok/s for a 135M model on one M4 Max core and 700+ tok/s for a 4B-active diffusion model on an RTX 5090.

**Gap / what is NOT established.** No published llama-bench row for the exact target (i5-10300H, GTX 1650 Ti) at any model size; the project must measure its own baselines. Extrapolating from the bandwidth argument (tokens/s ≈ usable memory bandwidth ÷ bytes touched per token), 10,000 tok/s on a ~30–40 GB/s laptop needs ≤ ~3–4 MB of weights touched per token, which is an inference from 2608.23841's framing, not a measured result.

---

## 9. Out-of-core / SSD-backed inference of very large models

- **FlexGen** — Sheng et al., 2023, arXiv:2303.06865 [V]. LP-scheduled GPU/CPU/disk offload plus 4-bit compression: OPT-175B on one 16 GB GPU at 1 token/s *aggregate* with effective batch size 144 (throughput, not interactive latency).
- **AirLLM** — github.com/lyogavin/airllm, 2023–2026 [S: README]. Layer-by-layer loading: Llama 3 70B in ~4 GB VRAM without quantisation, Llama 3.1 405B in ~8 GB, DeepSeek-V3 671B in ~12 GB, Kimi K3 (2.8T) under 4 GB (2026 update). README gives no tokens/s. Community reports: ~13–35 s per token for 70B, ~0.07 tok/s on an M2 laptop [S/U].
- **llama.cpp mmap, DeepSeek-R1 671B** — HF unsloth/DeepSeek-R1-GGUF discussion #13, Jan 2025 [S: measured]. Q2_K_XL (~212 GiB) on 96 GB RAM + 24 GB VRAM + Gen5 NVMe: 1.1–1.45 tok/s single stream (8 experts), 1.8–2.3 tok/s with experts forced to 4, ~2.1 tok/s aggregate over 8 parallel streams; ~0.3 tok/s with swap instead of mmap.
- **Expert-aware SSD streaming for MoE** — llama.cpp discussion #27149, Aug–Dec 2026 [S: prototype, not merged]. Qwen3-30B-A3B on a 16 GB M1 with ~2 GB RAM: 0.9 tok/s full-layer baseline, 4.7 tok/s (simulated compute) reading 31 MB instead of 263 MB per layer; CPU ceiling 4.4 tok/s; cache hit rate 42% calibrated vs 6% random.
- **PowerInfer-2** — arXiv:2406.06282 [V]. 47B model at 11.68 tok/s on a smartphone using neuron clusters and flash I/O.
- **Cambricon-LLM** — Yu et al., 2024, arXiv:2409.15654 [V]. NPU plus in-flash compute chiplet (simulated hardware): 70B at 3.44 tok/s, 7B at 36.34 tok/s; 22–45x over flash offloading.
- **MoE offloading:** **EdgeMoE** (2308.14352), **MoE-Infinity** (2401.14361; 3.1–16.7x per-token latency), **Fiddler** (2402.07033; 1.26x), **HOBBIT** (2411.01433; up to 9.93x) [V].
- **FlexInfer** (Du et al., 2025, arXiv:2503.03777; up to 12.5x over existing offloading), **Active-Weight Swapping between DRAM and Flash** (Jia et al., 2025, arXiv:2504.08378), **Neuralink** (Wang et al., 2024, arXiv:2410.19274, formerly listed as "Ripple"; 1.49x on smartphones) [V].
- **prima.cpp** — Li et al., 2025, arXiv:2504.08791 [V]. Home cluster of four devices: 70B at 674 ms/token; 32B with speculative decoding at 26 tok/s. Multi-device, so outside the single-laptop constraint.
- **Petals** — Borzunov et al., 2022, arXiv:2209.01188 [V]. BLOOM-176B at ~1 step/s over volunteer GPUs. Distributed, not local.
- **Kimi K3** — Moonshot AI, weights released July 2026 [S: vendor blog and mirrors]. 2.8T parameters, 104B activated, ~1.4 TB at native MXFP4. The first open multi-terabyte-class target.

**Gap / what is NOT established.** Measured single-stream rates for ≥100B models out of core are 0.03–2.3 tok/s on machines with far more RAM than the target; no tokens/s exists for any TB-scale model on a consumer machine (AirLLM reports only that it loads). A dense model must read every weight per token, so a 1 TB dense model on a 3–7 GB/s SSD is bounded near 0.003–0.007 tok/s. The only route to interactive speed is sparse access (MoE experts, memory/n-gram tables, contextual sparsity), where the bound is bytes actually touched per token plus random-read latency; nobody has published that bound, or a cache-hit model, for a 24 GB RAM laptop.

---

## References that could not be verified in this pass

- WiSARD original (Aleksander et al., 1984) — not fetched.
- Schwenk shortlist neural LM (~2007) — only via lecture notes.
- Mikolov et al. 2011 — bibliographic record and WER figure confirmed; "direct connections" detail not re-read.
- MegaByte generation-speed figure; Leviathan et al. 2–3x figure; LUT-LLM headline numbers; adaptive softmax and FGD speedup numbers; ConfLayers 1.4x.
- RASD datastore-size curve; SuffixDecoding Fig. 8 values (figure only).
- "Zhao and Cai 2026", "Dmitriev et al. 2026" (total-correlation step bounds).
- GTX 1650 tokens/s for sub-2B models (estimates only); llamaperf rows; any i5-10300H measurement.
- Groq 600–840 tok/s; Cerebras gpt-oss-120B figure; Pearl-Chat ~3,922 tok/s attribution.
- AirLLM tokens/s (community anecdotes only); Qwen3.8-Flash-Next table size (thread is inconsistent); Kimi K3 details (not read from the primary model card).

---

## 10. Addendum, session 2 (2026-12-21): prior art for the two-level shortlist output layer (M17, D11)

Searches run from the cloud session with the web-search tool only; arXiv and publisher pages could not be opened from the container, so every entry below is **[S-snippet]**: title/ID/claims as returned by the search engine, not read in full. Treat as leads to verify.

- **Generalizing and Hybridizing Count-based and Neural Language Models** — Neubig & Dyer, EMNLP 2016, arXiv:1606.00499 (ACL D16-1124). One framework (mixtures of distributions over the vocabulary with context-dependent weights) covering n-gram and neural LMs; hybrids that add count-based distributions to a neural softmax; "block dropout" of the easy-to-learn count distributions during training. **Closest work for the count-prior half of D11.** Difference: mixes full-vocabulary distributions; no candidate-restricted head, no escape/tail split, no decoding-cost argument.
- **Lightweight Adaptive Mixture of Neural and N-gram Language Models** — Bakhtin et al., 2018, arXiv:1804.07705. Gating network weighting a neural and an n-gram expert per position. Full-vocabulary mixture.
- **N-gram Is Back** — Li et al., 2022, arXiv:2210.14431. Neural LM fits the residual of an n-gram LM over the full vocabulary.
- **Learning to Screen (L2S)** — Chen, Si, Hsieh, 2018/2019, arXiv:1810.12406. A learned screening model picks a candidate cluster per context; exact softmax inside the set (approximate logits outside); top-k search an order of magnitude faster. **Closest for the shortlist half.** Difference: candidates learned from context vectors, applied post hoc to a trained model, approximation rather than a retrained proper two-level distribution; no count index.
- **CSV-Decode: Certifiable Sub-Vocabulary Decoding** — arXiv:2511.21702. Per-step sub-vocabulary for LLM decoding with an exact top-k certificate and fallback to the full vocabulary when certification fails; candidates from geometric bounds and vocabulary clustering. **Closest for the "exact greedy with tail only on demand" element** (our certificate is the trivial bound P(tail token) ≤ P(ESC), available because the model is trained as a two-level distribution).
- **Adaptive softmax** — Grave et al., arXiv:1609.04309: head/tail clusters fixed by frequency. **Unsupervised vocabulary expansion for RNNLMs in ASR** — arXiv:1806.10306: shortlist softmax with the out-of-shortlist mass redistributed. Schwenk-style shortlists (section 2).
- **Attention-based vocabulary selection for NMT** — arXiv:1706.03824; phrase-table and alignment candidates (section 2).
- Recent, not read: **"Count what repeats, spell what is rare: memories filled by counting mostly recall seen text"** arXiv:2612.08392; **"What's in a Tree? Hierarchical n-gram models as controlled approximators of language"** arXiv:2611.23093. Both look relevant to M13/M16 (what count memories can and cannot do).

**Verdict for D11 (provisional).** Every ingredient is published: count/neural hybrids (2016), context-dependent candidate sets for the softmax (2014–2019), two-level head/tail softmax (2016), certified sub-vocabulary decoding with fallback (2025). No source found that trains a language model whose head cluster is the n-gram successor list of the current context with an escape to an exact tail. That is absence of evidence from about ten queries. Classification: a combination of known parts, incremental-to-architectural; do not call it a new invention without a proper search by someone who can open the papers.

**The leak found in M17 has a precedent:** hybrid count/neural training is known to over-trust count distributions computed on the training text (the motivation for Neubig & Dyer's block dropout, per the abstract snippet). Our fix (disjoint index and gradient data) is the standard held-out remedy, not a contribution.

### 10b. Correction after a wider search (same day): the core of D11 is 26 years old

A sub-agent ran 53 further searches (snippets only), and the user approved adding arxiv.org, aclanthology.org, proceedings.neurips.cc, www.jmlr.org, www.isca-archive.org, openreview.net, api.semanticscholar.org and patents.google.com to the `research` cloud environment (the sub-agent requested this on its own initiative; it can be removed in the environment settings). With that, the main session downloaded and read the key paper.

- **A Neural Probabilistic Language Model** — Bengio, Ducharme, Vincent, NIPS 13 (2000), proceedings.neurips.cc/paper/2000/file/728f206c2a01bf572b5940d7d9a8fa4c-Paper.pdf **[V-body: PDF read in session 2, section 3 "Speeding-up and other Tricks"]**. "Short list": "instead of computing the actual probability of the next word, the neural network is used to compute the relative probability of the next word within that short list. The choice of the short list depends on the current context (the previous n words). We have used our smoothed trigram model to pre-compute a short list containing the most probable next words associated to the previous two words." In-list words get P_NN(w | w ∈ L, h) · P_trigram(w ∈ L | h), "where the softmax is only normalized over the words in the short list"; all other words get P_trigram(w | h); list and list mass are stored in a hash table indexed by the last two words.
  **This is the same construction as the head of M17**: a context-dependent candidate set taken from an n-gram model, a softmax normalised over it, and a proper distribution over the whole vocabulary. D11 is therefore **not a new idea**.
- Differences that remain (all incremental): in M17 the mass of the list is learned (escape unit) instead of fixed by the trigram; candidates carry a learned-scale count prior in their logits; the tail is a neural softmax instead of the trigram (EXP-04j tests the count tail too); the exact-greedy test P(best) ≥ P(ESC); longest-match back-off to fill the list; and the measurement that on a tiny core the result is both better and faster than a full softmax.
- Further leads from the sub-agent, **[S-snippet]** only: Park, Liu, Gales, Woodland, "Improved neural network based language modelling and adaptation", Interspeech 2010 (an output node for out-of-shortlist words: a learned escape for a fixed frequency shortlist); Schwenk & Gauvain shortlist continuous-space LMs (fixed shortlist, back-off LM for the rest); Huang, Zweig, Dumoulin, ICASSP 2014 (RNNLM calls restricted to words an n-gram model scores well); Yao et al., NAACL 2019 industry track, "Enabling Real-time Neural IME with Incremental Vocabulary Selection"; DynaSpec arXiv:2510.13847 (learned router to token clusters for a drafter's head); Feng et al., arXiv:2301.00066 (lookup dictionary keyed by hashed n-gram context; abstract **[V]** read: improves long-tail tokens in ASR LMs; whether the softmax is restricted was not checked); VocabTrim 2506.22694, SpecVocab 2602.13836, MicroSpec 2605.26444, FlashHead 2603.14591 (LLM-era head pruning); "The COUNT" arXiv:2610.20456 (title only).
- Abstracts **[V]** read in session 2 for: 1606.00499 (Neubig & Dyer: mixture framework of count-based and neural distributions with dynamic weights), 2511.21702 (CSV-Decode: per-step sub-vocabularies from geometric bounds with exact top-k certificates and fallback), 1810.12406 (L2S: screening model predicts a candidate set, exact softmax inside it).

**Final classification of D11:** a modern variant of Bengio et al.'s short list (2000), combined with known parts. Its value in this project is the measurement (tiny core + count index: better loss and faster decoding than the same core with a full softmax), not novelty.

## 11. Addendum, session 2 (2026-12-22): two prior-art sweeps by worker sessions

Full reports, with every query logged and every arXiv identifier checked against a retrieved record: `results/prior_art_round2.md` (worker r1; the nine round-2 ideas) and `results/prior_art_round3.md` (worker r3; the round-3 ideas, three unstarted ideas, and re-verification of this file's citations). Both are worker output: [V-body] where the worker read the paper body, otherwise as tagged there; the parent session has not re-opened the 2026 papers.

**Verdicts.** Every idea the project has tested or proposed is published at least in parts. Published outright: the short-list output layer (Bengio et al. 2000; a post-hoc memory-restricted output layer that is "more accurate and faster than the same model with its full output layer on one CPU core": van den Bosch, arXiv:2612.28930), the certified int8 screen (Song & Shah, arXiv:2612.18824, App. G.2; CertEx), speculative pipelined decoding (Predictive Pipelined Decoding, arXiv:2307.05908), the tree allocation rule of p9 (CalTree-LR, arXiv:2612.31111; Goose), the memoised local stack (SCONE, arXiv:2502.01637), the lagged large model in its synchronous form (Tandem Transformers, arXiv:2402.08644). No close match was found only for KL distillation through a short-list head (58 searches) and for a CPU timing of a whole generative core in lookup form (MemoryFormer, arXiv:2411.12992, reports FLOPs only; LookupFFN's lookup layer loses to a tuned dense kernel).

**The project's own caveat is in print.** arXiv:2612.08392 (Wang, Brunswic, Sengupta, Dec 2026): count-filled memories read by small language models "cut perplexity by 39-84% on text seen verbatim in training and by at most 4.4% on the rest". Cite it wherever an index result is reported, and report seen and unseen text separately (M20, M22 do).

**Negative results of this project that agree with published ones:** stale large-model state adds little to a small model (n1; Tandem; Mixture of Attentions Table 4); per-cluster frequencies over model states (n3; Xu, Alon, Neubig 2023, App. C); a soft n-gram from a neural teacher no better than hard counts (n4; Adel et al. 2014); learned mixing over Kneser-Ney gains a few percent, the cache supplies most (n7; Goodman 2001; Neubig & Dyer 2016); early-exit gating needs an equal-cost baseline (q1; Lawson & Aitchison, arXiv:2506.21103).

**Corrections to this file** (r1 and r3; details in r3's Part B): arXiv:2605.26444 is "NanoSpec"; arXiv:1806.10306 expands the shortlist of a trained RNNLM (it is not a shortlist softmax with redistributed mass); the Groq "600-840 tok/s on Llama 3.3 70B" figure has no source that could be found; DiffusionGemma has 3.8B active parameters and its card says "exceeding 1100 tokens per second" on an H100; L2S authors are Chen, Si, Kumar, Li, Hsieh; twelve entries can lose their [U]/[S] tag (list in r3 B.1); the GTX 1650 community measurement (44.1 tok/s for Qwen2.5-3B Q4_K_M), the SmolLM2-135M 504 tok/s entry and the MetriLLM figures could not be re-opened and should be read as [U].
