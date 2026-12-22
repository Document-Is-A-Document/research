# Prior art for N9 "linear-cost lookup core" (worker b1): reading report

*2026-12-22. Sources: arXiv abstract pages and PDFs, text extracted with `pdftotext -layout`, bodies read. Working copies are in `/tmp/claude-0/s/651208109485/scratchpad/pa/` (scratch, not durable).*

**Reading status.** READ = the body was read. No statement about a paper comes from memory (the one outside fact used is that BERT-base has 12 layers). Plots have no text layer, so values that exist only as points in a figure could not be read ("figure only"). Lines marked *(mine)* are my arithmetic or inference, not statements of the papers. Semantic Scholar refused every request (HTTP 429), so discovery rests on arxiv.org search only (see Search log).

**Identifiers.** Every identifier in the brief is correct; nothing had to be corrected. LookupFFN is arXiv:2403.07221 (posted 12 Mar 2024, comment field "ICML 2023"); PECAN is arXiv:2208.13571.

| # | Exact title | Identifier, venue | Status |
|---|---|---|---|
| 1 | Multiplying Matrices Without Multiplying (MADDNESS) | arXiv:2106.10860v1; ICML 2021, PMLR 139:992-1004 | READ, with appendices |
| 2 | LUT-NN: Empower Efficient Neural Network Inference with Centroid Learning and Table Lookup | arXiv:2302.03213v2; MobiCom 2023 | READ |
| 3 | LookupFFN: Making Transformers Compute-lite for CPU inference | arXiv:2403.07221v1; ICML 2023, PMLR 202 | READ |
| 4 | PECAN: A Product-Quantized Content Addressable Memory Network | arXiv:2208.13571v1, 13 Aug 2022 (cited as IEEE DATE 2023 in Stella Nera's references) | READ |
| 5 | Look-ups are not (yet) all you need for deep learning inference | arXiv:2207.05808v1, 12 Jul 2022, preprint | READ, whole paper |
| 6 | Deep Lookup Network | arXiv:2509.13662v1, 17 Sep 2025, journal-style manuscript | READ |
| 7 | T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge | arXiv:2407.00088v2; EuroSys 2025 | READ |
| 8 | Large Memory Layers with Product Keys | arXiv:1907.05242v2; NeurIPS 2019 | READ |
| 9 | Memory Layers at Scale | arXiv:2412.09764v2, 20 Dec 2024, preprint | READ |
| 10a | LUT-LLM: Efficient Large Language Model Inference with Memory-based Computations on FPGAs | arXiv:2511.06174v2; FCCM 2026 | READ |
| 10b | Stella Nera: A Differentiable Maddness-Based Hardware Accelerator for Efficient Approximate Matrix Multiplication | arXiv:2311.10207v2; ISVLSI 2025 | READ |
| 10c | RegLUT: Register-Blocked Lookup for Batched Ternary LLM Inference on Edge CPUs | arXiv:2612.08817v1, 5 Dec 2026, preprint | READ, sections 1-6 |
| 10d | FairyFuse: Multiplication-Free LLM Inference on CPUs via Fused Ternary Kernels | arXiv:2604.20913v1, 22 Apr 2026, preprint | READ, sections 1-5 |
| 10e | NoMAD-Attention: Efficient LLM Inference on CPUs Through Multiply-add-free Attention (found by search) | arXiv:2403.01273v1, 2 Mar 2024, preprint | READ |
| 10f | MemoryFormer: Minimize Transformer Computation by Removing Fully-Connected Layers (found by search) | arXiv:2411.12992v2; NeurIPS 2024 | READ |

---

## 1. MADDNESS — Blalock & Guttag, "Multiplying Matrices Without Multiplying"

- **Replaced.** One product AB, with B (weights) known in advance and a training set for A (activations): activation-side product quantisation (§3-4). C sub-spaces, K = 16 prototypes (4-bit codes), tables of prototype-times-weight products quantised to 8 bits (§3, App. A).
- **Encoding.** Not nearest prototype: a learned 4-level balanced tree per sub-space, each level testing one input coordinate (Alg. 1), so "its encoding cost per row is O(C) rather than O(D)" (§5.2). Prototypes are re-fitted by ridge regression (§4.3). Row sums use byte-averaging instructions, which "sacrifices a small amount of accuracy for a significant increase in speed" (§4.4).
- **Training.** Greedy tree building and ridge regression on stored activations. No gradient training, no fine-tuning.
- **Tasks.** Last (softmax) layer of VGG-like CIFAR-10/100 networks (A is 10,000 x 512), kernel classifiers on UCR time series, image filters (§5.3-5.5). Autoregressive LM: **no**. No complete network.
- **Accuracy.** "achieving virtually the same accuracy as exact multiplication more than an order of magnitude faster" (§5.3, Fig. 5; curve values figure only).
- **Speed.** MEASURED. "All experiments use a single thread on a Macbook Pro with a 2.6GHz Intel Core i7-4960HQ processor" (§5). Dense baseline: the faster of Eigen and the authors' own kernel (App. E.4). Batch regime, N >> D >= M. Abstract: "often runs 100× faster than exact matrix products". The gain is far below the operation saving: "If the hardware could lookup-accumulate as many bytes per cycle as it can multiply-accumulate, our method could be over 4× faster" (§5.3).
- **Limits admitted.** "we have not demonstrated results using convolutional layers in neural networks, or results accelerating full networks"; "our hash function is not differentiable" (§6).
- **For b1.** Known: the kernel (K = 16, int8 tables, 4-comparison encoder) and single-thread gains for one output layer in batch mode. Unmeasured: stacked layers, language models, one vector per call with d_out about d_in.

## 2. LUT-NN — Tang, Wang, Cao, Zhang, Chen, Cai, Liu, Yang

- **Replaced.** Activation-side PQ of the inputs of linear operators; tables = centroid times weight, INT8 (§3.3). CNNs: "we replace all convolution operators for CNN models by table lookup except the first one". BERT: "we replace the fully connected operators of the last 6 layers" (§6.1; the projections are not itemised). The attention score product is not replaced (§8).
- **Encoding.** Nearest centroid by Euclidean distance; K = 16; sub-vector length 9 (3x3 convolution), 4 (1x1), 16 or 32 for BERT (§6.1, Table 2). Hash trees were tried after centroid learning: a 12-level tree is needed for equal accuracy, and "hashing costs even higher than Euclidean distance calculation, since the tree traversing is sequential without SIMD support" (§8).
- **Training.** From the trained dense model: k-means initialisation on 1,024 samples, then "soft-PQ": hard argmin in the forward pass, softmax in the backward pass through a stop-gradient (Eq. 6), temperature LEARNED per layer, tables quantised during training (§3). ResNet18/CIFAR-10: learned temperature 94.4 %, annealed from 1 to 0.1 91.55 %, fixed at 1 89.85 % (Fig. 11). 150-200 epochs for CNNs, 3 for BERT (Table 3).
- **Tasks.** CNNs on six image and speech datasets up to ImageNet; BERT-base on four GLUE tasks. Autoregressive LM: **no**.
- **Accuracy (Tables 4-5).** ResNet18 CIFAR-10 94.40 against 95.26; ImageNet 67.38 against 69.76. BERT: SST-2 92.4 / 93.5, QQP 69.6 / 71.2, QNLI 87.4 / 90.5, RTE 64.7 / 66.4, mean 78.5 / 80.4. MADDNESS on the same layers, untrained: 10.01 % on CIFAR-10. Table precision: FP32 94.44, INT8 94.40, INT4 94.27 (§6.3).
- **Speed.** MEASURED latency on Pixel 4/6 (Cortex-A76/X1), Core i7-4790 and Xeon Silver 4210, against ONNX Runtime 1.12.1 and auto-tuned TVM 0.9.0 (§6.1). CNNs 1.30-4.23× end to end; BERT "5.6× and 6.8× on the ARM CPU and the x86 CPU"; BERT kernels 12.5× / 10.3× (§6.2). FLOP count for BERT 16× lower (Table 2). Thread count of the end-to-end figure: not found in the text (Fig. 9 covers 1-4 threads). *(mine)* With 6 of 12 layers replaced, 5.6-6.8× cannot be a whole-model figure if the other layers run dense; the scope is not stated.
- **Depth and limits.** Without training, "if we replace the last two layers, the accuracy sharply drops by 30%, and finally ends in 10% accuracy" (MADDNESS encoder; k-means PQ lasts until six layers; §2.3, Fig. 3). BERT: "Replacing the first two layers results in 80% accuracy loss"; "the accuracy drops obviously for the front three layers" (§6.1, §6.3). "The centroid search takes the most computation costs" (§5.1). "The real speedup is less than the FLOPs reduction" (§1).
- **For b1.** Known: hard-forward / soft-backward training with a learned temperature recovers most classifier accuracy when the early layers stay dense. Unmeasured: generation quality, all layers of a transformer, single-thread time against a tuned dense kernel at equal quality.

## 3. LookupFFN — Zeng, Davies, Pulijala, Sankaralingam, Singh

- **Replaced.** The whole two-layer feed-forward block of every transformer layer (attention untouched, §2.1) by ONE weighted sum of table rows (Eq. 7-8). The tables (2^τ rows of d values each) are free learned parameters, not prototype times weight.
- **Encoding.** A learned sign hash: z = xR, index = the sign bits of each group of τ projections; R is a structured map ("BH4": block-diagonal times Hadamard, four times) to avoid a dense projection (§3.2). h = 128-256 tables with τ = 8 (256 rows); RoBERTa-base h = 170, τ = 9. Float32 tables, "16MB and more" (§1).
- **Training.** From scratch, end to end. The looked-up row is weighted by a smooth function of z, so the weights need no straight-through estimator (§3.1).
- **Tasks.** RoBERTa masked-LM pretraining on Wikipedia, 4 layers of width 512, one RoBERTa-base run; MNLI fine-tuning (§4). Autoregressive LM: **no** (masked LM).
- **Quality, log perplexity (Tables 1-4).** Dense block 1.78 at 4.19 MFLOP. Lookup: h = 256 1.74 (1.38 MFLOP); h = 128 1.81 (0.69); h = 64 1.88; h = 32 1.94. RoBERTa-base 1.41 against 1.37 ("6.8× FLOP reduction"). MNLI 74.1/74.7 against 75.0/76.3. At equal hash cost, fewer and larger tables are better: (h, τ) = (64, 4) 1.98; (32, 8) 1.94; (20, 13) 1.87.
- **Speed.** FLOP counts throughout, plus one MEASURED latency (§4.3, Table 5): the block alone, 32,768 tokens per call, AMD EPYC-7452 with 32 cores, OpenMP and AVX2 (thread count not stated). PyTorch dense block 403 ms, LookupFFN 328 ms, optimised 160 ms, "2.51×". But "Switching to TensorFlow gives 2.39× improvement over the PyTorch VanillaFFN", and TF+XLA dense takes 123 ms (§4.3): faster than the optimised lookup *(mine: 160/123 = 1.3× slower)*. Of the 160 ms, 106 ms is hashing and 35 ms the row sums (Table 6).
- **Limits admitted.** "while the FLOP of LookupFFN is drastically lower than VanillaFFN, the corresponding speed up in latency is not as drastic" (§4.3). With a dense projection "the Hash step accounts for 89% of the total FLOP" (§4.2).
- **For b1.** This is b1's variant (b) (free rows, no hidden layer) and step 1 of the N9 plan. Known: parity with a dense block needs between 1,024 and 2,048 hash bits per token at d = 512; the 2.51× holds against PyTorch only. Unmeasured: autoregressive quality, attention projections, single-thread per-token time, a narrower dense model at equal time.

## 4. PECAN — Ran, Lin, Li, Zhou, Wong

- **Replaced.** Convolution and fully connected layers by activation-side PQ of im2col columns; tables = filter times prototype (§3). PECAN-A keeps a soft attention over prototypes at inference (a weighted sum, still multiplies). PECAN-D uses the hard nearest prototype in L1 distance: "a truly multiplier-free DNN solution" (abstract).
- **Sizes (Table A3).** PECAN-D: 32-128 prototypes per sub-vector of 3 values. PECAN-A: 8-16 prototypes per 9-32 values. Table precision: not stated.
- **Training.** Argmax forward, softmax (temperature 0.5) backward through a stop-gradient (Eq. 5), plus an annealed tanh surrogate for the sign gradient (Eq. 6). CIFAR models are trained from scratch, weights and prototypes jointly.
- **Tasks.** LeNet/MNIST, VGG-Small and ResNet20/32 on CIFAR-10/100, ConvMixer on TinyImageNet. Autoregressive LM: **no**; no transformer.
- **Accuracy (Tables 3-4), dense → A / D.** CIFAR-10: VGG-Small 91.21 → 91.82 / 90.19; ResNet20 92.55 → 90.32 / 87.88; ResNet32 92.85 → 90.53 / 88.46. CIFAR-100 ResNet20 69.55 → 63.15 / 58.01. Prototypes fitted on frozen pretrained weights: 91.76 / 87.43, against 91.82 / 90.19 from scratch (Table 6).
- **Speed.** Operation COUNTS only, plus a cycle estimate from per-operation latencies of a VIA Nano 2000 (§4.3). No wall-clock. PECAN-D on ResNet20 needs 211.71 M additions against 40.55 M multiply-adds (Table 3).
- **Depth.** "PECAN experiences less information loss for shallower CNNs" (§4.2).
- **For b1.** Known: joint training from scratch beats prototype-only fitting; hard assignment still costs 1-5 points on CIFAR-10 (4-5 on the ResNets) at about 2 code bits per input value. Nothing on speed.

## 5. "Look-ups are not (yet) all you need for deep learning inference" — McCarter & Dronen (negative result)

- **Method (ITLUMM, §2).** MADDNESS with three changes. (i) A permutation of the input dimensions before cutting sub-spaces (an OPQ rotation rounded to a permutation, or clustering of squared correlations). (ii) The table itself is optimised through the next non-linearity: minimise ‖σ(AB) − σ(GT)‖² + λ‖T − P₀B‖² (Eq. 3; KL divergence for a softmax). (iii) Layer-by-layer conversion: after converting layer l, freeze layers 1..l and "fine-tune the weights of layers l + 1, . . . , L (still using exact matrix multiplication)" (§2.3). The encoder is unchanged: "exactly 4 comparisons in order to map the subvector into one of 16 lookup-table rows" (§2.1).
- **Experiments.** (a) Classifier layer of VGG-like CIFAR networks: better than MADDNESS at every number of codebooks; the OPQ permutation gives "essentially no improvement", correlation clustering "a modest improvement"; KL beats squared error (§3.1, Fig. 1, figure only). (b) A whole network: an MNIST perceptron, "4 layers, with 30 neurons per layer", dense accuracy 96.8 (§3.2, Fig. 2). Autoregressive LM: **no**.
- **Result (Table 1), all layers converted.** 1 codebook 36.1 %; 2: 36.3 %; 4: 52.0 %; 8: 70.5 %; 16: 84.9 %. Only 1-2 codebooks are faster than the dense layer: "the performance breakeven point is between 2 and 3 codebooks", so "accelerating the entire network ITLUMM requires a loss of more than 60% accuracy" (§3.2).
- **Speed.** Not measured as time: results are given per number of codebooks, because runtime "relies on assumptions regarding hardware support and software implementation" (§3.1). How the break-even was obtained: not found in the text. Whether Table 1 used the fine-tuning of §2.3: not stated.
- **Why it fails, in their words.**
  1. Error compounds. Converting one layer already hurts, the first layers most: "Higher layers in the network, those closer to the output, are more robust". Converting all is "worse than that due to replacing any single layer" (§3.2).
  2. Two mechanisms are distinguished: a shift of the output distribution, which later layers can be retrained to absorb, and conversion that "may actually destroy information contained in the layer's inputs", which they cannot (§2.3).
  3. The encoder: "the MADDNESS hash function, which appears to be an accuracy bottleneck" (§4).
  4. Better partitioning does not rescue it: the rotation must be a permutation, and "NN activations are regularized (e.g. with dropout)" against the redundancy that PQ exploits (§4).
  5. *(mine)* The test bed is unfavourable: a 30-wide layer is so cheap that only 2 codebooks or fewer beat it.
- **Suggested, not tried.** "a differentiable hash function could improve inference accuracy and speed up conversion of full networks" (§4): the route LUT-NN, PECAN and Stella Nera took.
- **For b1.** Known: post-hoc tables with a non-differentiable encoder and frozen converted layers fail on a tiny perceptron. The diagnosis (information destroyed at the encoder, earliest layers most fragile) is what b1's per-layer error analysis should test first. No end-to-end training, no transformer, no measured time.

## 6. Deep Lookup Network — Guo, Wang, Mao, Dong, Wang, Liu, An

- **A different mechanism.** Each SCALAR weight-times-activation product becomes a lookup in a learned 2-D table (33 x 33 per layer by default), indexed by the quantised weight and the quantised activation (§3.1, Fig. 2). Not PQ: the operation count is that of the dense network (ResNet-20: 78 M for both, Table 5). First and last layers stay ordinary convolutions (§4.2).
- **Training.** End to end with straight-through estimators; tables must be kept monotone (free tables reach only 19-44 % on CIFAR-10, Table 1).
- **Tasks and accuracy.** CNNs only (CIFAR, ImageNet, super-resolution, point clouds): ResNet-20 CIFAR-10 92.68 against 92.25; ImageNet top-1 ResNet-18 70.49 against 69.76, MobileNet-v2 70.41 against 71.80 (Tables 5-6). Autoregressive LM: **no**; no transformer.
- **Speed.** Mostly CALCULATED: operation counts times per-operation cycles of Cortex-A7/A15 (Table 2); the "1.6× speedup" stands under "Theoretical Analyses" (§4.1.6). MEASURED (Table 4): Kirin 810 phone, batch 8, 0.88× (ResNet-20) and 0.83× (VGG-Small) of the dense time; threads and dense kernel not stated.
- **For b1.** Not a linear-cost core; nothing transfers on cost.

## 7. T-MAC — Wei, Cao, Cao, Ma, Wang, Zhang, Yang

- **Replaced.** Exact WEIGHT-side lookup. n-bit weights are split into n one-bit matrices; each group of 4 weight bits indexes a 16-entry table of signed sums of 4 activations, built at run time for each input (§3.1). Tables are int8, held in a SIMD register and read with TBL/PSHUFB (§4). Used for the products of all linear layers. *(mine)* The cost stays proportional to d_in·d_out, divided by 4 per bit plane.
- **Training and tasks.** No training: released quantised models, Llama-2-7B at 4/3/2/1 bits and BitNet-b1.58-3B. Autoregressive LM: **yes** (token generation), but not activation-side PQ.
- **Accuracy.** Same as llama.cpp (WikiText-2 perplexity 5.96 for both, Table 4). The optional averaging sum borrowed from MADDNESS is not free: perplexity 5.96 → 6.38, WinoGrande 70.8 → 67.8 (Table 4).
- **Speed.** MEASURED against llama.cpp b2794 on M2-Ultra, Raspberry Pi 5, Jetson AGX Orin and Surface Book 3 (i5-1035G7). Single-thread kernels up to 11.2 / 5.8 / 4.7 / 3.1× at 1/2/3/4 bits (§5.2). Single-thread end to end on the Pi: 2.8×, 6.7×, 5.8×; multi-thread on M2-Ultra 1.1-2.3× (§5.3). Llama-2-7B-4bit, one thread, M2-Ultra: 5.65 → 7.34 tokens/s (Table 4).
- **Limits.** Before table quantisation and memory-layout work the lookup kernel is "at most 17% slower compared to the llama.cpp baseline" (§5.5).
- **For b1.** Known: lookup kernels can beat de-quantising multiply kernels for single-token LLM decoding on CPUs, exactly, by a constant factor. It says nothing about replacing activations by codes, and the lossy averaging sum measurably hurts a language model.

## 8. "Large Memory Layers with Product Keys" — Lample, Sablayrolles, Ranzato, Denoyer, Jégou

- **Replaced.** The feed-forward block of 1-3 layers of a 12-24-layer transformer by a key-value memory (Fig. 3). A query network (to 512 dimensions, with batch normalisation) feeds two halves, each compared by inner product with 512 sub-keys; the exact top-k of the 512² product keys is selected; the output is the softmax-weighted SUM of k value rows. 4 heads, k = 32 (§3, §4.3). Float tables.
- **Training.** From scratch; value rows receive sparse updates.
- **Tasks.** Language modelling on 28 billion words of news, test perplexity (§4.1-4.2). The words "causal" or "autoregressive" do not occur; it is a transformer LM scored by perplexity, so effectively **yes**.
- **Quality (Table 1).** Width 1024, 12 layers: 17.7 → 15.6 / 14.8 / 14.5 with 1/2/3 memories; 24 dense layers: 16.0. "a memory augmented model with only 12 layers outperforms a baseline transformer model with 24 layers, while being twice faster at inference time" (abstract).
- **Speed.** MEASURED words per second (Fig. 4, Table 4); hardware not stated (training on 32 GPUs, sub-key search with a GPU nearest-neighbour library): not a CPU result. Time depends on heads times k, not on memory size (§4.5).
- **Depth.** "Putting memory at layer 1 (after the input token embeddings) gives the worst performance" (21.5 against 19.8 at layer 5 of 6, Table 3). Query batch normalisation is needed for key usage (Table 2).
- **For b1.** Known: a looked-up sum of rows in a few middle layers improves a language model at nearly constant time. The encoder is not cheap *(mine: 512 x 256 x 2 = 0.26 M multiply-adds per head for the sub-keys)*, and no model here has a lookup-only core.

## 9. "Memory Layers at Scale" — Berges, Oğuz, Haziza, Yih, Zettlemoyer, Ghosh

- **Replaced.** The feed-forward block of one ("Memory") or three ("Memory+") layers of Llama-style models by a product-key memory shared by those layers; Memory+ adds a gate, output = (y ⊙ silu(xᵀW₁))ᵀW₂ (§3, Eq. 2). 2^10 half-keys, about 1 M value rows (up to 64 M). k and the number of heads: not found in the text.
- **Training.** From scratch, 1 trillion tokens, base models of 134 M to 8 B parameters.
- **Tasks.** Autoregressive LM: **yes**; scored on question answering, coding benchmarks and answer likelihood.
- **Quality.** 1.3 B base: NaturalQuestions 7.76 → 13.68, TriviaQA 32.64 → 42.89 with 1 M values (Table 1). Training NLL 2.11 with one memory layer, 2.06 with three well spaced, 2.11 with six (Table 3).
- **Speed.** No inference timing against dense. A FLOP statement ("negligible differences in FLOPs", §5.1) and GPU kernel bandwidth (§3.1.4). Admitted: making memory layers "as fast, or even faster than regular FFN layers on current hardware" is "in principle possible" but "needs non-trivial effort" (§6).
- **Limits.** "replacing further FFN layers degrades performance, showing sparse and dense layers are both needed and likely complementary" (§3.1.3). Memory layers are "almost entirely memory bandwidth bound" (§1).
- **For b1.** Known: lookups ADD capacity to an autoregressive LM at low FLOP cost, in at most three layers. Not known: whether a lookup-only core matches a dense one, and any CPU time.

## 10. Lower priority and search finds

**10a. LUT-LLM — He, Ye, Ma, Wang, Cong.** FPGA accelerator. All linear projections of Qwen 3 1.7B use activation-weight vector co-quantisation (attention arithmetic stays FP32, §IV-A): activation sub-vectors of length 2 with 64 centroids (nearest centroid, Chebyshev distance), weights vector-quantised with 16 centroids, 2-D INT8 tables (§III, §V-A). Training: k-means initialisation per layer, then quantisation-aware training with a straight-through estimator, about 10 A100 GPU-hours (§V-A). Autoregressive LM: **yes**, but scored on GLUE, SQuAD and MMLU-Pro, not perplexity. FP16 → final (Table III): MNLI 87.6 → 86.9, RTE 80.9 → 76.5, SQuADv2 72.8 → 69.7, MMLU-Pro 33.1 → 30.8; activation quantisation alone: 87.0, 78.3, 70.3, 31.8. Speed: MEASURED on an AMD V80 FPGA against GPUs, "1.10 ∼ 3.29× faster generation" (abstract); no CPU. Admission: activation-only tables are "16× larger than the weights of FP16" (§III-B). For b1: the only whole-model activation-side result on a generative LM, at 3 code bits per activation value *(mine)*, on an FPGA.

**10b. Stella Nera — Schönleber, Cavigelli, Perotti, Benini, Andri.** MADDNESS made differentiable: hard 4-level tree forward, a softmax-of-tanh surrogate backward (§II-D). Codebook width 9, K = 16, INT8 tables; first and last layers in FP16. ResNet-9 on CIFAR-10 reaches 92.6 %, "an accuracy drop of 1.2%" (§I), after layer-by-layer conversion (25 epochs per layer) and 1,000 epochs of fine-tuning (§IV). Speed: post-layout ASIC simulation only; no CPU. LM: **no**. For b1: the comparison-tree encoder can be trained, at about one point on a 9-layer CNN and a very long schedule.

**10c. RegLUT — Tran & Do.** Weight-side lookups for ternary LLMs with batched tokens, inside llama.cpp. Autoregressive LM: **yes**. On lookup against multiply kernels: on an Apple M1 "a 4-bit multiply kernel that reads more than twice the weight bytes can beat the best batched LUT kernel on every weight shape" (abstract); "a LUT can win only when one table read covers more weight–token products than one dot instruction" (§3.3). MEASURED lookup/dot advantage on one thread (Table 1): 1.27-1.44 (Jetson Orin), 1.06-1.18 (M1 with SDOT), 2.12-2.28 (M1 without SDOT), 0.8-1.2 (Intel i7-1265U, AVX2 with VNNI). Lookup rate "about 1.0 per cycle on the x86 core we measured" (§3.2). "single-token decoding (N = 1) is not where LUT kernels should be used" (§3.3). For b1: on x86 with an int8 dot-product instruction a lookup kernel is about at parity; a gain must come from doing fewer operations, not cheaper ones.

**10d. FairyFuse — Zuo, Xi, Zeng, Wang, Leung.** Ternary weights applied by masked AVX-512 additions and subtractions, no tables. It argues that lookup kernels "incur indirect memory accesses and non-trivial on-chip LUT footprints" (§1) without timing one. Autoregressive LM: **yes** (7 B parameters). MEASURED on one Xeon 8558P socket: 32.43 tokens/s against 26.15 for llama.cpp Q4_K_M (1.24×); WikiText-2 perplexity 5.52 against 5.47 for FP16 (Table 5). Kernel, one thread, 4096 x 4096: 2,410 µs against 12,550 µs for FP32 (5.2×); the headline 29.6× compares 48 threads with one FP32 thread (Table 3). For b1: weight-side; a reminder to fix thread count and baseline kernel.

**10e. NoMAD-Attention — Zhang, Yi, Yao, Xu, Shrivastava (found by search).** The only hit with CPU timing of activation-side PQ lookups inside autoregressive LLMs, but for attention scores only. Cached KEY vectors are PQ-coded with 16 centroids per sub-quantiser (nearest centroid; codebooks per head by k-means on 100 training samples; no fine-tuning). For each query a 16-entry table of 8-bit dot products sits in a SIMD register and is read with shuffles, 32 keys at a time (§3). It holds only at sub-vector length 1 (4 bits per key value): "a negligible loss in perplexity (consistently less than a 4% increase)" (§4.2). LLaMA-2-7B (16-bit weights) on WikiText-2: 5.80 → 5.99, then 7.76 and 34.4 at lengths 2 and 4 (Fig. 3 text layer; the assignment of values to curves is my reading, checked against the stated 4 % bound). Speed: MEASURED, two Xeon E5-2695 v3, AVX2, llama.cpp baseline: kernel 8.3× on one thread at 16k context; end to end 2× at 16k context on 28 cores (§4.3-4.4). With 8-bit codes "PQ-Attention yields limited speedup" (§4.4). For b1: without retraining, 16-prototype PQ of attention keys survives only at one value per code.

**10f. MemoryFormer — Ding, Tang, Qin, Zhou, Xu, Li, Han, Liao, Wang (found by search).** The closest prior work to N9. In a decoder-only LM (Pythia configurations, trained from scratch on the Pile) every fully connected layer except the output head becomes a "Memory Layer": the Q, K, V projections and both layers of the feed-forward block (its block has no separate output projection O, Eq. 13); "the only one fully-connected layer in the MemoryFormer is the classifier head" (§3.1). Encoding is free: the normalised input is cut into K chunks of τ = 8 values and the SIGN BITS of a chunk are the table index (Eq. 2-6), i.e. 1 code bit per input value and 256-row tables (1,024 rows in the second feed-forward layer); K = 64 / 96 / 128 at d = 512 / 768 / 1024. Output = Σ_k p(z_k)·T_k[index], where p is a smooth weight that carries the gradient (Eq. 11); rows are free learned vectors; no activation function. Autoregressive LM: **yes**. Quality (Table 1): mean zero-shot accuracy on six benchmarks 0.404 / 0.423 / 0.458 against 0.375 / 0.389 / 0.435 for Pythia-70M / 160M / 410M. A perplexity comparison with the dense model: not found in the text; validation perplexity appears only in ablations at 8,000 steps, d = 512: (τ, K) = (4, 128) 19.01, (8, 64) 18.82, (10, 51) 18.67 (Table 3); table learning rate 3× the baseline's is best (Table 4). Speed: FLOP COUNTS only (non-attention FLOPs per block 6.4 G → 0.4 G at d = 512, Table 1); no wall-clock on any hardware. Tables are large: 16.8 MB for one Q layer at d = 512 (Table 3). For b1: N9's variant (b) with a sign-bit encoder exists and trains for Q, K, V and the feed-forward block; its likelihood against dense, its CPU time, int8 tables and code rates below 1 bit per value are unreported.

**Abstract only, NOT READ.** LUT-DLA (arXiv:2501.10658; vector-quantised lookup accelerator; "For transformer-based models, the accuracy drop ranges from 1.4% to 3.0%"), OASIS (2507.23035), AQPIM (2604.18137), Vec-LUT (2512.06443), DeepGEMM (2304.09049; 2-bit weights and activations, "up to 1.74×" over 8-bit QNNPACK kernels on x86): hardware designs or weight-side kernels. L³ "Large Lookup Layers" (2601.21461, ICML 2026) and MeKi (2602.03359): lookup tables indexed by the TOKEN, not by a code of the activation.

---

## Cross-reading: code bits per input value *(mine, computed from the settings above)*

| Work | Layers in lookup form | Code bits per input value | Loss against dense |
|---|---|---|---|
| MADDNESS | last layer only | 0.06 at about 100× | "virtually the same" beyond 10× |
| McCarter & Dronen | all 4 (30-wide) | 0.27 (2 codebooks) to 2.1 (16) | −60.5 to −11.9 points |
| LUT-NN, CNN | all but the first | 0.44 | −0.9 (CIFAR-10), −2.4 (ImageNet) |
| LUT-NN, BERT | last 6 of 12 | 0.125-0.25 | −1.9 GLUE points (4 tasks) |
| Stella Nera | all but first and last | 0.44 | −1.2 points |
| PECAN-D | all | 1.7-2.3 | −1.0 to −4.7 points (CIFAR-10) |
| LookupFFN | feed-forward block, all layers | 0.5 / 1 / 2 / 4 | +0.16 / +0.10 / +0.03 / −0.04 log-perplexity |
| LUT-LLM | all linear layers | 3 | −0.5 to −2.6 points (activations only) |
| NoMAD-Attention | attention keys, untrained | 4 / 2 / 1 | perplexity 5.80 → 5.99 / 7.76 / 34.4 |
| MemoryFormer | Q, K, V and feed-forward, all layers | 1 (sign bits) | zero-shot mean +0.02 to +0.03; perplexity against dense not found |
| b1 plan | feed-forward, then Q/K/V/O | 0.25-1 (d = 256, C = 16-64) | to be measured |

LookupFFN rows also carry a continuous weight, so its code bits understate the information passed.

## What is already known vs what b1's measurement would add

**Already known.**
1. The kernel and its encoders exist and are fast in batch mode for ONE layer (MADDNESS), with int8 tables and K = 16.
2. Post-hoc conversion without end-to-end training breaks after one or two layers: LUT-NN Fig. 3 and Table 4 (10 % on CIFAR-10), McCarter & Dronen Table 1, NoMAD beyond one value per code.
3. End-to-end training with a hard forward and soft backward pass brings classifiers back to within about 1-2.5 points when the first layer stays dense (LUT-NN, Stella Nera); PECAN-D, with every layer converted, loses 1-5 points. A learned temperature beat an annealed one (94.4 against 91.55 %).
4. For transformers the trained activation-side results are: BERT-base, last six layers (−1.9 GLUE points); a RoBERTa masked LM, feed-forward block only (parity at 2-4 code bits per input value); Qwen 3 1.7B on an FPGA at 3 bits per value; a decoder-only LM with Q, K, V and feed-forward as sign-hash table sums at 1 bit per value, judged by zero-shot accuracy only (MemoryFormer). Where layers were converted one by one, the early layers were the fragile ones (LUT-NN §6, McCarter §3.2, Lample Table 3).
5. Measured CPU gains are much smaller than operation counts and depend on the baseline: one layer in batch mode (MADDNESS); ONNX Runtime and TVM (LUT-NN); 2.51× against PyTorch but slower than TF+XLA dense (LookupFFN); weight-side lookup kernels at parity with an int8 dot-product instruction on x86 (RegLUT). Encoding, not the row sums, is the main cost (LUT-NN §5.1, LookupFFN Table 6).
6. Int8 tables are harmless (LUT-NN 94.40 against 94.44; T-MAC 5.96 = 5.96). Averaging sums are not (T-MAC 5.96 → 6.38).
7. Lookups used as ADDED capacity in 1-3 middle layers help autoregressive LMs (Lample et al.; Berges et al.), without CPU timing.

**Not found in anything read: what b1 would add.**
- a. One paper, MemoryFormer, trains an autoregressive LM whose feed-forward block and Q, K, V projections are table sums. It reports zero-shot accuracy and FLOPs only: no likelihood against the dense model, no time, float tables far larger than a cache. With prototypes (PQ) rather than sign bits, with int8 tables, or by post-hoc conversion, nothing was found. Others near it: LookupFFN (masked LM, feed-forward only), LUT-LLM (FPGA, task accuracy), NoMAD (attention scores, untrained).
- b. No paper compares a lookup model with a NARROWER dense model at equal measured CPU time. Every comparison is with the dense model of the same width, so the "d = 256 quality at d = 128 time" frontier is unmeasured.
- c. No single-thread, one-token-per-call timing of an activation-side lookup that replaces a WEIGHT product. MADDNESS, LUT-NN and LookupFFN time batches (10^4 rows, feature maps, 32,768 tokens); NoMAD times only the attention-score lookup.
- d. Below 0.5 code bit per input value the only trained transformer result is LUT-NN's half-converted BERT; LookupFFN and MemoryFormer work at 0.5-4 bits. b1's quality against C at d = 256-512 is new data. *(mine)* LookupFFN's Table 3 (+0.10 to +0.16 log-perplexity at 0.5-1 bit) suggests a loss larger than b1's 0.02 bits/byte falsifier if it transfers (assuming natural logarithms and about 4 bytes per token, +0.10 is about +0.04 bits/byte); that is a prediction to test, not a result.
- e. Per-product tolerance in a causal LM (feed-forward input, feed-forward output, Q, K, V, O) is reported nowhere.

**Cautions that follow from the reading.** Time the lookup core against the best dense kernel the engine can run (int8 dot products included) at equal quality, since LookupFFN's gain vanished against a compiled dense baseline. Count the encoder separately; in LUT-NN and LookupFFN it dominates. For post-hoc conversion keep the first layer's input dense or measure that layer alone (trained from scratch, MemoryFormer converts every layer). Use exact 16-bit accumulation, not byte averaging.

## Search log

**Semantic Scholar (api.semanticscholar.org).** The six queries of the brief plus one citation-list request for arXiv:2302.03213: 21 requests over about 30 minutes (08:25-08:55 UTC), back-off 20-100 s, every one answered HTTP 429. Zero results; no forward-citation search was possible.

**arxiv.org/search**, 44 queries (all fields; the engine requires every word of the query, so recall is low). Total hits in brackets.

- *The six queries of the brief:* "product quantization lookup table inference transformer" (0); "table lookup neural network inference language model" (2: LUT-NN); "LUT-NN language model" (1: LUT-NN); "MADDNESS transformer" (3: nothing relevant); "differentiable product quantization activation lookup" (0); "multiplication-free transformer lookup" (6: PECAN).
- *Queries that found something new:* "multiply-add-free attention" (6: **NoMAD-Attention**, read); "memory-based computation language model table lookup" (20: **MemoryFormer**, read; L³ and MeKi, abstracts); "product quantization table lookup inference" (3: OASIS, DeepGEMM, abstracts); "product quantization activations transformer" (20: AQPIM, abstract); "LUT-DLA" (3) and "Vec-LUT" (3): abstracts.
- *Only works already on the list:* "in-register lookup" (39: NoMAD, RegLUT, two weight-side kernels by title); "MADDNESS" (28: Stella Nera); "LUT-NN" (17); "LookupFFN" (1); "MemoryFormer" (1); "table lookup centroid neural network inference" (1); "vector quantization activations lookup table LLM inference" (2: LUT-LLM); "vector quantized activations lookup language model" (2: LUT-LLM); "product quantization activations language model lookup" (1: OASIS); "hash tables replace fully-connected layers transformer" (1) and "Memory Layer hash table transformer FLOPs lookup" (1): MemoryFormer itself, no follow-up.
- *Hits, none relevant:* "soft-PQ" (29); "product quantization language model inference CPU" (5); "lookup table language model training multiplication-free" (3); "approximate matrix multiplication product quantization neural network inference" (1); "lookup-based language model CPU multiplication-free training" (1); "table lookup language model autoregressive inference CPU" (1); "lookup table inference transformer centroid" (1); "lookup table TinyStories" (1).
- *No hits (13):* "lookup table matrix multiplication transformer product quantization"; "table lookup feed-forward language model CPU"; "product quantization matrix multiplication lookup neural network"; "lookup feed-forward transformer hashing CPU"; "vector quantization linear layer lookup table language model"; "product quantization attention key cache lookup CPU"; "learnable lookup feed-forward transformer memory"; "product quantization feed-forward transformer lookup"; "table lookup transformer inference vector quantization centroid learning"; "LUT-based transformer inference activation codebook"; "hashing lookup feed-forward transformer language modeling CPU inference"; "locality-sensitive hashing fully-connected layers lookup tables language model"; "lookup tables replace linear layers language model inference CPU latency".

**Outcome.** Two new relevant papers: NoMAD-Attention and MemoryFormer. MemoryFormer trains an autoregressive LM with lookup sums in its feed-forward block and Q, K, V projections, without any timing. No paper was found that compares such a model with a dense one at equal measured CPU time. MemoryFormer surfaced only at the 32nd of 44 queries, so recall is poor: with Semantic Scholar unavailable and arXiv matching all words, absence here is weak evidence, not proof.
