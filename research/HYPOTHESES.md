# HYPOTHESES

Generated from `RESEARCH_GRAPH.json` by `implementations/graph_tool.py render`. Do not edit by hand.

40 hypotheses, 28 edges.

## Status overview

| ID | Status | Confidence | Question |
|---|---|---|---|
| A1 | partially_supported | high (one model, one prompt set) | How many final tokens can one weight pass of an unchanged model certify? |
| A2 | supported | high for the direction; scaling law measured over 2.4 decades only | Does a datastore built from the model's OWN outputs raise acceptance, and how does acceptance scale with store size? |
| A3 | deferred | low (expect vacuous bounds) | Can remaining layers be provably skipped once the argmax is certain? |
| A4 | partially_supported | high that gain is <= 1.25x | Can lossless entropy coding of weights cut memory traffic? |
| A5 | proposed | medium | Can the exact argmax over the vocabulary be found without the full V*d product? |
| A6 | deferred | high that A1 dominates | Does Jacobi fixed-point iteration make exact greedy decoding parallel? |
| B1 | supported | high (two models of one family) | Do trained weights contain exploitable redundancy beyond quantisation? |
| B2 | deferred | low | Can weights be regenerated from seeds faster than they can be read? |
| B3 | refuted | high for post-hoc sharing | Can one shared block plus small per-layer deltas replace L distinct layers? |
| B4 | supported | medium | What is the minimum storage for the knowledge in a multi-TB model? |
| B5 | proposed | medium | Do tensor-train/Kronecker factorisations of embeddings keep quality? |
| C1 | partially_supported | medium at 0.4M-parameter cores; unknown at useful scale | Can a tiny in-cache dense core plus a very large sparsely-read hashed n-gram memory beat a dense model at equal bytes touched per token? |
| C2 | proposed | low-medium | Can product-quantised lookup replace matrix multiplication in the core? |
| C3 | proposed | low | Can tree-routed feed-forward layers cut MLP cost to log time? |
| C4 | proposed | medium | Is a constant-state recurrent core better than attention at the 1-5M parameter scale? |
| C5 | selected | medium | Can a large model run once per K tokens with a tiny decoder emitting the K tokens? |
| C6 | proposed | low | Can binary hypervector algebra (XOR/popcount) carry language modelling? |
| D1 | supported | proven identity | How many tokens can be sampled in parallel without changing the distribution? |
| D2 | proposed | medium | Can a small autoregressive head emit k tokens from one trunk state? |
| D3 | refuted | medium-high (one model) | Can runs of deterministic tokens be emitted in one step from memory? |
| D4 | proposed | medium | Can a plan be expanded in parallel segments? |
| E1 | partially_supported | medium | Can compute be spent in proportion to surprisal? |
| E2 | proposed | medium | Can MLP rows that will be inactive be skipped before they are read? |
| E3 | partially_supported | high that it fails for pretrained models; medium that the trained-in form scales | Can the vocabulary softmax be restricted to candidates proposed by memory? |
| E4 | proposed | medium | How often is the final greedy token already decided at an intermediate layer? |
| E5 | proposed | medium | Can attention over very long contexts be replaced by index lookups? |
| F1 | selected | low-medium | Can a large model's behaviour be distilled into core + memory rather than into a small dense net? |
| F2 | proposed | medium for code/JSON only | Can regular behaviour be compiled into explicit programs? |
| F3 | selected | low | Do facts and skills separate, so that a small core holds skills and memory holds facts? |
| G1 | selected | medium | Can TB-scale parameters live on SSD and be paged sparsely at interactive rates? |
| G2 | supported | high (arithmetic from measured constants; count-tier cost estimated) | How large a RAM-resident memory can be consulted at 10k tok/s? |
| G3 | supported | high at small scale | How much does a count-based infinity-gram tier add to a neural core? |
| G4 | selected | medium | Can learning be done by writing to memory instead of gradient descent? |
| G5 | proposed | medium | Can the context itself be indexed so that 1M-token contexts cost O(log T) per token? |
| H1 | refuted | medium (one small model, 0.9M-token store) | Is generated text 'decision-sparse'? |
| H2 | deferred | low | Can hidden-state computation be memoised across contexts? |
| H3 | proposed | low | Can a fixed random dynamical system with a trained readout model language? |
| H4 | refuted | medium | Can upper reasoning tiers run asynchronously, only on prediction error? |
| H5 | proposed | low | Can a model be partially evaluated with respect to a fixed context? |
| H6 | refuted | high that it fails | Is there a certificate that a drafted token is correct that is cheaper than the forward pass? |

## Track A — Exact computational acceleration

### A1 — How many final tokens can one weight pass of an unchanged model certify?

- **Hypothesis:** On bandwidth-bound hardware a pass over k drafted positions costs about one single-token pass, so lossless speed-up equals mean accepted draft length + 1 when drafts are free (suffix lookup).
- **Mathematical formulation:** S = E[L+1] / (1 + alpha*k + c_draft); iid acceptance p gives E[L] = p(1-p^k)/(1-p), S -> 1/(1-p).
- **Assumptions:** Greedy decoding; verification cost sub-linear in k (alpha << 1).
- **Expected advantage:** 2-10x exact, no retraining.
- **Existing research:** Leviathan 2023 speculative decoding; REST; prompt-lookup decoding; SAM-decoding; Token Recycling.
- **Predicted failure conditions:** alpha not small (compute-bound GPU, or tiny models where per-position compute dominates); low p on novel text.
- **Experiment:** EXP-03: SmolLM2 greedy with suffix-store drafts; measure alpha, E[L], wall-clock, exact match.
- **Results:** EXP-03 (M15), SmolLM2-135M, 300 Dolly test prompts: one weight pass certifies 2.06 tokens on average with own-answer store + context drafts (95% CI 1.96-2.15); 1.45 with context only. Real loop reproduces greedy exactly on 100/100 prompts. Wall-clock on cloud CPU only: 1.02x (store+context, k=16), 1.22x (context). GPU wall-clock on the laptop not measured. Prediction S in 1.5-3x holds for the token count; S > 5x not seen (best category 3.7). Replicated on SmolLM2-360M (w5, M19): 1.90 tokens/pass (CI 1.80-2.02), exact loop 100/100 at k=16 and k=4; CPU wall-clock 0.88x-1.15x. Tree-shaped multi-draft speculation is being measured (worker p9, p7).
- **Confidence:** high (one model, one prompt set)
- **Status:** partially_supported
- **Edges:** H1 generalises A1; A2 depends_on A1; A6 alternative_to A1; D3 shares_structure_with A1; H6 contradicts A1

### A2 — Does a datastore built from the model's OWN outputs raise acceptance, and how does acceptance scale with store size?

- **Hypothesis:** Self-distilled suffix stores match the model's greedy continuation more often than human-text stores, with E[L] growing roughly linearly in log(store tokens).
- **Mathematical formulation:** E[L](M) ~ a + c*log10(M) for store size M tokens; lossless S(M) ~ E[L](M)+1.
- **Assumptions:** The model's local continuation is largely a function of a short suffix.
- **Expected advantage:** Converts idle offline compute and SSD space into exact online speed.
- **Existing research:** REST (corpus store), Token Recycling (recycles own candidates online), infini-gram scaling.
- **Predicted failure conditions:** Slope c too small: a 10x gain would need more store than fits on disk.
- **Experiment:** EXP-03: stores of 10^4..10^6+ self-generated tokens vs equal-size human text; fit slope; test on held-out prompts.
- **Results:** EXP-03b: store of the model's own answers gives accepted length 0.48 vs 0.24 for human answers to the same prompts, slope +0.13 vs +0.065 accepted tokens per decade of store. Scaling is logarithmic: tokens/pass = 1.05 + 0.161 log10(store tokens) with context. 10x is unreachable by store growth (log law: never; power law N^0.22: ~5e11 tokens). Prior art (SuffixDecoding, SSSD) already uses own outputs; the equal-prompt self-vs-human comparison and the fitted law are the new measurements. Replicated on SmolLM2-360M: own answers accept 1.8x what human answers do; +0.150 tokens/pass per decade.
- **Confidence:** high for the direction; scaling law measured over 2.4 decades only
- **Status:** supported
- **Edges:** A2 depends_on A1

### A3 — Can remaining layers be provably skipped once the argmax is certain?

- **Hypothesis:** A Lipschitz/interval bound on the remaining layers certifies the greedy token early for a useful fraction of tokens.
- **Mathematical formulation:** Skip layers l+1..L if margin_l > 2*prod_j Lip_j * ||residual bound||.
- **Assumptions:** Tight per-layer Lipschitz bounds exist.
- **Expected advantage:** Exact layer skipping.
- **Existing research:** CALM, LayerSkip (not exact); interval bound propagation.
- **Predicted failure conditions:** Bounds grow exponentially with depth; LayerNorm/attention have large worst-case Lipschitz constants.
- **Experiment:** Compute empirical vs certified margins on SmolLM2.
- **Results:** (none yet)
- **Confidence:** low (expect vacuous bounds)
- **Status:** deferred
- **Edges:** E4 alternative_to A3

### A4 — Can lossless entropy coding of weights cut memory traffic?

- **Hypothesis:** Quantised weights have entropy well below their stored bit width, so in-cache decoding raises tokens/s on bandwidth-bound hardware.
- **Mathematical formulation:** traffic = N*H(w)/8 bytes instead of N*b/8; gain b/H if decode rate > bandwidth.
- **Assumptions:** Decoder throughput exceeds DRAM bandwidth per core.
- **Expected advantage:** <= b/H, expected 1.1-1.5x.
- **Existing research:** ZipNN, Huff-LLM, entropy-coded quantisation.
- **Predicted failure conditions:** H close to b (measured in EXP-02); decoder slower than DRAM.
- **Experiment:** EXP-02 measures H(w) at several bit widths.
- **Results:** EXP-02: entropy coding saves 19% at 4 bits (3.26 bits) and 19% at 8 bits (6.45 bits); lossless zstd on fp16 gives 12.3 of 16 bits (1.30x). Upper bound on traffic reduction about 1.2-1.3x, before decoder cost. Decoder speed not measured.
- **Confidence:** high that gain is <= 1.25x
- **Status:** partially_supported
- **Edges:** B1 supports A4

### A5 — Can the exact argmax over the vocabulary be found without the full V*d product?

- **Hypothesis:** Norm-bounded pruning (Cauchy-Schwarz on residual dimensions after a low-dim projection) certifies the top-1 token after scoring a small fraction of V.
- **Mathematical formulation:** score(v) <= s_k(v) + ||h_rest||*||e_rest(v)||; stop when bound < best exact score.
- **Assumptions:** Output embeddings have fast-decaying spectrum in a rotated basis.
- **Expected advantage:** Exact output layer at 5-20x fewer MACs; matters only for tiny cores where V*d dominates.
- **Existing research:** Exact MIPS bounds, SVD-softmax (Shim 2017), adaptive softmax.
- **Predicted failure conditions:** Flat spectrum makes bounds loose.
- **Experiment:** Measure candidates surviving the bound on SmolLM2 output layer.
- **Results:** (none yet)
- **Confidence:** medium
- **Status:** proposed
- **Edges:** E3 alternative_to A5

### A6 — Does Jacobi fixed-point iteration make exact greedy decoding parallel?

- **Hypothesis:** Iterating all k future positions in parallel converges in fewer than k passes.
- **Mathematical formulation:** y^(i+1)_t = argmax f(y^(i)_<t); passes <= k with equality in the worst case.
- **Assumptions:** Many positions stabilise early.
- **Expected advantage:** Reported ~1.4x.
- **Existing research:** Santilli 2023 Jacobi decoding; consistency LLMs.
- **Predicted failure conditions:** Language has long dependency chains: each pass usually fixes only one new token.
- **Experiment:** Subsumed by A1 (a draft source is strictly more informative than a random init).
- **Results:** (none yet)
- **Confidence:** high that A1 dominates
- **Status:** deferred
- **Edges:** A6 alternative_to A1


## Track B — Representational compression

### B1 — Do trained weights contain exploitable redundancy beyond quantisation?

- **Hypothesis:** NULL: trained transformer weights are close to incompressible structured noise; entropy after b-bit quantisation is near b bits, spectra are heavy but not low-rank, cross-layer correlation is near zero.
- **Mathematical formulation:** H(Q_b(w)) vs b; stable rank ||W||_F^2/||W||_2^2; energy captured by rank-r SVD; corr(vec W_l, vec W_m).
- **Assumptions:** SmolLM2-class models are representative.
- **Expected advantage:** Bounds what direct weight compression (Track B) can ever give.
- **Existing research:** ZipNN; low-rank studies; lottery ticket literature.
- **Predicted failure conditions:** Strong hidden structure appears (then exploit it).
- **Experiment:** EXP-02 on SmolLM2-135M/360M weights.
- **Results:** EXP-02, SmolLM2-135M, 211 matrices, 134.5M params. Entropy after b-bit uniform quantisation: 1.86/2, 2.58/3, 3.26/4, 4.74/6, 6.45/8 bits. zstd-19 on the symbols is never below order-0 entropy (no sequential structure). 88% of rank is needed for 99% of energy, 61% for 90% (not low-rank). Adjacent-layer weight correlation |r| <= 0.017. Only structure found: top-32 residual-stream singular subspaces of adjacent layers overlap 0.18-0.29 vs 0.056 random. Gap to the Gaussian rate-distortion bound is about 0.5 bit/weight. Replicated on SmolLM2-360M (361.8M params): 4-bit entropy 3.34, fp16 zstd 12.28 bits, 88% rank for 99% energy, adjacent-layer |r| <= 0.017.
- **Confidence:** high (two models of one family)
- **Status:** supported
- **Edges:** B1 supports A4; B1 contradicts B2; B1 contradicts B3

### B2 — Can weights be regenerated from seeds faster than they can be read?

- **Hypothesis:** Blocks of weights expressed as few coefficients over a PRNG basis reach < 2 bits/weight with usable accuracy and are reconstructed in cache.
- **Mathematical formulation:** w_block ~ U(seed) c, c in R^k, k << block; bits = (seed + k*b_c)/block.
- **Assumptions:** Random bases span weight blocks adequately.
- **Expected advantage:** Memory traffic replaced by compute (which the GPU has spare: 16 FLOP/byte balance).
- **Existing research:** SeedLM (Apple 2024), random-projection compression.
- **Predicted failure conditions:** If B1's null holds, random bases need k ~ block size: no gain beyond ~3 bits.
- **Experiment:** Synthetic: least-squares fit of real weight blocks on PRNG bases; error vs bits.
- **Results:** Not run. EXP-02 shows no structure beyond the marginal distribution, and random-codebook coding cannot beat the rate-distortion bound, so at most about 0.5 bit/weight is available to any better quantiser on this evidence.
- **Confidence:** low
- **Status:** deferred
- **Edges:** B1 contradicts B2

### B3 — Can one shared block plus small per-layer deltas replace L distinct layers?

- **Hypothesis:** Layers are perturbations of a shared operator after basis alignment.
- **Mathematical formulation:** W_l = W_0 + U_l V_l^T, rank r << d.
- **Assumptions:** Residual stream keeps a common basis.
- **Expected advantage:** Up to L-fold size cut; shared block stays in cache.
- **Existing research:** ALBERT, Universal Transformer, MiniViT weight multiplexing.
- **Predicted failure conditions:** Cross-layer weight correlation ~0 (EXP-02) means post-hoc sharing fails; needs training from scratch.
- **Experiment:** EXP-02 cross-layer correlation and delta rank.
- **Results:** EXP-02: same-role matrices in adjacent layers are uncorrelated (|r| <= 0.017), so W_l = W_0 + low-rank delta does not hold for a trained model. A weak shared residual subspace exists (3-5x random overlap in the top 32 of 576 directions). Sharing would have to be trained in, not extracted.
- **Confidence:** high for post-hoc sharing
- **Status:** refuted
- **Edges:** B1 contradicts B3

### B4 — What is the minimum storage for the knowledge in a multi-TB model?

- **Hypothesis:** Knowledge capacity is about 2 bits/parameter, so a 10^12-parameter model carries up to ~250 GB of irreducible knowledge.
- **Mathematical formulation:** bits_knowledge <= ~2N (empirical law); RAM 24 GB << 250 GB.
- **Assumptions:** Allen-Zhu & Li scaling law transfers to large models.
- **Expected advantage:** Shows O3 needs disk-resident sparse access, not compression into RAM.
- **Existing research:** Allen-Zhu & Li 2024 (Physics of LMs 3.3).
- **Predicted failure conditions:** Large models are far below capacity (then they compress much further).
- **Experiment:** Analytical; see MATHEMATICAL_RESULTS R11.
- **Results:** (none yet)
- **Confidence:** medium
- **Status:** supported
- **Edges:** B4 supports G1

### B5 — Do tensor-train/Kronecker factorisations of embeddings keep quality?

- **Hypothesis:** Embedding tables factor far better than transformer blocks.
- **Mathematical formulation:** E ~ TT-cores, params O(sum r^2 n_i) vs V*d.
- **Assumptions:** Token embeddings have low multilinear rank.
- **Expected advantage:** Embeddings are 20-60% of small-model parameters.
- **Existing research:** TT-embeddings (Hrinchuk 2020), Kronecker embeddings.
- **Predicted failure conditions:** Loss of rare-token precision.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Confidence:** medium
- **Status:** proposed


## Track C — Architectural reinvention

### C1 — Can a tiny in-cache dense core plus a very large sparsely-read hashed n-gram memory beat a dense model at equal bytes touched per token?

- **Hypothesis:** At a fixed budget (core <= ~5M params, <= ~30 memory rows read per token), adding hashed n-gram memory lowers held-out bits/token materially and keeps improving as the table grows.
- **Mathematical formulation:** h0 = E[x_t] + sum_n M_n[hash_n(x_{t-n+1..t})]; cost = 2*N_core FLOP + (N_orders) row reads; table size S free.
- **Assumptions:** Much of next-token information is a function of the recent suffix; collisions are tolerable.
- **Expected advantage:** Knowledge capacity grows with table size at constant compute: the only route to O1/O3 allowed by R2-R4.
- **Existing research:** RNNME (Mikolov 2011), SCONE (2025), BLT hash n-gram embeddings, N-Grammer, Memory Layers at Scale.
- **Predicted failure conditions:** Gain saturates with table size; gain vanishes as the core grows; no help on reasoning-type tokens.
- **Experiment:** EXP-04: train matched dense vs core+memory models on the same data; sweep table size; report bits/token vs bytes touched.
- **Results:** EXP-04e (M16), d=128, 20M training tokens, CPU: hashed input memory -0.24 bit/token, output memory -0.31, both -0.26, against -0.07 for doubling core depth, at equal core FLOPs. Falsifier (gain < 0.1 bit) not triggered. The gain disappears after interpolation with a count tier (5.45-5.49 for all). EXP-04g (M17): supplying the memory as an n-gram successor index through a two-level output layer gives 5.48 bits/token against 6.46, and is faster.
- **Confidence:** medium at 0.4M-parameter cores; unknown at useful scale
- **Status:** partially_supported
- **Edges:** C1 depends_on G2; C1 combines_with E3; C1 shares_structure_with G3; C1 depends_on F3; F1 depends_on C1; G1 combines_with C1; C4 combines_with C1

### C2 — Can product-quantised lookup replace matrix multiplication in the core?

- **Hypothesis:** Encoding activations with C sub-codebooks turns W x into C table lookups at d_in/C fewer operations.
- **Mathematical formulation:** W x ~ sum_c T_c[code_c(x)], T_c in R^{K x d_out}; cost C*d_out adds + encoding.
- **Assumptions:** Activations are quantisable with small error after training-aware tuning.
- **Expected advantage:** 10-30x fewer operations per layer; multiplication-free.
- **Existing research:** MADDNESS, LUT-NN, Stella Nera.
- **Predicted failure conditions:** Error compounds across layers; tables (K*C*d_out) exceed cache and become bandwidth-bound.
- **Experiment:** Synthetic: PQ error vs C on real activations.
- **Results:** (none yet)
- **Confidence:** low-medium
- **Status:** proposed
- **Edges:** C2 alternative_to C3

### C3 — Can tree-routed feed-forward layers cut MLP cost to log time?

- **Hypothesis:** A binary tree of neurons selects O(log n) neurons per token with small loss.
- **Mathematical formulation:** cost O(d log n) instead of O(d n).
- **Assumptions:** Hard routing trainable.
- **Expected advantage:** Up to 100x on the MLP.
- **Existing research:** Fast feedforward networks, UltraFastBERT.
- **Predicted failure conditions:** Accuracy collapse on generative LM; attention then dominates.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Confidence:** low
- **Status:** proposed
- **Edges:** C2 alternative_to C3

### C4 — Is a constant-state recurrent core better than attention at the 1-5M parameter scale?

- **Hypothesis:** With memory tables supplying local context, a recurrent core gives equal quality at lower per-token traffic (no KV cache growth).
- **Mathematical formulation:** state O(d) vs O(T*d*L); cost per token independent of context length.
- **Assumptions:** Long-range needs are modest at this scale.
- **Expected advantage:** Unbounded context at O(1) per token.
- **Existing research:** RWKV, Mamba, xLSTM, minGRU.
- **Predicted failure conditions:** Recall of distant tokens fails.
- **Experiment:** EXP-04 ablation if time permits.
- **Results:** (none yet)
- **Confidence:** medium
- **Status:** proposed
- **Edges:** C4 combines_with C1

### C5 — Can a large model run once per K tokens with a tiny decoder emitting the K tokens?

- **Hypothesis:** Per-token cost C_global/K + C_local with small quality loss.
- **Mathematical formulation:** cost/token = 2 N_g / K + 2 N_l.
- **Assumptions:** Semantics change slower than tokens.
- **Expected advantage:** K-fold on the dominant term.
- **Existing research:** MegaByte, Block Transformer, Byte Latent Transformer, Large Concept Models.
- **Predicted failure conditions:** Local decoder too weak; quality loss at K > 4-8.
- **Experiment:** Not scheduled this session (needs long training).
- **Results:** In progress: worker p5 (global trunk once every K tokens + tiny local decoder with the short-list head) on TinyStories.
- **Confidence:** medium
- **Status:** selected
- **Edges:** C5 shares_structure_with D2; C5 shares_structure_with H4

### C6 — Can binary hypervector algebra (XOR/popcount) carry language modelling?

- **Hypothesis:** Binding and bundling of 10k-bit vectors replaces float matmul.
- **Mathematical formulation:** cost d/64 word ops per bind.
- **Assumptions:** Similarity structure suffices.
- **Expected advantage:** Bit-parallel CPU arithmetic.
- **Existing research:** Hyperdimensional computing (Kanerva), binary networks.
- **Predicted failure conditions:** Far below neural quality on LM benchmarks.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Confidence:** low
- **Status:** proposed


## Track D — Parallel generation

### D1 — How many tokens can be sampled in parallel without changing the distribution?

- **Hypothesis:** Exactly those sets whose conditional total correlation is zero; in practice the low-entropy tokens.
- **Mathematical formulation:** KL(p(x_S|c) || prod_i p(x_i|c)) = TC(x_S|c).
- **Assumptions:** Factorised per-position sampling.
- **Expected advantage:** Explains and bounds diffusion-LM speed-ups.
- **Existing research:** MDLM, SEDD, Mercury; Li & Cai 2025.
- **Predicted failure conditions:** N/A (identity).
- **Experiment:** Analytical (R8); EXP-03 measures the free-token fraction.
- **Results:** (none yet)
- **Confidence:** proven identity
- **Status:** supported
- **Edges:** H1 shares_structure_with D1; D1 supports D4

### D2 — Can a small autoregressive head emit k tokens from one trunk state?

- **Hypothesis:** Trunk cost amortised over k tokens with graceful loss.
- **Mathematical formulation:** cost/token = C_trunk/k + C_head.
- **Assumptions:** Trunk state carries k tokens of plan.
- **Expected advantage:** k-fold.
- **Existing research:** Multi-token prediction (Gloeckle 2024), Block Transformer.
- **Predicted failure conditions:** Quality loss grows with k.
- **Experiment:** Covered conceptually by C5.
- **Results:** (none yet)
- **Confidence:** medium
- **Status:** proposed
- **Edges:** C5 shares_structure_with D2

### D3 — Can runs of deterministic tokens be emitted in one step from memory?

- **Hypothesis:** A measurable fraction of output tokens lie in runs where the suffix store has a unique successor that the model would also choose.
- **Mathematical formulation:** tokens/step = 1 + E[run length of agreed unique successors].
- **Assumptions:** Store is large; agreement predictor calibrated.
- **Expected advantage:** Multiplies any core's tokens/s by mean run length.
- **Existing research:** Copy-is-all-you-need, NEST, phrase-level retrieval generation.
- **Predicted failure conditions:** Runs short on novel text; unverified emission changes outputs.
- **Experiment:** EXP-03 run-length statistics (lossless variant = A1).
- **Results:** EXP-03b confidence table: no threshold gives exact unverified emission with useful coverage. Order>=16 & unanimous: 4.5% of tokens at 97.1% precision; order>=12 & >=8 unanimous matches: 0.39% of tokens, 116/116 correct. Runs must still be verified; as drafts they are already counted in A1.
- **Confidence:** medium-high (one model)
- **Status:** refuted
- **Edges:** D3 shares_structure_with A1

### D4 — Can a plan be expanded in parallel segments?

- **Hypothesis:** Outline then parallel infill gives near-linear speed-up in segments.
- **Mathematical formulation:** passes ~ len(plan) + max segment length.
- **Assumptions:** Segments conditionally independent given the plan.
- **Expected advantage:** Segment-fold on long outputs.
- **Existing research:** Skeleton-of-Thought.
- **Predicted failure conditions:** Cross-segment coherence loss; limited by compute bound R3.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Confidence:** medium
- **Status:** proposed
- **Edges:** D1 supports D4


## Track E — Computation elimination

### E1 — Can compute be spent in proportion to surprisal?

- **Hypothesis:** A cheap predictor's confidence identifies tokens whose big-model argmax it already matches, so the big model can be skipped there with bounded disagreement.
- **Mathematical formulation:** skip iff conf_cheap > tau; cost = (1-f_skip)*C_big + C_cheap; error = P(disagree | skipped).
- **Assumptions:** Cheap confidence is calibrated against big-model agreement.
- **Expected advantage:** 1/(1-f_skip); non-exact.
- **Existing research:** Cascades, Big-Little decoders, BLT entropy patching.
- **Predicted failure conditions:** Skipped tokens still must be absorbed into the big model's state, so cost is deferred not removed (unless batched).
- **Experiment:** EXP-03: agreement vs confidence curves.
- **Results:** EXP-03b: the model must still be consulted on 48.6% of tokens with the best store (63% of passes accept nothing). Surprisal-proportional compute via memory saves about half the passes, not an order of magnitude. EXP-04c: count-tier confidence does not identify positions where the model can be skipped (59% agreement at the confident 19% of positions). Trained-in gating (two-exit model) is being tested by worker q1.
- **Confidence:** medium
- **Status:** partially_supported
- **Edges:** H1 generalises E1; H4 generalises E1

### E2 — Can MLP rows that will be inactive be skipped before they are read?

- **Hypothesis:** A cheap predictor selects the 10-20% of MLP neurons that matter per token.
- **Mathematical formulation:** traffic *= active fraction.
- **Assumptions:** Activation sparsity is predictable.
- **Expected advantage:** 3-6x less MLP traffic.
- **Existing research:** Deja Vu, LLM in a flash, ReLU strikes back.
- **Predicted failure conditions:** SiLU/GELU models have weak sparsity; predictor cost.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Confidence:** medium
- **Status:** proposed

### E3 — Can the vocabulary softmax be restricted to candidates proposed by memory?

- **Hypothesis:** The union of n-gram successor lists plus the most frequent tokens (about 64-256 ids) contains the full-softmax argmax >95% of the time.
- **Mathematical formulation:** cost m*d instead of V*d; error = P(argmax not in shortlist).
- **Assumptions:** Store coverage of local continuations.
- **Expected advantage:** V/m (about 200-800x) on the output layer, which dominates tiny cores.
- **Existing research:** NMT candidate lists (Jean 2015), adaptive softmax, kNN-LM.
- **Predicted failure conditions:** Rare/novel tokens missed; recall drops out of domain.
- **Experiment:** EXP-04: shortlist recall and resulting greedy-agreement.
- **Results:** EXP-04c (M14): order-4 successor shortlist from 126M tokens of WikiText-103 contains the argmax of SmolLM2-135M on 86.6% of positions at m=64, 92.1% at m=256, 95.7% at m=1024 (360M model: 85.7/91.6/95.4%). Restricting the softmax changes 13% of greedy decisions at m=64. Recall grows ~4.8 points per decade of index. A frequency-only list reaches 47.9% at m=64. In-domain tiny cores (EXP-04e/05, M16): shortlist at m=64 keeps top-1 accuracy (29.9% vs 29.5%) and gives 3.4x tokens/s on one cloud CPU thread. Trained-in two-level form (EXP-04g, M17): head = 64 successors + escape, tail only after escape: 5.48 vs 6.46 bits/token for the same core, 1.38x (exact greedy) to 3.07x (head-only) faster; exact greedy needs the tail on 42% of tokens. Round-1 workers (M18): the two-level head equals interpolation with the same count model in quality (5.334 vs 5.331 at 60M tokens), keeps a 0.56-bit lead over the full softmax at d=128/60M and 0.30 at d=256/30M; speed advantage shrinks with core size; count-model tail gives exact decoding at head-only speed for +0.16-0.22 bit; on TinyStories the model beats the published 1M model at 7.6-10x its speed (vocabulary confound). Prior art: Bengio et al. 2000 short list.
- **Confidence:** high that it fails for pretrained models; medium that the trained-in form scales
- **Status:** partially_supported
- **Edges:** C1 combines_with E3; E3 alternative_to A5

### E4 — How often is the final greedy token already decided at an intermediate layer?

- **Hypothesis:** A large fraction of tokens are decided by mid-depth.
- **Mathematical formulation:** f(l) = P(argmax_l = argmax_L).
- **Assumptions:** Logit lens is usable without retraining.
- **Expected advantage:** Up to L/l on easy tokens (non-exact).
- **Existing research:** CALM, LayerSkip, logit lens.
- **Predicted failure conditions:** Pretrained models without early-exit training are poorly calibrated at intermediate layers.
- **Experiment:** Optional add-on to EXP-03.
- **Results:** (none yet)
- **Confidence:** medium
- **Status:** proposed
- **Edges:** E4 alternative_to A3

### E5 — Can attention over very long contexts be replaced by index lookups?

- **Hypothesis:** A suffix/hash index over the context retrieves the few positions that matter in O(log T).
- **Mathematical formulation:** cost O(log T + k d) instead of O(T d).
- **Assumptions:** Useful attention mass is concentrated on lexically or semantically matching positions.
- **Expected advantage:** 1M-token contexts at near-constant cost.
- **Existing research:** Reformer LSH attention, kNN attention, Unlimiformer.
- **Predicted failure conditions:** Diffuse attention patterns; aggregation tasks.
- **Experiment:** Covered partially by G5.
- **Results:** (none yet)
- **Confidence:** medium
- **Status:** proposed
- **Edges:** G5 alternative_to E5


## Track F — Intelligence distillation

### F1 — Can a large model's behaviour be distilled into core + memory rather than into a small dense net?

- **Hypothesis:** Memory tables trained on teacher outputs absorb the teacher's context-specific facts; the core only needs the residual.
- **Mathematical formulation:** min KL(teacher || core+memory) over tables of size S; residual entropy falls with S.
- **Assumptions:** C1 holds.
- **Expected advantage:** Student quality bounded by table size, not core size.
- **Existing research:** Standard distillation; residual n-gram learning (Li 2022).
- **Predicted failure conditions:** Residual is dominated by reasoning that tables cannot hold.
- **Experiment:** Follow-up to EXP-04 if C1 is supported.
- **Results:** In progress: worker p6 (distillation of TinyStories-28M into the two-level model in shared GPT-2-compact tokens).
- **Confidence:** low-medium
- **Status:** selected
- **Edges:** F1 depends_on C1

### F2 — Can regular behaviour be compiled into explicit programs?

- **Hypothesis:** Formatting, arithmetic and syntax can be executed by synthesised automata at near-zero cost.
- **Mathematical formulation:** cost O(1) per token for rule-covered tokens.
- **Assumptions:** Rule coverage identifiable.
- **Expected advantage:** Removes compute on rule-covered tokens.
- **Existing research:** Grammar-constrained decoding, neurosymbolic distillation, tool use.
- **Predicted failure conditions:** Coverage small outside structured output.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Confidence:** medium for code/JSON only
- **Status:** proposed

### F3 — Do facts and skills separate, so that a small core holds skills and memory holds facts?

- **Hypothesis:** Core capacity needed for reasoning procedures is small once factual recall is externalised.
- **Mathematical formulation:** loss(core, memory) decomposes; d loss/d core-size small at large memory.
- **Assumptions:** Separation exists.
- **Expected advantage:** Would make O1 and O4 compatible.
- **Existing research:** RAG, Memory Layers at Scale, retrieval-pretrained LMs.
- **Predicted failure conditions:** Reasoning quality tracks core size regardless of memory (expected by many).
- **Experiment:** EXP-04: core-size x memory-size grid, interaction term.
- **Results:** Not tested directly. EXP-04e: hashed memory and count tier are substitutes at the 0.4M-core scale (gain of one vanishes when the other is present), which is evidence that at this scale both store the same local statistics rather than separating facts from skills.
- **Confidence:** low
- **Status:** selected
- **Edges:** C1 depends_on F3


## Track G — Memory and knowledge

### G1 — Can TB-scale parameters live on SSD and be paged sparsely at interactive rates?

- **Hypothesis:** With <= I/r page reads per token (about 30 at 10k tok/s), a disk-resident table extends memory beyond RAM.
- **Mathematical formulation:** pages/token <= IOPS / r; bytes/token <= 4096*IOPS/r.
- **Assumptions:** Measured QD32 random-read IOPS; lookups batchable across a speculative window.
- **Expected advantage:** Capacity limited by disk (TB) rather than RAM.
- **Existing research:** DiskANN, SCONE offloaded embeddings, infini-gram on disk.
- **Predicted failure conditions:** QD1 latency (about 50-100 us) caps serial dependent lookups at ~1 per token at 10k tok/s.
- **Experiment:** EXP-01 measures IOPS; table-on-disk prototype if C1 is supported.
- **Results:** Not run. M13 gives the read cost of a count tier (about 10 random reads per token); a disk-resident version would need ~10 SSD reads per token, i.e. ~5,000 tok/s at the measured 49k IOPS (estimate from M0, not measured). Index-size scaling measured (w4, M18 d): 0.44 bit/token per decade for the two-level model, so a TB-scale index would not by itself give a strong model.
- **Confidence:** medium
- **Status:** selected
- **Edges:** B4 supports G1; G1 combines_with C1

### G2 — How large a RAM-resident memory can be consulted at 10k tok/s?

- **Hypothesis:** About 10^3 uncached 64-byte reads per token are affordable, so a ~20 GB table is usable at full rate.
- **Mathematical formulation:** reads/token <= R_random / r.
- **Assumptions:** Measured random-access rate with memory-level parallelism.
- **Expected advantage:** 20-40 billion low-precision memory parameters at constant per-token cost.
- **Existing research:** Product-key memory, Memory Layers at Scale.
- **Predicted failure conditions:** TLB misses on 4 KiB pages.
- **Experiment:** EXP-01.
- **Results:** M5: 3,200 random DRAM reads per token at 10k tok/s. M13: an order-5 count tier needs ~10 reads per token, 0.3% of that budget; its index is 46 bytes per training token (5.5 GB for 118M tokens).
- **Confidence:** high (arithmetic from measured constants; count-tier cost estimated)
- **Status:** supported
- **Edges:** C1 depends_on G2

### G3 — How much does a count-based infinity-gram tier add to a neural core?

- **Hypothesis:** Interpolating suffix-array counts with a small core gives large perplexity gains that grow with corpus size.
- **Mathematical formulation:** p = lambda(conf) p_ngram + (1-lambda) p_core.
- **Assumptions:** Corpus matches the test domain.
- **Expected advantage:** Training-free capacity growth.
- **Existing research:** infini-gram, kNN-LM, neural cache.
- **Predicted failure conditions:** Domain shift; sparse counts at long orders.
- **Experiment:** EXP-04 baseline row (n-gram alone and interpolated).
- **Results:** M13: KN-5 alone 6.25 bits/token (GPT-2 BPE, 118M tokens), 1.24 bits per decade of corpus. M16: on the 8k BPE the count tier alone (5.53) beats every tiny neural model (6.15-6.46); interpolation gives 5.45-5.49, i.e. the tier adds ~0.7-1.0 bit to a 0.4-0.8M core and the core adds ~0.3 bit to the tier. M17: the same combination as one model with a shortlist head: 5.48.
- **Confidence:** high at small scale
- **Status:** supported
- **Edges:** C1 shares_structure_with G3; G4 depends_on G3

### G4 — Can learning be done by writing to memory instead of gradient descent?

- **Hypothesis:** Appending n-gram rows from new text improves held-out loss on that domain immediately, with no forgetting.
- **Mathematical formulation:** loss(new domain) after insertion of M tokens, zero gradient steps on the core.
- **Assumptions:** C1/G3 hold.
- **Expected advantage:** Continual learning at disk-write cost.
- **Existing research:** kNN-LM datastore growth, neural cache, RETRO.
- **Predicted failure conditions:** Only surface statistics are learned.
- **Experiment:** EXP-04 add-on: insert domain text into the count tier.
- **Results:** In progress: worker q6 (adding text to the index versus gradient fine-tuning, domain shift and new names).
- **Confidence:** medium
- **Status:** selected
- **Edges:** G4 depends_on G3

### G5 — Can the context itself be indexed so that 1M-token contexts cost O(log T) per token?

- **Hypothesis:** An online suffix index over the context supplies copy candidates and memory rows regardless of context length.
- **Mathematical formulation:** per-token cost O(log T) lookups vs O(T d) attention.
- **Assumptions:** Long-context use is dominated by retrieval/copy.
- **Expected advantage:** Context length decoupled from compute.
- **Existing research:** Prompt-lookup decoding, neural cache, infini-gram.
- **Predicted failure conditions:** Tasks needing aggregation over the whole context.
- **Experiment:** EXP-03 prompt-lookup variant at long contexts.
- **Results:** (none yet)
- **Confidence:** medium
- **Status:** proposed
- **Edges:** G5 alternative_to E5


## Track H — Unconventional inventions

### H1 — Is generated text 'decision-sparse'?

- **Hypothesis:** Only a minority of output tokens are decisions that require the full model; the rest are determined by a short suffix. The decision fraction f_d bounds lossless speed-up at 1/f_d.
- **Mathematical formulation:** f_d = P(cheap predictor argmax != model argmax); S_lossless <= 1/f_d (given free drafts, alpha=0).
- **Assumptions:** Greedy decoding.
- **Expected advantage:** A single measurable quantity that governs Tracks A, D and E.
- **Existing research:** Speculative decoding acceptance rates; Nguyen 2024 n-gram rule coverage of transformer predictions.
- **Predicted failure conditions:** f_d > 0.5 on realistic tasks (then lossless routes cap at 2x).
- **Experiment:** EXP-03.
- **Results:** EXP-03b: decision fraction 0.486 with own-answer store + context; 0.69 with context only. Not decision-sparse at this scale; decreases only ~0.04 per decade of store.
- **Confidence:** medium (one small model, 0.9M-token store)
- **Status:** refuted
- **Edges:** H1 generalises A1; H1 shares_structure_with D1; H1 generalises E1

### H2 — Can hidden-state computation be memoised across contexts?

- **Hypothesis:** For frequent suffixes the top-layer state is predictable from a table keyed by the suffix hash, and a cheap consistency check validates it.
- **Mathematical formulation:** h_L(context) ~ T[hash(suffix_k)] + low-rank correction.
- **Assumptions:** A cheap validity certificate exists.
- **Expected advantage:** Skips the forward pass on cache hits.
- **Existing research:** Attention memoisation, kNN-LM.
- **Predicted failure conditions:** No certificate cheaper than the forward pass (see H6); without it this is just E1.
- **Experiment:** Analytical; merged into E1/A1.
- **Results:** (none yet)
- **Confidence:** low
- **Status:** deferred
- **Edges:** H2 depends_on H6

### H3 — Can a fixed random dynamical system with a trained readout model language?

- **Hypothesis:** A large sparse reservoir (or cellular automaton) plus linear readout approaches trained-RNN quality.
- **Mathematical formulation:** s_t = f(A s_{t-1} + B x_t), A fixed sparse; train readout only.
- **Assumptions:** Echo-state property gives enough memory.
- **Expected advantage:** Training and inference with sparse integer updates.
- **Existing research:** Echo state networks, reservoir computing for text.
- **Predicted failure conditions:** Known: far worse than trained networks per parameter.
- **Experiment:** Cheap check inside EXP-04 if time permits.
- **Results:** (none yet)
- **Confidence:** low
- **Status:** proposed

### H4 — Can upper reasoning tiers run asynchronously, only on prediction error?

- **Hypothesis:** An event-driven hierarchy in which tier i+1 is invoked only when tier i's surprisal exceeds a threshold preserves quality at a fraction of compute.
- **Mathematical formulation:** cost = sum_i C_i * P(surprise_{i-1} > tau_i).
- **Assumptions:** Surprisal predicts need for deeper computation.
- **Expected advantage:** Compute proportional to information content.
- **Existing research:** Predictive coding, hierarchical multiscale RNN, BLT entropy patching, dynamic token pooling.
- **Predicted failure conditions:** Upper tier must still ingest skipped tokens (state continuity).
- **Experiment:** EXP-04: gate the neural core by count-tier confidence; measure quality vs fraction of core calls.
- **Results:** EXP-04c gating table: where the count tier is confident (context order>=3, share>=0.8; 18.9% of positions) its top candidate equals the 135M model's argmax 59% of the time. Running the core only on count-tier prediction error is not lossless; the count tier is a different predictor (75% accurate vs the model's 63% there).
- **Confidence:** medium
- **Status:** refuted
- **Edges:** C5 shares_structure_with H4; H4 generalises E1

### H5 — Can a model be partially evaluated with respect to a fixed context?

- **Hypothesis:** Specialising the network to a system prompt or domain yields a smaller residual network.
- **Mathematical formulation:** f(prompt, x) -> f_prompt(x) with fewer active parameters.
- **Assumptions:** Context makes many units constant.
- **Expected advantage:** Smaller active set per deployment.
- **Existing research:** KV prefix caching, prompt compression, pruning for a task.
- **Predicted failure conditions:** Few units are context-constant.
- **Experiment:** Not scheduled.
- **Results:** (none yet)
- **Confidence:** low
- **Status:** proposed

### H6 — Is there a certificate that a drafted token is correct that is cheaper than the forward pass?

- **Hypothesis:** A randomised sketch (Freivalds-style) could verify drafts in sub-linear time.
- **Mathematical formulation:** Freivalds verifies AB=C in O(n^2) given C; a network's output is not given, only a guessed token.
- **Assumptions:** Linear-algebraic verification transfers to nonlinear networks.
- **Expected advantage:** Would break bound R3.
- **Existing research:** Freivalds' algorithm; verifiable computation (needs a prover that did the work).
- **Predicted failure conditions:** A guessed argmax carries ~17 bits; verifying it requires the logits' ordering, which depends on all weights. No prover exists who has done the work.
- **Experiment:** Analytical argument in MATHEMATICAL_RESULTS R3.
- **Results:** No such certificate is known; exact per-token verification costs a full pass. Treated as a working impossibility, not a theorem.
- **Confidence:** high that it fails
- **Status:** refuted
- **Edges:** H6 contradicts A1; H2 depends_on H6
