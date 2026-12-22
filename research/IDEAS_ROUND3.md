# IDEAS FOR ROUND 3

Report of an independent hypothesis-generation sub-agent, received 2026-12-22 ~02:35 UTC, saved verbatim below. Its external references are search snippets only (marked [snippet]); nothing here is a measured result of this project. Decisions taken on it are recorded in NEXT_ACTIONS.md and RESUME.md.

---

# New experiment-ready hypotheses N1–N9 (2026-12-22)

**Basis.** I read CURRENT_STATE, MATHEMATICAL_RESULTS M0–M19, FAILED_APPROACHES, DISCOVERIES, PRIOR_ART (all), HYPOTHESES (40 nodes), NEXT_ACTIONS and worker_w7_notes; nothing in the repository was modified.

**Prior-art limits.** I ran about 45 web searches. arxiv.org, mattmahoney.net and proceedings.mlr.press do not resolve from this session, so every external source is **[snippet]** (search-engine summary, not read). They would have to be allowed in the session's network settings; I requested nothing. **[repo]** means taken from PRIOR_ART.md (read) but not re-verified by me. "From memory" items are unverified.

**Honest headline.** No idea here has more than about a 10% chance of ≥10× tokens/s at matched quality in the useful-quality regime. The likeliest ≥10× results are on narrower metrics: N7 (tokens/s at tiny-model quality) and N6 (RAM bytes at matched bits). N1 and N2 are the only two aimed at the real limit, where the advantage shrinks as the core grows.

All experiments use the M17 protocol: index and gradient data disjoint, equal vocabulary, equal training tokens, same engine and container for timing.

---

## N1. Lagged heavy lane

**Statement.** A per-token fast lane (tiny core plus index head) sees a heavy model's state only for tokens ≤ t−Δ. Because nothing emitted in the last Δ tokens depends on the heavy lane, it can process K = Δ positions per pass exactly, with no speculation or rollback.

**Mechanism and gain.**
- M2/M3: batching positions moves the GPU from the bandwidth bound to the compute bound and amortises τ_gpu = 83 µs over K.
- 28M-parameter fp32 heavy lane: single-stream ceiling is 179 GB/s ÷ 112 MB ≈ 1,600 tok/s; lagged ceiling is 1.78×10¹² ÷ 56 MFLOP ≈ 32,000 tok/s, so the fast lane (26k tok/s, cloud) becomes the limit.
- 135M fp16: about 660 → 6,600 tok/s (M3).
- That is 10–18× for the same heavy weights [ESTIMATE]. What survives at matched quality depends on one unmeasured quantity: the fraction ρ(Δ) of the heavy model's advantage that remains at lag Δ.
- On CPU-only there is no multiply-add gain, only batching efficiency (α ≈ 0.04–0.14, M15).

**Prior art.**
- Tandem Transformers (2402.08644) [snippet]: the small model attends to large-model representations of previous blocks, but the large model stays on the critical path once per block; 1.16×.
- Block Transformer (2406.02657) [snippet]: 10–20× batched GPU throughput; loss roughly log-linear in block length.
- N-vium (2605.13190) [snippet]: defers upper layers and batches them with later tokens, exact, +58%.
- Asynchronous speculative decoding (AMUSD 2410.17375, SwiftSpec 2506.11309, PicoSpec 2603.19133) [snippet]: asynchronous, but still verify-and-rollback.
- Delayed Streams Modeling (2509.08753) [snippet]: delay as a latency knob in speech.
- HRM-LM (2604.14442) [snippet] and Clockwork RNN.
- *Still new:* a trained-in lag of at least one block so the heavy lane is fully pipelined, the measured staleness curve ρ(Δ), and the index-backed fast lane. Architecturally this is incremental over Tandem; it also sharpens existing node C5.

**Experiment.**
- Data: TinyStories with the compacted GPT-2 vocabulary (29,364, from `06h`).
- Heavy lane: published TinyStories-28M, frozen, last-layer state computed on the fly (about 1–2k tok/s batched, so 6–11 h per run).
- Fast lane: the existing two-level d=128, L=2, m=64 model with input + W·g at the last block boundary ≤ t−K. K ∈ {1, 2, 4, 8, 16, 32, ∞}, one container each, 40M gradient tokens.
- Baselines: the same fast lane without g; the published 1M/3M/8M/28M ladder in the same engine; a Tandem-style variant (lag 1..K) as upper reference.
- Metric: bits/byte and ρ(K) = (b_fast − b_K)/(b_fast − b_28M); then laptop tok/s modelled from M0, labelled ESTIMATE.
- Expected: ρ(1) 0.6–0.8, ρ(8) 0.3–0.5, ρ(32) 0.15–0.3.
- **Falsifier:** ρ(8) < 0.2. That would also close C5 and D2 at this scale.
- Follow-up: SmolLM2-135M states on WikiText (about 20M tokens per container-day), then a geometric multi-rate stack (widths ×2, rates ÷4).

**Risk.** The heavy model's advantage may be fast local composition, not slow state. The fair baseline is a fused-kernel dense model of equal quality on the GPU, which may be nearly as fast. Tokens per joule get worse.

**Prior.** ≥2×: 30%. ≥10×: 5%.

---

## N2. Activation-addressed sparse-stream core

**Statement.** Make the residual stream wide (d = 1024–4096) and exactly k-sparse (k = 16–32, top-k after every sublayer). Every matrix product then becomes a sum of k weight rows, costing k·d_out, with the active indices acting as memory addresses.

**Mechanism and gain.**
- d = 1024, k = 16, 24 matrices: 0.39M multiply-adds per token, the same as the dense d=128, L=2 core.
- It holds 25M parameters (64× more) and touches 0.39 MB per token at int8, inside M3's 2.3 MB DRAM budget.
- Core cost becomes linear in d, the same order as the short-list head, which removes the d²-versus-d shrinkage of M18(c).
- If sparse parameters are worth about 1/3 of a dense parameter (Chorus [repo]), the dense equivalent costs several times more; 10× needs better than that.

**Prior art.**
- TopK Language Models (2506.21468) [snippet]: closest. TopK hidden states for interpretability; a secondhand figure gives perplexity 14.96 versus 11.76 dense at equal width, and sparsity is not used for compute.
- Spark Transformer (2506.06644) [snippet]: 8% of FFN neurons active, 2.5× fewer FLOPs, 1.79× CPU.
- Product-key memory (1907.05242), PEER (2407.04153), Memory Layers (2412.09764; "match dense models trained with 4× compute") [snippet].
- Numenta Complementary Sparsity (2112.13896) [snippet]: 100× on FPGA, vision.
- *Still new:* sparsity of the stream itself, so attention projections, FFN and head are all row gathers; an equal-multiply-add CPU comparison; co-design with M0's read budget.

**Experiment.**
- Data: TinyStories, 8k BPE, two-level head on every arm, **200M training tokens** (w7 shows that at 20–40M tokens data, not capacity, is the limit).
- Sparse arms: d ∈ {512, 1024, 2048} with k·d constant; straight-through top-k, k annealed.
- Dense arms at equal tokens: d128 L2, d256 L2, d256 L4, to locate the matched-quality dense cost.
- Cost: 1–2 container-days per arm.
- Metric: bits/byte against multiply-adds and measured µs per token.
- Expected: sparse d1024/k16 ≈ a dense core costing 2–4× more.
- **Falsifier:** not at least 0.02 bits/byte better than dense d128 L2 at equal multiply-adds. 10× requires matching d256 L4.

**Risk.** Top-k optimisation (dead units); about 384 row gathers per token may cost as much time as the dense core they replace; equal-width evidence (TopK LMs) is negative.

**Prior.** ≥2×: 30%. ≥10×: 5%.

---

## N3. Neural-key successor index

**Statement.** Key successor lists by a learned discrete code of the context (product-quantised core state, 2–4 sub-codes) as well as by the literal n-gram, and fill them by counting in one forward pass over the index corpus. Learned context classes pool statistics across surface forms, which literal n-grams cannot.

**Mechanism and gain.**
- Literal contexts fragment: 71% of test 5-grams are unseen (M13); head coverage is 76.5%; tail tokens cost 11.8 bits each (M17, M18f).
- Each point of coverage is worth about 0.07 bit. The cache variant gained 0.156 bit (M18g).
- Target: −0.15 to −0.35 bit at 3–6 extra RAM reads, zero extra multiply-adds.
- By the project's own exchange rate, quadrupling the core bought only 0.026 bits/byte (w7), so this would be worth more than 4× core compute.

**Prior art.**
- kNN-LM (1911.00172), Efficient kNN-LM (2109.04212) [repo/snippet].
- RetoMaton (2201.12431) [snippet]: clusters keys into automaton states.
- Xu et al. (2301.02828) [snippet]: approximate search generalises better.
- **Lngram / Lngram v2 (2605.24869, 2609.03426) [snippet]: closest.** Learned binary routing codes from hidden states, exact n-gram table lookup of gradient-trained memories.
- COUNT (2610.20456) [snippet, secondhand]: frozen count table as extra input, worth about 57% more compute at 1B.
- Class-based n-grams and random-forest LMs (from memory).
- *Still new:* counts rather than trained embeddings under learned keys, used as output candidates plus prior for a tiny core, and the index-size law. This is a combination of published parts.

**Experiment.**
- Data: WikiText-103, 8k BPE, M17 split.
- Keys: freeze the d128 L2 model; codes are 2 × 4,096 k-means sub-quantisers of h_t, fitted on gradient-split text only; one pass over 107.8M index tokens (1–2 h).
- Head: 48 literal + 16 code-keyed slots plus prior features; retrain for 20M tokens.
- Baselines: M17 (5.477); the cache variant (5.321); a **non-neural control** with the same slots filled from skip-gram or Brown-class contexts.
- Metric: bits/token, coverage, tok/s, at four index sizes.
- Expected: coverage 80–83%, −0.15 to −0.35 bit.
- **Falsifier:** less than 0.08 bit over the non-neural control. That would be the M16 absorption again.

**Risk.** Circularity: the code comes from a state that already sees the context, so the counts may restate what the core knows.

**Prior.** ≥2× (decode cost at matched bits): 35%. ≥10×: 8%.

---

## N4. Teacher-compiled soft index

**Statement.** Fill successor lists with a strong teacher's next-token distributions averaged over occurrences (expected counts) instead of one-hot corpus successors. For contexts seen one to three times, a single teacher distribution carries the information of many samples.

**Mechanism and gain.**
- The index law is −0.44 bit per decade (M18d), so a 10× "data-equivalent" from soft labels is worth about 0.4 bit at unchanged decode cost and index size.
- It helps only where variance, not the bias of a 4-gram key, is the limit.
- Offline cost: one teacher pass. The TinyStories-8M teacher over 50M tokens takes about 6–8 container-hours.

**Prior art.**
- Deoras et al. 2011 (sample from an RNNLM, train an n-gram) and Arisoy et al. (NNLM to back-off conversion) [snippet, via citing papers and patents].
- Suresh et al. (1905.08701) [snippet]: approximating neural models as WFA / n-grams.
- Krishnan et al. (2306.06892) [snippet]: n-gram probabilities taken directly from GPT-2; gains appear tied to interpolation with the count baseline.
- *Still new:* the soft index as the short-list head of a neural core, measured as a corpus-size multiplier. The idea is old in ASR and reported gains were modest (from memory).

**Experiment.**
- Data: TinyStories, compacted GPT-2 vocabulary shared by teacher and student.
- Arms: hard index 50M; soft index 50M (teacher top-16); hard index 200M and 458M (scaling control). Two-level d128 L2, 40M gradient tokens.
- Fair baseline: ordinary logit distillation of the same teacher into the same student.
- Metric: bits/byte, coverage, equivalent corpus multiplier.
- Expected: soft-50M ≈ hard-200M to hard-500M.
- **Falsifier:** multiplier < 2, or < 0.05 bit over hard-50M plus logit distillation.

**Risk.** TinyStories is already data-rich; key bias may dominate; WikiText has no same-vocabulary teacher on hand.

**Prior.** Index bytes at matched bits: ≥2× 40%, ≥10× 12%. As decode speed: ≥2× 20%, ≥10× 3%.

---

## N5. Phrase vocabulary with spell-out escape

**Statement.** A short-list head costs m·d whatever V is, so use 10⁵–10⁶ multi-token units and replace the vocabulary tail with an escape into sub-unit spelling through the same head. Core passes per byte fall and no V·d product is ever needed.

**Mechanism and gain.**
- Bytes per token: 4.2 → 7–10 on formulaic text.
- Input embedding is one RAM row; rare-unit embeddings are composed from sub-token embeddings.
- The ceiling is about 2–3×. This multiplies with other ideas; it is not a 10× idea alone.

**Prior art.**
- SuperBPE (2503.13423) [snippet]: 33% fewer tokens at 200k vocabulary, 27% less inference compute.
- Generation with Dynamic Vocabulary (2410.08481) [snippet]: phrases as units, −20% latency.
- zip2zip (2506.01084) [snippet]: 15–40% fewer tokens.
- Luong & Manning hybrid word–character (1604.00788) [snippet].
- PPM escape (from memory); Copy-is-all-you-need [repo].
- *Still new:* only the pairing "the short-list head makes V free, so push V to 10⁶ and delete the tail".

**Experiment.**
- Data: TinyStories; vocabularies 8k (baseline), 64k, 256k, 1M (mined phrases, greedy longest match).
- Same d128 L2 model, equal training and index *bytes*.
- Metric: bits/byte and exact-decode bytes/s in the same engine.
- Expected: within ±0.01 bits/byte at 1.6–2.2× bytes/s.
- **Falsifier:** more than 0.03 bits/byte worse with less than 1.5× bytes/s at every V.

**Risk.** Successor lists thin out as V grows, so coverage falls. Canonical-segmentation likelihood is only an upper bound on true cost (conservative, but it must be stated).

**Prior.** ≥2×: 35%. ≥10×: 1%.

---

## N6. Topic-paged index (working-set law)

**Statement.** Partition the index by document cluster and keep in RAM only the shards selected by the running context, re-selected every ~64 tokens with sequential SSD reads issued ahead of need. A few percent of shards should give nearly all the gain, and topic-conditional counts should be sharper.

**Mechanism and gain.**
- M4 allows less than one dependent SSD read per token but 1.33 GB/s sequential; a 64 MB shard set loads in 50 ms.
- A random 5% of the index costs +0.57 bit by the M18(d) law; a selected 5% should cost about nothing.
- That is ≥10× fewer RAM bytes at matched bits, and the only visible route to a TB-scale index (O3).

**Prior art.**
- Mahajan, Beeferman & Huang, ICASSP 1999 [snippet]: IR-selected topic n-gram adaptation, −37% perplexity on WSJ (their number).
- Fujii et al. (cs/0206037) [snippet].
- kNN-LM domain datastores and cluster pruning (1911.00172, 2109.04212) [snippet].
- infini-gram on disk (2401.17377) [snippet]: 7 bytes/token, <20 ms per query, too slow per token.
- *Still new:* the measured working-set curve for a successor index with a paging schedule derived from M0/M4. Mostly classical.

**Experiment.**
- Phase 1 needs no training and takes hours. WikiText-103: k-means the training articles into 256–4,096 shards; select the top-s shards from the previous 128–512 tokens; score KN-5 and head coverage on the selected shards plus a 10% global backbone, at RAM fraction f ∈ {1, 2, 5, 10, 20, 100}%.
- Baselines: full index (5.61); random shards of equal size; the cache variant.
- Phase 2: two-level head with shard-conditional prior.
- Expected: f = 5% within 0.05 bit of full.
- **Falsifier:** selected-5% more than 0.2 bit worse than full, or no better than random-20%.

**Risk.** WikiText is the friendly case; chat and stories have weak topical structure. The metric is RAM, not speed.

**Prior.** RAM at matched bits: ≥2× 65%, ≥10× 30%.

---

## N7. Context-mixing head, and a baseline the project has not run

**Statement.** Score candidates by gated logistic mixing of many count statistics with no matrix product. The mixer weights are selected by a hashed context, as in PAQ and gated linear networks, and the statistics are pre-trained offline on the index corpus.

**Two forms.**
- (A) Mix over the 64 head slots. This is a small change to the existing L=0 model.
- (B) Bitwise over a code tree: about 13 binary decisions per token.

**Mechanism and gain.**
- The current frontier (fast engine, head-only, random-weight timings) is 5.477 bits at 26k tok/s (L2), 5.508 at 62k (d128 L1), 5.603 at 161k (d64 L1).
- The L=0 model gets 6.056 with one prior feature, while KN-5 on the same data gets 5.61. Multi-order mixing is therefore missing from the cheapest model.
- (B) costs about 150 table reads per token, 5% of M5's budget: roughly 2–4 µs, or 250–500k tok/s [ESTIMATE]. lpaq-class compressors run near 1 MB/s (from memory; the benchmark page was unreachable).
- Target: ≤5.50 bits at ≥300k tok/s, about 5× the L1 point and more than 10× the L2 point.

**Prior art.**
- PAQ/lpaq (Mahoney) [snippet, overview only].
- Gated Linear Networks (1712.01897, 1910.01526) [snippet]: "PAQ models are a special case".
- Nacrith (2602.19626), StateSMix (2605.02904) [snippet]: neural plus n-gram mixing for compression.
- SNM skip-gram LMs (1412.1454) [snippet]: "same league as RNN LMs".
- RNNME [repo].
- *Still new:* essentially nothing as a method. The value is the fair CPU baseline at this quality level, offline-trained use as a generator, and use as the head under a larger core. If it wins, D9 and D11 must be restated against it.

**Experiment.**
- Data: WikiText-103 and TinyStories, M17 splits; mixer trained in one pass on the gradient split.
- Arms: orders 1–5 only (like for like with KN-5); plus skip, cache and topic contexts; plus a second mixing layer.
- Baselines: KN-5, and the three two-level points above, all timed exactly in the same container.
- Metric: bits/token (proper distribution) and tok/s.
- Expected: 5.35–5.55 bits at 150–400k tok/s.
- **Falsifier:** no configuration beats 5.60 bits at ≥160k tok/s.

**Risk.** Exact greedy over a code tree needs best-first search (sampling needs one descent). It stays in the tiny-quality regime and does not address capability.

**Prior.** ≥2× over the frontier: 45%. ≥10×: 12% (20% against the L2 point only).

---

## N8. Stateless on-demand core

**Statement.** Keep all cross-token state in a cheap path computed for every token (embeddings plus one narrow attention layer). Make the expensive path position-local and run it only when a gate computed from index statistics alone says the head is undecided. The gate does not depend on the model, so the skip pattern is known at training time and decoding is exact for the model as trained.

**Mechanism and gain.**
- E1 and H4 failed because skipped tokens must still enter the big model's state, and because cheap confidence did not match model agreement. The first is removed by construction, the second by training with the gate.
- Gain on the heavy path is 1 ÷ (gated-on fraction): about 2.5–3× on TinyStories, about 1.8× on WikiText. The honest ceiling is about 3×.

**Prior art.**
- **N-vium (2605.13190) [snippet]: closest and strong.** Mixture of exits, exact sampling, deferred upper layers batched later.
- M2R2 (2502.02040), FlexiDepth (2503.23798), vSkipper (2609.37062) [snippet]: the KV-mismatch problem and its fixes.
- BiLD (2302.07863), CITER (2502.01976) [snippet]; CALM, LayerSkip, MoD [repo].
- *Still new:* a gate from the count index, known before any network runs, and a heavy path with no cross-position state.

**Experiment.**
- Data: TinyStories and WikiText, 8k BPE.
- Model: layer 1 at d=128 for every token; heavy path of 4 position-local d=512 MLP blocks; gated-on rates 100/50/30/15/0%.
- Baseline: dense two-level d256 L4 at equal *average* multiply-adds and equal tokens (40M).
- Metric: bits/byte against average multiply-adds.
- Expected: 30% gating within 0.01 bits/byte of always-on.
- **Falsifier:** no better than the dense baseline at equal average cost (±0.005).

**Risk.** A position-local heavy path cannot do multi-hop composition, so it probably does not scale to useful models.

**Prior.** ≥2×: 30%. ≥10×: 1%.

---

## N9. Linear-cost lookup core (C2 refined)

**Statement.** Replace each d×d product by C table lookups indexed by learned hash codes of sub-vectors, trained from scratch, so core cost is C·d int8 adds. The concrete addition to C2 is the scaling argument: core cost becomes linear in d, the same order as the head.

**Mechanism and gain.** d = 512, C = 32, 16-entry tables: 16k adds per matrix against 262k FMAs; about 0.39 MB of tables touched per token. A d=512 lookup core would cost about what a dense d=128 core costs.

**Prior art.**
- MADDNESS, LUT-NN, "Look-ups are not (yet) all you need" (negative), LUT-LLM, RegLUT/FairyFuse [repo §3].
- LookupFFN (2403.07221) [snippet]: FFN only, RoBERTa-small, 2.51× CPU.
- Deep Lookup Network (2509.13662) [snippet].
- *Still new:* a whole-core generative model, compared at equal measured wall-clock.

**Experiment.**
- Data: TinyStories, two-level head, 100M tokens.
- Step 1: replace the FFN only at d=256 (a LookupFFN replication). Step 2: the projections.
- Baseline: dense two-level at equal µs per token.
- **Falsifier:** FFN-only loses more than 0.02 bits/byte against dense d256, or is less than 2× faster in the engine.

**Risk.** Error compounds with depth; SIMD multiplies now beat lookup kernels (RegLUT). This is the least likely of the nine to work.

**Prior.** ≥2×: 15%. ≥10×: 2%.

---

## Considered and not proposed

- **Lenient speculation.** Known; at most about 3×.
- **Bounded-residual certificates.** Exact, but confident positions are only 19–35% of tokens, so at most 1.5×.
- **Persistent-kernel GPU decoding.** Pure engineering; needs the laptop.
- **Ternary cores.** Known, 2–4×.

## Ranking (gain × probability ÷ cost)

| Rank | Idea | P(≥2×) / P(≥10×) | Cost (container-days) | Metric |
|---|---|---|---|---|
| 1 | N7 context-mixing head | 45% / 12% | 1, plus ~2 days of coding | tok/s at matched bits, tiny regime |
| 2 | N6 topic paging | 65% / 30% | 0.5 | RAM bytes at matched bits |
| 3 | N1 lagged lane | 30% / 5% | 6 | single-stream tok/s, laptop (modelled) |
| 4 | N3 neural keys | 35% / 8% | 3 | decode cost at matched bits |
| 5 | N4 soft index | 40% / 12% | 4 | index bytes at matched bits |
| 6 | N2 sparse stream | 30% / 5% | 8+ | multiply-adds at matched bits |
| 7 | N5 phrase vocabulary | 35% / 1% | 2 | bytes/s |
| 8 | N8 stateless gate | 30% / 1% | 3 | average multiply-adds |
| 9 | N9 lookup core | 15% / 2% | 5 | µs per token |

**Run first:**

1. **N7.** It is cheap and likely. Either the project gains a faster head and a better L=0 model, or it gains the strong baseline its Level-1 claims currently lack. Both outcomes protect the "fair baselines" rule.
2. **N1's staleness curve.** One hardware-independent measurement decides whether any heavy model can sit off the critical path, the only route by which the idle GPU helps at 10,000 tok/s. A null result closes C5, D2 and N1 together. It is the experiment most informative about larger scale.
3. **N6 phase 1.** Hours, no training. It decides whether objective O3 has a route at all and removes the "0.8–1.8 GB index" caveat if positive.

N3 and N4 share the index pipeline and should follow as a pair. N2 is the highest-ceiling architectural bet but needs 200M-token runs to be informative; start it only after N1 shows whether capacity or staleness is the binding limit.

## References (all [snippet] unless marked)

- Tandem Transformers — https://arxiv.org/abs/2402.08644
- Block Transformer — https://arxiv.org/abs/2406.02657
- N-vium — https://arxiv.org/abs/2605.13190
- AMUSD — https://arxiv.org/abs/2410.17375
- SwiftSpec — https://arxiv.org/abs/2506.11309
- PicoSpec — https://arxiv.org/abs/2603.19133
- OverFill — https://arxiv.org/abs/2508.08446
- Delayed Streams Modeling — https://arxiv.org/abs/2509.08753
- HRM-LM — https://arxiv.org/abs/2604.14442
- Hourglass — https://arxiv.org/abs/2110.13711
- TopK Language Models — https://arxiv.org/abs/2506.21468
- Spark Transformer — https://arxiv.org/abs/2506.06644
- Complementary Sparsity — https://arxiv.org/abs/2112.13896
- Product-key memory — https://arxiv.org/abs/1907.05242
- PEER — https://arxiv.org/abs/2407.04153
- Memory Layers at Scale — https://arxiv.org/abs/2412.09764
- kNN-LM — https://arxiv.org/abs/1911.00172
- Efficient kNN-LM — https://arxiv.org/abs/2109.04212
- RetoMaton — https://arxiv.org/abs/2201.12431
- Why do kNN-LMs work? — https://arxiv.org/abs/2301.02828
- Lngram — https://arxiv.org/abs/2605.24869
- Lngram v2 — https://arxiv.org/abs/2609.03426
- COUNT — https://arxiv.org/abs/2610.20456
- Count what repeats — https://arxiv.org/abs/2612.08392
- Suresh et al. — https://arxiv.org/abs/1905.08701
- Krishnan et al. — https://arxiv.org/abs/2306.06892
- Neubig & Dyer — https://arxiv.org/abs/1606.00499
- IBM NNLM-to-back-off conversion — https://research.ibm.com/publications/converting-neural-network-language-models-into-back-off-language-models-for-efficient-decoding-in-automatic-speech-recognition
- SuperBPE — https://arxiv.org/abs/2503.13423
- Generation with Dynamic Vocabulary — https://arxiv.org/abs/2410.08481
- zip2zip — https://arxiv.org/abs/2506.01084
- Luong & Manning — https://arxiv.org/abs/1604.00788
- Mahajan et al. — https://www.microsoft.com/en-us/research/?p=155673
- Fujii et al. — https://arxiv.org/abs/cs/0206037
- infini-gram — https://arxiv.org/abs/2401.17377
- Gated Linear Networks — https://arxiv.org/abs/1910.01526 and https://arxiv.org/abs/1712.01897
- PAQ — https://en.wikipedia.org/wiki/PAQ
- Large Text Compression Benchmark (not reachable) — https://mattmahoney.net/dc/text.html
- Nacrith — https://arxiv.org/abs/2602.19626
- StateSMix — https://arxiv.org/abs/2605.02904
- SNM skip-gram LM — https://arxiv.org/abs/1412.1454
- M2R2 — https://arxiv.org/abs/2502.02040
- FlexiDepth — https://arxiv.org/abs/2503.23798
- vSkipper — https://arxiv.org/abs/2609.37062
- MoDification — https://arxiv.org/abs/2410.14268
- BiLD — https://arxiv.org/abs/2302.07863
- CITER — https://arxiv.org/abs/2502.01976
- LUT-NN — https://arxiv.org/abs/2302.03213
- Look-ups are not (yet) all you need — https://arxiv.org/abs/2207.05808
- LookupFFN — https://arxiv.org/abs/2403.07221
- Deep Lookup Network — https://arxiv.org/abs/2509.13662
- LUT-LLM — https://arxiv.org/abs/2511.06174
- [read, in repository] `/home/user/research/research/MATHEMATICAL_RESULTS.md` (M0–M19), `/home/user/research/research/PRIOR_ART.md` (§1–10b), `/home/user/research/research/HYPOTHESES.md`, `/home/user/research/results/worker_w7_notes.md`, `/home/user/research/results/exp05e_fast_engine_real_models.json`, `/home/user/research/results/exp06h_tinystories_gpt2tok.json`
