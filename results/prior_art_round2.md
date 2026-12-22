# Prior-art sweep for the round-2 ideas (worker r1)

Run 2026-12-22 from 02:20 UTC in a cloud container. Task brief: `experiments/tasks/r1.md`. The parent session merges this file into `research/PRIOR_ART.md`; nothing under `research/` was edited here.

**Aim.** For each of the nine ideas under test in round 2, find what is already published, so that no result is written up as new when it is not. The search was adversarial: it looked for the work that already did our variant, under other names and in other fields.

**Legend** (as in `research/PRIOR_ART.md`, extended to works that are not on arXiv)
- **[V]** title, authors, year and abstract retrieved during this pass (arXiv abstract page, Semantic Scholar API record, or the publisher's page).
- **[V-body]** statement or number taken from the paper body (PDF text) read during this pass.
- **[S]** secondary source or search snippet only (includes bibliographic records without an abstract).
- **[U]** unverified in this pass: ID, year or claim not confirmed. Not to be cited as fact.

All speed-up figures are the cited authors' own, on their baselines and hardware, unless stated.

**Method.** Semantic Scholar API (relevance search, citations, references, recommendations), arXiv listing search, arXiv abstract pages, PDF bodies read with `pypdf`, publisher pages on aclanthology.org, proceedings.neurips.cc, www.jmlr.org and www.isca-archive.org, Google Patents, and the web-search tool for leads. openreview.net answers with a browser check from this container and was not used. Each idea was searched by a separate sub-agent of this session with the same rules; the worker then checked every arXiv ID in every section against the retrieved records (title and abstract present) and re-read the quoted passages of the closest works. Every query is logged: per-idea counts are in each section, the full list is in `results/prior_art_round2_queries.md`.

**A verdict of "no close match" is absence of evidence from a finite search, never proof of novelty.**

---

**Sections still being searched (not yet in this file):** 1. Short-list / two-level output layer over n-gram successor candidates; 2. Context-cache candidates and features in the short-list head; 3. Global network every K tokens + small local decoder; 4. Two-exit / gated computation (cheap predictor for easy tokens); 5. Very large vocabularies through candidate-restricted output layers; 6. Speculative, multi-core pipelined decoding of one stream (exact); 7. Near-free tiny neural draft model for lossless speculative decoding; 8. Distilling a dense teacher into a tiny core plus n-gram index; 9. Exact output-layer acceleration with certificates.

---

## 10. Cross-field check (not in the brief): lossless text compression

Added by the worker because the nine briefs search under language-modelling names, while the same constructions have been built for decades in data compression under other names: "context mixing" (count-based context models combined by a small learned network), "escape" (PPM's probability of leaving the list of symbols seen in the current context), and "secondary estimation". Two 2026 preprints from this field bear directly on ideas 1, 2 and 4. Both are single-author preprints; their numbers are unreviewed.

**Searches run.** 4 web searches, 2 arXiv searches, 1 Semantic Scholar search (a second one failed on rate limits); bodies read: StateSMix, Nacrith, the PAQ8 report (mixer section).

**StateSMix: Online Lossless Compression via Mamba State Space Models and Sparse N-gram Context Mixing** — Roberto Tacconelli, April 2026, arXiv:2605.02904. [V; V-body]
- *What it does (body):* a tiny neural predictor trained online on the file being compressed (state-space model, width 32, 2 layers, "approximately 120K active parameters per file") over BPE tokens, plus nine sparse n-gram hash tables (orders 2-8, 16, 32). The count evidence enters the logits, not a mixture of distributions: "only tokens with non-zero counts need to be updated", with delta_j = lambda * log(1 + c_j / alpha) added to the logit of each seen successor (section 4.5.1, eq. 10), "only O(fan-out) operations per token, where fan-out is typically 5-30 for natural language". The strength of the count bias is scaled by the neural model's own entropy (section 4.5.4). A two-token "LZ hash predictor" adds a logit boost to the most recent continuation of the last two tokens (section 4.6), which is a context cache expressed as a logit feature.
- *Against our variants:* same as idea 1 element "count prior added to candidate logits with a learned or tuned scale" (our a*log share(w|c)) and as idea 2 element "cache-derived features added to logits"; same regime (sub-million-parameter core on one CPU, counts doing much of the work). Different: the softmax is still computed over the whole (file-specific) vocabulary, there is no candidate restriction, no escape and no exactness test; the model and the tables are trained online on the test file (compression setting), not on a separate corpus; scales lambda, alpha are hand-set per order, not learned.
- *Numbers that bear on ours:* the paper states the output cost problem of tiny cores that `research/PRIOR_ART.md` section 2 lists as unreported: "At v_e = 44,298 and D_M = 32, this projection (~1.4M MADs) is the per-token bottleneck" (section 4.3.1), and "online training ... dominates at ~75% of runtime, driven by the head projection" (section 6.5). Speed: 1.1K tokens/s on one core and 2.0K on four (Table 7), i.e. far below our 10,000-60,000 tokens/s, and exactly because the head is not restricted. The n-gram tables add 4.1% on top of the neural model (abstract).

**Nacrith: Neural Lossless Compression via Ensemble Context Modeling and High-Precision CDF Coding** — Roberto Tacconelli, February 2026, arXiv:2602.19626. [V; V-body]
- *What it does (body):* SmolLM2-135M plus an online token-level n-gram model (orders 1-4; each context keeps at most 64 continuations, section 3.5). Section 3.8, "Confidence-Based LLM Skip": "When the N-gram model expresses high confidence (Shannon entropy H(p_ng) < tau bits, with tau = 1.5 calibrated empirically on a held-out sample) ... we skip the LLM forward pass entirely and use the N-gram prediction directly" (Algorithm 1, lines 4-9). The gate reads only the count model, so the decoder can reproduce it and the code stays lossless: the combined predictor is a proper distribution with a deterministic, context-only gate.
- *Against our variants:* this is idea 4's elements (a), (b), (e) and half of (c): a per-token choice between a count predictor and the network, the gate computed from count-model confidence alone before the network runs, a proper likelihood. Different: the gate is a fixed entropy threshold, not trained with the model; the two "exits" do not share a head; the network is a pretrained 135M transformer, not trained jointly with the count exit; the n-gram model is built online from the document, not from a corpus index; nothing is said about how skipped positions enter the transformer's attention cache later (not found in the body); speed is reported on a GPU.
- *Numbers that bear on ours:* "On highly compressible text the skip rate reaches 30-70%" (section 3.8). In the ablation (Table 7) the row "+ N-gram + Skip" improves enwik8 (first 1 MB) from 1.285 to 0.897 bits per byte, and the text says "the N-gram model contributes exclusively through the skip mechanism, not through the mixer". A gain of that size from skipping a much stronger model is surprising and was not checked here; treat it as the author's claim. Throughput 20-30 tokens/s on a GTX 1050 Ti (section 5.5).

**A Machine Learning Perspective on Predictive Coding with PAQ** — Byron Knoll, Nando de Freitas, 2011, arXiv:1108.3298. [V; V-body for the mixer description]
- *What it does (body, section 3):* documents PAQ8, in which "552 prediction models are used. The model mixer combines the output of the 552 predictors into a single prediction"; the mixer "closely resembles a neural network with one hidden layer", with the weight set selected by context, followed by a secondary estimation table. The predictors are mostly count statistics of n-gram-like contexts. This is the long-standing form of "count features combined by a small learned gated network", at the bit level.
- *Against our variants:* same principle as the count features in our head (ideas 1, 2) and as a learned confidence-dependent combination (idea 4); different in everything concrete (binary predictions, online learning, no candidate set, no skipping of computation).

**Also relevant**
- **DZip** — Goyal, Tatwawadi, Chandak, Ochoa, 2019, arXiv:1911.03572 [V] and **DeepZip**, 2018, arXiv:1811.08162 [V]: neural predictors with arithmetic coding; DZip's "hybrid architecture based on adaptive and semi-adaptive training" (abstract). Context only.
- PPM (prediction by partial matching) escape estimation: the classical mechanism by which a count model assigns mass to "a symbol not among the successors seen in this context" and backs off. Our learned ESC unit plays this role for a neural head. Only secondary descriptions were retrieved (web snippets of course notes and a 1997 paper on parameterised escape estimators) [S]; no primary source was opened in this pass.
- cmix (LSTM mixer over context models) and NNCP (Bellard: Transformer trained online): known to the worker, mentioned in the related-work sections of the two preprints above; primary sources are not on the allowed hosts [U].

**What this changes for the nine verdicts**
- Idea 1: "a count prior added to the logits of the tokens seen after the current context, with the network supplying the rest" is published in StateSMix (2026) for a tiny CPU model; what StateSMix lacks is the restriction of the softmax to those tokens, which is the part that Bengio et al. (2000) already had. The observation that the vocabulary product dominates a tiny core's cost is also in print there.
- Idea 2: a recent-continuation cache expressed as logit boosts on top of a tiny neural predictor is in StateSMix (its LZ predictor and its online n-gram tables are caches of the document so far).
- Idea 4: gating the network by n-gram confidence, per token, with a context-only gate and exact likelihood accounting, is in Nacrith (2026). Our remaining differences are the trained gate, the shared head, the jointly trained exits and the treatment of the attention cache.

---

