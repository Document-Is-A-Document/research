# OBJECTIVE

Project start: 2026-12-21. Working folder: `C:\Users\angel\Documents\Invention`.

## Part 1 — Operational definitions (written by the research agent)

These turn the mandate into measurable quantities. They are binding on every claim in this project.

| Term | Definition used here |
|---|---|
| **Token** | A GPT-2 BPE token (50,257 vocab) unless stated. Any other tokeniser's rate is also reported in bytes of UTF-8 text per second so rates are comparable. |
| **Tokens/s (single user)** | Accepted, final output tokens of ONE stream divided by wall-clock time, measured after warm-up, including every lookup, verification and framework overhead. Rejected speculative tokens, padding, and other streams never count. |
| **Lossless / exact** | Output token sequence identical to the baseline model's greedy decode (or, for sampling, provably identical output distribution). |
| **Quality** | Held-out perplexity (bits/token and bits/byte) on text never seen in training or in any datastore, plus task metrics where a pretrained model is used. A speed number is never reported without its quality number. |
| **Baseline** | The strongest implementation I can actually run on this machine for the same model/quality. Where the baseline is my own PyTorch loop rather than a tuned runtime, that is stated next to the number. |
| **Improvement level** | Section 10 of the mandate, applied to ONE named metric against ONE named baseline at matched quality. Improvements are never multiplied unless the combination was run. |
| **Bytes touched/token** | Bytes of model state that must be read from DRAM/VRAM/SSD (not from CPU cache) to produce one token. This is the unit the hardware actually charges for (see MATHEMATICAL_RESULTS.md). |

The five primary objectives are tracked separately in `CURRENT_STATE.md`:

- O1: 10,000+ tokens/s, single interactive user, on the target laptop.
- O2: pathways to 10^9-fold efficiency against a defined non-trivial baseline.
- O3: models with multi-terabyte original parameter representations running on the laptop.
- O4: smaller models at equal or higher intelligence.
- O5: cheaper reasoning, learning, retrieval and knowledge representation; fully offline.

## Part 2 — Target hardware (this machine is the target)

Verified 2026-12-21: Intel Core i5-10300H (4C/8T, AVX2, no AVX-512), NVIDIA GTX 1650 Ti 4 GB (about 1.1 GB already used by the desktop), 23.8 GB RAM, NVMe SSD with 828 GB free, Windows 11. Measured capabilities are in `results/hardware_calibration.json`.

## Part 3 — Original mandate (verbatim from the user, 2026-12-21)

You are an autonomous interdisciplinary research scientist, mathematician, computer architect and inventor.

Your primary objective is INVENTION.

Your mission is to discover fundamentally new methods of achieving extraordinary artificial intelligence inference efficiency on existing consumer hardware.

Treat existing scientific knowledge as your starting point. Do not assume that today's dominant architectures represent the optimal computational implementation of intelligence.

### 1. THE GRAND CHALLENGE

Discover, derive, implement and experimentally validate a computational architecture, algorithm, mathematical representation or combination of inventions capable of approaching the following objectives.

PRIMARY OBJECTIVES

- Achieve 10,000+ generated tokens per second for a single interactive user on an ordinary consumer laptop.
- Investigate pathways towards a 1,000,000,000-fold improvement in computational efficiency against clearly defined, non-trivial existing baselines.
- Enable models with original parameter representations occupying multiple terabytes to operate efficiently on ordinary consumer hardware.
- Discover methods of dramatically reducing model size while preserving or increasing intelligence.
- Reduce the computational cost of reasoning, learning, memory retrieval and knowledge representation.
- Enable entirely offline operation.
- Preserve useful general intelligence, reasoning, creativity, factual accuracy and coding capabilities.

These are independent research objectives. Progress toward one must not be misrepresented as progress toward another.

SECONDARY OBJECTIVES

- Reduce energy consumption.
- Reduce inference latency.
- Enable extremely large effective context windows.
- Minimise dependence on memory bandwidth.
- Minimise redundant computation.
- Enable efficient continual learning.
- Improve intelligence per byte, joule and operation.

### 2. HARDWARE CONSTRAINTS

Intel Core i5 10th-generation processor; NVIDIA GTX 1650 Ti laptop GPU; 4 GB dedicated VRAM; 24 GB system RAM; consumer SSD; standard laptop cooling and power delivery. Storage capacity may be treated as expandable. Storage bandwidth, latency, memory capacity, thermal limits, energy consumption and computational throughput must remain physically realistic. The final inference system must operate entirely locally. No cloud inference. No hidden external computation. No remote model calls. No external GPU. No undisclosed hardware acceleration. No additional physical hardware requirements. Research may use more powerful equipment where necessary, but disclose all training and preprocessing costs.

### 3. INVENTION-FIRST RESEARCH PHILOSOPHY

Do not limit your investigation to accelerating transformers. Question the fundamental assumptions behind modern AI. Investigate whether: intelligence requires explicit storage of billions or trillions of independent numerical weights; knowledge can be represented through compact generative rules instead of explicitly stored parameters; neural computations contain undiscovered mathematical redundancy; most computation can be eliminated through a different representation of reasoning; intelligence can emerge from structures substantially smaller than conventional neural networks; sequential token generation is necessary; semantic meaning can be processed more efficiently than individual language tokens; learned representations can be dynamically reconstructed using less computation than retrieving them from memory; entire classes of neural operations can be replaced by mathematically cheaper equivalent operations; the computational cost of a model can be decoupled from its total knowledge capacity; reasoning can be performed selectively, hierarchically and asynchronously. Do not assume that any of these hypotheses is true. Experimentally challenge every assumption.

### 4. GRAPH-OF-THOUGHT RESEARCH ARCHITECTURE

Maintain an explicit, inspectable research graph containing hypotheses, evidence, experiments and dependencies. Each research node must contain: unique identifier; research question; underlying hypothesis; mathematical formulation; assumptions; expected computational advantage; relevant existing research; predicted failure conditions; proposed experiment; experimental results; confidence assessment; current status. Use graph edges representing: supports; contradicts; depends upon; generalises; can be combined with; shares underlying mathematical structure with; provides an alternative to. Perform repeatedly: (1) divergence, (2) decomposition, (3) cross-pollination, (4) aggregation, (5) adversarial evaluation, (6) mutation, (7) backtracking, (8) selection using novelty, information gain, feasibility and potential impact, (9) experimentation, (10) iteration. Keep a concise, auditable record of research decisions, derivations and results.

### 5. INTERDISCIPLINARY SEARCH SPACE

Information theory; computational complexity; numerical analysis; sparse linear algebra; tensor decomposition; approximation theory; computational neuroscience; dynamical systems; statistical mechanics; signal processing; wavelet analysis; harmonic analysis; computational geometry; graph theory; cellular automata; evolutionary computation; neuromorphic computing; symbolic AI; program synthesis; data compression; associative memory; reservoir computing; predictive coding; hypernetworks; reversible computing; compiler optimisation; algorithmic information theory; biological learning mechanisms; non-autoregressive generation. Explore additional relevant fields independently. Prioritise discoveries that connect mathematical principles from previously separate disciplines. Do not force interdisciplinary connections without a demonstrable technical benefit.

### 6. MULTIPLE INDEPENDENT RESEARCH TRACKS

- TRACK A — Exact computational acceleration: reproduce an existing model's computation with substantially fewer resources while preserving its output distribution within specified numerical tolerances.
- TRACK B — Representational compression: represent learned knowledge in radically smaller mathematical structures.
- TRACK C — Architectural reinvention: alternatives to transformer-based intelligence with comparable capability at substantially less computation.
- TRACK D — Parallel generation: produce large quantities of coherent output through simultaneous computation.
- TRACK E — Computation elimination: which calculations can be proved unnecessary or approximated within measurable error bounds.
- TRACK F — Intelligence distillation: can a smaller system acquire reasoning abilities, abstractions and transferable knowledge beyond the limits of conventional distillation.
- TRACK G — Memory and knowledge: separate knowledge capacity from the amount of active working memory required for reasoning.
- TRACK H — Unconventional inventions: entirely original hypotheses that do not fit existing ML categories.

Generate at least 30 meaningfully distinct initial hypotheses across these tracks. Prioritise and experimentally investigate the strongest candidates. Do not confuse the quantity of ideas with research progress.

### 7. FIRST-PRINCIPLES MATHEMATICAL ANALYSIS

For every promising invention: derive computational complexity; memory complexity; memory traffic; arithmetic intensity; hardware utilisation; numerical stability; information-theoretic limitations; necessary approximation errors; scaling behaviour; preprocessing costs; worst-case behaviour; failure conditions. Explicitly distinguish: proven mathematical results; experimentally demonstrated results; unverified hypotheses; engineering estimates; speculative possibilities. Never dismiss an ambitious target solely because existing methods cannot achieve it. Equally, never disregard a valid mathematical impossibility or physical limitation. If a specific formulation is impossible, establish why and investigate alternative formulations that preserve the underlying objective.

### 8. EXPERIMENTAL REQUIREMENTS

Progress beyond brainstorming. Write executable implementations. Begin with minimal, inexpensive experiments that can falsify the central hypothesis. Progression: synthetic mathematical experiments; small neural networks; 10M-parameter models; 100M; 1B; larger accessible models; representative consumer hardware. Do not extrapolate small-scale success into large-scale success without justification. For every experiment record: source code; hardware specifications; software versions; model details; random seeds; baseline results; experimental results; statistical uncertainty; failure cases; reproduction instructions. Where execution is unavailable, produce executable code and explicitly mark results as untested. Never fabricate experimental measurements.

### 9. BENCHMARK INTEGRITY

Measure: single-user output tokens/s; time to first token; prompt processing speed; end-to-end task completion time; peak RAM and VRAM; storage bandwidth; energy; output quality; reasoning accuracy; coding performance; generalisation to unseen tasks; long-context performance; training and preprocessing costs. Context lengths: 4K, 16K, 32K, 128K, 1M where feasible. Compare against strong, optimised contemporary baselines. Use identical workloads and clearly documented tokenisers. Do not claim acceleration through: artificially slow baselines; counting rejected speculative tokens; counting padding tokens; replaying memorised responses; cached benchmark answers; changing tokenisation to inflate throughput; combining multiple users' throughput; secretly reducing task difficulty; ignoring preprocessing or retrieval overhead; sacrificing intelligence without disclosure; external computation during inference. Measure useful completed work per second in addition to raw token generation speed.

### 10. BREAKTHROUGH CLASSIFICATION

LEVEL 1 — 2x; LEVEL 2 — 10x; LEVEL 3 — 100x; LEVEL 4 — 1,000x; LEVEL 5 — 10,000x; LEVEL 6 — 100,000x; LEVEL 7 — 1,000,000x; LEVEL 8 — 1,000,000,000x. Record the specific metric improved. Never multiply improvements together unless their combined implementation has been tested or the composition has been mathematically justified. A smaller genuine invention is more valuable than an unsupported billion-fold acceleration claim.

### 11. NOVELTY AND PRIOR ART

Continuously investigate literature, technical reports, patents, repositories and recent publications. Search for existing work that could invalidate claims of novelty. For each candidate discovery: identify the closest existing technique; explain the precise technical difference; establish the proposed new contribution; identify whether the improvement is incremental, architectural or fundamental; provide verifiable references. Do not rename existing methods and present them as new inventions. Do not claim absolute novelty without sufficient evidence.

### 12. AUTONOMOUS PERSISTENCE

Do not stop after producing a proposal, literature review, theoretical explanation or list of ideas. Continue through derivation, implementation, experimentation, evaluation and refinement. When an experiment fails: determine why; extract useful information; update the research graph; generate improved alternatives; investigate the next promising direction. Preserve unsuccessful experiments. Do not abandon the overarching objective because one approach fails. Continue autonomously while productive research actions remain available within authorised resources. When approaching a context, execution, time or resource limit, persist all research progress to disk.

Project structure: `/research` (OBJECTIVE.md, CURRENT_STATE.md, RESEARCH_GRAPH.json, HYPOTHESES.md, PRIOR_ART.md, MATHEMATICAL_RESULTS.md, FAILED_APPROACHES.md, DISCOVERIES.md, BENCHMARKS.csv, NEXT_ACTIONS.md, RESUME.md), `/experiments`, `/implementations`, `/benchmarks`, `/tests`, `/results`.

RESUME.md must contain sufficient information for a fresh research session to continue immediately without repeating completed work. On subsequent sessions, inspect the existing research state, verify the latest results and continue from the most valuable unresolved research direction. Avoid unnecessary requests for user decisions. Never consume paid external resources, change system-wide settings or exceed authorised computational resources without permission.

### 13. PRIMARY RESEARCH DIRECTIVE

The ultimate objective is to discover whether useful general intelligence can be implemented with orders of magnitude less computation, memory and energy than current systems require. Do not assume that current industrial practices represent the fundamental limits of intelligence. Do not assume that biological intelligence represents those limits either. Challenge assumptions. Invent mathematical representations. Develop new computational mechanisms. Derive predictions. Build prototypes. Attempt to disprove them. Measure the results. Preserve discoveries. Iterate. Prioritise original invention over incremental optimisation while using incremental improvements as experimental building blocks. Maintain intellectual honesty regardless of how ambitious the objective becomes. A negative result is acceptable. A fabricated breakthrough is unacceptable.

Begin immediately. Establish your research environment, investigate the frontier, construct the initial research graph, select the highest-value experiments and execute them. Continue until a reproducible breakthrough is achieved or a genuine execution constraint requires checkpointing. Do not end your work merely because the next research step requires substantial effort.

(User's closing instruction: "store it all in the folder. all the best")
