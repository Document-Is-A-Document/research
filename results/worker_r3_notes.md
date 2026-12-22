# Worker r3 notes: prior art for the round-3 ideas, and re-verification of citations

Branch `main-io9rgj-r3`. Task brief `experiments/tasks/r3.md`. Run 2026-12-22, 07:43 to about 09:00 UTC, cloud container (no training, no heavy computation, setup scripts not run). Deadline 15:00 UTC met. Nothing under `research/` was edited.

## Deliverables

| File | What it is |
|---|---|
| `results/prior_art_round3.md` | The report (about 29,000 words): verdict table, "what this changes for the project", Part A (twelve idea sections), Part B (citation re-verification: B.1 PRIOR_ART.md, B.2 r1's open items and corrections, B.3 the three 2026 papers), method and limits. |
| `results/prior_art_round3_queries.md` | Every query, per tag, with result counts, and the list of records and PDFs retrieved. Generated from the helper's log. |
| `experiments/prior_art_tools/quotecheck.py` | New: checks that every quoted passage of a report occurs verbatim in a retrieved text. |
| `experiments/prior_art_tools/queries_md.py` | New: turns the helper's log into the query listing. |

## Verdicts (the exact defensible sentences are in the report)

| Idea | Verdict | Closest work |
|---|---|---|
| N1 lagged heavy lane | published in parts | Tandem Transformers 2402.08644 (schedule and injection); fast-slow robot policies (HiRT 2410.05273; 2607.15621; 2612.00984) |
| N2 sparse-stream core | published in parts | Q-Sparse 2407.10969; TopK LMs 2506.21468 |
| N3 neural-key index | published in parts, including the negative result | Xu, Alon, Neubig 2301.02828 App. C; L2S; RetoMaton; Xu & Jelinek 2004 |
| N4 soft index | published in parts (the index construction is already published) | Adel et al., Interspeech 2014; Suresh et al. 1905.08701 |
| N6 topic-paged index | published in parts | Seymore & Rosenfeld 1997; Florian & Yarowsky 1999; Moore & Lewis 2010 |
| N7 context-mixing head | published in parts | PAQ8 / GLN; Neubig & Dyer 2016; SNM; Goodman 2001 |
| q6 learning by writing | published in parts | Peng et al. 2303.01421; Bhardwaj et al. 2211.07828; The COUNT 2610.20456 section 5 |
| p10 draft head | published in parts | EAGLE 2401.15077; Mainardi et al., EACL 2026; SAM-Decoding; DraftBridge 2612.23924 |
| p9 / p7 tree speculation | published in parts (p9's mechanism in full) | CalTree-LR 2612.31111; Goose 2604.02047; DistillSpec |
| Lookup-table layers (not started) | published in parts; worth starting only as a bounded measurement | MemoryFormer 2411.12992; LookupFFN 2403.07221 |
| Memoised local stack (not started) | already published; a small measurement at most | SCONE 2502.01637 |
| Look-ahead short-lists (not started) | published in parts; not worth its own line | Kim et al. 2404.09221; Deep Tandem; DCOCO 2610.12570 |

## For the parent session: things to act on

1. **Cite arXiv:2612.08392 (Wang, Brunswic, Sengupta, 4 Dec 2026) wherever an index result is reported, and report seen and unseen text separately.** It publishes the caveat the audit found: count-filled memories cut perplexity by 39-84% on text seen verbatim in training and by at most 4.4% on the rest. `PRIOR_ART.md` lists it as "not read". Details: report, "What this changes", item 1.
2. **N1 (worker n1):** say that the synchronous schedule is Tandem Transformers with block length K and that Tandem's section 5 has the same input injection; what is new is the curve rho(K) for text. The pipelined schedule has precedents with staleness curves in robot and driving control (cite HiRT). Do not write "first off the critical path". Section A1. n1's first results (pushed at 08:35 UTC: rho 0.086 and 0.011 at K = 8, falsifier triggered) agree with the published text evidence (Mixture of Attentions Table 4; "patch lag" in Scratchpad Patching, arXiv:2605.09630); cite both when the negative result is written up.
3. **N3, N4, N7:** the negative or weak results are in the literature (Xu et al. 2023 App. C; Adel et al. 2014 and Krishnan et al. 2023; Goodman 2001 and Neubig & Dyer 2016). Report them as agreeing with those, with the citations. Sections A3, A4, A6.
4. **p9:** cite CalTree-LR (18 Dec 2026) and Goose (App. D.10) for the allocation rule, SMART (2604.09731) for the size rule. The defensible part is the measurement below 1B and beyond 32-60 nodes. Section A9.
5. **b1 (lookup-table core):** add MemoryFormer (arXiv:2411.12992, NeurIPS 2024) to the brief's reading list; it is a whole decoder-only core in lookup form (FLOPs only, no timing) and is the closest work. LookupFFN's 2.51x is against PyTorch; the same paper gives 123 ms for the dense layer under TF+XLA against 160 ms for the lookup layer. Section A10.
6. **Do not start "memoised local stack" as a novelty line** (it is SCONE) **or "look-ahead short-lists"** (published coverage of future positions is too low: top-16 coverage 0.57-0.61 at offset 15). Sections A11, A12.
7. **Corrections for `research/PRIOR_ART.md`** (Part B): (i) 2605.26444 is "NanoSpec" (r1 was right); (ii) arXiv:1806.10306 in section 10 is misdescribed: it expands the shortlist of a trained RNNLM, it is not a shortlist softmax with redistributed mass; (iii) Groq "600-840 tok/s on Llama 3.3 70B" has no source that could be found (276-330 in the search summaries); (iv) DiffusionGemma has 3.8B active parameters and the model card says "exceeding 1100 tokens per second" on an H100; (v) quote ConceptMoE's "117%" verbatim; (vi) L2S authors are Chen, Si, Kumar, Li, Hsieh; (vii) twelve items can lose their [U] or [S] (list in B.1, "Result in five lines"); (viii) the GTX 1650 entry (`akilito446/edge-llm-lab`), the SmolLM2-135M 504 tok/s entry and the MetriLLM figures were not returned by web search and their hosts cannot be opened from here; they should be [U].
8. **Song & Shah (2612.18824)** should be cited as a certified nucleus-sampling paper whose Appendix G.2 contains the int8 screen, with its own negative finding for 8-bit screens; the Mausberg preprint and the GitHub implementations r1 listed are unopened, and only `certhead` (PyPI) was found again by search. Drop the phrase about common practice in open-source serving stacks. Part B.2, B.3.
9. **GitHub cannot be read from these sessions** although the brief lists it: github.com answers "GitHub access to this repository is not enabled for this session" for every repository but this one. Whoever opens the Mausberg preprint (sammausberg.com) and the GitHub items needs a machine with ordinary web access.

## How it was done

- **Part A:** one reader (sub-agent of this session) per idea, twelve in all, each with the same rule sheet (at least ten differently worded searches with results; citation walks; the three to six closest works downloaded and read in the body; every statement tagged [BODY] / [ABSTRACT] / [SECONDARY]; verbatim quotations with pages; nothing from memory). Each read the idea's statement, the worker's notes as of 07:45 UTC and the relevant section of r1's report. About 3.8 M tokens for the twelve readers together.
- **Part B:** by the worker itself. Every one of the 39 identifiers of 2026 in `PRIOR_ART.md` and all 49 identifiers of `IDEAS_ROUND3.md` were fetched from arxiv.org; the three papers of B.3 were read in the body (2612.28930 in full); the Hugging Face threads and model cards were read through huggingface.co; r1's five corrections were each looked up in the source.
- **Checks by the worker on the whole report:**
  - `verify.py`: 325 distinct arXiv identifiers are cited; every one has a retrieved abstract record (six were missing after assembly and were fetched then; all matched).
  - `quotecheck.py`: 216 quoted passages occur verbatim in a retrieved text (paper body, abstract record, Hugging Face page or worker notes). The 84 quoted strings it did not find were read one by one: they are the report's own wording (defensible sentences, claims not to make, wording of `PRIOR_ART.md`, titles) or spans mis-paired by nested quotation marks; none is presented as a quotation from a paper.
  - By hand, in the extracted texts: for each idea section, the numbers the verdict rests on (for example Tandem's training block length; Mixture of Attentions Table 4; HiRT Table 4; Q-Sparse's 45.58%; TopK LMs 14.96 / 11.76; Xu & Jelinek's table; Adel et al. Table 4; Suresh et al. Table 2; Seymore & Rosenfeld; Moore & Lewis; SNM and Neubig & Dyer tables; Peng et al. Table 5; Bhardwaj et al.; EAGLE-3; Mainardi et al. Table 1; CalTree-LR; Goose; SuffixDecoding; Sequoia; MemoryFormer; LookupFFN; LUT-NN; SCONE Tables 3 and 5; Kim et al. Table 4; DCOCO Table 18; DiffAR) and the workers' own numbers quoted from their notes. All matched. What was not re-read rests on the reader's reading.
  - One identifier that the worker gave a reader from memory was wrong (DySpec is arXiv:2410.11744, not 2409.11744); the reader caught it from the retrieved record and it never entered the report. This is the reason for the rule "nothing from memory".
- **Search effort** (from the helper's log; per-tag table at the top of `results/prior_art_round3_queries.md`): 480 searches sent, 366 with results (arXiv listing search 312, of which 219 with results; web 93; citation-graph walks 50; patents 12; Semantic Scholar keyword search 1 answered, 7 refused); 539 abstract pages and records; 161 PDFs converted to text. Every idea has at least 24 searches with results, except the memoised local stack (17), where the closest work was known from `PRIOR_ART.md` (SCONE) and read in full.

## Limits (also in the report)

- Semantic Scholar keyword search was refused throughout (HTTP 429); its other endpoints answered part of the time. Coverage rests on arXiv listing search, reference lists read in the PDFs, and web search for leads.
- Not reachable: openreview.net (browser check), github.com (other repositories), proceedings.mlr.press, dl.acm.org, ieeexplore.ieee.org, author and vendor sites. Works that live only there are listed per section.
- The workers' notes were read as of 07:45 UTC, when most were in progress, and again at 08:48 UTC; results that appeared in between (n1, n4, q6, p9) are added to the sections as marked updates. Numbers quoted from the notes may have moved since.
- Many closest works are unreviewed 2026 preprints.
- Sections were drafted by sub-agents; the worker's checks are listed above.

## Housekeeping

- The first commit of this branch was amended once, seconds after its first push (its trailer), and re-pushed with `--force-with-lease`; no other history was rewritten.
- Scratch data (papers, texts, cache, log) was kept in the session's scratch directory, not in the repository.
- During the first host probe (07:50 UTC) one public README was fetched from raw.githubusercontent.com, before it was clear that GitHub access in this session is limited to the project's repository. Nothing from it was used, and that host was not used again; no reader was allowed to use it.
