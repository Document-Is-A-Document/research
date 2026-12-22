# Worker r1 notes: prior-art sweep for the round-2 ideas

Branch `main-io9rgj-r1`. Task brief `experiments/tasks/r1.md`. Run 2026-12-22, 02:20 to about 04:15 UTC, cloud container (no training, no heavy computation, setup scripts not run). Deadline 12:00 UTC met.

## Deliverables

| File | What it is |
|---|---|
| `results/prior_art_round2.md` | The report: nine idea sections, a cross-field section (lossless compression) and the summary (one-page table, consequences for the project, limits). About 47,000 words. |
| `results/prior_art_round2_queries.md` | Every search query that got an answer, per idea, with result counts, and the list of PDFs downloaded. Generated from the helper's log. |
| `experiments/prior_art_tools/` | The three helper scripts (`pa.py` search and retrieval with a cross-process rate limiter, `pdftext.py` PDF to text, `verify.py` checks IDs in a markdown file against retrieved records). Scratch data goes to `$PA_ROOT` (default `/tmp/pa`), never into the repository. |

Nothing under `research/` was edited.

## Verdicts (details and exact defensible wording in the report)

| Idea | Verdict | Closest work |
|---|---|---|
| 1 short-list head | published in parts | Bengio 2000; Park et al. 2010; van den Bosch arXiv:2612.28930 (17 Dec 2026) |
| 2 context cache in the head | published in parts | Nallapati 2016; CopyNet; pointer sentinel; RepeatNet; Lau et al. 1993 |
| 3 trunk every K + local decoder | published in parts | TurboMamba arXiv:2610.20682; Block Transformer; MegaByte |
| 4 count-gated two-exit model | published in parts | Nacrith arXiv:2602.19626; Deoras et al. 2011; N-vium; Bakhtin 2018 |
| 5 very large vocabulary | published in parts | SuperBPE; PIXAR; Languini |
| 6 speculative pipelined decoding | published in parts (the scheme itself is published) | Predictive Pipelined Decoding arXiv:2307.05908; PipeInfer; SpecPipe |
| 7 near-free tiny drafter | published in parts | van den Bosch arXiv:2611.16714; Spector & Re 2023; Cascade Speculative Drafting |
| 8 distillation into core + index | published in parts; KL through a short-list head: no close match in 58 searches | Sparse Logit Sampling (ghost token); PP-KD; Marian; DWC |
| 9 certified int8 screen, escape test | already published | Song & Shah arXiv:2612.18824 App. G.2; CertEx; CSV-Decode; fastText |

## For the parent session: things to act on

1. `research/CURRENT_STATE.md`, "Breakthrough level earned so far", item (a): add van den Bosch, arXiv:2612.28930, as prior work that reports "more accurate and faster than the same model with its full output layer, one CPU core" for a memory-restricted output layer (post hoc, 14-70 M-parameter models). Our trained-in form and scale differ; the idea and the headline measurement are no longer ours alone.
2. q5 notes should name Predictive Pipelined Decoding (arXiv:2307.05908) as the method, not only "value prediction" and "lookahead decoding".
3. M18(h) should cite Song & Shah (arXiv:2612.18824, Appendix G.2) and CertEx (arXiv:2610.21325, section 4.6) for the int8 screen, and say "bit-identical to the float32 reference kernel". An author-hosted preprint (Mausberg, Oct 2026) and several open-source "certified int8 LM head" implementations are known only from citations and web-search summaries; they should be opened from a machine with unrestricted access.
4. q1 needs an equal-cost plain baseline at each operating point (Lawson & Aitchison, arXiv:2506.21103, negative result).
5. p5: Block Transformer found adding the trunk state to token embeddings worse than feeding it as prefix tokens (its Appendix F); published single-stream gains of this architecture are 1.16-2.2x.
6. q2: use a staged tokenizer curriculum (SuperBPE) if merging across spaces; removing pre-tokenisation outright is known to hurt (Dagan et al., arXiv:2402.01035).
7. M18(i): add a dense TinyStories baseline with a factorised (two-level, class-based) output layer; Vennam et al., arXiv:2411.06371, report 3x training throughput and 5x fewer FLOPs for an 8.1 M-parameter TinyStories model that way, with no index (report section 5, worker's addendum).
8. Corrections to `research/PRIOR_ART.md` are listed in the report's summary, item 9 (NanoSpec name, MegaByte speed figure, the section-2 gap statement, Leviathan's bigram figure, two leads upgraded to [V-body]).

## How it was done

- One sub-agent of this session per idea, all with the same written rules (at least 10 differently-worded searches, citation walks in both directions on the closest hits, bodies of the 3-6 closest works read from PDF text, legend [V]/[V-body]/[S]/[U], adversarial aim). The worker searched the compression literature itself (section 10), assembled the report and wrote the summary.
- Checks by the worker: all 373 distinct arXiv IDs cited in the report have a retrieved abstract record whose title or authors match the text beside the ID (`verify.py`, then a second pass on surnames, then by eye for the 59 short-name citations); about a hundred quoted passages and numbers from the closest works of every section were looked up again in the extracted paper texts, all matching. Non-arXiv works tagged [V-body] have their PDF text in the scratch directory (ISCA archive, ACL Anthology, NeurIPS proceedings, JMLR).
- Counts from the helper's log at the time of the last commit are in the table "Search effort per idea" of the report's summary (about 300 searches with results, of which Semantic Scholar keyword searches fewer than 20; 65 citation-graph walks; about 490 abstract records; 137 PDFs converted to text; 26 to 47 searches with results per idea).

## Limits (also in the report)

- Semantic Scholar's keyword search answered 17 queries and refused the rest (HTTP 429, unauthenticated pool); none was answered after 02:59 UTC, including retries made after all sub-agents had finished. Its citation endpoint returned only 546 of the 8,348 papers citing Bengio et al. 2003, so the citation walk of that paper is incomplete. The brief's "Semantic Scholar API and arXiv search" was therefore met mostly through arXiv search, the Semantic Scholar citation endpoints and web search. A second pass with an API key would be worth the hour.
- arXiv's listing search requires every term to match; 195 of the 368 arXiv queries returned nothing for that reason.
- Not reachable: IEEE, ACM, GitHub, PyPI, author pages, vendor documentation, openreview.net. Works known only from there are [S] or [U] in the report.
- No patent search worth the name (one or two free-text queries per idea).
- The sections were written by sub-agents; passages the worker did not re-read rest on their reading.
