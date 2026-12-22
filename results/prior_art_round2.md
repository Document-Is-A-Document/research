# Prior-art sweep for the round-2 ideas (worker r1)

Started 2026-12-22 02:20 UTC in a cloud container. Task brief: `experiments/tasks/r1.md`. This file is written section by section; a section that is not yet here is still being searched. The parent session merges the result into `research/PRIOR_ART.md`.

**Aim.** For each of the nine ideas under test in round 2, find what is already published, so that no result is written up as new when it is not. The search is adversarial: it looks for the work that already did our variant.

**Legend** (as in `research/PRIOR_ART.md`, with one extension for works that are not on arXiv)
- **[V]** title, authors, year and abstract retrieved during this pass (arXiv abstract page, Semantic Scholar API record, or the publisher's page).
- **[V-body]** statement or number taken from the paper body (PDF text) read during this pass.
- **[S]** secondary source or search snippet only (includes bibliographic records without an abstract).
- **[U]** unverified in this pass: ID, year or claim not confirmed. Not to be cited as fact.

**Method.** Semantic Scholar API (relevance search, citations, references, recommendations), arXiv listing search, arXiv abstract pages, PDF bodies read with `pypdf`, publisher pages on aclanthology.org, proceedings.neurips.cc, www.jmlr.org and www.isca-archive.org, Google Patents, and the web-search tool for leads. openreview.net answers with a browser check from this container and was not used. Every query is logged; the per-idea counts are in each section and the full list is in Appendix A.

**A verdict of "no close match" is absence of evidence from a finite search, never proof of novelty.**

---

(sections 1-9, the summary table and the query appendix follow as they are completed)
