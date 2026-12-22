# Worker r3 notes: prior art for the round-3 ideas, and re-verification of citations

Branch `main-io9rgj-r3`. Task brief `experiments/tasks/r3.md`. Started 2026-12-22 07:43 UTC in a cloud container (no training, no heavy computation, setup scripts not run). STATUS: IN PROGRESS (this file is rewritten when each part is pushed).

## Deliverables (being filled)

| File | What it is | State |
|---|---|---|
| `results/prior_art_round3.md` | Verdict table, Part A (one section per idea), Part B (citation re-verification) | in progress |
| `results/prior_art_round3_queries.md` | Every query, generated from the helper's log | at the end |
| `results/worker_r3_notes.md` | This file | in progress |

## Hosts, as found at 07:50 UTC

Reachable with `curl` through the session proxy: arxiv.org, api.semanticscholar.org, aclanthology.org, proceedings.neurips.cc, www.jmlr.org, www.isca-archive.org, patents.google.com, huggingface.co.
Not usable: openreview.net (answers with a "Verifying your browser" page); github.com (refused for every repository except this project's: "GitHub access to this repository is not enabled for this session"); export.arxiv.org, proceedings.mlr.press, dl.acm.org, ieeexplore.ieee.org (refused by the network settings). The brief lists github.com as reachable; in this session it is not, and attaching other repositories needs a tool that can ask for approval, which the brief forbids. Works that live only there are marked "could not be fetched".
