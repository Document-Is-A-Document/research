# RESUME — read this first

**STOPPED on 2026-12-22 at the owner's request (asked about 10:30 UTC; done 12:10 UTC).** All 25 running worker sessions were stopped and archived after pushing their state (none had unpushed work); the five scheduled self-checks were deleted; nothing is running and nothing will start by itself. Read `research/CURRENT_STATE.md` (one screen), then `research/MATHEMATICAL_RESULTS.md` M22-M27.

To continue later:
1. `git fetch origin main-io9rgj && git checkout main-io9rgj` (laptop: `git merge origin/main-io9rgj`). `main` still holds the session-1 checkpoint.
2. Target-hardware measurements (nothing has been measured on the laptop): `laptop/README.md`, one command, about 3.5 hours; it writes `results/laptop_*.json`.
3. First work for a new session: (a) check the worker-reported results of M27 against their result files, starting with q1 (two-exit, 2.2-2.8x), x1 (code edits, about 3x), p7 (tiny draft model), n7 (context-mixing head); (b) merge the code of the six branches that conflicted (`main-io9rgj-v1`, `-p1`, `-p3`, `-p4`, `-q5`, `-x1`: conflicts in `experiments/06d_tinystories_escape.py`, `implementations/spec_decode.py`, `experiments/03c_speculative_loop.py`); (c) rerun the full test suite (the last full run, before the final merges, passed 290 tests; after the merges 922 tests passed and the run was cut at 9 minutes inside the laptop-kit tests); (d) the unfinished experiments: speculative cascades with tiny draft models (`experiments/tasks/m1.md`), lookup-table core (`experiments/tasks/b1.md`).
4. Worker checkpoints (model weights) were in the workers' containers and are gone; every result file and all code is in git.

The rest of this file is the record of the session as it ran (swarm tables, operating lessons); it describes sessions that are now archived.

Last checkpoint: 2026-12-22 ~08:20 UTC, cloud session 2 (still running; a swarm of worker sessions is active, see "Swarm status"). Merged so far: w1-w9, a1, c1, r1, r2 (final), p0 (interim). Clean results: MATHEMATICAL_RESULTS.md M22. The work is on git branch `main-io9rgj` of `https://github.com/Document-Is-A-Document/research` (`main` still holds the session-1 checkpoint). Worker branches are `main-io9rgj-w1 … -w9` (round 1) and `main-io9rgj-p1 … -p8`, `-q1`, `-q2`, `-q5`, `-q9` (round 2).

## How to continue in one minute

1. Laptop: `git fetch origin main-io9rgj && git merge origin/main-io9rgj`.
2. Read `research/CURRENT_STATE.md` (one screen), then `research/NEXT_ACTIONS.md`.
3. All measured results with sources: `research/MATHEMATICAL_RESULTS.md` (M0–M22; M20 = audit corrections, M21 = the 20-microsecond budget, M22 = clean re-measurements). Next experiments as ranked by the controller: `research/NEXT_EXPERIMENTS.md` (`python3 implementations/research_controller.py select`). Laptop measurements: `laptop/README.md` (one command). Hypothesis graph: `research/RESEARCH_GRAPH.json` (render with `implementations/graph_tool.py`). Numbers also in `research/BENCHMARKS.csv`. Each worker's own account: `results/worker_*_notes.md`.

## AUDIT AND DIRECTIVE (2026-12-22 ~02:40-03:10 UTC) — read before anything else

- An independent audit (`research/AUDIT_SESSION2.md`, corrections in MATHEMATICAL_RESULTS.md M20) found the TinyStories evaluation contaminated (32% of evaluation stories verbatim in the train file, hence in the index) and the "8x" speed factor to be the published model's vocabulary. That claim is withdrawn; no breakthrough level is currently claimed. Fix: `experiments/06a0_tinystories_dedup.py` (in `setup_tinystories.sh`). All TinyStories workers were told at ~03:10 UTC to rebuild on clean data; anything they measured before is "contaminated, superseded". Clean reference table: worker p0.
- The owner sent a new governing directive, saved verbatim as `research/RESEARCH_DIRECTIVE.md` (target 50,000 tok/s; four paths A-D; an executable research controller and more memory files; an independent review of the "8x" result). M21 is the 20-microsecond budget analysis it asks for. Worker c1 builds the controller and the new files.

## Owner's instructions that still apply (given during session 2)

- Priority is a real invention; usage and time are not constraints ("take days if needed", "more subagents and swarm is fine", higher effort levels are fine for workers that need them).
- The original brief still binds: no fabricated numbers, fair baselines, matched quality, honest prior art, local-only inference, results stored in this folder.
- The main session's effort level was raised to "extra" by the owner.

## Two environments — do not mix their timings

| | Laptop (target) | Cloud containers (session 2 and all workers) |
|---|---|---|
| Hardware | i5-10300H 4C/8T, GTX 1650 Ti 4 GB, 23.8 GB RAM, NVMe | 4 vCPU Xeon 2.1 GHz, 15 GB RAM, no GPU |
| Python | `.venv/Scripts/python.exe` (3.12, torch 2.6.0+cu124) | `.venv/bin/python` (3.13, torch 2.16, transformers 5.x) |
| Timings | the only ones that count for the objectives | always labelled "cloud CPU, not target hardware"; containers differ by ±20% |

`.venv/`, `models/`, `data/`, `logs/` are not in git. Rebuild: `bash experiments/setup_cloud.sh` (WikiText side) and `bash experiments/setup_tinystories.sh` (TinyStories side). Checkpoints (`data/ckpt/*.pt`) are not in git. The cloud environment named `research` allows huggingface.co and, since session 2, arxiv.org, aclanthology.org, proceedings.neurips.cc, www.jmlr.org, www.isca-archive.org, openreview.net, api.semanticscholar.org, patents.google.com (added at a sub-agent's request and approved by the owner; removable in the environment settings).

Cloud lessons: never run two index builds at once (5–9 GB each; several out-of-memory kills); keep total threads ≤ 4; time things to be compared in one session; worker sessions cannot use `send_message` (it needs an approval nobody is there to give): they report by pushing to their branch, and the parent polls with `git fetch`. A worker that goes idle with a job running is nudged with `send_message` from the parent.

## Swarm status (update this table when it changes)

Round 1 (finished or finishing; merged into `main-io9rgj` unless noted):

| Worker | Task | State at 02:20 UTC |
|---|---|---|
| w1 | d=128, 60 M tokens: full softmax vs two-level | runs A–E done; final notes pending; merged up to run B/C/D |
| w2 | two-level at d=256 | done, merged |
| w3 | full-softmax baselines at d=256 | done, merged |
| w4 | index-size scaling (WikiText) | sweep + seed 1 done and merged; seed 2 and m=128 pending |
| w5 | EXP-03 on SmolLM2-360M | done, merged |
| w6 | context cache in the head | runs done, final notes pending; code merged |
| w7 | TinyStories vs published dense models | done, merged; an extra d=256 40 M-token run pending |
| w8 | faster exact engine | done, merged (its session is blocked on a `send_message` approval; nothing is lost) |
| w9 | count-model tail | done, merged |

Round 2 (started 02:10–02:20 UTC on 2026-12-22; deadlines 16:00–20:00 UTC the same day; task briefs for p5–p7, q1, q2, q5, q9 are in `experiments/tasks/`, the others were given in the session prompt and are summarised here):

| Worker (effort) | Branch | Question | Deadline |
|---|---|---|---|
| p1 | `-p1` | How far does much longer training (80 M, 240 M tokens) take the 0.40 M-parameter two-level model on TinyStories? Target: the published 3M model's 0.627 bits/byte | 16:00 |
| p2 | `-p2` | Best head on TinyStories at fixed core and 40 M tokens: smoothed prior, context cache, context 256, m=128, combination, second seed | 16:00 |
| p3 | `-p3` | Memory-lean index build; index-size sweep 10 M–400 M tokens and order-5 index on TinyStories | 16:00 |
| p4 | `-p4` | Equal-vocabulary dense baselines (8,192 tokens, full softmax): d=128 L=2, d=64 L=8, d=128 L=8, long-trained, with timings | 16:00 |
| p5 (max) | `-p5` | Global trunk running once every K tokens + tiny local decoder | 18:00 |
| p6 (extra) | `-p6` | Distillation from TinyStories-28M into the two-level model, in GPT-2-compact tokens | 18:00 |
| p7 (extra) | `-p7` | Tiny model as a free draft model for lossless speed-up of TinyStories-28M/8M/3M | 18:00 |
| p8 | `-p8` | Speed/quality frontier of core sizes with the fast engine; count tail on TinyStories; same-session ratios to the published 1M/3M models | 16:00 |
| q1 (max) | `-q1` | Two-exit model: run the core only where the counts are unsure | 20:00 |
| q2 (max) | `-q2` | Very large vocabulary (32k–512k, multi-word tokens) with short-list head and count tail: more bytes per step at equal bits/byte? | 20:00 |
| q5 (max) | `-q5` | Speculative pipelined decoding of one stream on 2–4 cores, exact output | 20:00 |
| q9 (max) | `-q9` | Sample-quality audit: blind grading and strong-model likelihood of generated stories, tiny model vs published 1M/3M/8M | 18:00 |
| p9 (extra) | `-p9` | Multi-draft (tree) lossless speculation with free index drafts on SmolLM2-135M/360M (`experiments/tasks/p9.md`) | 14:00 |
| p10 (extra) | `-p10` | Draft head reading the target's hidden state (EAGLE-style) + index drafts for SmolLM2-135M: tokens per pass (`experiments/tasks/p10.md`) | 18:00 |
| q6 (extra) | `-q6` | Learning by writing to the index instead of gradient steps: domain shift and new names (`experiments/tasks/q6.md`) | 18:00 |
| n1 (max) | `-n1` | Lagged heavy lane: how much of TinyStories-28M's advantage survives when its state reaches the tiny model K tokens late (IDEAS_ROUND3 N1) | 08:00 Dec 23 |
| n2 (max) | `-n2` | Sparse-stream core (wide, exactly k-sparse residual stream) vs dense at equal multiply-adds (N2) | 08:00 Dec 23 |
| n3 (max) | `-n3` | Neural-key successor index vs a non-neural control (N3) | 08:00 Dec 23 |
| n4 (extra) | `-n4` | Teacher-compiled soft index (N4) | 08:00 Dec 23 |
| n6 (extra) | `-n6` | Topic-paged index: working-set curve, RAM at matched bits (N6) | 20:00 |
| n7 (extra) | `-n7` | Context-mixing head with no matrix product; the fast baseline at tiny-model quality (N7) | 20:00 |
| p0 (extra) | `-p0` | CLEAN re-baseline of the TinyStories table on de-duplicated data + size of the contamination effect (`experiments/tasks/p0.md`) → `results/reference_table_clean.md` | 12:00 |
| a1 (extra) | `-a1` | Audit corrections: WikiText overlap mask and clean-token numbers, one-session like-for-like timings, Dolly prompt duplicates (`experiments/tasks/a1.md`) | 16:00 |
| c1 (extra) | `-c1` | Research controller, typed graph, experiment registry, lineage and the memory files required by RESEARCH_DIRECTIVE.md (`experiments/tasks/c1.md`); owns RESEARCH_GRAPH.json and the new files, not the parent-owned ones | 10:00 |
| r1 (extra) | `-r1` | Prior-art sweep for all round-2 ideas, reading the papers (`experiments/tasks/r1.md`) → `results/prior_art_round2.md` | 12:00 |
| r2 | `-r2` | Laptop kit: `laptop/run_all.py`, one command for every pending target-hardware measurement (`experiments/tasks/r2.md`) | 12:00 |

Phase 3 (started 06:47-08:12 UTC on 2026-12-22; picked from `research/NEXT_EXPERIMENTS.md` to bring replication, prior art and implementation up to the directive's shares; briefs in `experiments/tasks/`):

| Worker (effort) | Branch | Session id | Question | Deadline |
|---|---|---|---|---|
| v1 (extra) | `-v1` | `session_0173x55wU5guqYxd7TbTcgzL` | Replication / falsification: two-level vs plain mixture at d=256 on identical clean tokens (V-D256-MIX); the pass-time step between k=2 and k=4 (AN3); training loss above evaluation loss on TinyStories (AN5) | 16:00 |
| r3 (extra) | `-r3` | `session_0173x55wrckpbBwDL5sggh2e` | Prior art read in full for N1-N7, q6, p7/p9/p10 and three unstarted ideas (lookup-table layers, memoised local stack, look-ahead short-lists); re-verification of every [S]/[U] and 2026 citation | 15:00 |
| b1 (max) | `-b1` | `session_0173x55yVFwE2iL5VmygkYNg` | A core made of table lookups instead of matrix products (N9 / C2): post-hoc and native, quality at equal measured time, falsifier fixed in advance | 23:00 |
| x1 (extra) | `-x1` | `session_0173x55zCWu1YJiSPxYptjXE` | Lossless speculation on code-edit and rewriting workloads with a small code model (A2-REP; falsifier: <= 2.5 tokens per pass) | 18:00 |
| m1 (max) | `-m1` | `session_0173x55zkPHmfsfpYzDYCZqL` | Speculative cascades with the project's tiny draft models: exact speculative sampling, mixture targets, context-dependent weights, generation judged by a third model (follows M25) | 23:00 |

State at 10:25 UTC: a1, c1, r1, r2, q9, p9, r3 finished and merged (results in MATHEMATICAL_RESULTS.md M22-M26; prior art in PRIOR_ART.md section 11); p0 merged up to its 05:03 commit (seed 1 since done: 0.761 / 0.783; 40M tokens, full softmax and timings pending); v1 items 1-3 done (extra runs until ~16:00), not merged yet; all others running. Parent experiments EXP-08 (M23, M25) are local scripts `experiments/08a-08g_*.py`. The parent's own container was restarted twice (05:50, 08:11): background jobs started here die with it, so anything longer than a few minutes belongs in a worker.

The parent session scheduled wake-up checks for itself at 05:00, 09:00, 13:00, 16:30 and 20:30 UTC on 2026-12-22 (it also wakes when a background poll or sub-agent returns). At each check: fetch, verify, merge, fold results into the research files, push.

Two local sub-agents were started at 02:15 UTC: an "invention hypotheses" report (returned 02:35 UTC, saved as `research/IDEAS_ROUND3.md`; its top ideas became workers n1-n7) and a red-team audit of the claims in M12–M19 (leaks, fairness, arithmetic). Their reports are to be saved as `research/IDEAS_ROUND3.md` and `research/AUDIT_SESSION2.md` when they return, and acted on.

When a worker finishes: `git fetch origin <branch>`, read `results/worker_<id>_notes.md`, check the numbers against its JSON files, `git merge --no-edit origin/<branch>`, run the tests, then add the result to MATHEMATICAL_RESULTS.md / BENCHMARKS.csv / the graph. Do not repeat a claim from a worker's notes without that check.

## What exists (code)

| Item | Where |
|---|---|
| Hardware calibration (laptop) | `benchmarks/hardware_calibration.py` |
| Weight redundancy | `experiments/02_weight_redundancy.py` |
| Suffix-match draft stores, lossless speculation | `implementations/suffix_store.py`, `experiments/03a–03d` |
| Count n-gram tier | `implementations/ngram.py`, `experiments/04b`, `04i` |
| Tiny cores ± hashed memory | `implementations/tiny_lm.py`, `experiments/04e` |
| Two-level short-list head (index + escape + tail) | `implementations/escape_lm.py`, `experiments/04g`; count tail `escape_tail_lm.py`, `04j`; context cache `escape_cache_lm.py`, `04h` |
| Compiled single-thread engines | `implementations/tiny_infer.py` (reference), `tiny_infer_fast.py` (w8, ~2× faster, same tokens), `tiny_infer_tail.py` |
| CPU timing scripts | `experiments/05`, `05b`, `05c`, `05d*`, `05e`, `07`, `07b` |
| TinyStories pipeline and published-model baselines | `experiments/06a–06h`, `implementations/tinystories_common.py`, `experiments/setup_tinystories.sh` |
| Tests | `tests/` (73+ tests; `python -m pytest tests -q`) |

## Key findings so far

See `research/CURRENT_STATE.md`. In one paragraph: exact acceleration of real models tops out near 2× on chat text (2 tokens per weight pass, logarithmic in store size, replicated on two models); post-hoc weight compression is worth ~1.2×; a count index read through a short-list output layer (Bengio et al. 2000, re-discovered) makes a sub-million-parameter core better and several times faster, enough to beat the published TinyStories-1M model at 7–10× its speed, but the advantage shrinks as the core grows and index growth buys only 0.44 bit per decade. No result has been timed on the laptop yet, so no breakthrough level is final. Round 2 tests whether the tiny-model family can reach the published 3M/8M models' quality at ≥10× their speed against fair equal-vocabulary baselines, and several higher-risk ideas.

## Rules that still bind

Never record a cloud timing as a laptop measurement. Never claim a speed-up without the same-machine baseline and the quality beside it. Mark anything untested as untested. Do not stack factors that were not tested together. Prior art is checked before the word "new" is used.

## Operating the swarm: what actually works (learned 2026-12-22 05:00-06:10 UTC)

- A `send_message` to a worker whose turn is running (it is polling a job) is NOT read, with default priority or with `priority: "next"`: it waits until that turn ends, which may be hours. To make a busy worker read its queue: send the message, then `interrupt_session` on it; the interrupt ends the current tool call (background jobs keep running) and the queued message starts a new turn. Verified on 13 workers.
- Workers treat a peer message as information, not as an order, and prefer the non-destructive remedy. Ask for the cheapest fix that restores validity (e.g. re-score existing checkpoints on clean stories) rather than "stop everything and rebuild".
- The contamination notice of 02:45 UTC reached nobody until 05:50-06:05 UTC. Workers p1-p8, q1, q2, q5, q6, q9 therefore worked about three hours on the raw TinyStories files; they were told to re-score on the clean stories of the original evaluation set (`results/tinystories_eval_v1_flags.json`: dup = 0, 1,289 stories; strict: 1,133) and got 2-3 hours more. Round-3 workers (n1, n2, n4, p0) were started after the fix and use the rebuilt clean data (`experiments/06a0_tinystories_dedup.py`). So two valid TinyStories evaluation variants exist: "clean-v2" (rebuilt data, 1,888 stories) and "clean-v1" (original set minus duplicates, 1,289 stories). Compare only within a variant; worker p0 reports the reference models on both.
- Poll workers through `git fetch` and one line per branch; `list_sessions` and `list_events` are too large to use routinely.
