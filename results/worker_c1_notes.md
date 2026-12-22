# Worker c1 notes: research controller, typed graph, registry, lineage and the new memory files

Branch `main-io9rgj-c1`, 2026-12-22. Task: `experiments/tasks/c1.md`. No model was trained and no measurement was
made; the setup scripts were not run. Everything here is plain `python3` (standard library; `pytest` for the tests).
Parent-owned files (`MATHEMATICAL_RESULTS.md`, `CURRENT_STATE.md`, `RESUME.md`, `DISCOVERIES.md`,
`FAILED_APPROACHES.md`, `BENCHMARKS.csv`, `PRIOR_ART.md`, `NEXT_ACTIONS.md`) were not touched.

## 1. What was delivered

| Item of the brief | Files |
|---|---|
| 1. Typed graph, migrated in place | `research/RESEARCH_GRAPH.json` (140 nodes, 189 edges); v1 kept at `research/archive/RESEARCH_GRAPH_v1.json`; migration script `experiments/c1_build_graph.py`; view `research/HYPOTHESES.md` |
| 2. Operation graph and controller | `research/OPERATION_GRAPH.json`, `implementations/research_controller.py`; `implementations/graph_tool.py` is now a shim that keeps `render`, `set`, `edge` (v1 tool at `research/archive/graph_tool_v1.py`); `tests/test_research_controller.py` (29 tests) |
| 3. Experiment registry | `research/EXPERIMENT_REGISTRY.json` (42 entries), built by `experiments/c1_build_registry.py` |
| 4. Lineage, frozen implementations, checkpoints | `research/DISCOVERY_LINEAGE.json` (`experiments/c1_build_lineage.py`); `discoveries/{two_level_shortlist_head, lossless_suffix_speculation, exact_fast_engine}/` with README + MANIFEST; `implementations/freeze_discovery.py`; `checkpoints/README.md` |
| 5. New memory files | `research/VERIFIED_DISCOVERIES.md` (rendered from the lineage file), `research/SCALING_RESULTS.md` (with `experiments/c1_scaling_checks.py` -> `results/c1_scaling_checks.json`), `research/UNEXPLAINED_ANOMALIES.md` (rendered from the anomaly nodes) |
| 6. `select` run and committed | `research/NEXT_EXPERIMENTS.md`, console output `results/c1_select_output.txt` |

Graph content: the 40 v1 nodes with every v1 field verbatim (a test compares them with the archive) plus typed
fields; 5 questions; the three deficits of M21 as bottlenecks BN1-BN3; 5 propositions for the bounds (M3, M4, M7,
M9, M21); N1-N9 and the pipelined-decoding hypothesis of q5; 5 algorithm nodes for the working mechanisms; M12-M19
as 14 result and 7 negative-result nodes with their M20 status (2 withdrawn, 1 superseded); 7 counterexamples (the
audit's findings and the M14 / M15 ones); 1 verified-discovery node; 6 anomalies; 26 implementation nodes for the
round-2/3 workers (plus 6 verification experiments taken from the audit and the worker notes); 4 combined
inventions created with the `combine` operation. All 12 node types and all 11 edge types of directive section V are in use.

## 2. How the controller governs selection

- Every mutating operation (`generate`, `expand`, `evaluate`, `combine`, `reopen`, `set`, `edge`) is followed by the
  operations that `OPERATION_GRAPH.json` lists under its `then`: validate -> propagate -> select -> render. The chain is
  read from the file (a test swaps the graph and gets a different chain); each execution is logged in `runs` with
  what it read, wrote and returned.
- `propagate` recomputes, from the priors and the CURRENT statuses of the neighbours, each candidate's probability and
  impact: a refuted node lowers what depends on it (x0.25) and, through open nodes, what depends on those (square-root
  decay); a standing result supports (x1.15) or contradicts (x0.6); a refuted special case lowers its generalisation;
  a working mechanism raises the impact of what can combine with it (x1.25); a claim that still waits for a
  verification experiment informs at half strength; several terms in one direction count as sqrt(n) (correlated
  evidence). It is idempotent (priors are never overwritten) and lists reopen candidates.
- `select` scores every open candidate twice: without the graph (100 x p x impact x information gain / cost) and with
  it (propagated values, extra information for nodes that others depend on or wait for, and a UCB-style bonus
  c * sqrt(ln(1+T)/(1+n)) for paths and bottlenecks with few tests), then fills a budget under the allocation
  targets of section IX, counting the hours already committed to running workers. Both rankings and the reason for
  every move are printed and written to `NEXT_EXPERIMENTS.md`.

Result of the committed run (budget 96 container-hours):

- **39 of 55 candidates change rank when the graph terms are switched on.** Largest moves: AN5 6 -> 12 (the
  contamination finding contradicts its leading explanation); V-PRIOR-N 12 -> 7 (four running ideas wait for it);
  G1 16 -> 21 (the index-size law contradicts it); E1 23 -> 28 (two refuted generalisations and the M14 gating
  counterexample); H2 50 -> 54 (depends on the refuted H6); F1 and G4 up 3 each (they combine with the working
  two-level head, and their bottlenecks have few tests).
- **Allocation.** Hours committed to running workers: unconventional 236.5 (56% against a target of 30%), existing
  discoveries 98.5 (23% / 20%), replication and falsification 54 (13% / 15%), implementation and evaluation 23
  (5% / 20%), prior art 9.5 (2% / 10%). The controller therefore gives nothing more to the over-target class and
  picks: the like-for-like mixture comparison at d = 256 (audit finding 4, never run), reading the prior art of
  N1-N9 (only search snippets exist), re-verifying the 2026 citations, speculation on a repetitive workload, two
  cheap anomaly experiments (pass-time step, training loss above evaluation loss), and a decoding path for the cache
  head: 30 hours. 66 hours stay unspent because the under-target classes have no further free candidates; that is
  the signal to generate candidates there, not to add to the largest class.
- The highest-ranked node overall is V-LAPTOP (run the laptop kit): it needs the owner's machine, so it is listed
  but not picked.

**All priors (p, impact, information gain, cost) are judgments.** For N1-N9 the probabilities and costs are the
figures of IDEAS_ROUND3.md; for the v1 nodes I set them from the v1 confidence labels and each node's stated
experiment; impact and information gain are mine everywhere. Each node carries its `selection.basis`. The ranking is
a consistent way of spending hours given those judgments; it is not evidence about any hypothesis.

## 3. Commands

```
python3 implementations/research_controller.py select budget=96 top=60     # both rankings, picks, NEXT_EXPERIMENTS.md
python3 implementations/research_controller.py tree BN1                    # candidate tree of a bottleneck
python3 implementations/research_controller.py evaluate N6 outcome=supports file=results/<file>.json note="..." [decisive=1 stage=3 classification="experimental observation"]
python3 implementations/research_controller.py combine N3 N4 CI-X interaction="..." prediction="..."
python3 implementations/research_controller.py expand BN2 NEW-ID title="..." summary="..." p=0.3 impact=5 cost_hours=12 info_gain=0.5
python3 implementations/research_controller.py reopen H4 reason="..." p=0.2
python3 implementations/graph_tool.py set IMPL-p0 status done               # when a worker's result is merged
python3 implementations/freeze_discovery.py verify
python3 -m pytest tests/test_research_controller.py -q                      # 29 tests, no torch needed
python3 experiments/c1_build_registry.py                                    # refresh branch states and result-file lists
```

When a worker reports: (1) `evaluate` the hypothesis node(s) with the merged result file; (2) set its `IMPL-<id>` node
to `done`; (3) edit its entry in `experiments/c1_build_registry.py` (status, outcome) and re-run it. `evaluate` refuses
a result file that does not exist. `experiments/c1_build_graph.py` is a one-off: `--force` rebuilds from the v1
archive and would discard later `evaluate` / `reopen` records.

## 4. Where the existing documents disagree (not resolved silently)

Where a choice was unavoidable I followed M20 and CURRENT_STATE.md, as the brief says. Items marked (parent) are in
files I may not edit.

1. **DISCOVERIES.md D13 and FAILED_APPROACHES.md ("Unigram tail / fixed list mass") still say the learned escape is
   worth 0.51 bit; M20.6 and M18(f) say 0.30** at equal tail. Lineage and graph use 0.30. (parent)
2. **DISCOVERIES.md D15 and BENCHMARKS.csv (rows EXP-05e) quote 10,502 / 24,402 tok/s (reference 5,389 / 12,536) and
   15,465 / 57,073 (7,791 / 26,858), cite `results/exp05e_fast_engine_real_models.json` and label the run "idle machine".
   That file holds different numbers:** d = 128 L = 2 exact 10,536 best / 9,978 median (reference 5,779), head-only
   24,762 (12,644); L = 1 exact 15,210 (7,183), head-only 51,334 (26,316). The quoted run exists only in `logs/`
   (not in git) and was partly contended (M20.3; audit finding 3); the committed file is the re-run that the audit says
   overlapped its own scans. Neither set is a clean timing. (parent)
3. **RESUME.md "Key findings so far"** still says the tiny model is "enough to beat the published TinyStories-1M model
   at 7-10x its speed"; the same file's audit section, M20 and CURRENT_STATE.md withdraw that. (parent)
4. **Level statements left standing inside MATHEMATICAL_RESULTS.md:** the "Level:" lines of M16 and M17 (and the bullet
   "First measured crossing of 10,000 tok/s") carry no pointer to M20, which withdraws them; only M18(i) has a warning.
   A reader of M16 / M17 alone sees Level 1 claimed. (parent)
5. **DISCOVERIES.md D12 "3.4x at d=128"** is the post-hoc shortlist ratio of D9 (contended run, withdrawn as a level);
   the same-container ratios at d = 128 are 1.45x exact and 2.85x head-only (w1), or 1.65x / 3.85x against always-tail (w2). (parent)
6. **"Exact greedy needs the tail on 42% of tokens" (M17 text, D11, BENCHMARKS.csv) against 37.9% (M17 variants
   table, w4).** Both are in the result files and they are different quantities: 0.423 tail evaluations per new token in
   the free-running timing run (`exp05b`), 37.9% of teacher-forced test positions (`exp04g`). No document says which is
   which; worker w4 already flagged it.
7. **DISCOVERIES.md D14 says "one seed; final notes pending"; M18(g) and the result files hold two seeds** (5.304 / 5.306). (parent)
8. **M20's list of "what stands" does not mention M12**, and the audit covered M13-M19 only. CURRENT_STATE.md lists M12 as
   "Measured on two models". I recorded D4 / R-M12 as "not audited; stands".
9. **M13 says "no sign of saturation at 1e8 tokens".** Recomputing the slopes between neighbouring corpus sizes from the
   same result file gives -1.35, -1.29, -1.19, -1.14 bits per decade at order 5: no plateau, but a 15% decline of the
   slope inside the measured range (orders 2-4 flatten faster). The fitted -1.24 is right as an average. Reported in
   SCALING_RESULTS.md as recomputed arithmetic, not as a correction of M13.
10. **M18(d) "they meet near 3e8 tokens"** gives one number; worker w4's notes give 1.7e8-2.0e8 for order 5 and
    2.8e8-4.1e8 for order 4.
11. **M18(c), second bullet:** "0.43-0.52 bit over the count tier here, against 0.13-0.25 at d = 128" compares runs
    that differ in index fraction, budget and learning rate; w2's like-for-like control gives 0.32-0.41 bit at d = 128
    (the third bullet of M18(c) mentions the control but the confounded pair stays).
12. **Stale small figures still in parent files after M20.10:** BENCHMARKS.csv "1.37 bits/byte" (1.38) and "3.6k-931k
    store tokens" (3,292); D6 "3.6 k"; M17 "Memory cost: the index is 1.8 GB" (1.49 GB). (parent)
13. **M18's heading says "Eight worker sessions"; it uses w1-w9** (audit finding 8). (parent)
14. **NEXT_ACTIONS.md is from before round 2** ("State after cloud session 2 (2026-12-21 UTC)", "20 tests"): its section 2
    (train the shortlist into the model) was done as M17, and its section 1.2 still gives 3,688 -> 12,670 tok/s as the
    cloud result to compare with. `NEXT_EXPERIMENTS.md` is generated from the graph and does not replace it; the two
    should be reconciled by the parent. RESUME.md also says "(M0-M19)" and "73+ tests".
15. **The brief asks for registry entries q1-q9 and n1-n7; only q1, q2, q5, q6, q9 and n1-n4, n6, n7 exist** (RESUME.md
    swarm table, `experiments/tasks/`). The registry lists q3, q4, q7, q8, n5 as "named without a task". N5 is covered
    in part by q2 and N8 in part by q1 (their distinguishing elements, spell-out escape and a position-local heavy
    path, are in neither brief); N9 is unassigned.
16. **CURRENT_STATE.md says the graph held "40 hypotheses from session 1 plus round-2/3 ideas (N1-N9)".** Before this
    migration `RESEARCH_GRAPH.json` held only the 40 v1 nodes; N1-N9 existed only in IDEAS_ROUND3.md.
17. **v1 node texts cite an older numbering** ("MATHEMATICAL_RESULTS R3 / R8 / R11", "R2-R4"). R3 and R8 correspond to M3
    and M8; B4's "R11" is the storage estimate, now M10 (M11 is the status table). The v1 texts were kept verbatim.
18. **Targets:** the v1 nodes G1, G2, IDEAS_ROUND3.md (N1, N7) and M3 / D1 are written for 10,000 tok/s; the directive
    now sets 50,000. I added the M21 figures beside them (e.g. 636 instead of 3,200 DRAM reads per token) and left
    the originals.
19. **worker_w7_notes.md** refers to "the last section" for a d = 256, 40 M-token run; there is no such section, and
    `results/exp06_ts_esc64_prior_d256_40M.json` holds only a step-0 curve (RESUME.md: "pending").
20. **Clocks.** CURRENT_STATE.md and RESUME.md date the audit and directive at "~02:40-03:10 UTC"; the commits that
    contain them are stamped 02:38-02:39 and this container's `date -u` read 02:42 when I started. The deadlines of the
    briefs are presumably container time; worker w7 also saw `date -u` step backwards once.
21. **DISCOVERIES.md opens with "Only experimentally verified or proven results"** and still lists D16, which M20
    marks unverified (the row says so). VERIFIED_DISCOVERIES.md classifies D16 as "none (claim withdrawn)".

One thing found that is in no document: `results/exp04g_esc64_knprior_L0.json` (Kneser-Ney smoothed prior, no core)
gives 5.991 bits/token against 6.056 with the raw share. It bears on anomaly AN2 and was recorded there with `evaluate`.

## 5. Judgment calls

- **Classification.** "Reproduced discovery" only where a separate session re-ran the measurement on a second model
  (D5, D6, D17; same code, so never an independent re-implementation). D4 (two models, but one session and not
  audited) and D11 (second seed by another worker, baseline with one seed) stay "experimental observation". D15 is
  "verified engineering improvement" over the project's own first engine only. Nothing is classified "potentially
  original invention" or "demonstrated scalable breakthrough"; a test enforces that for the lineage file and the graph.
- **Stage** = highest stage of section XV reached in order; later stages with evidence out of order are named in
  `stage_note`. By that rule nothing is beyond stage 5: held-out evaluation (6) is not clean for the WikiText results
  (variants compared on test, train/test overlap) and no result has been timed on the target hardware.
- **Withdrawn claims** are nodes with status `withdrawn` / `superseded` and classification `none`; the measurements they
  rest on are kept in their evidence lists.
- **Costs** of running workers are budgets from launch to deadline, not measured use; costs of finished round-1 workers
  are session windows from the git log.
- **Edges that I deliberately did not add:** the CPU wall-clock result of M15 is not a `contradicts` edge on A1 (A1's
  open criterion is the GPU timing; the edge would count the same evidence twice against a prior that already knows
  it). In general a prior is the judgment of the idea on its own merits, and the evidence edges do the rest.
- **Commit trailers** carry the session link and `Co-Authored-By: Claude` without a model name (this session's rules
  forbid model identifiers in commits; the parent's commits include one).

## 6. Not done, and limits

- No evolutionary or quality-diversity search, Pareto frontier or Monte Carlo tree search (directive VIII, IX): there
  is no cheap executable evaluation to drive them, and the directive asks for the simplest controller. `expand` and
  `combine` are the mutation and crossover steps, applied by hand; the candidate trees per bottleneck are in
  `NEXT_EXPERIMENTS.md` section 6.
- The frozen copies under `discoveries/` were verified by SHA-256 only, plus the tests that need nothing but numpy
  (suffix store: 11 passed; n-gram: 5 passed, the sixth imports torch). This container has no torch or numba, so the
  engine tests and the commands in the READMEs were not re-run here. The README commands for the parent session's own
  runs are reconstructed from the `args` blocks of the result files (the shell lines were not saved); the workers'
  commands are verbatim from their notes.
- The registry reports nothing from the branches of running workers, only where each branch stood when the registry
  was last built (`origin` in each entry: at that time every worker except n7 had a branch, 1-6 commits beyond d223344).
- Edge factors and the exploration constant are defaults in `OPERATION_GRAPH.json -> parameters`; they were chosen to
  be moderate, not fitted to anything.
- `HYPOTHESES.md` is now a full dump of 140 nodes (about 195 kB); the short view is `NEXT_EXPERIMENTS.md`.
- Every controller command appends to `runs` in `OPERATION_GRAPH.json` (latest 200 kept), so that file changes with
  each invocation; commit it together with the graph.

## 7. Checks run

`python3 -m pytest tests/test_research_controller.py -q`: 29 passed (propagate, select, operations, operation-graph
chain, v1 content preserved, every evidence file exists, registry and lineage consistent, frozen copies intact).
`python3 -m pytest tests/test_suffix_store.py tests/test_ngram.py -q`: 16 passed, 1 not runnable without torch. The
other test files need torch / numba and were not run in this container; no file they test was changed.
