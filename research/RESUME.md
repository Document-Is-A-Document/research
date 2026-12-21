# RESUME — read this first

Last checkpoint: 2026-12-22, early in session 1 (user is shutting the PC down; any job that was running is dead on restart).

## How to continue in one minute

1. Read `research/OBJECTIVE.md` (mandate + binding metric definitions), `research/MATHEMATICAL_RESULTS.md` (bounds M0–M11), `research/HYPOTHESES.md` (40 nodes; generated from `RESEARCH_GRAPH.json`).
2. Check which result files exist in `results/` (list below) — re-run anything missing.
3. Continue at "Next actions" below, in order.

## Environment (already built, do not rebuild)

- Python env: `.venv/` (Python 3.12.10; torch 2.6.0+cu124, numpy 2.5.5, numba, scipy, transformers, tokenizers, huggingface_hub, pyarrow, zstandard, psutil). Run everything as `.venv/Scripts/python.exe <script>` from the project root.
- No C compiler on the machine; use numba for compiled CPU kernels.
- Hardware = the target laptop itself: i5-10300H 4C/8T, GTX 1650 Ti 4 GB (≈1.1 GB used by the desktop), 23.8 GB RAM, NVMe SSD.
- Downloaded (logged in `results/downloads.json`): `models/SmolLM2-135M-Instruct`, `models/SmolLM2-360M-Instruct`, `data/wikitext` (wikitext-103-raw-v1 parquet), `data/dolly` (databricks-dolly-15k.jsonl).

## Completed

| Item | Where | Status |
|---|---|---|
| Mandate + metric definitions | `research/OBJECTIVE.md` | done |
| EXP-01 hardware calibration | `benchmarks/hardware_calibration.py` → `results/hardware_calibration.json` | done, measured |
| First-principles bounds M0–M11 | `research/MATHEMATICAL_RESULTS.md` | done |
| Research graph, 40 hypotheses, 28 edges | `research/RESEARCH_GRAPH.json`, `implementations/graph_tool.py` | done (results fields mostly empty) |
| Suffix-match draft stores | `implementations/suffix_store.py` | written, NOT yet tested |
| EXP-02 weight redundancy script | `experiments/02_weight_redundancy.py` | done on the 135M model (result M12); 360M model not run |
| Prior-art survey | `research/PRIOR_ART.md` | done (293 lines, written by a sub-agent that checked arXiv IDs; not yet re-read by the main session) |

## Key findings so far (all in MATHEMATICAL_RESULTS.md)

- Measured: GPU 1.78 TFLOP/s fp32 (fp16 is 4.4× slower), 179 GB/s VRAM read, 83 µs per GPU round trip; CPU 315 GFLOP/s large matmul, 27 GFLOP/s for one in-cache matvec stream; DRAM 23 GB/s, 3.2×10⁷ random reads/s; SSD 1.33 GB/s sequential, 8.6k IOPS at QD1, ≥49k at QD8+.
- M3: at 10,000 tok/s no dense model above ~9×10⁷ parameters can be evaluated per token on this GPU by any batching scheme; on the CPU the single-stream limit is ~1.35×10⁶ parameters. Exact acceleration of large models cannot meet the 10k target.
- M4: a dense 2 TB model costs 1,504 s/token here; TB-scale parameters are usable only if each token touches ≤10⁻⁵ of them (≈5 SSD pages per token at 10k tok/s).
- M9: for cores small enough for the CPU budget, the 50k-vocabulary softmax (12.9 M multiply-adds) is the dominant cost and must be replaced by a shortlist.
- M12 (EXP-02): SmolLM2-135M weights have almost no redundancy beyond their marginal distribution; post-hoc re-encoding is worth ~1.2-1.3x.
- Prior art (sub-agent report): self-generated draft stores exist (SuffixDecoding 2411.04975, SSSD 2411.05894); hashed n-gram tables + neural core is crowded; using n-gram successor lists as the softmax shortlist was not found.
- The project is a git repo; remote `https://github.com/Document-Is-A-Document/research`. `.venv/`, `models/`, `data/` are not in git: a cloud session has no GPU and must re-download or stick to CPU-only work.
- No efficiency "level" has been claimed. Nothing experimental about model quality has been measured yet.

## Next actions (detail in NEXT_ACTIONS.md)

1. EXP-02: read/re-run results; run also on the 360M model; fill nodes B1, B2, B3, A4.
2. EXP-03 (nodes H1, A1, A2, D3, E1): lossless speculative decoding of SmolLM2-360M-Instruct with free suffix-store drafts; self-generated vs human-text store; acceptance vs store size; wall-clock and exactness.
3. EXP-04 (nodes C1, E3, F3, G3, H4): tiny core + hashed n-gram memory vs dense model at equal bytes touched per token, trained on WikiText-103; shortlist softmax recall; measured CPU tokens/s with numba.
4. Fill `DISCOVERIES.md`, `FAILED_APPROACHES.md`, `BENCHMARKS.csv`, update the graph via `graph_tool.py set ...`.
