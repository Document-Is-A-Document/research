# discoveries/

One folder per substantial result, holding a frozen, byte-identical copy of the implementation files that produced
it, the exact commands, and the environment (RESEARCH_DIRECTIVE.md section XVII: preserve the original
implementation and an isolated working version before further modification).

**No breakthrough level is claimed for anything in this folder** (CURRENT_STATE.md). "Substantial" means: a
result the rest of the project builds on, whatever its novelty. Classification, audit status and lineage of every
discovery row D1-D17: `research/VERIFIED_DISCOVERIES.md` and `research/DISCOVERY_LINEAGE.json`.

| Folder | Result | Discovery rows | Status after the audit (M20) |
|---|---|---|---|
| `two_level_shortlist_head/` | Two-level output layer whose head is the n-gram successor short list (M17) | D11, D12 | bits/token stand subject to the WikiText overlap caveat; every Level-1 statement withdrawn; not a new idea (Bengio et al. 2000) |
| `lossless_suffix_speculation/` | Lossless speculative decoding with free suffix-store drafts, about 2 tokens per weight pass (M15, M19) | D5, D6, D17 | stands; a correction for 7 duplicated prompts is pending (about 2.01 instead of 2.06, estimate) |
| `exact_fast_engine/` | Faster exact single-thread engine with an int8-screened vocabulary product (M18 h) | D15 | exactness and relative speed stand; a speed-up over the project's own first engine, not an efficiency level |

Rules:

- A frozen folder is never edited. A later version of a result gets a new folder.
- Freeze with `python3 implementations/freeze_discovery.py freeze NAME path ...` (it refuses uncommitted files and
  existing folders, and writes `MANIFEST.json` with the SHA-256 of every file, the commit it was frozen from and
  every commit that touched each file). Check with `python3 implementations/freeze_discovery.py verify`
  (also run by `tests/test_research_controller.py`).
- Test files are stored as `tests/frozen_test_*.py` so that pytest does not collect them with the live tests; run
  them by naming the file.
- The frozen scripts compute their root as the folder above `experiments/`, i.e. the discovery folder. To run a
  frozen script against the project's data: `ln -s ../../data discoveries/NAME/data; mkdir -p discoveries/NAME/results`,
  then call it by path with the project's interpreter. Checkpoints are not in git: see `checkpoints/README.md`.
