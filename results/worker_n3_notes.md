# Worker n3 notes — EXP-N3: neural-key successor index (counts filed under a learned code of the context)

Branch `main-io9rgj-n3`. All timings: **cloud CPU child container, not target hardware** (4 vCPU, 15 GB, no GPU).
Every number below was produced by the runs listed; nothing is estimated. **Status: IN PROGRESS** (this file is rewritten after every finished step; the section "Results" says what is final).

## Setup

- `bash experiments/setup_cloud.sh` was run by hand, line by line, because its `pip install` stalled for an earlier worker: `python3 -m venv .venv`, `uv pip install` of the script's package list (torch 2.16.0, numba 0.68.1, numpy 2.5.5, tokenizers 0.23.3), WikiText-103 only from `Salesforce/wikitext` (the SmolLM2 models and Dolly are not needed by this task and were not downloaded), `experiments/04d_bpe8k.py`, then the tests. `results/downloads.json` and `results/exp04a_tokenize_bpe8k.json` are unchanged.
- Data identical to the reference: `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69…`, train split 134,705,784 tokens, test 321,519, validation 281,272. 94 existing tests passed before any change.
- M17 split: index = first 80% of train (107,764,627 tokens), gradient = last 20% (26,941,157 tokens).

## Verbatim-overlap mask (COMMON.md, audit finding 5)

`implementations/overlap_mask.py` of worker a1 was not on `main-io9rgj` when this work started, so the mask was written here (`implementations/n3_overlap.py`, `experiments/n3_overlap_report.py`, `results/n3_overlap.json`): every 32-token window of train is hashed, test positions covered by a matching window are marked.

| span length | test tokens covered | first / second half of test | validation covered |
|---|---|---|---|
| 16 | 8.83% | 12.09% / 5.57% | 6.76% |
| 32 | **6.38%** | 8.72% / 4.04% | 3.85% |
| 64 | 4.77% | 6.24% / 3.30% | 2.16% |

The audit's figures (6.4% of test, 8.7% / 4.0% by half, 3.9% of validation) are reproduced. 5.59% of test tokens are covered by spans found in the index part alone, 1.60% by spans in the gradient part alone. Every evaluation below is reported on all scored test tokens and on the 93.6% outside the 32-token spans.

(Sections below are filled in as the runs finish.)
