# Two-level output layer with the n-gram successor short list as its head (M17; D11, D12)

Frozen on 2026-12-22 from commit 9b84aa6 (files identical to main-io9rgj at d223344, the state the audit examined).
`MANIFEST.json` holds the SHA-256 of every file and every commit that touched it; the 5.48 bits/token of M17 was
first produced at commit 251dd0e (2026-12-21 19:50 UTC), later commits only added backward-compatible options
(index_frac / grad_from in e19160d, the Kneser-Ney prior `prior=2` in de0bc40, zero-layer cores in 20369f0).

## What it is

For context c let S(c) be m successor candidates from an order-4 n-gram index (longest context first). The head is
a softmax over S(c) and one ESCAPE unit, with a count prior `a * log share(w | c) + b_order` in the candidate
logits (5 learned scalars); the tail is an ordinary softmax over the rest of the vocabulary, weighted by P(ESC).
It is a proper distribution over the vocabulary. Exact greedy decoding needs the V x d tail product only when the
best candidate's probability is below P(ESC) [PROVEN, M17].

## What stands and what does not (MATHEMATICAL_RESULTS.md M20)

- Stands: 5.477 bits/token on WikiText-103 test (seed 1: 5.482) for a 0.4 M-parameter core, against 6.460 for the
  same core with a full softmax and 5.72 / 5.61 for the count tier of order 4 / 5 on the same index; subject to
  M20.5 (6.4% of test tokens lie in spans of >= 32 tokens that occur verbatim in train).
- On identical positions the head is 0.03-0.13 bit BEHIND a plain mixture of the full-softmax model with the same
  count tier (M18 b, M20.4). Its merit over that mixture is speed, not quality.
- Withdrawn: every Level-1 statement. The ratios 1.38x / 3.07x of M17 were not like-for-like; the same-container
  figures are 1.45x (exact) and 2.85x (head-only, approximate); a one-process timing is owed (worker a1).
  The TinyStories comparison built on this model is unverified (contaminated evaluation set, M20.1-2).
- Not a new idea: Bengio, Ducharme and Vincent (2000), "short list" (PRIOR_ART.md 10b).
- A leak to avoid: the index must be built on text disjoint from the gradient data (M17), otherwise each training
  position's count features contain its own target.

## Files

| Frozen file | Role |
|---|---|
| `implementations/escape_lm.py` | index construction (`build_index`, `build_index_kn`), candidate lists, the PyTorch model `Head` |
| `implementations/ngram.py` | Kneser-Ney n-gram model and successor lists |
| `implementations/tiny_lm.py` | the tiny transformer core |
| `implementations/tiny_infer.py` | compiled single-thread engine, `generate_escape` (exact greedy, head-only, always-tail) |
| `experiments/04g_escape_softmax.py` | training and evaluation (EXP-04g) |
| `experiments/05b_cpu_inference_escape.py` | decoding timings (EXP-05b) |
| `experiments/04d_bpe8k.py`, `experiments/setup_cloud.sh`, `experiments/00_download_assets.py` | data: WikiText-103, the 8,192-token BPE, the environment |
| `tests/frozen_test_tiny_infer.py`, `tests/frozen_test_ngram.py` | the engine reproduces the PyTorch model; the n-gram model against a dictionary reference |

## Environment in which the numbers were produced

Cloud CPU container: 4 vCPU Xeon 2.1 GHz, 15 GB RAM, no GPU; Python 3.13, torch 2.16.0+cu132 (recorded in
`results/exp04e_d128L2_dense.json`; RESUME.md). `experiments/setup_cloud.sh` installs unpinned packages (numpy,
numba, scipy, tokenizers, transformers, huggingface_hub, pyarrow, zstandard, psutil, pytest, safetensors, torch);
versions other than torch were not recorded. Data: WikiText-103 raw (`Salesforce/wikitext`), 8,192-token
byte-level BPE; check `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69fc7cbd7f1a41d1268147df5ce6ebde981fcbba5abfdd7592`
and a train split of 134,705,784 tokens (worker notes w1-w4). **Every timing is a cloud CPU container, not the
target laptop.**

## Commands

```
bash experiments/setup_cloud.sh                 # environment, WikiText-103, 8k BPE, unit tests (10-15 min)

# Main result (results/exp04g_esc64_prior.json, checkpoint data/ckpt/esc64_prior.pt; 2,237 s of training on 3 threads).
# Reconstructed from the `args` block of the result file (the parent session's shell line was not saved):
OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3 MKL_NUM_THREADS=3 .venv/bin/python experiments/04g_escape_softmax.py esc64_prior \
    d=128 L=2 m=64 prior=1 tokens=2e7 seed=0 index_frac=0.8 machine="cloud CPU Xeon 2.1GHz, not target hardware"

# Seed-1 replicate, verbatim from results/worker_w4_notes.md (results/exp04g_w4_idx_0p8_seed1.json: 5.482):
OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3 MKL_NUM_THREADS=3 .venv/bin/python experiments/04g_escape_softmax.py w4_idx_0p8_seed1 \
    d=128 L=2 m=64 prior=1 tokens=2e7 seed=1 index_frac=0.8 grad_from=0.8 machine="cloud CPU child container, not target hardware"

# Decoding timing, form used by the workers (results/exp05b_cpu_inference_esc64_prior.json); nothing else running:
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/05b_cpu_inference_escape.py esc64_prior \
    "cloud CPU child container, 1 thread, idle machine, not target hardware"

# Baselines (live scripts, not frozen here):
#   same core, full softmax (6.460): experiments/04e_core_memory.py d128L2_dense d=128 L=2 tokens=2e7 kn=1 sl=1 machine=...
#   count tier on the same 80% index (5.723 / 5.606): experiments/w1_count_baseline_50pct.py frac=0.8
#   60 M-token runs, mixtures on identical positions: results/worker_w1_notes.md

# Tests
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m pytest tests -q        # live tree
.venv/bin/python -m pytest discoveries/two_level_shortlist_head/tests/frozen_test_tiny_infer.py \
    discoveries/two_level_shortlist_head/tests/frozen_test_ngram.py -q             # this frozen copy
```

## Numbers a re-run should reproduce (from the result files)

| Quantity | Value | File |
|---|---|---|
| test bits/token (321,472 tokens), seed 0 / seed 1 | 5.4766 / 5.4823 | `results/exp04g_esc64_prior.json`, `results/exp04g_w4_idx_0p8_seed1.json` |
| top-1 accuracy, exact greedy | 34.25% | `results/exp04g_esc64_prior.json` |
| true token inside the 64 candidates | 76.49% | same |
| exact greedy needs the tail, teacher-forced test positions | 37.87% | same |
| tail evaluations per new token, free-running timing run | 0.423 | `results/exp05b_cpu_inference_esc64_prior.json` |
| count tier on the same index, order 4 / 5 | 5.7227 / 5.6058 | `results/exp04g_count_baseline.json` |
| index size | 1,490,844,696 bytes (107,764,627 tokens) | `results/exp05c_count_only_decode.json` |

## Verified in the freezing session (worker c1, a container without torch / numba)

SHA-256 identity of every frozen file with the live file (`freeze_discovery.py verify`); `frozen_test_ngram.py`:
5 tests pass, the sixth imports torch and could not run there. The torch-dependent tests and the commands above
were NOT re-run by the freezing session.
