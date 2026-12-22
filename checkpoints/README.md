# checkpoints/

**Checkpoints are not in git.** This folder is intentionally empty: it exists so that the directive's project
structure (RESEARCH_DIRECTIVE.md section XIX) has a place that says where the trained weights are and how to
get them back.

## Where they live

Every training script writes its weights under `data/ckpt/`, which is git-ignored together with `data/`,
`models/`, `.venv/` and `logs/` (`.gitignore`). A checkpoint therefore exists only inside the container (or on
the laptop) that trained it, and is lost when that container is reclaimed. Each worker's checkpoints lived in
that worker's own container. What IS in git for every run: the result file with the full argument list (`args`),
the training curve and the evaluation, and the code.

| Script | Checkpoint path |
|---|---|
| `experiments/04e_core_memory.py NAME ...` (tiny cores, full softmax, hashed memory) | `data/ckpt/NAME.pt` |
| `experiments/04g_escape_softmax.py NAME ...` (two-level short-list head) | `data/ckpt/NAME.pt` |
| `experiments/04h_escape_cache.py NAME ...` (context-cache head) | `data/ckpt/04h_NAME.pt` |
| `experiments/04j_count_tail.py NAME ...` (count-model tail) | `data/ckpt/NAME.pt` |
| `experiments/06d_tinystories_escape.py NAME ...` (TinyStories) | `data/ckpt/ts_NAME.pt` |

Pretrained models (SmolLM2-135M/360M, the published TinyStories models) are downloaded, not trained:
`experiments/00_download_assets.py` and `experiments/setup_tinystories.sh`. Indexes are rebuilt from the token
streams (cached under `data/`, about 2 minutes and 5-9 GB of RAM each; never build two at once in a 15 GB
container).

## How to regenerate one

1. `bash experiments/setup_cloud.sh` (WikiText side) or `bash experiments/setup_tinystories.sh` (TinyStories side;
   it now de-duplicates the data first, see MATHEMATICAL_RESULTS.md M20.1).
2. Run the script with the arguments stored in the result file, e.g.
   `OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3 .venv/bin/python experiments/04g_escape_softmax.py esc64_prior d=128 L=2 m=64 prior=1 tokens=2e7 seed=0 index_frac=0.8 machine="<label of the machine it runs on>"`.
   Training is deterministic in its data order for a given seed and thread count, but floating-point results
   differ slightly between machines: expect the test bits/token of the table to within about 0.01
   (two seeds differ by 0.006, M18 a).
3. The script overwrites `results/<prefix>_NAME.json`: to keep the original result file, use a new NAME.

Rows below are generated from the `args` block of every result file on main-io9rgj that belongs to a
checkpoint-writing script (thread counts and machine labels are in the files). Training seconds are cloud CPU
containers, not the target laptop.

| Checkpoint | Command that regenerates it (prefix with `.venv/bin/python`) | Test bits/token | Training seconds | Result file |
|---|---|---|---|---|
| `data/ckpt/d128L2_dense.pt` | `experiments/04e_core_memory.py d128L2_dense d=128 L=2 mem_in=0 mem_out=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k kn=1 sl=1` | 6.460 | 1598 | `results/exp04e_d128L2_dense.json`  |
| `data/ckpt/d128L2_min18.pt` | `experiments/04e_core_memory.py d128L2_min18 d=128 L=2 mem_in=18 mem_out=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k kn=1 sl=1` | 6.225 | - | `results/exp04e_d128L2_min18.json`  |
| `data/ckpt/d128L2_min18_mout18.pt` | `experiments/04e_core_memory.py d128L2_min18_mout18 d=128 L=2 mem_in=18 mem_out=18 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k kn=1 sl=1` | 6.198 | 1496 | `results/exp04e_d128L2_min18_mout18.json`  |
| `data/ckpt/d128L2_mout18.pt` | `experiments/04e_core_memory.py d128L2_mout18 d=128 L=2 mem_in=0 mem_out=18 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k kn=1 sl=1` | 6.151 | 1565 | `results/exp04e_d128L2_mout18.json`  |
| `data/ckpt/d128L4_dense.pt` | `experiments/04e_core_memory.py d128L4_dense d=128 L=4 mem_in=0 mem_out=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k kn=1 sl=1` | 6.391 | 1782 | `results/exp04e_d128L4_dense.json`  |
| `data/ckpt/w1_d128L2_dense_60M.pt` | `experiments/04e_core_memory.py w1_d128L2_dense_60M d=128 L=2 mem_in=0 mem_out=0 tokens=6e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k kn=1 sl=1` | 5.898 | 3052 | `results/exp04e_w1_d128L2_dense_60M.json`  |
| `data/ckpt/w3_d256L2_dense.pt` | `experiments/04e_core_memory.py w3_d256L2_dense d=256 L=2 mem_in=0 mem_out=0 tokens=3e+07 seed=0 lr=0.002 bs=64 T=128 tok=bpe8k kn=1 sl=1 train_from=0` | 5.682 | 3364 | `results/exp04e_w3_d256L2_dense.json`  |
| `data/ckpt/w3_d256L2_dense_secondhalf.pt` | `experiments/04e_core_memory.py w3_d256L2_dense_secondhalf d=256 L=2 mem_in=0 mem_out=0 tokens=3e+07 seed=0 lr=0.002 bs=64 T=128 tok=bpe8k kn=1 sl=1 train_from=0.5` | 5.688 | 3439 | `results/exp04e_w3_d256L2_dense_secondhalf.json`  |
| `data/ckpt/esc16_prior.pt` | `experiments/04g_escape_softmax.py esc16_prior d=128 L=2 m=16 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8` | 5.594 | 1988 | `results/exp04g_esc16_prior.json`  |
| `data/ckpt/esc256_prior.pt` | `experiments/04g_escape_softmax.py esc256_prior d=128 L=2 m=256 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8` | 5.421 | 3031 | `results/exp04g_esc256_prior.json`  |
| `data/ckpt/esc64_knprior.pt` | `experiments/04g_escape_softmax.py esc64_knprior d=128 L=2 m=64 prior=2 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8` | 5.440 | 1611 | `results/exp04g_esc64_knprior.json`  |
| `data/ckpt/esc64_knprior_L0.pt` | `experiments/04g_escape_softmax.py esc64_knprior_L0 d=128 L=0 m=64 prior=2 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8` | 5.991 | 1358 | `results/exp04g_esc64_knprior_L0.json`  |
| `data/ckpt/esc64_noprior.pt` | `experiments/04g_escape_softmax.py esc64_noprior d=128 L=2 m=64 prior=0 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8` | 5.987 | 2138 | `results/exp04g_esc64_noprior.json`  |
| `data/ckpt/esc64_prior.pt` | `experiments/04g_escape_softmax.py esc64_prior d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8` | 5.477 | 2237 | `results/exp04g_esc64_prior.json`  |
| `data/ckpt/esc64_prior_L0.pt` | `experiments/04g_escape_softmax.py esc64_prior_L0 d=128 L=0 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8` | 6.056 | 1589 | `results/exp04g_esc64_prior_L0.json`  |
| `data/ckpt/esc64_prior_L1.pt` | `experiments/04g_escape_softmax.py esc64_prior_L1 d=128 L=1 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8` | 5.508 | 1599 | `results/exp04g_esc64_prior_L1.json`  |
| `data/ckpt/esc64_prior_L4.pt` | `experiments/04g_escape_softmax.py esc64_prior_L4 d=128 L=4 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8` | 5.485 | 1958 | `results/exp04g_esc64_prior_L4.json`  |
| `data/ckpt/esc64_prior_d64L1.pt` | `experiments/04g_escape_softmax.py esc64_prior_d64L1 d=64 L=1 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8` | 5.603 | 1346 | `results/exp04g_esc64_prior_d64L1.json`  |
| `data/ckpt/esc64_prior_min18.pt` | `experiments/04g_escape_softmax.py esc64_prior_min18 d=128 L=2 m=64 prior=1 mem_in=18 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8` | 5.605 | 2579 | `results/exp04g_esc64_prior_min18.json`  |
| `data/ckpt/w1_esc64_d128L2_60M.pt` | `experiments/04g_escape_softmax.py w1_esc64_d128L2_60M d=128 L=2 m=64 prior=1 mem_in=0 tokens=6e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.5 grad_from=0.5` | 5.334 | 4668 | `results/exp04g_w1_esc64_d128L2_60M.json`  |
| `data/ckpt/w1_esc64_d128L2_60M_idx80.pt` | `experiments/04g_escape_softmax.py w1_esc64_d128L2_60M_idx80 d=128 L=2 m=64 prior=1 mem_in=0 tokens=6e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 grad_from=0.8` | 5.258 | 5204 | `results/exp04g_w1_esc64_d128L2_60M_idx80.json`  |
| `data/ckpt/w2_esc256_d256L2.pt` | `experiments/04g_escape_softmax.py w2_esc256_d256L2 d=256 L=2 m=256 prior=1 mem_in=0 tokens=3e+07 seed=0 lr=0.002 bs=64 T=128 tok=bpe8k index_frac=0.5 grad_from=0.5` | 5.368 | 4167 | `results/exp04g_w2_esc256_d256L2.json`  |
| `data/ckpt/w2_esc64_d128L2_ctrl.pt` | `experiments/04g_escape_softmax.py w2_esc64_d128L2_ctrl d=128 L=2 m=64 prior=1 mem_in=0 tokens=3e+07 seed=0 lr=0.002 bs=64 T=128 tok=bpe8k index_frac=0.5 grad_from=0.5` | 5.489 | 3021 | `results/exp04g_w2_esc64_d128L2_ctrl.json`  |
| `data/ckpt/w2_esc64_d256L2.pt` | `experiments/04g_escape_softmax.py w2_esc64_d256L2 d=256 L=2 m=64 prior=1 mem_in=0 tokens=3e+07 seed=0 lr=0.002 bs=64 T=128 tok=bpe8k index_frac=0.5 grad_from=0.5` | 5.384 | 3797 | `results/exp04g_w2_esc64_d256L2.json`  |
| `data/ckpt/w4_idx_0p025.pt` | `experiments/04g_escape_softmax.py w4_idx_0p025 d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.025 grad_from=0.8` | 6.151 | 2129 | `results/exp04g_w4_idx_0p025.json`  |
| `data/ckpt/w4_idx_0p05.pt` | `experiments/04g_escape_softmax.py w4_idx_0p05 d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.05 grad_from=0.8` | 6.031 | 2286 | `results/exp04g_w4_idx_0p05.json`  |
| `data/ckpt/w4_idx_0p1.pt` | `experiments/04g_escape_softmax.py w4_idx_0p1 d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.1 grad_from=0.8` | 5.921 | 2254 | `results/exp04g_w4_idx_0p1.json`  |
| `data/ckpt/w4_idx_0p2.pt` | `experiments/04g_escape_softmax.py w4_idx_0p2 d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.2 grad_from=0.8` | 5.777 | 2211 | `results/exp04g_w4_idx_0p2.json`  |
| `data/ckpt/w4_idx_0p4.pt` | `experiments/04g_escape_softmax.py w4_idx_0p4 d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.4 grad_from=0.8` | 5.641 | 2176 | `results/exp04g_w4_idx_0p4.json`  |
| `data/ckpt/w4_idx_0p8_seed1.pt` | `experiments/04g_escape_softmax.py w4_idx_0p8_seed1 d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=1 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 grad_from=0.8` | 5.482 | 2377 | `results/exp04g_w4_idx_0p8_seed1.json`  |
| `data/ckpt/04h_c0_feats.pt` | `experiments/04h_escape_cache.py c0_feats d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 grad_from=0.8 c=0 feats=1 recent=0` | 5.402 | 4870 | `results/exp04h_c0_feats.json`  |
| `data/ckpt/04h_c0_nofeats_seed1.pt` | `experiments/04h_escape_cache.py c0_nofeats_seed1 d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=1 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 grad_from=0.8 c=0 feats=0 recent=0` | 5.482 | 4048 | `results/exp04h_c0_nofeats_seed1.json`  |
| `data/ckpt/04h_c16_feats.pt` | `experiments/04h_escape_cache.py c16_feats d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 grad_from=0.8 c=16 feats=1 recent=0` | 5.321 | 4862 | `results/exp04h_c16_feats.json`  |
| `data/ckpt/04h_c16_feats_recent.pt` | `experiments/04h_escape_cache.py c16_feats_recent d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 grad_from=0.8 c=16 feats=1 recent=1` | 5.304 | 4818 | `results/exp04h_c16_feats_recent.json`  |
| `data/ckpt/04h_c16_feats_recent_seed1.pt` | `experiments/04h_escape_cache.py c16_feats_recent_seed1 d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=1 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 grad_from=0.8 c=16 feats=1 recent=1` | 5.306 | 4161 | `results/exp04h_c16_feats_recent_seed1.json`  |
| `data/ckpt/04h_c16_nofeats.pt` | `experiments/04h_escape_cache.py c16_nofeats d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 grad_from=0.8 c=16 feats=0 recent=0` | 5.404 | 4746 | `results/exp04h_c16_nofeats.json`  |
| `data/ckpt/neural64_ref.pt` | `experiments/04j_count_tail.py neural64_ref d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 tail=neural fixed_mass=0 kn_check=1` | 5.477 | 1595 | `results/exp04j_neural64_ref.json`  |
| `data/ckpt/tail_bi256.pt` | `experiments/04j_count_tail.py tail_bi256 d=128 L=2 m=256 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 tail=bigram fixed_mass=0 kn_check=1` | 5.580 | 2966 | `results/exp04j_tail_bi256.json`  |
| `data/ckpt/tail_bi64.pt` | `experiments/04j_count_tail.py tail_bi64 d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 tail=bigram fixed_mass=0 kn_check=1` | 5.692 | 919 | `results/exp04j_tail_bi64.json`  |
| `data/ckpt/tail_bi64_fixedmass.pt` | `experiments/04j_count_tail.py tail_bi64_fixedmass d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 tail=bigram fixed_mass=1 kn_check=1` | 5.989 | 976 | `results/exp04j_tail_bi64_fixedmass.json`  |
| `data/ckpt/tail_uni64.pt` | `experiments/04j_count_tail.py tail_uni64 d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 tok=bpe8k index_frac=0.8 tail=unigram fixed_mass=0 kn_check=1` | 6.093 | 794 | `results/exp04j_tail_uni64.json`  |
| `data/ckpt/ts_esc64_prior.pt` | `experiments/06d_tinystories_escape.py esc64_prior d=128 L=2 m=64 prior=1 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 n_index=2e+08 n_grad=6e+07 full=0` | - | 2004 | `results/exp06_ts_esc64_prior.json` TinyStories, raw (contaminated) data: superseded, M20.1 |
| `data/ckpt/ts_esc64_prior_40M.pt` | `experiments/06d_tinystories_escape.py esc64_prior_40M d=128 L=2 m=64 prior=1 tokens=4e+07 seed=0 lr=0.003 bs=64 T=128 n_index=2e+08 n_grad=6e+07 full=0` | - | 3083 | `results/exp06_ts_esc64_prior_40M.json` TinyStories, raw (contaminated) data: superseded, M20.1 |
| `data/ckpt/ts_esc64_prior_d256.pt` | `experiments/06d_tinystories_escape.py esc64_prior_d256 d=256 L=2 m=64 prior=1 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 n_index=2e+08 n_grad=6e+07 full=0` | - | 2091 | `results/exp06_ts_esc64_prior_d256.json` TinyStories, raw (contaminated) data: superseded, M20.1 |
| `data/ckpt/ts_esc64_prior_d256_40M.pt` | `experiments/06d_tinystories_escape.py esc64_prior_d256_40M d=256 L=2 m=64 prior=1 tokens=4e+07 seed=0 lr=0.003 bs=64 T=128 n_index=2e+08 n_grad=6e+07 full=0` | - | - | `results/exp06_ts_esc64_prior_d256_40M.json` TinyStories, raw (contaminated) data: superseded, M20.1 |
| `data/ckpt/ts_full_d128L2.pt` | `experiments/06d_tinystories_escape.py full_d128L2 d=128 L=2 m=64 prior=1 tokens=2e+07 seed=0 lr=0.003 bs=64 T=128 n_index=2e+08 n_grad=6e+07 full=1` | - | 1421 | `results/exp06_ts_full_d128L2.json` TinyStories, raw (contaminated) data: superseded, M20.1 |

Checkpoints of the workers still running (p0-p10, q1-q9, n1-n7, a1) follow the same convention in their own
containers; their result files will carry the arguments when the parent session merges them.
