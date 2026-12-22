#!/bin/bash
# q9 (sample-quality audit): train the two tiny models, as experiments/06d (worker w7), 4e7 gradient tokens each.
# After experiments/setup_tinystories.sh, from the repository root:
#   nohup bash experiments/q9_run_train.sh > logs/q9_train.log 2>&1 &
# 3 threads (the fourth core samples from the published models meanwhile).
M="cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
PY=.venv/bin/python
export TOKENIZERS_PARALLELISM=false
NUMBA_NUM_THREADS=3 $PY experiments/06d_tinystories_escape.py q9_esc64_prior_40M d=128 L=2 m=64 prior=1 tokens=4e7 n_index=2e8 n_grad=6e7 threads=3 "machine=$M" > logs/06d_q9_esc64_prior_40M.log 2>&1
NUMBA_NUM_THREADS=3 $PY experiments/06d_tinystories_escape.py q9_full_d128L2_40M d=128 L=2 full=1 tokens=4e7 n_index=2e8 n_grad=6e7 threads=3 "machine=$M" > logs/06d_q9_full_d128L2_40M.log 2>&1
