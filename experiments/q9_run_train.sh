#!/bin/bash
# q9 (sample-quality audit): train the two tiny models, as experiments/06d (worker w7), 4e7 gradient tokens each.
# After experiments/setup_tinystories.sh, from the repository root:
#   nohup bash experiments/q9_run_train.sh > logs/q9_train.log 2>&1 &
# Restart-safe: the full training state is saved every 250 steps and a re-launch resumes exactly; a model whose
# results file already holds the final evaluation is skipped. 4 threads, nothing else running.
M="cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
PY=.venv/bin/python
export TOKENIZERS_PARALLELISM=false
done_() { $PY -c "import json,sys; sys.exit(0 if 'eval' in json.load(open('results/exp06_ts_$1.json')) else 1)" 2>/dev/null; }
done_ q9_esc64_prior_40M || NUMBA_NUM_THREADS=4 $PY experiments/06d_tinystories_escape.py q9_esc64_prior_40M d=128 L=2 m=64 prior=1 tokens=4e7 n_index=2e8 n_grad=6e7 threads=4 state_every=250 resume=1 "machine=$M" >> logs/06d_q9_esc64_prior_40M.log 2>&1
done_ q9_full_d128L2_40M || NUMBA_NUM_THREADS=4 $PY experiments/06d_tinystories_escape.py q9_full_d128L2_40M d=128 L=2 full=1 tokens=4e7 n_index=2e8 n_grad=6e7 threads=4 state_every=250 resume=1 "machine=$M" >> logs/06d_q9_full_d128L2_40M.log 2>&1
