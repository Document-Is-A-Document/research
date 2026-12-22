#!/bin/bash
# q9: sample the 200 prompts x 2 temperatures from the published models, one thread. From the repository root:
#   nohup bash experiments/q9_run_dense_samples.sh > logs/q9_dense_samples.log 2>&1 &
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
for m in 1M 3M 8M 33M; do
  .venv/bin/python experiments/q9c_sample_dense.py $m 2>&1 | grep -v "deprecated\|forward_call"
done
