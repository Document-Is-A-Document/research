#!/bin/bash
# q9: re-score w7's evaluation stories with the published models in the file's layout (single newline between
# paragraphs) and in the models' own layout (blank line). One thread. From the repository root:
#   nohup bash experiments/q9_run_layout_check.sh > logs/q9_layout_check.log 2>&1 &
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
M="cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
for m in 1M 3M 8M 28M 33M; do
  .venv/bin/python experiments/q9h_dense_layout_check.py $m "machine=$M" 2>&1 | grep -v "deprecated\|forward_call\|Fetching\|Loading weights\|LOAD REPORT\|^Key\|^---\|UNEXPECTED\|^$\|Notes:\|can be ignored"
done
