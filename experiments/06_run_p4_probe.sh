#!/bin/bash
# worker p4: learning-rate probe for the deep full-softmax models, 4M gradient tokens each, selection on the held-out
# tail of the TRAIN stream (holdout_bits_per_token_final), never on the evaluation set.
M="cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
for cfg in "128 8" "64 8"; do set -- $cfg
  for lr in 1e-3 3e-3 6e-3; do
    .venv/bin/python experiments/06d_tinystories_escape.py p4_probe_d$1L$2_lr$lr d=$1 L=$2 full=1 tokens=4e6 lr=$lr grad_all=1 holdout=5e5 threads=4 "machine=$M" > logs/p4_probe_d$1L$2_lr$lr.log 2>&1
  done
done
