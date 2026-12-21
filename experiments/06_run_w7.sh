#!/bin/bash
# EXP-06 (worker w7) run order after 06a (data) and 06c (index, Kneser-Ney). From the repository root:
#   nohup bash experiments/06_run_w7.sh > logs/06_run.log 2>&1 &
M="cloud CPU child container, not target hardware"
PY=.venv/bin/python
export TOKENIZERS_PARALLELISM=false
# 1. dense decoding speed: one thread, nothing else running
for m in 1M 3M 8M 28M 33M; do
  OMP_NUM_THREADS=1 $PY experiments/06b_tinystories_dense.py $m time threads=1 "machine=$M" > logs/06b_time_$m.log 2>&1
done
# 2. dense bits/byte on one thread in the background, the tiny models on three threads in the foreground
( for m in 1M 3M 8M 28M 33M; do
    OMP_NUM_THREADS=1 $PY experiments/06b_tinystories_dense.py $m eval threads=1 "machine=$M" > logs/06b_eval_$m.log 2>&1
  done ) &
NUMBA_NUM_THREADS=3 $PY experiments/06d_tinystories_escape.py esc64_prior d=128 L=2 m=64 prior=1 tokens=2e7 n_index=2e8 n_grad=6e7 threads=3 "machine=$M" > logs/06d_esc64_prior.log 2>&1
NUMBA_NUM_THREADS=3 $PY experiments/06d_tinystories_escape.py full_d128L2 d=128 L=2 full=1 tokens=2e7 n_index=2e8 n_grad=6e7 threads=3 "machine=$M" > logs/06d_full_d128L2.log 2>&1
wait
