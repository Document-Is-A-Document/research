#!/bin/bash
# p6 extra runs on duplicate-free data, one thread, in sequence (idempotent; rerun after an interruption):
#   head-only distillation (no full-vocabulary product per position), a second seed of the plain run, a plain run
#   with 4x the tokens on a 4x larger duplicate-free slice (what the same CPU buys without a teacher).
#   nohup bash experiments/p6_run_extras.sh >> logs/p6_run_extras.log 2>&1 &
exec 6> logs/p6_run_extras.lock; flock -n 6 || { echo "already running"; exit 1; }
M="cloud CPU child container, not target hardware"
export NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
PY=.venv/bin/python
train() { n=$1; shift; $PY experiments/p6_train.py $n "$@" dedup=1 threads=1 "machine=$M" >> logs/p6_$n.log 2>&1; echo "$(date -u +%H:%M:%S) finished $n (exit $?)"; }
echo "$(date -u +%H:%M:%S) extras"
train d_kdhead09_20M w=0.9 kd=head tokens=2e7 n_grad=2e7
train d_base_20M_s1 w=0 tokens=2e7 n_grad=2e7 seed=1
train d_base_80M w=0 tokens=8e7 n_grad=8e7
echo "$(date -u +%H:%M:%S) extras finished"
