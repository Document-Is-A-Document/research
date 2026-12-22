#!/bin/bash
# p6 stage B on duplicate-free data (dedup=1; experiments/p6_dedup.py): four distillation runs and the two plain runs.
# Idempotent: rerun after an interruption; runs resume, finished runs are skipped.
#   nohup bash experiments/p6_run_stageB.sh >> logs/p6_run_stageB.log 2>&1 &
exec 7> logs/p6_run_stageB.lock; flock -n 7 || { echo "already running"; exit 1; }
M="cloud CPU child container, not target hardware"
export NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
PY=.venv/bin/python
train() { n=$1; shift; $PY experiments/p6_train.py $n "$@" dedup=1 n_grad=2e7 threads=1 "machine=$M" >> logs/p6_$n.log 2>&1; echo "$(date -u +%H:%M:%S) finished $n (exit $?)"; }
echo "$(date -u +%H:%M:%S) stage B (dedup data)"
train d_base_20M w=0 tokens=2e7 &
train d_kd05_20M w=0.5 tokens=2e7 & P1=$!
train d_kd09_20M w=0.9 tokens=2e7 & P2=$!
train d_kd05_40M w=0.5 tokens=4e7 &
train d_kd09_40M w=0.9 tokens=4e7 &
wait $P1 $P2
train d_base_40M w=0 tokens=4e7 &
wait
echo "$(date -u +%H:%M:%S) stage B finished"
