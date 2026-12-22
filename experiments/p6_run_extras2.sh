#!/bin/bash
# p6 extra runs, second queue (one thread, in sequence; idempotent): the head-only distillation term with the teacher's
# out-of-list mass assigned to the escape unit (kd=headesc), at w = 0.9 and 0.5. Starts when d_base_40M has finished.
#   nohup bash experiments/p6_run_extras2.sh >> logs/p6_run_extras2.log 2>&1 &
exec 5> logs/p6_run_extras2.lock; flock -n 5 || { echo "already running"; exit 1; }
M="cloud CPU child container, not target hardware"
export NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
PY=.venv/bin/python
train() { n=$1; shift; $PY experiments/p6_train.py $n "$@" dedup=1 threads=1 "machine=$M" >> logs/p6_$n.log 2>&1; echo "$(date -u +%H:%M:%S) finished $n (exit $?)"; }
until grep -q '"eval"' results/p6_d_base_40M.json 2>/dev/null; do sleep 20; done
echo "$(date -u +%H:%M:%S) extras2"
train d_kdheadesc09_20M w=0.9 kd=headesc tokens=2e7 n_grad=2e7
train d_kdheadesc05_20M w=0.5 kd=headesc tokens=2e7 n_grad=2e7
echo "$(date -u +%H:%M:%S) extras2 finished"
