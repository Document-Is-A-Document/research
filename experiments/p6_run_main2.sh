#!/bin/bash
# p6 main pipeline, second version (replaces p6_run_main.sh after 04:31 UTC). Idempotent; rerun after an interruption.
#   nohup bash experiments/p6_run_main2.sh >> logs/p6_run_main2.log 2>&1 &
# Change: each teacher shard is restarted every 5 blocks. With the allocator settings below (which remove the
# page-fault overhead) the heap of a long-lived shard grew from 2.0 to 3.1 GB in 55 minutes and the machine came within
# 2 GB of running out of memory; a fresh process every ~12 minutes keeps each shard near 2 GB.
# The plain baselines (base_20M, base_40M) are started by p6_run_main.sh and may still be running beside this.
exec 8> logs/p6_run_main2.lock; flock -n 8 || { echo "already running"; exit 1; }
M="cloud CPU child container, not target hardware"
export NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
PY=.venv/bin/python
train() { n=$1; shift; $PY experiments/p6_train.py $n "$@" n_grad=2e7 threads=1 "machine=$M" >> logs/p6_$n.log 2>&1; echo "$(date -u +%H:%M:%S) finished $n (exit $?)"; }
shard() {
  for it in $(seq 1 60); do
    $PY experiments/p6_teacher.py 28M train n_grad=2e7 threads=1 block=1000 max_blocks=5 shard=$1/4 "machine=$M" >> logs/p6_teacher_train_s$1.log 2>&1
    tail -n 1 logs/p6_teacher_train_s$1.log | grep -q "^shard done" && return 0
  done
  return 1
}
echo "$(date -u +%H:%M:%S) teacher (restart every 5 blocks)"
for i in 0 1 2 3; do shard $i & SH[$i]=$!; done
wait ${SH[0]} ${SH[1]} ${SH[2]} ${SH[3]}
echo "$(date -u +%H:%M:%S) teacher shards finished"
$PY experiments/p6_teacher.py 28M train mode=summary n_grad=2e7 block=1000 "machine=$M" > logs/p6_teacher_train_summary.log 2>&1
grep -q '"complete": true' logs/p6_teacher_train_summary.log || { echo "teacher incomplete, stopping"; exit 1; }
echo "$(date -u +%H:%M:%S) stage B"
train kd05_20M w=0.5 tokens=2e7 &
train kd09_20M w=0.9 tokens=2e7 &
train kd05_40M w=0.5 tokens=4e7 &
train kd09_40M w=0.9 tokens=4e7 &
wait
echo "$(date -u +%H:%M:%S) main pipeline finished"
