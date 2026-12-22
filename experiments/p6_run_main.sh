#!/bin/bash
# p6 main pipeline (worker p6). Idempotent: rerun it after an interruption (the container was restarted once) and it
# continues: teacher shards resume at their next block, training runs resume from data/ckpt/p6_<NAME>.resume.pt,
# finished runs are skipped.   nohup bash experiments/p6_run_main.sh > logs/p6_run_main.log 2>&1 &
# Stage A: teacher scoring of the gradient slice (4 one-thread shards) + the two plain baselines (1 thread, in sequence)
# Stage B: the four distillation runs, one thread each, in parallel
exec 9> logs/p6_run_main.lock; flock -n 9 || { echo "already running"; exit 1; }
M="cloud CPU child container, not target hardware"
export NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
# glibc otherwise maps and unmaps every 240 MB buffer (position chunk x vocabulary): 28% of the CPU time was page faults
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
PY=.venv/bin/python
train() { n=$1; shift; $PY experiments/p6_train.py $n "$@" n_grad=2e7 threads=1 "machine=$M" >> logs/p6_$n.log 2>&1; echo "$(date -u +%H:%M:%S) finished $n (exit $?)"; }
echo "$(date -u +%H:%M:%S) stage A"
$PY experiments/p6_teacher.py 28M train mode=init n_grad=2e7 block=1000 > /dev/null 2>&1
( train base_20M w=0 tokens=2e7; train base_40M w=0 tokens=4e7 ) &
BASE=$!
for i in 0 1 2 3; do
  $PY experiments/p6_teacher.py 28M train n_grad=2e7 threads=1 block=1000 shard=$i/4 "machine=$M" >> logs/p6_teacher_train_s$i.log 2>&1 &
  SH[$i]=$!
done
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
