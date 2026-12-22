#!/bin/bash
# EXP-08 (worker p8) job queue: each worker pops the first line of logs/p8_queue.txt and runs it; start two workers
# (2 threads per job, 4 in total).   nohup bash experiments/08_run_p8_queue.sh W1 > logs/p8_worker_W1.log 2>&1 &
# Queue line format:  NAME|script.py|arguments...      (log: logs/p8_NAME.log)
M="machine=cloud CPU child container (4 vCPU), 2 threads, a second 2-thread training alongside; not target hardware"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2
Q=logs/p8_queue.txt
while true; do
  line=$( flock logs/p8_queue.lock bash -c "head -n 1 $Q; sed -i 1d $Q" )
  [ -z "$line" ] && break
  name=${line%%|*}; rest=${line#*|}; script=${rest%%|*}; args=${rest#*|}
  echo "$(date -u +%H:%M:%S) $1 start $name"
  .venv/bin/python experiments/$script $name $args threads=2 "$M" > logs/p8_$name.log 2>&1
  echo "$(date -u +%H:%M:%S) $1 done $name rc=$?"
done
