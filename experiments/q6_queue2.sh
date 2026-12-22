#!/bin/bash
# Task q6: run the commands of logs/q6_queue_<NAME>.txt one after another (lines may be appended while it runs).
#   bash experiments/q6_queue2.sh NAME [THREADS]
# Two such queues with 2 threads each share the 4 cores.  While a queue has nothing to do, the file
# logs/q6_queue_<NAME>.idle exists (a job that needs the machine alone waits for the other queue.s file).  touch logs/q6_queue_<NAME>.stop ends it.
NAME=$1; export Q6_THREADS=${2:-2}
export OMP_NUM_THREADS=$Q6_THREADS NUMBA_NUM_THREADS=$Q6_THREADS OPENBLAS_NUM_THREADS=$Q6_THREADS MKL_NUM_THREADS=$Q6_THREADS
Q=logs/q6_queue_$NAME.txt; LOG=logs/q6_queue_$NAME.log; i=0
touch $Q; rm -f logs/q6_queue_$NAME.idle
while true; do
  n=$(wc -l < $Q)
  if [ $i -lt $n ]; then
    rm -f logs/q6_queue_$NAME.idle
    i=$((i+1)); cmd=$(sed -n "${i}p" $Q)
    echo "[$(date -u +%H:%M:%S)] START $cmd" >> $LOG
    bash -c "$cmd" >> $LOG 2>&1
    echo "[$(date -u +%H:%M:%S)] END rc=$? $cmd" >> $LOG
  else
    touch logs/q6_queue_$NAME.idle
    [ -f logs/q6_queue_$NAME.stop ] && break
    sleep 5
  fi
done
