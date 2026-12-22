#!/bin/bash
# Task q6: run the commands listed in logs/q6_queue.txt one after another (lines may be appended while it runs;
# `touch logs/q6_queue.stop` ends it when the list is exhausted).  One heavy job at a time: 4 threads, <= 15 GB.
Q=logs/q6_queue.txt; i=0
touch $Q
while true; do
  n=$(wc -l < $Q)
  if [ $i -lt $n ]; then
    i=$((i+1)); cmd=$(sed -n "${i}p" $Q)
    echo "[$(date -u +%H:%M:%S)] START $cmd" >> logs/q6_queue.log
    bash -c "$cmd" >> logs/q6_queue.log 2>&1
    echo "[$(date -u +%H:%M:%S)] END rc=$? $cmd" >> logs/q6_queue.log
  else
    [ -f logs/q6_queue.stop ] && break
    sleep 5
  fi
done
