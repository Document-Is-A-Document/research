#!/bin/bash
# Worker n3: a tiny job queue. Runs the lines of QUEUEFILE one after another in the repository root; lines may be
# appended while it runs. A line "STOP" ends the queue. Each job's output goes to logs/<queue name>.log.
#   nohup experiments/n3_queue.sh logs/n3_qA.txt &        (threads are set inside each line, e.g. "TH=2 ...")
Q=$1; NAME=$(basename "$Q" .txt); N=0
while true; do
  TOTAL=$(wc -l < "$Q" 2>/dev/null || echo 0)
  if [ "$N" -lt "$TOTAL" ]; then
    N=$((N + 1)); LINE=$(sed -n "${N}p" "$Q")
    [ "$LINE" = "STOP" ] && break
    [ -z "$LINE" ] && continue
    echo "=== [$(date -u +%H:%M:%S)] start job $N: $LINE" >> "logs/${NAME}.log"
    bash -c "$LINE" >> "logs/${NAME}.log" 2>&1
    echo "=== [$(date -u +%H:%M:%S)] end job $N (exit $?)" >> "logs/${NAME}.log"
  else
    sleep 20
  fi
done
