#!/bin/bash
# Worker w4: run the index-size sweep of EXP-04g strictly one training job at a time.
#   bash experiments/w4_queue.sh THREADS "name:index_frac:seed:m" ...
# Each job: d=128 L=2 prior=1 tokens=2e7 grad_from=0.8. Logs to logs/<name>.log; wall-clock appended to logs/w4_wall.txt.
TH=$1; shift
export OMP_NUM_THREADS=$TH NUMBA_NUM_THREADS=$TH MKL_NUM_THREADS=$TH
for job in "$@"; do
  IFS=: read -r name frac seed m <<< "$job"
  t0=$(date +%s)
  echo "$(date -u +%FT%TZ) start $name index_frac=$frac seed=$seed m=$m threads=$TH" >> logs/w4_wall.txt
  .venv/bin/python experiments/04g_escape_softmax.py "$name" d=128 L=2 m="$m" prior=1 tokens=2e7 seed="$seed" \
     index_frac="$frac" grad_from=0.8 machine="cloud CPU child container, not target hardware" > "logs/$name.log" 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) end   $name rc=$rc wall_seconds=$(( $(date +%s) - t0 ))" >> logs/w4_wall.txt
done
