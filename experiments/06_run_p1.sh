#!/bin/bash
# Worker p1 driver: trains the runs in order (4 threads), and times each finished model on the idle machine (1 thread)
# before the next training starts.   nohup bash experiments/06_run_p1.sh RUN [RUN ...] > logs/06_run_p1.log 2>&1 &
# TRAIN_ENV: optional environment for the training process only (e.g. the jemalloc preload; timings run without it)
# RUN = name:d:L:tokens:eval_every   (a run whose results file already has "eval" is not retrained)
M="cloud CPU child container, not target hardware"
[ -n "$WAIT_PID" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 10; done
for r in "$@"; do
  IFS=: read n d L tok ev <<< "$r"
  if ! grep -q '"eval":' results/exp06_ts_$n.json 2>/dev/null; then
    echo "$(date -u) train $n"
    env $TRAIN_ENV .venv/bin/python experiments/06d_tinystories_escape.py $n d=$d L=$L m=64 prior=1 seed=0 tokens=$tok n_index=2e8 n_grad=${NGRAD:-258320100} \
      threads=4 eval_every=$ev resume=1 "machine=$M" > logs/06d_$n.log 2>&1 || { echo "$(date -u) TRAIN FAILED $n"; continue; }
  fi
  echo "$(date -u) timing $n"
  bash experiments/06_run_p1_timing.sh $n
  echo "$(date -u) done $n"
done
