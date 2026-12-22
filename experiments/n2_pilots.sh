#!/bin/bash
# Task n2: pilot runs that choose the sparse-stream variant. Scored on the DEV slice of the train stream only
# (pilot=1: the evaluation set is not read). Two runs at a time, 2 threads each.
#   bash experiments/n2_pilots.sh TOKENS "name args..." "name args..." ...
# Out: results/n2_<name>.json, logs/n2_<name>.log
TOK=$1; shift
M="machine=cloud CPU child container (4 vCPU Xeon 2.1 GHz), not target hardware; 2 threads, two pilots at a time"
run() { name=$1; shift; OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n2_train.py $name "$@" tokens=$TOK n_grad=6e7 threads=2 pilot=1 resume=0 eval_every=1e12 progress_every=100000 "$M" > logs/n2_$name.log 2>&1; }
while [ $# -gt 0 ]; do
  run $1 & shift
  if [ $# -gt 0 ]; then run $1 & shift; fi
  wait
done
