#!/bin/bash
# Worker p0: controller for the plan of 03:50 UTC (replaces experiments/p0_lanes.sh, kept for the record).
# Measured on this container: the two-level training run does 4,621 tok/s on 3 threads beside one other process, and
# seven threads on four cores did 6.8k tok/s in total (2.1k + 2.4k + 2.3k), so the runs are kept at <= 4 busy threads:
#   now      reference run A (3 threads, running)  +  published 28M, then 33M (1 thread)
#   then     full softmax 20M (B, paused at step ~250, resumed)  beside A
#   A done   40M two-level (C, 2 threads, paused at step ~250, resumed) + B + full softmax 40M (E, 1 thread)
#   B done   seed-1 run (D, 1 thread)
# Paused runs (SIGSTOP) keep their state; their recorded train_seconds include the pause and are NOT training times.
#   nohup bash experiments/p0_ctl.sh PID_A PID_B PID_C PID_DENSE > logs/p0_ctl.log 2>&1 &
M="cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
PY=.venv/bin/python
export TOKENIZERS_PARALLELISM=false
PA=$1; PB=$2; PC=$3; PD=$4
waitpid() { while kill -0 $1 2>/dev/null; do sleep 10; done; }
score() { OMP_NUM_THREADS=$2 NUMBA_NUM_THREADS=$2 $PY experiments/p0_score_stream.py model $1 threads=$2 > logs/p0_score_$1.log 2>&1
          $PY experiments/p0_table.py > logs/p0_table.log 2>&1; echo "scored $1 $(date -u)"; }
train() { th=$1; n=$2; shift; shift
  OMP_NUM_THREADS=$th NUMBA_NUM_THREADS=$th $PY experiments/06d_tinystories_escape.py $n d=128 L=2 n_index=2e8 n_grad=6e7 threads=$th "$@" "machine=$M" > logs/06d_$n.log 2>&1
  score $n $th; }
( waitpid $PD
  OMP_NUM_THREADS=1 $PY experiments/p0_dense_eval.py 33M threads=1 "machine=$M" > logs/p0_dense_33M.log 2>&1
  $PY experiments/p0_table.py > logs/p0_table.log 2>&1
  echo "dense done, resuming B $(date -u)"; kill -CONT $PB; waitpid $PB; score clean_full_d128L2 1
  train 1 clean_esc64_prior_seed1 m=64 prior=1 tokens=2e7 seed=1 ) &
( waitpid $PA; echo "A done, resuming C $(date -u)"; kill -CONT $PC
  score clean_esc64_prior 1 &
  train 1 clean_full_d128L2_40M full=1 tokens=4e7 seed=0 ) &
( waitpid $PC; score clean_esc64_prior_40M 2 ) &
wait
echo "controller done $(date -u)"
