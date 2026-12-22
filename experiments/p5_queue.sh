#!/bin/bash
# Task p5: run queue for the 4-core container (what starts when another job ends). Each rule is an independent watcher.
#   nohup bash experiments/p5_queue.sh > logs/p5_queue.log 2>&1 &
cd "$(dirname "$0")/.."
PY=.venv/bin/python; S=experiments/p5_trunk_train.py
M="machine=cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware"
A="inj_scale=0.0625 detach_in=1 lr_trunk=1e-3"
export OMP_WAIT_POLICY=passive
running() { pgrep -f "p5_trunk_train.py $1 " > /dev/null; }
waitstart() { until running $1; do sleep 15; done; }
waitend() { while running $1; do sleep 15; done; echo "$(date -u +%H:%M:%S) $1 ended"; }
launch() { name=$1; shift; echo "$(date -u +%H:%M:%S) launch $name $*"; nohup $PY $S $name "$@" "$M" > logs/p5_$name.log 2>&1 & }
threads() { echo "$(date -u +%H:%M:%S) $1 -> $2 threads"; echo $2 > logs/p5_$1.threads; }

# the tiny model alone at the long budget (control for the long trunk runs)
( waitend k8_40M; launch tiny_240M K=0 T=128 tokens=2.4e8 n_grad=2.579e8 full_eval_at=4e7,8e7,1.2e8,1.6e8,2e8 threads=1 ) &
# first timing session as soon as both 40M trunk models exist, then the long K=4 run gets the freed thread
( waitend k8_40M; waitend k4_40M; bash experiments/p5_timing_session.sh s1 tiny_40M tinyT256_40M k4_40M k8_40M > logs/p5_session_s1.log 2>&1
  threads k4_240M 2 ) &
( waitstart tiny_240M; waitend tiny_240M; threads k8_240M 2 ) &
( waitend k4_240M; launch k2_40M K=2 $A tokens=4e7 threads=2 ) &
( waitend k8_240M; launch k4_L1_40M K=4 L=1 $A tokens=4e7 threads=2 ) &
( waitstart k2_40M; waitend k2_40M; launch k1_40M K=1 $A tokens=4e7 threads=2 ) &
( waitstart k4_L1_40M; waitend k4_L1_40M; waitstart k1_40M; threads k1_40M 4 ) &
wait
