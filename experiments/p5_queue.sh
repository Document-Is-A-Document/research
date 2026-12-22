#!/bin/bash
# Task p5: run queue for the 4-core container (what starts when another job ends). Each rule is an independent watcher.
#   nohup bash experiments/p5_queue.sh > logs/p5_queue.log 2>&1 &
# (Second version, started 05:27 UTC: the first one launched tiny_240M when k8_40M ended. Added here: the plain deeper
# local model as the equal-cost control for the trunk.)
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

# first timing session as soon as both 40M trunk models exist, then the long K=4 run gets the freed thread
( waitend k4_40M; bash experiments/p5_timing_session.sh s1 tiny_40M tinyT256_40M k4_40M k8_40M > logs/p5_session_s1.log 2>&1
  threads k4_240M 2 ) &
( waitend tiny_240M; threads k8_240M 2 ) &
# equal-cost control: the same multiply-adds per token spent on local depth instead of a trunk (4 local layers, no trunk)
( waitend k4_240M; launch tinyL4_40M K=0 L=4 T=128 tokens=4e7 threads=2 ) &
( waitstart tinyL4_40M; waitend tinyL4_40M; launch k2_40M K=2 $A tokens=4e7 threads=2 ) &
( waitend k8_240M; launch k4_L1_40M K=4 L=1 $A tokens=4e7 threads=2 ) &
( waitstart k4_L1_40M; waitend k4_L1_40M; launch k1_40M K=1 $A tokens=4e7 threads=2 ) &
( waitstart k2_40M; waitend k2_40M; waitstart k1_40M; threads k1_40M 4 ) &
wait
