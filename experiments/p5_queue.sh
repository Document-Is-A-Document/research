#!/bin/bash
# Task p5: run queue for the 4-core container (what starts when another job ends). Each rule is an independent watcher.
#   nohup bash experiments/p5_queue.sh > logs/p5_queue.log 2>&1 &
# (Second version, started 05:27 UTC: the first one launched tiny_240M when k8_40M ended. Added here: the plain deeper
# local model as the equal-cost control for the trunk.)
cd "$(dirname "$0")/.."
PY=.venv/bin/python; S=experiments/p5_trunk_train.py
M="machine=cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware"
A="inj_scale=0.0625 detach_in=1 lr_trunk=1e-3"
# (OMP_WAIT_POLICY=passive was set here until 06:58 UTC: it made 2-thread jobs spend 20% of the CPU in the kernel and run at ~55% speed; removed)
running() { pgrep -f "p5_trunk_train.py $1 " > /dev/null; }
waitstart() { until running $1; do sleep 15; done; }
waitend() { while running $1; do sleep 15; done; echo "$(date -u +%H:%M:%S) $1 ended"; }
launch() { name=$1; shift; echo "$(date -u +%H:%M:%S) launch $name $*"; nohup $PY $S $name "$@" "$M" > logs/p5_$name.log 2>&1 & }
threads() { echo "$(date -u +%H:%M:%S) $1 -> $2 threads"; echo $2 > logs/p5_$1.threads; }

# (fourth version, started 06:40 UTC, after the contamination notice: one run added that measures the training-side flaw)
( waitend tiny_240M; threads k8_240M 2 ) &
# equal-cost controls: the same multiply-adds per token spent on local depth instead of a trunk (no trunk, T=128):
# 4 local layers ~ the K=8 trunk model's cost, 6 local layers ~ the K=4 trunk model's cost
( waitend k4_240M; launch tinyL4_40M K=0 L=4 T=128 tokens=4e7 threads=2 ) &
# the tiny model trained only on gradient stories that do NOT also occur in the index slice (11% of the gradient
# stories do; at those positions the count features contain the target): how much does that flaw cost on clean text?
( waitstart tinyL4_40M; waitend tinyL4_40M; launch tiny_40M_graddedup K=0 T=128 tokens=4e7 grad_dedup=1 threads=2 ) &
( waitstart tiny_40M_graddedup; waitend tiny_40M_graddedup; launch k2_40M K=2 $A tokens=4e7 threads=2 ) &
( waitend k8_240M; launch k4_L1_40M K=4 L=1 $A tokens=4e7 threads=2 ) &
( waitstart k4_L1_40M; waitend k4_L1_40M; launch tinyL6_40M K=0 L=6 T=128 tokens=4e7 threads=2 ) &
# K=1 (the trunk at every token): the first 2,000 steps of the 40M schedule only (comparable with every other 40M run at
# equal steps); the whole run would take about 5 thread-hours that are not left
( waitstart k2_40M; waitend k2_40M; launch k1_first16M K=1 $A tokens=4e7 stop_after=2001 threads=2 ) &
( waitstart tinyL6_40M; waitend tinyL6_40M; waitstart k1_first16M; threads k1_first16M 4 ) &
wait
