#!/bin/bash
# Task p5: run queue for the 4-core container (what starts when another job ends). Each rule is an independent watcher.
#   nohup bash experiments/p5_queue.sh >> logs/p5_queue.log 2>&1 &
# Fifth version (07:00 UTC). History: v1 launched tiny_240M when k8_40M ended and ran timing session s1 when k4_40M
# ended; v2-v4 added the equal-cost deeper-local controls, the partial K=1 run and the gradient-dedup control.
# OMP_WAIT_POLICY=passive, set by v1-v4, made 2-thread jobs spend 20% of the CPU in the kernel and run at ~55% speed:
# removed; a job that was started with it is restarted (SIGUSR1 + resume=1) when it gets a second thread.
cd "$(dirname "$0")/.."
PY=.venv/bin/python; S=experiments/p5_trunk_train.py
M="machine=cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware"
A="inj_scale=0.0625 detach_in=1 lr_trunk=1e-3"
LONG="tokens=2.4e8 n_grad=2.579e8 full_eval_at=4e7,8e7,1.2e8,1.6e8,2e8"
running() { pgrep -f "p5_trunk_train.py $1 " > /dev/null; }
finished() { python3 -c "import json,sys; d=json.load(open('results/p5_ts_$1.json')); sys.exit(0 if ('eval' in d or 'stopped_after_steps' in d) else 1)" 2>/dev/null; }
waitend() { until ! running $1 && finished $1; do sleep 15; done; echo "$(date -u +%H:%M:%S) $1 ended"; }
launch() { name=$1; shift; echo "$(date -u +%H:%M:%S) launch $name $*"; nohup $PY $S $name "$@" "$M" > logs/p5_$name.log 2>&1 & }
restart() {   # restart NAME ARGS...: save the running job (SIGUSR1), then continue it with new arguments (resume=1)
  name=$1; shift
  pid=$(pgrep -f "p5_trunk_train.py $name "); [ -n "$pid" ] && kill -USR1 $pid
  while running $name; do sleep 2; done
  echo "$(date -u +%H:%M:%S) restart $name $*"; nohup $PY $S $name "$@" resume=1 "$M" >> logs/p5_$name.log 2>&1 &
}

# Sixth version (07:50 UTC): the 40M ablations run as single-thread jobs, one per freed core. Reason: a 2-thread job
# loses half its speed whenever any other process runs (even in SCHED_IDLE: its second OpenMP thread sleeps between
# operations), single-thread jobs do not.
# longest job first on the first free core
( waitend tiny_240M; launch k2_40M K=2 $A tokens=4e7 threads=1 ) &
# equal-cost controls: the same multiply-adds per token spent on local depth instead of a trunk (no trunk, T=128):
# 4 local layers ~ the K=8 trunk model's cost, 6 local layers ~ the K=4 trunk model's cost
( waitend k4_240M; launch tinyL4_40M K=0 L=4 T=128 tokens=4e7 threads=1; launch k4_L1_40M K=4 L=1 $A tokens=4e7 threads=1 ) &
( waitend k8_240M; launch tinyL6_40M K=0 L=6 T=128 tokens=4e7 threads=1 ) &
# the tiny model trained only on gradient stories that do NOT also occur in the index slice (11% of the gradient
# stories do; at those positions the count features contain the target): how much does that flaw cost on clean text?
( waitend tinyL4_40M; launch tiny_40M_graddedup K=0 T=128 tokens=4e7 grad_dedup=1 threads=1 ) &
# K=1 (the trunk at every token): the first 2,000 steps of the 40M schedule only (comparable with every other 40M run at
# equal steps); the whole run would take about 5 thread-hours that are not left. It takes over cores as they free up.
( waitend k4_L1_40M; launch k1_first16M K=1 $A tokens=4e7 stop_after=2001 threads=1
  waitend k2_40M; echo 2 > logs/p5_k1_first16M.threads; echo "$(date -u +%H:%M:%S) k1_first16M -> 2 threads"
  waitend tiny_40M_graddedup; echo 3 > logs/p5_k1_first16M.threads; echo "$(date -u +%H:%M:%S) k1_first16M -> 3 threads"
  waitend tinyL6_40M; echo 4 > logs/p5_k1_first16M.threads; echo "$(date -u +%H:%M:%S) k1_first16M -> 4 threads" ) &
wait
