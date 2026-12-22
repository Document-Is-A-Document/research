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

# Eighth version (08:45 UTC). (1) k8_240M was saved at step 13,207 (108.2M tokens) and paused at 07:58 to free a core
# for the equal-cost plain-depth control tinyL4_40M; (2) at step 2,000 that control was ahead of both trunk models on dev,
# so the long plain-depth control tinyL4_240M starts when tinyL4_40M ends (launched by a small watcher outside this file,
# command in logs/p5_queue.log) and takes every core the other jobs leave free; (3) the trunk ablations K=2, 1-layer local
# decoder and K=1 first run only the first 2,000 steps of the 40M schedule (comparable with every 40M run at equal steps;
# resumable with resume=1 if time is left); (4) new: the K=4 trunk model with the tiny model's own window (T=128, 64
# windows per step), so that the comparison with the plain 4-layer model is not confounded by the window length.
alloc() {   # alloc NAME: while NAME runs, give it every core that the other running jobs do not use
  name=$1; last=0
  while running $name || ! finished $name; do
    if running $name; then
      used=0
      for j in tiny_240M k2_40M k4_L1_40M k1_40M k4_T128_40M tiny_40M_graddedup tinyL4_40M tinyL4_240M; do
        [ $j != $name ] && running $j && used=$((used + 1))
      done
      running k4_240M && used=$((used + 2))
      free=$((4 - used)); [ $free -lt 1 ] && free=1
      if [ $free != $last ]; then echo $free > logs/p5_$name.threads; echo "$(date -u +%H:%M:%S) $name -> $free threads"; last=$free; fi
    fi
    sleep 30
  done
}
( until running tinyL4_240M; do sleep 15; done; alloc tinyL4_240M ) &
( waitend tiny_240M; launch k2_40M K=2 $A tokens=4e7 stop_after=2001 threads=1 ) &
( waitend k2_40M; launch k4_T128_40M K=4 T=128 $A tokens=4e7 threads=1 ) &
( waitend k4_240M; launch k4_L1_40M K=4 L=1 $A tokens=4e7 stop_after=2001 threads=1
  # the tiny model trained only on gradient stories that do NOT also occur in the index slice (11% of them do; at those
  # positions the count features contain the target): how much does that flaw cost on clean text?
  launch tiny_40M_graddedup K=0 T=128 tokens=4e7 grad_dedup=1 threads=1 ) &
( waitend k4_L1_40M; launch k1_40M K=1 $A tokens=4e7 stop_after=2001 threads=1 ) &
wait
