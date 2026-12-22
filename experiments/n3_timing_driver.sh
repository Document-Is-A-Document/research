#!/bin/bash
# Worker n3: wait until both job queues sit at their barrier (nothing else running), then run two timing sessions
# back to back in one idle window and release the queues.  usage: n3_timing_driver.sh BARRIER_A BARRIER_B TAG1 TAG2
BA=$1; BB=$2; T1=$3; T2=$4
while ! (pgrep -f "logs/$BA" > /dev/null && pgrep -f "logs/$BB" > /dev/null); do sleep 10; done
sleep 30
M="machine=cloud CPU child container, not target hardware"
ARGS="dense=n3_d128L2_dense_grad20.pt base=n3_esc64_prior.pt runs=base_s0,nk_s0,ctl_class_s0,ctl_skip_s0,fr_ctl_c0,fr_nkd_c0,fr_nkd_ctl onecore=fr_nk2,fr_nk2_c0,fzt_dense_nk rounds=9 nseq=100"
echo "[$(date -u +%H:%M:%S)] idle window: $(uptime)" > logs/n3_timing_$T1.log
.venv/bin/python experiments/n3_timing.py $T1 $ARGS "$M" >> logs/n3_timing_$T1.log 2>&1
echo "[$(date -u +%H:%M:%S)] second session: $(uptime)" > logs/n3_timing_$T2.log
.venv/bin/python experiments/n3_timing.py $T2 $ARGS "$M" >> logs/n3_timing_$T2.log 2>&1
echo "[$(date -u +%H:%M:%S)] done" >> logs/n3_timing_$T2.log
touch "logs/$BA" "logs/$BB"
