#!/bin/bash
# Task n2: one decoding-timing session (one thread, nothing else running: every n2_train.py process is paused with
# SIGSTOP for the duration and resumed afterwards). Two passes of experiments/n2_decode_timing.py (best of 3 each),
# i.e. "best of 3 and a repeat".
#   bash experiments/n2_timing_session.sh TAG NAME [NAME ...]
TAG=$1; shift
PIDS=$(pgrep -f "experiments/n2_train.py" | tr '\n' ' ')
[ -n "$PIDS" ] && kill -STOP $PIDS
sleep 3
M="cloud CPU child container (4 vCPU Xeon 2.1 GHz, AVX-512, L2 2 MB/core, L3 260 MB shared), not target hardware; 1 thread, training jobs paused"
for pass in a b; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/n2_decode_timing.py ${TAG}_$pass "$M; pass $pass" "$@" reps=3 nseq=50 > logs/n2_timing_${TAG}_$pass.log 2>&1
done
[ -n "$PIDS" ] && kill -CONT $PIDS
echo "timing session $TAG done $(date -u +%H:%M:%S)"
