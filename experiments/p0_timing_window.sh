#!/bin/bash
# Worker p0: one decoding-speed session (experiments/p0_timing.py) while the remaining training processes are
# STOPPED (SIGSTOP: they keep their memory, use no CPU), then resumed. Their recorded train_seconds include the stop.
#   nohup bash experiments/p0_timing_window.sh OUT "label" [p0_timing args] > logs/p0_timing_window.log 2>&1 &
OUT=$1; LABEL=$2; shift; shift
PIDS=$(pgrep -f "experiments/06d_tinystories_escape.py")
echo "stopping $PIDS $(date -u)"; [ -n "$PIDS" ] && kill -STOP $PIDS
sleep 30
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python experiments/p0_timing.py $OUT "$@" "machine=$LABEL" > logs/p0_timing_$OUT.log 2>&1
echo "timing exit $? $(date -u)"
[ -n "$PIDS" ] && kill -CONT $PIDS
echo "resumed $PIDS $(date -u)"
