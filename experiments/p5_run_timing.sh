#!/bin/bash
# Task p5: one decoding-speed session on an IDLE machine; ours and the published dense models interleaved.
#   bash experiments/p5_run_timing.sh TAG NAME [NAME ...]
# Everything strictly on one thread (the BLAS behind numba's np.dot is multi-threaded unless told otherwise).
# Order: 06f dense 3M, ours (round a), dense 3M and 1M in both engines (round a), ours (round b), dense both engines
# (round b), 06f dense 1M. "Dense in both engines" = experiments/p5_dense_fast_engine.py (the 06f functions copied
# verbatim next to the same model in the tiny_infer_fast kernels, interleaved).
# The dense engine is experiments/06f (worker w7), unchanged; it writes results/exp06_dense_engine_<M>.json, which is a
# committed reference file, so that file is saved first, the new result moved to results/p5_dense_engine_<M>_<TAG>_<k>.json
# and the reference restored.
TAG=$1; shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=.venv/bin/python
LABEL="cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware; one thread, BLAS threads = 1"
KEEP=$(mktemp -d)
dense() {  # dense MODEL k
  cp results/exp06_dense_engine_$1.json $KEEP/$1.json
  { time $PY experiments/06f_tinystories_dense_engine.py $1 "$LABEL" > logs/p5_dense_$1_${TAG}_$2.log 2>&1 || true; } 2>> logs/p5_dense_$1_${TAG}_$2.log
  tail -n 4 logs/p5_dense_$1_${TAG}_$2.log | tr '\n' ' '; echo
  mv results/exp06_dense_engine_$1.json results/p5_dense_engine_$1_${TAG}_$2.json
  cp $KEEP/$1.json results/exp06_dense_engine_$1.json
}
ours() {   # ours k [extra options]; the PyTorch token check is done in round a only
  k=$1; shift
  $PY experiments/p5_trunk_cpu_inference.py ${TAG}_$k "$LABEL" "${NAMES[@]}" "$@" > logs/p5_timing_${TAG}_$k.log 2>&1
  grep -E "^50 .*(ref_exact|fast_exact)|PyTorch check" logs/p5_timing_${TAG}_$k.log | cut -c1-170
}
densefast() {  # densefast MODEL k
  $PY experiments/p5_dense_fast_engine.py $1 ${TAG}_$2 "$LABEL" > logs/p5_dense_fast_$1_${TAG}_$2.log 2>&1
  grep -E "^(reference|fast)" logs/p5_dense_fast_$1_${TAG}_$2.log | cut -c1-200
}
NAMES=("$@")
# Options through the environment: A_OPTS / B_OPTS = extra options of rounds a / b of ours (defaults: round a with the
# PyTorch token check and the 200-prompt repeat, round b without both); ROUND_C=1 adds a third round like b;
# DENSE=0 leaves the published models out (they are timed in another session of the same hour).
A_OPTS=${A_OPTS-}; B_OPTS=${B_OPTS-check=0 n200=0}; DENSE=${DENSE-1}; ROUND_C=${ROUND_C-0}
date -u
[ "$DENSE" = 1 ] && dense 3M a
ours a $A_OPTS
[ "$DENSE" = 1 ] && { densefast 3M a; densefast 1M a; }
ours b $B_OPTS
[ "$DENSE" = 1 ] && { densefast 3M b; densefast 1M b; }
[ "$ROUND_C" = 1 ] && ours c $B_OPTS
[ "$DENSE" = 1 ] && dense 1M a
if [ "${PLAIN_DEPTH-0}" = 1 ]; then   # speed of the plain two-level model at 2, 4, 6, 8 local layers (untrained weights)
  $PY experiments/p5_plain_depth_speed.py $TAG "$LABEL" > logs/p5_plain_depth_speed_$TAG.log 2>&1
  grep -c local_layers logs/p5_plain_depth_speed_$TAG.log
fi
if [ "${DENSE_DEFAULT_BLAS-0}" = 1 ]; then
  # the 06f engine as w7 ran it: no limit on the BLAS threads behind numba's np.dot (is the reference number of the
  # published 3M model, 2,590 bytes/s, a one-thread number? compare "real" with "user" in the log)
  ( unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS; dense 3M defaultblas )
fi
date -u
git status --short results/exp06_dense_engine_1M.json results/exp06_dense_engine_3M.json
