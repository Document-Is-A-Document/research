#!/bin/bash
# Task p5: one decoding-speed session on an IDLE machine; ours and the published dense models interleaved.
#   bash experiments/p5_run_timing.sh TAG NAME [NAME ...]
# Everything strictly on one thread (the BLAS behind numba's np.dot is multi-threaded unless told otherwise).
# Order: dense 3M, ours (round a), dense 1M, ours (round b), dense 3M again, dense 1M again.
# The dense engine is experiments/06f (worker w7), unchanged; it writes results/exp06_dense_engine_<M>.json, which is a
# committed reference file, so that file is saved first, the new result moved to results/p5_dense_engine_<M>_<TAG>_<k>.json
# and the reference restored.
set -e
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
ours() {   # ours k
  $PY experiments/p5_trunk_cpu_inference.py ${TAG}_$1 "$LABEL" "${NAMES[@]}" > logs/p5_timing_${TAG}_$1.log 2>&1
}
NAMES=("$@")
date -u
dense 3M a
ours a
dense 1M a
ours b
dense 3M b
dense 1M b
date -u
git status --short results/exp06_dense_engine_1M.json results/exp06_dense_engine_3M.json
