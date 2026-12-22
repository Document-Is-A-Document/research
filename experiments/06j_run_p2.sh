#!/bin/bash
# worker p2: launch one 06j run in the background.  bash experiments/06j_run_p2.sh NAME THREADS key=value ...
# JEM=1: preload jemalloc with page retention (same arithmetic, bitwise identical losses in a 30-step check, ~1.3x the
# training speed on this machine: the default allocator spends ~45% of the time in the kernel mapping 270 MB tensors).
NAME=$1; TH=$2; shift 2
export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH NUMBA_NUM_THREADS=$TH
if [ "$JEM" = "1" ]; then export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 MALLOC_CONF=dirty_decay_ms:-1,muzzy_decay_ms:-1; fi
nohup .venv/bin/python experiments/06j_tinystories_cache.py $NAME d=128 L=2 tokens=4e7 n_index=2e8 n_grad=6e7 threads=$TH "$@" \
  "machine=cloud CPU child container, not target hardware" >> logs/06j_$NAME.log 2>&1 &
