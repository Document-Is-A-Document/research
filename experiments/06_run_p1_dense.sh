#!/bin/bash
# Worker p1: same-container decoding speed of the published TinyStories 1M and 3M models with w7's compiled engine (06f, unchanged),
# 1 thread, idle machine, two runs each. 06f writes results/exp06_dense_engine_<M>.json (an existing file of w7): the committed file
# is restored and my measurement is stored as results/exp06_dense_engine_<M>_p1_run<k>.json.
M="cloud CPU child container, not target hardware"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
for k in 1 2; do for m in 1M 3M; do
  .venv/bin/python experiments/06f_tinystories_dense_engine.py $m "$M" > logs/06f_p1_${m}_run$k.log 2>&1 \
    && cp results/exp06_dense_engine_$m.json results/exp06_dense_engine_${m}_p1_run$k.json
  git checkout -q results/exp06_dense_engine_$m.json
done; done
