#!/bin/bash
# Worker p1: decoding-speed runs for finished TinyStories two-level models; one thread, nothing else running.
#   bash experiments/06_run_p1_timing.sh NAME [NAME ...]
# For each NAME: 06e (reference engine) twice (first run kept as *_run1.json) and 06i (both engines) twice (tags run1, run2).
M="cloud CPU child container, not target hardware"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
for n in "$@"; do
  .venv/bin/python experiments/06e_tinystories_cpu_inference.py $n "$M" > logs/06e_${n}_run1.log 2>&1
  cp results/exp06_cpu_inference_$n.json results/exp06_cpu_inference_${n}_run1.json
  .venv/bin/python experiments/06i_tinystories_fast_inference.py $n "$M" run1 > logs/06i_${n}_run1.log 2>&1
  .venv/bin/python experiments/06e_tinystories_cpu_inference.py $n "$M" > logs/06e_${n}.log 2>&1
  .venv/bin/python experiments/06i_tinystories_fast_inference.py $n "$M" run2 > logs/06i_${n}_run2.log 2>&1
done
