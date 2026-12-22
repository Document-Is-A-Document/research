#!/bin/bash
# EXP-06 (worker w7) decoding-speed runs with the compiled engine: one thread, nothing else running.
#   nohup bash experiments/06_run_w7_timing.sh NAME [NAME ...] > logs/06_timing.log 2>&1 &
# NAME: a tiny model of 06d (e.g. esc64_prior, full_d128L2) or dense:1M ... dense:33M
M="cloud CPU child container, not target hardware"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
for n in "$@"; do
  case $n in
    dense:*) .venv/bin/python experiments/06f_tinystories_dense_engine.py ${n#dense:} "$M" > logs/06f_engine_${n#dense:}.log 2>&1 ;;
    *)       .venv/bin/python experiments/06e_tinystories_cpu_inference.py $n "$M" > logs/06e_$n.log 2>&1 ;;
  esac
done
