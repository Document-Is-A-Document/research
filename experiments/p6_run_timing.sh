#!/bin/bash
# p6 decoding-speed runs with the compiled reference engine: one thread, nothing else running, every model timed
# twice (_run1, then the plain name) with the models interleaved so that ratios come from one session.
#   nohup bash experiments/p6_run_timing.sh NAME [NAME ...] > logs/p6_timing.log 2>&1 &
# NAME: a p6 student (results/p6_<NAME>.json) or dense:1M ... dense:33M (06f; its output is copied to
# results/p6_dense_engine_<MODEL>[_run1].json and w7's reference file is restored).
M="cloud CPU child container, not target hardware"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
for rep in _run1 ""; do
  for n in "$@"; do
    case $n in
      dense:*) m=${n#dense:}
               .venv/bin/python experiments/06f_tinystories_dense_engine.py $m "$M" > logs/p6_06f_engine_$m$rep.log 2>&1
               cp results/exp06_dense_engine_$m.json results/p6_dense_engine_$m$rep.json
               git checkout -- results/exp06_dense_engine_$m.json ;;
      *)       .venv/bin/python experiments/p6_decode.py $n "$M" $rep > logs/p6_decode_$n$rep.log 2>&1 ;;
    esac
    echo "$(date -u +%H:%M:%S) timed $n$rep"
  done
done
