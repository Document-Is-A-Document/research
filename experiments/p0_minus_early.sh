#!/bin/bash
# Worker p0: the index-without-copies control, run on the two cores that are free once the 40M two-level run is done
# (the seed-1 run and the 40M full-softmax run keep training on the other two). Every memory-heavy step runs alone and
# is marked as the first victim of the out-of-memory killer, so that it cannot take a training run with it.
#   nohup bash experiments/p0_minus_early.sh > logs/p0_minus_early.log 2>&1 &
PY=.venv/bin/python
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
victim() { ( echo 1000 > /proc/self/oom_score_adj; exec "$@" ); }
while [ ! -f results/exp06clean_ts_clean_esc64_prior_40M.json ]; do sleep 10; done
sleep 5; free -m | head -2
victim $PY experiments/p0_index_minus.py 2e8 > logs/p0_index_minus.log 2>&1
echo "index minus exit $? $(date -u)"
for n in clean_esc64_prior clean_esc64_prior_40M; do
  victim $PY experiments/p0_score_stream.py model $n threads=1 index=minus > logs/p0_score_${n}_idxminus.log 2>&1 &
done
wait
echo "scored with the index without copies $(date -u)"; $PY experiments/p0_table.py > logs/p0_table.log 2>&1
for o in 4 5; do
  victim $PY experiments/p0_score_stream.py kn $o 2e8 minus > logs/p0_kn${o}_minus.log 2>&1
  echo "kn $o minus exit $? $(date -u)"; $PY experiments/p0_table.py > logs/p0_table.log 2>&1
done
$PY -m pytest tests -q > logs/p0_pytest.log 2>&1
echo "pytest exit $? $(date -u)"
echo "minus early done $(date -u)"
