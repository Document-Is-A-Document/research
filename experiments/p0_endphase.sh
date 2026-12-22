#!/bin/bash
# Worker p0: what runs after the last training run is scored (idle machine from here on).
#   nohup bash experiments/p0_endphase.sh > logs/p0_endphase.log 2>&1 &
PY=.venv/bin/python
export TOKENIZERS_PARALLELISM=false
while ! grep -q "controller done" logs/p0_ctl.log; do sleep 10; done
while pgrep -f "experiments/06d_tinystories_escape.py|experiments/p0_score_stream.py|experiments/p0_timing.py|pytest" > /dev/null; do sleep 10; done
echo "idle $(date -u)"; $PY experiments/p0_table.py > logs/p0_table.log 2>&1; sleep 30
# 1. decoding speed, second session: the repeat of run1 on a smaller workload (the machine measured slower than planned:
#    one round of run1 took 310 s), with the 40M two-level model added; nothing else running
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 $PY experiments/p0_timing.py run2 rounds=7 tf_stories=40 fr_prompts=40 \
  esc=clean_esc64_prior,clean_esc64_prior_40M full=clean_full_d128L2 dense=1M,3M \
  "machine=cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware; one thread; nothing else running" > logs/p0_timing_run2.log 2>&1
echo "timing run2 exit $? $(date -u)"; $PY experiments/p0_table.py > logs/p0_table.log 2>&1
# 2. the index without the copies of the old evaluation stories (9 GB peak, alone), then the same weights scored with it
$PY experiments/p0_index_minus.py 2e8 > logs/p0_index_minus.log 2>&1
echo "index minus exit $? $(date -u)"
for n in clean_esc64_prior clean_esc64_prior_seed1 clean_esc64_prior_40M; do
  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 $PY experiments/p0_score_stream.py model $n threads=1 index=minus > logs/p0_score_${n}_idxminus.log 2>&1 &
done
wait
echo "scored with the index without copies $(date -u)"; $PY experiments/p0_table.py > logs/p0_table.log 2>&1
for o in 4 5; do
  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 $PY experiments/p0_score_stream.py kn $o 2e8 minus > logs/p0_kn${o}_minus.log 2>&1
  echo "kn $o minus exit $? $(date -u)"; $PY experiments/p0_table.py > logs/p0_table.log 2>&1
done
echo "endphase done $(date -u)"
