#!/bin/bash
# Worker p0: what runs after the last training run is scored (idle machine from here on). Replaces p0_endphase.sh, which
# was written before the index-without-copies control moved to experiments/p0_minus_early.sh.
#   nohup bash experiments/p0_endphase2.sh > logs/p0_endphase2.log 2>&1 &
PY=.venv/bin/python
export TOKENIZERS_PARALLELISM=false
while ! grep -q "controller done" logs/p0_ctl.log; do sleep 10; done
while pgrep -f "experiments/06d_tinystories_escape.py|experiments/p0_score_stream.py|experiments/p0_timing.py|experiments/p0_index_minus.py|experiments/p0_minus_early.sh|pytest" > /dev/null; do sleep 10; done
echo "idle $(date -u)"; $PY experiments/p0_table.py > logs/p0_table.log 2>&1; sleep 30
# 1. decoding speed, second session: the repeat of run1 on a smaller workload (one round of run1 took 310 s on this
#    machine), with the 40M two-level model added; nothing else running
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 $PY experiments/p0_timing.py run2 rounds=7 tf_stories=40 fr_prompts=40 \
  esc=clean_esc64_prior,clean_esc64_prior_40M full=clean_full_d128L2 dense=1M,3M \
  "machine=cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware; one thread; nothing else running" > logs/p0_timing_run2.log 2>&1
echo "timing run2 exit $? $(date -u)"; $PY experiments/p0_table.py > logs/p0_table.log 2>&1
# 2. memory-traffic micro-benchmark (seconds), still idle
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 $PY experiments/p0_membw.py rounds=9 > logs/p0_membw.log 2>&1
echo "membw exit $? $(date -u)"
# 3. the seed-1 model with the index without copies (if that index exists)
if [ -f data/idx/ts_bpe8k_succ4_200000000_minus_oldeval.npz ] && [ ! -f results/exp06clean_ts_clean_esc64_prior_seed1_idxminus.json ]; then
  OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 $PY experiments/p0_score_stream.py model clean_esc64_prior_seed1 threads=4 index=minus > logs/p0_score_clean_esc64_prior_seed1_idxminus.log 2>&1
  echo "seed1 minus exit $? $(date -u)"
fi
$PY experiments/p0_table.py > logs/p0_table.log 2>&1
echo "endphase done $(date -u)"
