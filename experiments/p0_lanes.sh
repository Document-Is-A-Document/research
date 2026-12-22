#!/bin/bash
# Worker p0: job queues for the clean re-baseline (see results/worker_p0_notes.md).
#   nohup bash experiments/p0_lanes.sh X > logs/p0_lane_X.log 2>&1 &     the training queue, 3 threads
#   nohup bash experiments/p0_lanes.sh Y > logs/p0_lane_Y.log 2>&1 &     1 thread: published models, then the seed-1 run
# Total threads 4. Memory: a Kneser-Ney or index build peaks near 9 GB and is never run beside these queues.
M="cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
PY=.venv/bin/python
export TOKENIZERS_PARALLELISM=false
train() {  # THREADS NAME args...
  th=$1; n=$2; shift; shift
  [ -f results/exp06clean_ts_$n.json ] && return
  OMP_NUM_THREADS=$th NUMBA_NUM_THREADS=$th $PY experiments/06d_tinystories_escape.py $n d=128 L=2 n_index=2e8 n_grad=6e7 threads=$th "$@" "machine=$M" > logs/06d_$n.log 2>&1
  OMP_NUM_THREADS=$th NUMBA_NUM_THREADS=$th $PY experiments/p0_score_stream.py model $n threads=$th > logs/p0_score_$n.log 2>&1
  $PY experiments/p0_table.py > logs/p0_table.log 2>&1
}
dense() { [ -f results/exp06clean_dense_$1.json ] || OMP_NUM_THREADS=1 $PY experiments/p0_dense_eval.py $1 threads=1 "machine=$M" > logs/p0_dense_$1.log 2>&1; }
case $1 in
  X) train 3 clean_esc64_prior m=64 prior=1 tokens=2e7 seed=0
     train 3 clean_full_d128L2 full=1 tokens=2e7 seed=0
     train 3 clean_esc64_prior_40M m=64 prior=1 tokens=4e7 seed=0
     train 3 clean_full_d128L2_40M full=1 tokens=4e7 seed=0 ;;
  # --- re-plan of 03:31 UTC: three threads gave only 1.7 cores of work (4,621 tok/s), so the remaining runs are spread
  #     over more processes; the reference run (started 03:21 with 3 threads) is left to finish as it is.
  A2) while pgrep -f "06d_tinystories_escape.py clean_esc64_prior d=128" > /dev/null; do sleep 10; done
      OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 $PY experiments/p0_score_stream.py model clean_esc64_prior threads=2 > logs/p0_score_clean_esc64_prior.log 2>&1
      $PY experiments/p0_table.py > logs/p0_table.log 2>&1
      train 2 clean_full_d128L2_40M full=1 tokens=4e7 seed=0 ;;
  B) train 1 clean_full_d128L2 full=1 tokens=2e7 seed=0 ;;
  C) train 2 clean_esc64_prior_40M m=64 prior=1 tokens=4e7 seed=0 ;;
  Y) dense 8M; dense 28M; dense 33M
     train 1 clean_esc64_prior_seed1 m=64 prior=1 tokens=2e7 seed=1 ;;
esac
echo "lane $1 done $(date -u)"
