#!/bin/bash
# EXP-08 (worker p8): re-score every finished checkpoint on the clean / strict stories (08e); skips what exists.
#   bash experiments/08_run_p8_rescore.sh [threads]
TH=${1:-1}
M="machine=cloud CPU child container, $TH thread(s); not target hardware"
export OMP_NUM_THREADS=$TH NUMBA_NUM_THREADS=$TH
run() {  # out ckpt tail d L
  [ -s results/exp08_rescore_$1.json ] && return
  [ -s data/ckpt/ts_$2.pt ] || return
  f=results/exp06_ts_$2.json; [ -s $f ] || f=results/exp08_ts_$2.json
  grep -q '"eval"' $f || return                      # training not finished
  nice .venv/bin/python experiments/08e_tinystories_rescore_clean.py $2 tail=$3 d=$4 L=$5 out=$1 threads=$TH "$M" > logs/p8_rescore_$1.log 2>&1
}
for c in "64 1" "64 2" "96 1" "128 1" "128 2" "192 1" "192 2" "256 1"; do set -- $c; run p8_d$1L$2_s0 p8_d$1L$2_s0 neural $1 $2; done
for L in 1 2; do
  run p8_d128L${L}_s1 p8_d128L${L}_s1 neural 128 $L
  run p8_ct_d128L${L}_s0 p8_ct_d128L${L}_s0 bigram 128 $L
  run p8_ct_d128L${L}_s0_unigram p8_ct_d128L${L}_s0 unigram 128 $L       # same network, unigram tail swapped in
  run p8_d128L${L}_s0_swap_bigram p8_d128L${L}_s0 bigram 128 $L           # neural-tail network, bigram tail swapped in
done
