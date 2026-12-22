#!/bin/bash
# Worker n3: model-free pilot of non-neural keyed sources (one level each): lists on the index split, then shortlist
# coverage on VALIDATION (never test) for c = 0..64 keyed slots.  usage: n3_pilot_controls.sh FRAC CLS pattern [pattern ...]
# source id = p<CLS>_<pattern with , -> _ and ; -> __>
FRAC=$1; CLS=$2; shift 2
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-1}
for P in "$@"; do
  ID="p${CLS}_$(echo "$P" | sed 's/,/_/g; s/;/__/g')"
  if [ ! -f "data/n3/xl_${ID}_${FRAC}.npz" ]; then
    .venv/bin/python experiments/n3_lists.py "$ID" kind=pat "pat=$P" "cls=$CLS" index_frac=$FRAC top=64 || exit 1
  fi
  .venv/bin/python experiments/n3_train.py "cov_${ID}_${FRAC}" mode=coverage "src=$ID" index_frac=$FRAC cs=0,8,16,32,64 || exit 1
done
