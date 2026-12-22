#!/bin/bash
# Worker n3: model-free pilot of neural-key sources: lists on the index split, then shortlist coverage on VALIDATION
# (never test) for several numbers of keyed slots.  usage: [LAG=3] n3_pilot_neural.sh FRAC KEY PQNAME "levels" [levels ...]
# source id = n<KEY>_<PQNAME>_<levels with , -> _ and ; -> __>
FRAC=$1; KEY=$2; PQN=$3; shift 3
for LV in "$@"; do
  ID="n${KEY}_${PQN}_$(echo "$LV" | sed 's/,/_/g; s/;/__/g')${LAG:+_lag$LAG}"
  if [ ! -f "data/n3/xl_${ID}_${FRAC}.npz" ]; then
    .venv/bin/python experiments/n3_lists.py "$ID" kind=nk "key=$KEY" "pq=$PQN" "levels=$LV" index_frac=$FRAC top=64 lag=${LAG:-0} || exit 1
  fi
  .venv/bin/python experiments/n3_train.py "cov_${ID}_${FRAC}" mode=coverage "src=$ID" index_frac=$FRAC cs=0,8,16,32,64 || exit 1
done
