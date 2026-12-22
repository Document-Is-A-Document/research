#!/bin/bash
# Task p5: re-score on the clean evaluation stories every finished model and along-the-way checkpoint that has no
# results/p5_clean_*.json yet, N at a time (default 4). Run when cores are free.
#   bash experiments/p5_rescore_pending.sh [N] [PREFIX]      PREFIX: only names starting with it
cd "$(dirname "$0")/.."
N=${1:-4}; PRE=${2:-}
todo=()
for f in results/p5_ts_${PRE}*.json; do
  n=$(basename $f .json); n=${n#p5_ts_}
  case $n in *aborted*|pilot*|k1_first16M) continue;; esac
  if [ ! -f results/p5_clean_$n.json ] && [ -f data/ckpt/p5_$n.pt ] && ! pgrep -f "p5_trunk_train.py $n " > /dev/null \
     && python3 -c "import json,sys; sys.exit(0 if 'eval' in json.load(open('$f')) else 1)"; then todo+=("$n"); fi
done
for c in data/ckpt/p5_${PRE}*_at*M.pt; do
  [ -f "$c" ] || continue
  b=$(basename $c .pt); b=${b#p5_}; n=${b%_at*}; s=_at${b##*_at}
  [ -f results/p5_clean_$n$s.json ] || todo+=("$n@$s")
done
echo "pending: ${todo[*]}"
printf '%s\n' "${todo[@]}" | xargs -r -P $N -I{} sh -c '.venv/bin/python experiments/p5_rescore_clean.py {} 2>&1 | grep -v Warn | tail -n 1'
