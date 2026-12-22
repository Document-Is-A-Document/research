#!/bin/bash
# Task p5: watcher that re-scores, on the clean evaluation stories, every finished model and every along-the-way
# checkpoint that has no results/p5_clean_*.json yet (one at a time, scheduling class SCHED_IDLE: a "nice" process still took a whole core from the 2-thread training job).
#   nohup bash experiments/p5_auto_rescore.sh > logs/p5_auto_rescore.log 2>&1 &
cd "$(dirname "$0")/.."
while true; do
  for f in results/p5_ts_*.json; do
    n=$(basename $f .json); n=${n#p5_ts_}
    case $n in *aborted*|pilot*|k1_first16M) continue;; esac
    # finished = the training script has written its final evaluation (top-level key "eval") and exited
    if [ ! -f results/p5_clean_$n.json ] && [ -f data/ckpt/p5_$n.pt ] && ! pgrep -f "p5_trunk_train.py $n " > /dev/null \
       && python3 -c "import json,sys; sys.exit(0 if 'eval' in json.load(open('$f')) else 1)"; then
      echo "$(date -u +%H:%M:%S) rescoring $n"; chrt -i 0 .venv/bin/python experiments/p5_rescore_clean.py $n 2>&1 | grep -v Warn | tail -n 1
    fi
  done
  for c in data/ckpt/p5_*_at*M.pt; do
    [ -f "$c" ] || continue
    b=$(basename $c .pt); b=${b#p5_}; n=${b%_at*}; s=_at${b##*_at}
    if [ ! -f results/p5_clean_$n$s.json ]; then
      sleep 20                                    # the checkpoint may still be being written
      echo "$(date -u +%H:%M:%S) rescoring $n@$s"; chrt -i 0 .venv/bin/python experiments/p5_rescore_clean.py $n@$s 2>&1 | grep -v Warn | tail -n 1
    fi
  done
  sleep 60
done
