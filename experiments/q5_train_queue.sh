#!/bin/bash
# Task q5: the four training runs, one after the other, 4 threads each (cloud CPU child container, not target hardware).
# Safe to start again after an interruption: finished runs are skipped, an interrupted one continues from its state file.
#   nohup bash experiments/q5_train_queue.sh > logs/train_queue.log 2>&1 &
cd "$(dirname "$0")/.."
MACH="machine=cloud CPU child container (4 vCPU Xeon 2.3 GHz, 15 GB, no GPU), not target hardware"
run() {
  name=$1; shift
  if .venv/bin/python -c "import json,sys; sys.exit(0 if 'eval' in json.load(open('results/exp06_ts_$name.json')) else 1)" 2>/dev/null; then
    echo "$name: finished, skipped"; return
  fi
  .venv/bin/python experiments/q5_train_resumable.py $name "$@" m=64 prior=1 n_index=2e8 n_grad=6e7 threads=4 "$MACH" >> logs/train_$name.log 2>&1
}
run q5_d128L1_40M d=128 L=1 tokens=4e7 resume_from_weights=3000   # first attempt (06d) was cut at step ~3250 by a container restart; weights of step 2999 survived
run q5_d128L2_40M d=128 L=2 tokens=4e7
run q5_d128L0_40M d=128 L=0 tokens=4e7
run q5_d256L2_20M d=256 L=2 tokens=2e7
echo queue done
