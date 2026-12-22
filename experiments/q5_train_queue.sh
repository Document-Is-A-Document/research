#!/bin/bash
# Task q5: the training runs, one after the other, 4 threads each (cloud CPU child container, not target hardware).
# Safe to start again at any time: it waits for a training run that is still going, skips finished runs and
# continues an interrupted one from its state file.
#   nohup bash experiments/q5_train_queue.sh > logs/train_queue.log 2>&1 &
cd "$(dirname "$0")/.."
MACH="machine=cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
run() {
  name=$1; shift
  while pgrep -f "q5_train_resumable.py" > /dev/null; do sleep 20; done
  if .venv/bin/python -c "import json,sys; sys.exit(0 if 'eval' in json.load(open('results/exp06_ts_$name.json')) else 1)" 2>/dev/null; then
    echo "$name: finished, skipped"; return
  fi
  .venv/bin/python experiments/q5_train_resumable.py $name "$@" m=64 prior=1 n_index=2e8 n_grad=6e7 threads=4 "$MACH" >> logs/train_$name.log 2>&1
}
# the first attempt at L=1 (06d itself) was cut at step ~3250 by a container restart; the weights of step 2999 survived
run q5_d128L1_40M d=128 L=1 tokens=4e7 resume_from_weights=3000
run q5_d128L2_40M d=128 L=2 tokens=4e7
run q5_d256L2_20M d=256 L=2 tokens=2e7      # the budget of w7's esc64_prior_d256
run q5_d128L0_20M d=128 L=0 tokens=2e7      # zero-layer predictor (a 4e6-token run, q5_L0_quick, already showed no gain over the index order)
echo queue done
