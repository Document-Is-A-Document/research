#!/bin/bash
# Worker p3, phase B: two-level model runs, one at a time, 4 threads. Args: list of "NAME:extra args" items.
# Fixed for every run: d=128 L=2 prior=1 seed=0, gradient slice = last 5e7 tokens of the train stream (408320100..458320100).
P=.venv/bin/python
for item in "$@"; do
  name=${item%%:*}; extra=${item#*:}
  [ -s results/exp06_ts_$name.json ] && grep -q '"eval"' results/exp06_ts_$name.json && continue
  $P experiments/06d_tinystories_escape.py $name d=128 L=2 prior=1 seed=0 n_grad=5e7 grad_start=408320100 lean=1 threads=4 \
     "machine=cloud CPU child container, not target hardware" $extra > logs/06d_$name.log 2>&1
  git add results/exp06_ts_$name.json && git commit -qm "p3: run $name" && git push -q origin main-io9rgj-p3
done
echo QUEUE_B_DONE
