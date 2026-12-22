#!/bin/bash
# Worker p3: count-only baselines again with per-story sums (1 thread each, beside a training run).
P=.venv/bin/python
for N in 3e7 1e8 2e8 4e8 1e7; do for O in 4 5; do
  $P experiments/08b_p3_kn.py $N $O threads=1 > logs/p3_kn${O}_$N.log 2>&1
done; done
for O in 4 5; do $P experiments/08b_p3_kn.py 2e8 $O threads=1 start=2e8 > logs/p3_kn${O}_2e8_start2e8.log 2>&1; done
$P experiments/08b_p3_kn.py 5e7 4 threads=1 start=408320100 > logs/p3_kn4_grad.log 2>&1
$P experiments/08b_p3_kn.py 5e7 4 threads=1 > logs/p3_kn4_5e7.log 2>&1
echo QUEUE_KN_DONE
