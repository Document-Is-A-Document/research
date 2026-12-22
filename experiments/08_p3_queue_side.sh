#!/bin/bash
# Worker p3: side jobs run while no training is running (4 threads, one job at a time).
P=.venv/bin/python
$P experiments/08g_p3_near_duplicates.py > logs/p3_near_dup.log 2>&1
$P experiments/08b_p3_kn.py 4e8 5 > logs/p3_kn5_4e8.log 2>&1
$P experiments/08b_p3_kn.py 1e7 5 > logs/p3_kn5_1e7.log 2>&1
for O in 4 5; do $P experiments/08b_p3_kn.py 2e8 $O start=2e8 > logs/p3_kn${O}_2e8_start2e8.log 2>&1; done
$P experiments/08b_p3_kn.py 5e7 4 start=408320100 > logs/p3_kn4_grad.log 2>&1
$P experiments/08b_p3_kn.py 5e7 4 > logs/p3_kn4_5e7.log 2>&1
for M in 1M 3M 8M 28M 33M; do $P experiments/08f_p3_dense_per_story.py $M threads=4 > logs/p3_dense_$M.log 2>&1; done
$P experiments/06d_tinystories_escape.py p3_N2e8 d=128 L=2 prior=1 seed=0 n_grad=5e7 grad_start=408320100 lean=1 threads=4 \
   "machine=cloud CPU child container, not target hardware" m=64 tokens=2e7 n_index=2e8 eval_only=1 > logs/06d_p3_N2e8_evalonly.log 2>&1
echo QUEUE_SIDE_DONE
