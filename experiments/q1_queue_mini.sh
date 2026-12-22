#!/bin/bash
# Q1 (worker q1): cheap-exit design mini-runs (6M gradient tokens each, d=128, 1 layer, two exits unless noted).
# Selection uses the held-out TRAIN slice only. Sequential, 3 threads (one core left for development).   bash experiments/q1_queue_mini.sh
M="machine=cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
C="d=128 L=1 tokens=6e6 n_held=5e5 dump=0 threads=3"
P=.venv/bin/python
# mini_plainL1 (exits=1, the plain 1-layer model at the same budget) was run first with threads=4:
# $P experiments/q1a_train.py mini_plainL1 d=128 L=1 tokens=6e6 n_held=5e5 dump=0 threads=4 exits=1 "$M"
$P experiments/q1a_train.py mini_a $C exits=2 cemb=0 clev=0 cctx=0 "$M"        > logs/q1_mini_a.log 2>&1
$P experiments/q1a_train.py mini_c $C exits=2 cemb=1 clev=1 cctx=0 "$M"        > logs/q1_mini_c.log 2>&1
$P experiments/q1a_train.py mini_d $C exits=2 cemb=1 clev=1 cctx=1 "$M"        > logs/q1_mini_d.log 2>&1
$P experiments/q1a_train.py mini_e $C exits=2 cemb=1 clev=1 cctx=2 "$M"        > logs/q1_mini_e.log 2>&1
$P experiments/q1a_train.py mini_f $C exits=2 cemb=1 clev=1 cctx=0 wc=0.3 "$M" > logs/q1_mini_f.log 2>&1
$P experiments/q1a_train.py mini_b $C exits=2 cemb=1 clev=0 cctx=0 "$M"        > logs/q1_mini_b.log 2>&1
echo done > logs/q1_queue_mini.done
