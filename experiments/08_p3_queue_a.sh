#!/bin/bash
# Worker p3, phase A: index builds (one at a time) and count-only baselines. Run from the repository root.
P=.venv/bin/python
$P experiments/08a_p3_index_build.py 4e8 > logs/p3_idx_o4_4e8.log 2>&1
$P experiments/08a_p3_index_build.py 2e8 order=5 > logs/p3_idx_o5_2e8.log 2>&1
$P experiments/08a_p3_index_build.py 4e8 order=5 > logs/p3_idx_o5_4e8.log 2>&1
$P experiments/08a_p3_index_build.py 2e8 threads=1 tag=_1thread > logs/p3_idx_o4_2e8_1t.log 2>&1
$P experiments/08a_p3_index_build.py 4e8 threads=1 tag=_1thread > logs/p3_idx_o4_4e8_1t.log 2>&1
$P experiments/08a_p3_index_build.py 2e8 builder=lean_kn > logs/p3_idx_kn_2e8.log 2>&1
$P experiments/08a_p3_index_build.py 458320100 tag=_whole_stream_memory_only > logs/p3_idx_o4_all.log 2>&1
rm -f data/idx/ts_bpe8k_succ4lean_458320100.npz     # never used for a model: it would contain the gradient slice
for N in 1e7 3e7 1e8 2e8 4e8; do for O in 4 5; do
  $P experiments/08b_p3_kn.py $N $O > logs/p3_kn${O}_$N.log 2>&1
done; done
echo QUEUE_A_DONE
