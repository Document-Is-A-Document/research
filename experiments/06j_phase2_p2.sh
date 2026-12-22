#!/bin/bash
# worker p2, phase 2 (four runs side by side, one thread each, jemalloc). Safe to run again after a container restart.
export JEM=1
JEM=0 bash experiments/06j_run_p2.sh D_T256_s0 1 m=64 T=256 bs=32 prior=1 c=0 feats=0 recent=0 seed=0
bash experiments/06j_run_p2.sh D_T256_cache16_s0 1 m=64 T=256 bs=32 prior=1 c=16 feats=1 recent=1 seed=0
bash experiments/06j_run_p2.sh A_ref_s1 1 m=64 T=128 prior=1 c=0 feats=0 recent=0 seed=1
bash experiments/06j_run_p2.sh F128_kn_cache16_m128_s0 1 m=128 T=128 prior=2 c=16 feats=1 recent=1 seed=0
