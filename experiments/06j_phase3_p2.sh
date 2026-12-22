#!/bin/bash
# worker p2, phase 3 (one thread each, jemalloc). Safe to run again after a container restart: runs resume.
export JEM=1
bash experiments/06j_run_p2.sh F256_kn_cache16_m128_s0 1 m=128 T=256 bs=32 prior=2 c=16 feats=1 recent=1 seed=0
bash experiments/06j_run_p2.sh F128_kn_cache16_m128_s1 1 m=128 T=128 prior=2 c=16 feats=1 recent=1 seed=1
bash experiments/06j_run_p2.sh X128_kn_cache32_m256_s0 1 m=256 T=128 prior=2 c=32 feats=1 recent=1 seed=0
JEM=1 bash experiments/06j_run_p2.sh F256_kn_cache16_m128_s1 1 m=128 T=256 bs=32 prior=2 c=16 feats=1 recent=1 seed=1   # started when D_T256_s0 had finished
