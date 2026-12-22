#!/bin/bash
# worker p2, phase 1 (four runs side by side, one thread each). Safe to run again after a container restart: runs resume.
bash experiments/06j_run_p2.sh A_ref_s0 1 m=64 T=128 prior=1 c=0 feats=0 recent=0 seed=0
bash experiments/06j_run_p2.sh B_kn_s0 1 m=64 T=128 prior=2 c=0 feats=0 recent=0 seed=0
bash experiments/06j_run_p2.sh C_cache16_s0 1 m=64 T=128 prior=1 c=16 feats=1 recent=1 seed=0
bash experiments/06j_run_p2.sh E_m128_s0 1 m=128 T=128 prior=1 c=0 feats=0 recent=0 seed=0
