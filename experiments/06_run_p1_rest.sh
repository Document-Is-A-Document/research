#!/bin/bash
# Worker p1: after the 240M run (pid $1) ends: its timings, the dense reference timings, then runs (c) and (d).
while kill -0 $1 2>/dev/null; do sleep 10; done
echo "$(date -u) timing p1c_d128L2_240M"; bash experiments/06_run_p1_timing.sh p1c_d128L2_240M
echo "$(date -u) dense timing"; bash experiments/06_run_p1_dense.sh
echo "$(date -u) rest"
bash experiments/06_run_p1.sh p1c_d128L1_80M:128:1:8e7:1e7 p1c_d192L2_80M:192:2:8e7:1e7
