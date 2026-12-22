#!/bin/bash
# worker p4: status + watchdog (relaunches the driver if a container restart killed it)
cd "$(dirname "$0")/.."
date -u
bash experiments/06_run_p4_launch.sh
grep -h "EVAL\|resumed" logs/06d_p4_full_*.log | tail -${1:-4} | cut -c1-330
tail -qn1 logs/06d_p4_full_*.log | cut -c1-160
ls results | grep -c "exp06h\|cpu_inference_p4"
