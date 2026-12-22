#!/bin/bash
# N6 phase 2 (worker n6): run n6e_paged_two_level.py configurations one after another with TH threads each.
#   bash experiments/n6_phase2_queue.sh TH "NAME key=val ..." "NAME key=val ..."
# A configuration whose results file already holds a test result is skipped.
TH=$1; shift
mkdir -p logs
for spec in "$@"; do
  set -- $spec; n=$1
  if [ -f results/n6e_$n.json ] && grep -q '"test"' results/n6e_$n.json; then echo "skip $n"; continue; fi
  OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH .venv/bin/python experiments/n6e_paged_two_level.py $spec threads=$TH > logs/n6e_$n.log 2>&1
  tail -1 logs/n6e_$n.log | cut -c1-300
done
