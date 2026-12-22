#!/bin/bash
# Run a list of n6c_working_set.py configurations, P at a time, one thread each (worker n6).
#   bash experiments/n6_run_grid.sh P "NAME key=val ..." "NAME key=val ..." ...
# Configurations whose results file exists are skipped.
P=$1; shift
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
printf '%s\n' "$@" | xargs -P "$P" -I{} bash -c 'set -- {}; n=$1; if [ ! -f results/n6c_$n.json ]; then .venv/bin/python experiments/n6c_working_set.py {} > logs/n6c_$n.log 2>&1; fi; tail -1 logs/n6c_$n.log'
