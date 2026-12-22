#!/bin/bash
# worker p4: the three full-softmax baselines, one after the other on 4 threads, each followed by its single-thread
# decoding timings on the then idle machine (06e reference engine; 06h reference + fast engine; each twice).
#   bash experiments/06_run_p4.sh "NAME d L tokens lr eval_every" ...
# Safe to re-run after a container restart: training resumes from the last evaluation point, finished stages are skipped.
M="cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
for cfg in "$@"; do set -- $cfg
  if [ "$1" = p4_esc64_prior ]; then    # the two-level model, w7's command (threads=4), so both sides are timed in THIS container
    grep -q '"train_seconds"' results/exp06_ts_$1.json 2>/dev/null || .venv/bin/python experiments/06d_tinystories_escape.py $1 d=128 L=2 m=64 prior=1 tokens=2e7 n_index=2e8 n_grad=6e7 threads=4 "machine=$M" > logs/06d_$1.log 2>&1
    sleep 20
    for sfx in _run1 ""; do
      [ -s results/exp06j_fast_engine_$1$sfx.json ] || .venv/bin/python experiments/06j_escape_fast_engine.py $1 "$M" $sfx > logs/06j_$1$sfx.log 2>&1
    done
    [ -s results/exp06_cpu_inference_$1.json ] || .venv/bin/python experiments/06e_tinystories_cpu_inference.py $1 "$M" > logs/06e_$1.log 2>&1
    continue
  fi
  if ! grep -q '"train_seconds"' results/exp06_ts_$1.json 2>/dev/null || ! grep -q '"eval_seconds"' results/exp06_ts_$1.json; then
    .venv/bin/python experiments/06d_tinystories_escape.py $1 d=$2 L=$3 full=1 tokens=$4 lr=$5 eval_every=$6 grad_all=1 holdout=5e5 resume=1 threads=4 "machine=$M" >> logs/06d_$1.log 2>&1
    sleep 20
  fi
  [ -s results/exp06_cpu_inference_$1_run1.json ] || { .venv/bin/python experiments/06e_tinystories_cpu_inference.py $1 "$M" > logs/06e_$1_run1.log 2>&1 && mv results/exp06_cpu_inference_$1.json results/exp06_cpu_inference_$1_run1.json; }
  [ -s results/exp06h_fast_engine_$1_run1.json ] || .venv/bin/python experiments/06h_dense_fast_engine.py $1 "$M" _run1 > logs/06h_$1_run1.log 2>&1
  [ -s results/exp06_cpu_inference_$1.json ] || .venv/bin/python experiments/06e_tinystories_cpu_inference.py $1 "$M" > logs/06e_$1.log 2>&1
  [ -s results/exp06h_fast_engine_$1.json ] || .venv/bin/python experiments/06h_dense_fast_engine.py $1 "$M" > logs/06h_$1.log 2>&1
done
