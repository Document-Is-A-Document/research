#!/bin/bash
# worker p4: dense full-softmax baselines and the two-level reference, one after the other on 4 threads; after each
# training: re-score all its checkpoints on the clean / strict evaluation stories (06l), then single-thread decoding
# timings on the then idle machine (06h or 06j twice = run + repeat, prompts from non-duplicated stories; 06e once).
#   bash experiments/06_run_p4.sh "NAME d L tokens lr eval_every" ... "p4_esc64_priorSUFFIX tokens" ...
# Safe to re-run after a container restart: training resumes from the last evaluation point, finished stages are skipped.
M="cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
for cfg in "$@"; do set -- $cfg
  case $1 in
  p4_esc*)   # the two-level model, w7's command (threads=4), so both sides are scored and timed in THIS container
    grep -q '"train_seconds"' results/exp06_ts_$1.json 2>/dev/null || .venv/bin/python experiments/06d_tinystories_escape.py $1 d=128 L=2 m=64 prior=1 tokens=$2 n_index=2e8 n_grad=6e7 threads=4 "machine=$M" > logs/06d_$1.log 2>&1
    K=j ;;
  *)
    if ! grep -q '"train_seconds"' results/exp06_ts_$1.json 2>/dev/null; then
      .venv/bin/python experiments/06d_tinystories_escape.py $1 d=$2 L=$3 full=1 tokens=$4 lr=$5 eval_every=$6 grad_all=1 holdout=5e5 resume=1 threads=4 "machine=$M" >> logs/06d_$1.log 2>&1
    fi
    K=h ;;
  esac
  grep -q '"final": true' results/exp06l_clean_$1.json 2>/dev/null || .venv/bin/python experiments/06l_p4_rescore_clean.py $1 4 > logs/06l_$1.log 2>&1
  sleep 20
  for sfx in _run1 ""; do
    [ -s results/exp06${K}_fast_engine_$1$sfx.json ] || .venv/bin/python experiments/06${K}_$( [ $K = h ] && echo dense || echo escape )_fast_engine.py $1 "$M" $sfx > logs/06${K}_$1$sfx.log 2>&1
  done
  [ -s results/exp06_cpu_inference_$1.json ] || .venv/bin/python experiments/06e_tinystories_cpu_inference.py $1 "$M" > logs/06e_$1.log 2>&1
done
