#!/bin/bash
# q9: automatic measures (step 3) and the appendix on truncated samplers. Runs while the blind grading is done; it
# writes files only (the grader does not look at them before the grades are saved). From the repository root:
#   nohup bash experiments/q9_run_measures.sh > logs/q9_measures.log 2>&1 &
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
F='deprecated\|forward_call\|Fetching\|Loading weights\|LOAD REPORT\|^Key\|^---\|UNEXPECTED\|^$\|Notes:\|can be ignored\|Warning'
# 1. plausibility under the two strongest published models (two processes, one thread each)
$PY experiments/q9d_score.py 28M 2>&1 | grep -v "$F" &
$PY experiments/q9d_score.py 33M 2>&1 | grep -v "$F" &
# 2. appendix samples: head-only sampling of the two-level model, top-64 sampling of the 1M and 3M models
$PY experiments/q9b_sample_tiny.py q9_esc64_prior_40M two_level_40M_headonly head_only=1 2>&1 | grep -v "$F"
$PY experiments/q9c_sample_dense.py 1M top_k=64 2>&1 | grep -v "$F" &
$PY experiments/q9c_sample_dense.py 3M top_k=64 2>&1 | grep -v "$F" &
wait
cat results/q9_samples_two_level_40M_headonly.jsonl results/q9_samples_ts1M_top64.jsonl results/q9_samples_ts3M_top64.jsonl > results/q9_samples_truncated.jsonl
rm results/q9_samples_two_level_40M_headonly.jsonl results/q9_samples_ts1M_top64.jsonl results/q9_samples_ts3M_top64.jsonl
$PY experiments/q9d_score.py 28M samples=results/q9_samples_truncated.jsonl out=results/q9_scores_truncated_28M.jsonl 2>&1 | grep -v "$F" &
$PY experiments/q9d_score.py 33M samples=results/q9_samples_truncated.jsonl out=results/q9_scores_truncated_33M.jsonl 2>&1 | grep -v "$F" &
# 3. measures of the main samples (one index-sized array at a time), then of the appendix samples
$PY experiments/q9e_measures.py 2>&1 | grep -v "$F"
wait
$PY experiments/q9e_measures.py samples=results/q9_samples_truncated.jsonl "scores=results/q9_scores_truncated_{}.jsonl" out=results/q9_measures_truncated 2>&1 | grep -v "$F"
echo "measures done"
