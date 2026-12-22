#!/bin/bash
# q9: after the two tiny models are trained: sample them, merge all samples, write the blinded grading files and
# verify them against the samples (prints counts only). From the repository root:
#   bash experiments/q9_run_samples_tiny.sh
set -e
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
$PY experiments/q9b_sample_tiny.py q9_esc64_prior_40M two_level_40M
$PY experiments/q9b_sample_tiny.py q9_full_d128L2_40M full_softmax_40M
$PY experiments/q9_merge_samples.py
$PY experiments/q9f_blind.py
$PY experiments/q9f_blind.py verify
$PY experiments/q9k_sampler_check.py          # engine against PyTorch on the trained models (debugging prompts only)
