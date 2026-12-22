#!/bin/bash
# q9 (appendix to the memorisation comparison): greedy continuations (temperature 0: the most probable token at every
# step; for the two-level model the exact greedy token) of all six models for the 200 prompts, and the same
# reproduction measures as for the sampled continuations. Greedy decoding is the rule under which a model that has
# memorised a story recites it, so it bounds from above what sampling at temperature 1.0 or 0.7 can show.
#   bash experiments/q9_run_greedy.sh      (waits for running q9n jobs, then uses 4 single-thread processes)
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
while pgrep -f q9n_clean_eval > /dev/null; do sleep 10; done
date -u
$PY experiments/q9b_sample_tiny.py q9_esc64_prior_40M two_level_40M temps=0 || exit 1
$PY experiments/q9b_sample_tiny.py q9_full_d128L2_40M full_softmax_40M temps=0 || exit 1
for M in 1M 3M 8M 33M; do $PY experiments/q9c_sample_dense.py $M temps=0 & done
wait
$PY experiments/q9_merge_samples.py greedy || exit 1
rm -f results/q9_samples_two_level_40M.jsonl results/q9_samples_full_softmax_40M.jsonl results/q9_samples_ts1M.jsonl \
      results/q9_samples_ts3M.jsonl results/q9_samples_ts8M.jsonl results/q9_samples_ts33M.jsonl
$PY experiments/q9m_memorisation.py samples=results/q9_samples_greedy.jsonl out=results/q9_memorisation_greedy
date -u; echo "greedy done"
