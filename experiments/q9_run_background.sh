#!/bin/bash
# q9: everything that runs while the blind grading is done (files only): automatic measures and the appendix
# samples, then the layout check of the published models on w7's evaluation set. Re-launchable. From the root:
#   nohup bash experiments/q9_run_background.sh > logs/q9_background.log 2>&1 &
[ -s results/q9_measures_truncated.json ] || bash experiments/q9_run_measures.sh > logs/q9_measures.log 2>&1
bash experiments/q9_run_layout_check.sh > logs/q9_layout_check.log 2>&1
echo "background work done"
