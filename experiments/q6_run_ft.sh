#!/bin/bash
# Task q6: the fine-tuning runs (conditions d, e), one after another, 4 threads.  Finished runs are skipped.
#   bash experiments/q6_run_ft.sh lr  d1          learning-rate choice on the dev slice (N=1e6, G=1e6; 3 rates x 2 models)
#   bash experiments/q6_run_ft.sh d   d1 LR2 LRF  condition d: two-level (rate LR2) and full softmax (rate LRF)
#   bash experiments/q6_run_ft.sh e   d1 LR2      condition e (write 80%, fine-tune on 20%, write the rest), all weights / scalars only
PY=.venv/bin/python
run() {  # name, args...
  n=$1; shift
  [ -s results/q6_ft_$n.json ] && { echo "skip $n"; return; }
  $PY experiments/q6_finetune.py $n "$@" > logs/q6_ft_$n.log 2>&1 || echo "FAILED $n"
  tail -1 logs/q6_ft_$n.log
}
mode=$1; dom=$2
if [ "$mode" = lr ]; then
  for lr in 3e-4 1e-3 3e-3; do
    run ${dom}_dev_two_lr$lr dom=$dom N=1e6 G=1e6 model=two mem=base lr=$lr dev=1
    run ${dom}_dev_full_lr$lr dom=$dom N=1e6 G=1e6 model=full mem=base lr=$lr dev=1
  done
elif [ "$mode" = d ]; then
  lr2=$3; lrf=$4
  for ng in "1e5 1e5" "1e5 1e6" "1e6 1e6" "1e6 4e6" "1e7 1e7"; do
    set -- $ng
    run ${dom}_d_two_N$1_G$2 dom=$dom N=$1 G=$2 model=two mem=base lr=$lr2
    run ${dom}_d_full_N$1_G$2 dom=$dom N=$1 G=$2 model=full mem=base lr=$lrf
  done
elif [ "$mode" = e ]; then
  lr2=$3
  for ng in "1e5 1e5" "1e6 1e6" "1e7 1e6"; do
    set -- $ng
    run ${dom}_e_two_N$1_G$2 dom=$dom N=$1 G=$2 model=two mem=added_split lr=$lr2
    run ${dom}_e_scalars_N$1_G$2 dom=$dom N=$1 G=$2 model=two mem=added_split lr=$lr2 which=scalars
  done
fi
