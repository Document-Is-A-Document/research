#!/bin/bash
# Task q6: the fine-tuning runs (conditions d, e), one after another, 4 threads.  Finished runs are skipped.
#   bash experiments/q6_run_ft.sh lr  d1          learning-rate choice on the dev slice (N=1e6, G=1e6; 3 rates x 2 models)
#   bash experiments/q6_run_ft.sh d   d1 LR2 LRF  condition d: two-level (rate LR2) and full softmax (rate LRF)
#   bash experiments/q6_run_ft.sh lrs d1          the same choice for condition e: 6 scalars (3 rates) and all weights (3 rates)
#   bash experiments/q6_run_ft.sh e   d1 LRE LRS  condition e (write 80%, fine-tune on 20%, write the rest): all weights (rate LRE) / 6 scalars (rate LRS)
#   bash experiments/q6_run_ft.sh leaky d1 LR     control: write everything, then fine-tune on the same text (the M17 leak)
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
elif [ "$mode" = lrs ]; then
  for lr in 1e-2 3e-2 1e-1; do
    run ${dom}_dev_scalars_lr$lr dom=$dom N=1e6 G=1e5 model=two mem=added_split which=scalars lr=$lr dev=1
  done
  for lr in 3e-4 1e-3 3e-3; do
    run ${dom}_dev_e_lr$lr dom=$dom N=1e6 G=1e6 model=two mem=added_split lr=$lr dev=1
  done
elif [ "$mode" = e ]; then
  lr2=$3; lrs=$4
  for ng in "1e5 1e5" "1e6 1e6" "1e7 1e6"; do
    set -- $ng
    run ${dom}_e_two_N$1_G$2 dom=$dom N=$1 G=$2 model=two mem=added_split lr=$lr2
    run ${dom}_e_scalars_N$1_G1e5 dom=$dom N=$1 G=1e5 model=two mem=added_split lr=$lrs which=scalars
  done
elif [ "$mode" = leaky ]; then
  run ${dom}_leaky_two_N1e6_G1e6 dom=$dom N=1e6 G=1e6 model=two mem=added_leaky lr=$3
fi
