#!/bin/bash
# Task q6: the fine-tuning runs (conditions d, e), one after another.  Finished runs are skipped.  Threads: $Q6_THREADS (default 4).
#   bash experiments/q6_run_ft2.sh lr  d1          learning-rate choice on the dev slice (N=1e6, G=1e6; 3 rates x 2 models),
#                                                  one more rate upward while the highest one wins
#   bash experiments/q6_run_ft2.sh lrs d1          the same choice for condition e: 6 scalars and all weights
#   bash experiments/q6_run_ft2.sh d   d1 [short]  condition d with the chosen rates: two-level and full softmax; "short" = one budget per size
#   bash experiments/q6_run_ft2.sh e   d1          condition e (write 80%, fine-tune on 20%, write the rest): all weights / 6 scalars
#   bash experiments/q6_run_ft2.sh leaky d1        control: write everything, then fine-tune on the same text (the M17 leak)
PY=.venv/bin/python
T=${Q6_THREADS:-4}
pick() { $PY experiments/q6_pick_lr.py "$@"; }
run() {  # name, args...
  n=$1; shift
  [ -s results/q6_ft_$n.json ] && { echo "skip $n"; return; }
  $PY experiments/q6_finetune.py $n "$@" threads=$T > logs/q6_ft_$n.log 2>&1 || echo "FAILED $n"
  tail -1 logs/q6_ft_$n.log
}
mode=$1; dom=$2; opt=$3
if [ "$mode" = lr ]; then
  for m in two full; do
    for lr in 3e-4 1e-3 3e-3; do run ${dom}_dev_${m}_lr$lr dom=$dom N=1e6 G=1e6 model=$m mem=base lr=$lr dev=1; done
    [ "$(pick $dom $m)" = 3e-3 ] && run ${dom}_dev_${m}_lr1e-2 dom=$dom N=1e6 G=1e6 model=$m mem=base lr=1e-2 dev=1
    [ "$(pick $dom $m)" = 1e-2 ] && run ${dom}_dev_${m}_lr3e-2 dom=$dom N=1e6 G=1e6 model=$m mem=base lr=3e-2 dev=1
  done
elif [ "$mode" = lrs ]; then
  for lr in 1e-2 3e-2 1e-1; do run ${dom}_dev_scalars_lr$lr dom=$dom N=1e6 G=1e5 model=two mem=added_split which=scalars lr=$lr dev=1; done
  [ "$(pick $dom scalars)" = 1e-1 ] && run ${dom}_dev_scalars_lr3e-1 dom=$dom N=1e6 G=1e5 model=two mem=added_split which=scalars lr=3e-1 dev=1
  for lr in 3e-4 1e-3 3e-3; do run ${dom}_dev_e_lr$lr dom=$dom N=1e6 G=1e6 model=two mem=added_split lr=$lr dev=1; done
  [ "$(pick $dom e)" = 3e-3 ] && run ${dom}_dev_e_lr1e-2 dom=$dom N=1e6 G=1e6 model=two mem=added_split lr=1e-2 dev=1
  [ "$(pick $dom e)" = 3e-4 ] && run ${dom}_dev_e_lr1e-4 dom=$dom N=1e6 G=1e6 model=two mem=added_split lr=1e-4 dev=1
elif [ "$mode" = d ]; then
  lr2=$(pick $dom two); lrf=$(pick $dom full)
  echo "rates: two-level $lr2, full softmax $lrf"
  if [ "$opt" = short ]; then list="1e5:1e5 1e6:1e6 1e7:1e7"; else list="1e5:1e5 1e5:1e6 1e6:1e6 1e6:4e6 1e7:1e7"; fi
  for ng in $list; do
    N=${ng%%:*}; G=${ng##*:}
    run ${dom}_d_two_N${N}_G$G dom=$dom N=$N G=$G model=two mem=base lr=$lr2
    run ${dom}_d_full_N${N}_G$G dom=$dom N=$N G=$G model=full mem=base lr=$lrf
  done
elif [ "$mode" = e ]; then
  lre=$(pick $dom e); lrs=$(pick $dom scalars)
  echo "rates: all weights $lre, scalars $lrs"
  for ng in 1e5:1e5 1e6:1e6 1e7:1e6; do
    N=${ng%%:*}; G=${ng##*:}
    run ${dom}_e_two_N${N}_G$G dom=$dom N=$N G=$G model=two mem=added_split lr=$lre
    run ${dom}_e_scalars_N${N}_G1e5 dom=$dom N=$N G=1e5 model=two mem=added_split lr=$lrs which=scalars
  done
elif [ "$mode" = leaky ]; then
  run ${dom}_leaky_two_N1e6_G1e6 dom=$dom N=1e6 G=1e6 model=two mem=added_leaky lr=$(pick $dom e)
fi
true
