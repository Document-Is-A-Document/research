#!/bin/bash
# Task q5: measure one trained model on a quiet machine. Waits until results/exp06_ts_<NAME>.json has its final
# evaluation, pauses a running training job (SIGSTOP), runs the hit-rate script and the timing harness, resumes it.
#   bash experiments/q5_measure.sh NAME [NSEQ=200] [ROUNDS=9] [TAG=] [PRED=] [ONLY=]
cd "$(dirname "$0")/.."
name=$1; nseq=${2:-200}; rounds=${3:-9}; tag=${4:-}; pred=${5:-}; only=${6:-}
MACH="machine=cloud CPU child container (4 vCPU Xeon 2.8 GHz model 85, 1 MB L2/core, 33 MB L3, 15 GB, shared host), training job paused, nothing else running; not target hardware"
until .venv/bin/python -c "import json,sys; sys.exit(0 if 'eval' in json.load(open('results/exp06_ts_$name.json')) else 1)" 2>/dev/null; do sleep 30; done
sleep 45                                             # let a following training job start, so that it can be paused
PIDS=$(pgrep -f "q5_train_resumable.py")
[ -n "$PIDS" ] && kill -STOP $PIDS
sleep 2
extra=()
[ -n "$pred" ] && extra+=("pred=$pred")
[ -n "$only" ] && extra+=("only=$only")
if [ -z "$tag" ]; then
  .venv/bin/python experiments/q5a_hit_rates.py $name nseq=200 "${extra[@]:0:1}" "machine=cloud CPU child container (counts only: hardware-independent)" > logs/q5a_$name.log 2>&1
fi
.venv/bin/python experiments/q5b_spec_timing.py $name rounds=1 nseq=8 ref_rounds=0 tag=_warm "${extra[@]}" "machine=warm-up" > /dev/null 2>&1
rm -f results/q5_spec_timing_${name}_warm.json
.venv/bin/python experiments/q5b_spec_timing.py $name rounds=$rounds nseq=$nseq ref_rounds=2 "tag=$tag" "${extra[@]}" "$MACH" > logs/q5b_${name}${tag}.log 2>&1
[ -n "$PIDS" ] && kill -CONT $PIDS
echo "measured $name $tag $(date -u)"
