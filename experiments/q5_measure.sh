#!/bin/bash
# Task q5: measure one trained model on a quiet machine. Waits until results/exp06_ts_<NAME>.json has its final
# evaluation, pauses a running training job (SIGSTOP), runs everything below, resumes it.
#   bash experiments/q5_measure.sh NAME [NSEQ=200] [ROUNDS=11] [PRED=] [WARM=2000] [STRESS_SECONDS=150]
#   environment: Q5_RED_ROUNDS (7) rounds of the reduced sessions, Q5_ALL_NSEQ (100000 = all) and Q5_ALL_ROUNDS (5) of the
#   all-prompts session; a slow model (d=256) is run with fewer prompts and rounds, as 06e did for the slow dense models
# Prompt sets (DATA CONTAMINATION NOTICE, COMMON.md): clean = evaluation stories that are not in the train file (the
# headline: full configuration list, then a repeat and a pass over ALL distinct clean prompts with the reduced list);
# strict and memorised with the reduced list. Every run checks every output against the single-thread engine.
cd "$(dirname "$0")/.."
name=$1; nseq=${2:-200}; rounds=${3:-11}; pred=${4:-}; warm=${5:-2000}; stress=${6:-150}
rr=${Q5_RED_ROUNDS:-7}; an=${Q5_ALL_NSEQ:-100000}; ar=${Q5_ALL_ROUNDS:-5}
MACH="machine=cloud CPU child container (4 vCPU Xeon 2.8 GHz model 85, 1 MB L2/core, 33 MB L3, 15 GB, shared host), training job paused, nothing else running; not target hardware"
RED="spec:chain2:index:gt+s16,spec:chain3:index:gt+s16,spec:chain4:index:gt+s16,spec:mixed4:index:gt+s16,spec:chain2:index:lt+s16,spec:chain3:index:lt+s16,spec:chain4:index:lt+s16,spec:chain4:index:ltcold+s16,spec:chain4:index:ltfrozen+s16"
until .venv/bin/python -c "import json,sys; sys.exit(0 if 'eval' in json.load(open('results/exp06_ts_$name.json')) else 1)" 2>/dev/null; do sleep 30; done
sleep 45                                             # let a following training job start, so that it can be paused
PIDS=$(pgrep -f "q5_train_resumable.py")
[ -n "$PIDS" ] && kill -STOP $PIDS
sleep 2
extra=()
[ -n "$pred" ] && extra+=("pred=$pred")
run() { .venv/bin/python experiments/q5b_spec_timing.py $name "warm_prompts=$warm" "$@" "$MACH"; }
# 1. counts (one thread): hit rates by prompt set
.venv/bin/python experiments/q5a_hit_rates.py $name nseq=$nseq "warm_prompts=$warm" "${extra[@]}" "machine=cloud CPU child container (counts only: hardware-independent)" > logs/q5a_$name.log 2>&1
# 2. timings
run rounds=1 nseq=8 ref_rounds=0 tag=_warmup "only=$RED" > /dev/null 2>&1; rm -f results/q5_spec_timing_${name}_warmup.json
run rounds=$rounds nseq=$nseq ref_rounds=2 "${extra[@]}" > logs/q5b_${name}.log 2>&1
run rounds=$rr nseq=$nseq ref_rounds=0 set=strict "only=$RED" > logs/q5b_${name}_strict.log 2>&1
run rounds=$rr nseq=$nseq ref_rounds=0 set=memorised "only=$RED" > logs/q5b_${name}_memorised.log 2>&1
run rounds=$rr nseq=$nseq ref_rounds=0 tag=_repeat "only=$RED" > logs/q5b_${name}_repeat.log 2>&1
run rounds=$ar nseq=$an ref_rounds=0 tag=_allprompts "only=$RED" > logs/q5b_${name}_allprompts.log 2>&1
# 3. long exactness run (all distinct clean prompts, over and over)
if [ "$stress" -gt 0 ]; then
  .venv/bin/python experiments/q5g_exactness_stress.py $name "conf=spec:chain4:index:lt+s16,spec:chain4:self0:gt+s16,spec:chain3:index:gt+s16,spec:mixed4:index:lt+s16" seconds=$stress "warm_prompts=$warm" \
      "machine=cloud CPU child container (4 vCPU, shared host), training job paused; counts only" > logs/q5g_$name.log 2>&1
fi
# 4. counts: the stale-state probe (one thread) and the re-scoring on clean stories (3 threads)
.venv/bin/python experiments/q5e_stale_state_probe.py $name > logs/q5e_$name.log 2>&1
.venv/bin/python experiments/q5f_rescore_clean.py $name threads=3 > logs/q5f_$name.log 2>&1
[ -n "$PIDS" ] && kill -CONT $PIDS
echo "measured $name $(date -u)"
