#!/bin/bash
# Q1 (worker q1): main runs. TinyStories, d=128, m=64, prior=1, index = train[:2e8], 4e7 gradient tokens sampled from
# train[2e8:2.6e8], held-out slice 1.5e6 tokens. Sequential, 4 threads. Restartable: finished runs are skipped, an
# interrupted run resumes from its last saved state (q1a_train.py), results are committed and pushed after each run.
#   nohup bash experiments/q1_queue_main.sh > logs/q1_queue_main.log 2>&1 &
M="machine=cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
C="d=128 tokens=4e7 threads=4"
G="exits=2 cemb=1 clev=1 cctx=0 wc=1.0"
P=.venv/bin/python
done_run () { [ -f results/q1_$1.json ] && grep -q '"eval_seconds"' results/q1_$1.json; }
run () { name=$1; shift; done_run $name && return; echo "$(date -u +%H:%M:%S) start $name"; $P experiments/q1a_train.py $name $C "$@" "$M" >> logs/q1_$name.log 2>&1
         echo "$(date -u +%H:%M:%S) end $name"; done_run $name && bash experiments/q1_commit.sh "Q1 run $name" results/q1_$name.json; }
curve () { [ -f results/q1_curve_$1.json ] && return; done_run $1 || return; $P experiments/q1b_curves.py $1 ref=$2 > logs/q1_curve_$1.log 2>&1
           bash experiments/q1_commit.sh "Q1 curve $1" results/q1_curve_$1.json; }
run ref_L1  L=1 exits=1                              # plain two-level references
run g_i     L=1 $G kv=std exit_layer=0               # option (i): 1-layer core, skipped positions compute k/v from the embedding
curve g_i ref_L1
run ref_L0  L=0 exits=1
run g_is    L=1 $G kv=static exit_layer=0            # option (iii) at 1 layer: static keys/values (table rows)
curve g_is ref_L1
run ref_L2  L=2 exits=1
run g_iiis  L=2 $G kv=static exit_layer=0            # option (iii) at 2 layers: static keys/values in both layers
curve g_iiis ref_L2
run g_ii    L=2 $G kv=std exit_layer=1               # option (ii): 2 layers, skipped positions run layer 1 only (early exit after layer 1)
curve g_ii ref_L2
run g_isS   L=1 $G kv=static exit_layer=0 summ=1     # + cached summary of the last full state in the cheap exit
curve g_isS ref_L1
echo "$(date -u +%H:%M:%S) queue done"; echo done > logs/q1_queue_main.done
