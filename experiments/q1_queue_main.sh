#!/bin/bash
# Q1 (worker q1): main runs. TinyStories, d=128, m=64, prior=1, index = train[:2e8], 4e7 gradient tokens sampled from
# train[2e8:2.6e8], held-out slice 1.5e6 tokens. Restartable: finished runs are skipped, an interrupted run resumes from
# its last saved state (q1a_train.py), results are committed and pushed after each run.
# Two queues side by side with 2 threads each (measured on the second host: two 2-thread runs together give 1.2x the
# throughput of one 4-thread run):
#   nohup bash experiments/q1_queue_main.sh A >> logs/q1_queue_A.log 2>&1 &
#   nohup bash experiments/q1_queue_main.sh B >> logs/q1_queue_B.log 2>&1 &
export NUMBA_NUM_THREADS=2
M="machine=cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
C="d=128 tokens=4e7 threads=2"
G="exits=2 cemb=1 clev=1 cctx=0 wc=1.0"
P=.venv/bin/python
done_run () { [ -f results/q1_$1.json ] && grep -q '"eval_seconds"' results/q1_$1.json; }
run () { name=$1; shift
         while pgrep -f "q1a_train.py $name " > /dev/null; do sleep 5; done          # a run started by an earlier copy of this script
         if ! done_run $name; then echo "$(date -u +%H:%M:%S) start $name"; $P experiments/q1a_train.py $name $C "$@" "$M" >> logs/q1_$name.log 2>&1; echo "$(date -u +%H:%M:%S) end $name"; fi
         grep -q '"eval_clean"' results/q1_$name.json || $P experiments/q1g_rescore.py $name >> logs/q1_rescore.log 2>&1   # runs started before the contamination notice
         done_run $name && bash experiments/q1_commit.sh "Q1 run $name" results/q1_$name.json; }
# curves: every point on clean / strict / all evaluation stories (data contamination notice); a curve file written before the notice is redone
curve () { [ -f results/q1_curve_$1.json ] && grep -q '"headline_subset"' results/q1_curve_$1.json && return; done_run $1 || return; done_run $2 || return
           echo "$(date -u +%H:%M:%S) curve $1"
           $P experiments/q1b_curves.py $1 ref=$2 threads=2 thetas=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.01 > logs/q1_curve_$1.log 2>&1
           bash experiments/q1_commit.sh "Q1 curve $1 (clean / strict / all)" results/q1_curve_$1.json; }
# combined head at full positions for a trained two-exit model (no retraining), then its curve
comb () { done_run $1 || return; done_run $2 || return
          while pgrep -f "q1i_combine.py $1 " > /dev/null; do sleep 5; done        # started by an earlier copy of this script
          if ! done_run ${1}c; then echo "$(date -u +%H:%M:%S) combine $1"; $P experiments/q1i_combine.py $1 threads=2 > logs/q1_combine_$1.log 2>&1
            bash experiments/q1_commit.sh "Q1 combined head ${1}c" results/q1_${1}c.json; fi
          curve ${1}c $2; }
if [ "$1" = "A" ]; then
  run ref_L1  L=1 exits=1                              # plain two-level reference, 1 layer
  # 6M-token check of the trigger features (compare with results/q1_mini_c.json: same configuration without them)
  done_run mini_e3 || $P experiments/q1a_train.py mini_e3 d=128 L=1 tokens=6e6 n_held=5e5 dump=0 threads=2 $G cema=3 "$M" > logs/q1_mini_e3.log 2>&1
  run g_is    L=1 $G kv=static exit_layer=0            # option (iii) at 1 layer: static keys/values (table rows)
  curve g_is ref_L1
  run g_isS2E L=1 $G kv=static exit_layer=0 summ=2 cema=3   # static k/v + read-only cached summary + trigger features in the cheap exit
  curve g_isS2E ref_L1
  run g_isEM  L=1 $G kv=static exit_layer=0 cema=3 cmlp=128   # static k/v + trigger features + a small MLP (d -> 128 -> d) in the cheap exit
  curve g_isEM ref_L1
  run g_iiisEM L=2 $G kv=static exit_layer=0 cema=3 cmlp=128  # 2-layer static core + the strong cheap exit (trigger features + small MLP)
  curve g_iiisEM ref_L2
  comb g_iiisEM ref_L2
  run g_i     L=1 $G kv=std exit_layer=0               # option (i): 1-layer core, skipped positions compute k/v from the embedding
  curve g_i ref_L1
  # step 4 of the brief: a core 4x more expensive (d=256, 2 layers, 20M gradient tokens as w7's d=256 reference). Trigger features in
  # the core's input for both the two-exit model and its plain reference (they improved the 1-layer core by 0.03 bits/byte), MLP in the cheap exit
  run g256FEM d=256 tokens=2e7 L=2 $G kv=static exit_layer=0 fema=3 cmlp=256
  curve g256FEM ref256_L2F
  comb g256FEM ref256_L2F
  # harder text: WikiText-103 with the setup of 04g (index = first 80% of train, 20M gradient tokens from the rest)
  run wt_g_is   data=wt tokens=2e7 L=1 $G kv=static exit_layer=0
  curve wt_g_is wt_ref_L1
  run wt_g_isEM data=wt tokens=2e7 L=1 $G kv=static exit_layer=0 cema=3 cmlp=128
  curve wt_g_isEM wt_ref_L1
  run g_iiis  L=2 $G kv=static exit_layer=0            # option (iii) at 2 layers with the brief's cheap exit
  curve g_iiis ref_L2
else
  run ref_L0  L=0 exits=1                              # plain two-level reference, no core
  run g_isS   L=1 $G kv=static exit_layer=0 summ=1     # static k/v + cached summary of the last full state in the cheap exit
  # 6M-token check of a small MLP in the cheap exit on top of the trigger features (compare with results/q1_mini_e3.json)
  done_run mini_e3m || $P experiments/q1a_train.py mini_e3m d=128 L=1 tokens=6e6 n_held=5e5 dump=0 threads=2 $G cema=3 cmlp=128 "$M" > logs/q1_mini_e3m.log 2>&1
  run g_isE   L=1 $G kv=static exit_layer=0 cema=3     # static k/v + trigger features (exponential averages over the context)
  curve g_isE ref_L1
  curve g_isS ref_L1
  run g_L0EM  L=0 $G cema=3 cmlp=128                   # no core at all: "full" exit = plain zero-layer model, cheap exit = trigger features + small MLP
  run ref_L2  L=2 exits=1                              # plain two-level reference, 2 layers
  run ref_L1F L=1 exits=1 fema=3                       # plain 1-layer model with the trigger features in the core's input
  comb g_isEM ref_L1                                   # combined head at full positions: cheap + full head scores averaged
  comb g_isE ref_L1
  # trigger features in the core's input as well (one set of tables, read by both exits) + MLP in the cheap exit; reference = ref_L1F
  run g_isFEM L=1 $G kv=static exit_layer=0 fema=3 cmlp=128
  curve g_isFEM ref_L1F
  comb g_isFEM ref_L1F
  run ref256_L2F d=256 tokens=2e7 L=2 exits=1 fema=3   # plain reference for g256FEM (with the trigger features in the core's input)
  run wt_ref_L1 data=wt tokens=2e7 L=1 exits=1         # WikiText references
  run g_ii    L=2 $G kv=std exit_layer=1               # option (ii): 2 layers, skipped positions run layer 1 only (early exit after layer 1)
  curve g_ii ref_L2
  run ref_d64L1 d=64 L=1 exits=1                       # a smaller plain model: the other way to spend less (width instead of gating)
  run wt_ref_L0 data=wt tokens=2e7 L=0 exits=1
  run wt_ref_L2 data=wt tokens=2e7 L=2 exits=1         # (M17: 5.477 bits/token)
  curve wt_g_is wt_ref_L1
  curve wt_g_isEM wt_ref_L1
  # longer budget (80M gradient tokens from the same 60M-token slice): does the core pull away from the cheap exit with more training?
  run g_isEM_80M L=1 tokens=8e7 $G kv=static exit_layer=0 cema=3 cmlp=128
  curve g_isEM_80M ref_L1
fi
# sweep: curves whose reference run was not finished when their turn came (idempotent)
for pair in g_isEM:ref_L1 g_isE:ref_L1 g_isFEM:ref_L1F g_iiisEM:ref_L2 g256FEM:ref256_L2F; do comb ${pair%%:*} ${pair##*:}; done
for pair in g_isFEM:ref_L1F g_is:ref_L1 g_isE:ref_L1 g_isS:ref_L1 g_isS2E:ref_L1 g_isEM:ref_L1 g_i:ref_L1 g_iiisEM:ref_L2 g_iiis:ref_L2 g_ii:ref_L2 g256FEM:ref256_L2F wt_g_is:wt_ref_L1 wt_g_isEM:wt_ref_L1; do
  curve ${pair%%:*} ${pair##*:}
done
echo "$(date -u +%H:%M:%S) queue $1 done"; echo done > logs/q1_queue_$1.done
