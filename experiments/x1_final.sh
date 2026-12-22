#!/bin/bash
# final phase of task x1; started once, waits for the test queue to finish
cd /home/user/research
PY=.venv/bin/python
MODEL=models/Qwen2.5-Coder-0.5B-Instruct
NAME=Qwen2.5-Coder-0.5B-Instruct
M1="machine=cloud CPU child container (4 vCPU), 1 thread pinned to one core, the other 3 cores run other single-thread jobs of this experiment; not target hardware"
while ! grep -q "all test jobs done" logs/x1_supervisor.log; do sleep 20; done
echo "$(date -u) stage 1: extra pass"
for i in 0 1 2 3; do OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup taskset -c $i $PY experiments/x1c_loop.py extra $MODEL n_loop=50 threads=1 "$M1" > logs/x1c_extra_$i.log 2>&1 & done
wait
echo "$(date -u) stage 2: merge + loop summary"
$PY experiments/x1b_generate.py merge "machine=cloud CPU child container, not target hardware" > logs/x1_merge.log 2>&1
$PY experiments/x1c_loop.py summary > logs/x1_loop_summary.log 2>&1
echo "$(date -u) stage 3: replays (4 in parallel), quality, first report"
for w in canitedit hefix wikifix hesynth; do
  OMP_NUM_THREADS=1 nohup $PY experiments/03b_replay.py ${NAME}_x1-$w dedup_prompts=1 hist=1 cluster=1 ks=4,8,16,32,64,128,256 policies=results/x1_arms_all.json > logs/x1_03b_$w.log 2>&1 &
done
wait
$PY experiments/x1g_quality.py sample=0 > logs/x1g_quality.log 2>&1
$PY experiments/x1d_policy_dev.py > logs/x1d_dev_final.log 2>&1
$PY experiments/x1f_report.py > logs/x1f_report.log 2>&1
echo "$(date -u) stage 3 done"
echo "$(date -u) stage 4: quiet timing (alpha, 03c at 4 threads and 1 thread)"
sleep 20
$PY experiments/x1e_alpha.py $MODEL "machine=cloud CPU child container (4 vCPU), quiet machine, not target hardware" rounds=15 > logs/x1e_alpha.log 2>&1
Q4="cloud CPU child container (4 vCPU), 4 threads, quiet machine, not target hardware"
Q1="cloud CPU child container (4 vCPU), 1 thread, quiet machine, not target hardware"
OMP_NUM_THREADS=4 $PY experiments/03c_speculative_loop.py $MODEL 16 16 "$Q4" ref=results/exp03_gen_${NAME}_x1-canitedit.json.gz out=results/exp03c_loop_${NAME}_x1-canitedit_4threads.json arms=results/x1_arms_quiet.json threads=4 greedy_again=1 alpha_ctx=512 > logs/x1_03c_canitedit_4t.log 2>&1
echo "$(date -u) 03c canitedit 4 threads done"
OMP_NUM_THREADS=1 $PY experiments/03c_speculative_loop.py $MODEL 20 16 "$Q1" ref=results/exp03_gen_${NAME}_x1-hefix.json.gz out=results/exp03c_loop_${NAME}_x1-hefix_1thread.json arms=results/x1_arms_quiet.json threads=1 greedy_again=1 alpha_ctx=512 > logs/x1_03c_hefix_1t.log 2>&1
echo "$(date -u) 03c hefix 1 thread done"
OMP_NUM_THREADS=4 $PY experiments/03c_speculative_loop.py $MODEL 20 16 "$Q4" ref=results/exp03_gen_${NAME}_x1-wikifix.json.gz out=results/exp03c_loop_${NAME}_x1-wikifix_4threads.json arms=results/x1_arms_quiet.json threads=4 greedy_again=1 alpha_ctx=512 > logs/x1_03c_wikifix_4t.log 2>&1
echo "$(date -u) 03c wikifix 4 threads done"
OMP_NUM_THREADS=4 $PY experiments/03c_speculative_loop.py $MODEL 30 16 "$Q4" ref=results/exp03_gen_${NAME}_x1-hefix.json.gz out=results/exp03c_loop_${NAME}_x1-hefix_4threads.json arms=results/x1_arms_quiet.json threads=4 greedy_again=1 alpha_ctx=512 > logs/x1_03c_hefix_4t.log 2>&1
echo "$(date -u) 03c hefix 4 threads done"
OMP_NUM_THREADS=4 $PY experiments/03c_speculative_loop.py $MODEL 12 16 "$Q4" ref=results/exp03_gen_${NAME}_x1-hesynth.json.gz out=results/exp03c_loop_${NAME}_x1-hesynth_4threads.json arms=results/x1_arms_quiet.json threads=4 greedy_again=1 alpha_ctx=512 > logs/x1_03c_hesynth_4t.log 2>&1
echo "$(date -u) 03c hesynth 4 threads done"
$PY experiments/x1f_report.py > logs/x1f_report.log 2>&1
echo "$(date -u) FINAL PHASE DONE"
