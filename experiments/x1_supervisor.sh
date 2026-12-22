#!/bin/bash
# keeps every core busy: once the store workers are gone, any free core gets a loop worker for all four workloads
cd /home/user/research
M="machine=cloud CPU child container (4 vCPU), 1 thread pinned to one core, the other 3 cores run other single-thread jobs of this experiment; not target hardware"
total=$(( 195 + 164 + 150 + 164 ))
while true; do
  ndone=$(ls data/x1/gen/test/ 2>/dev/null | grep -c "\.json$")
  [ "$ndone" -ge "$total" ] && break
  nclaim=$(ls data/x1/gen/test/claims 2>/dev/null | wc -l)
  nloop=$(pgrep -f "x1c_loop.py worker" | wc -l)
  if [ "$nclaim" -ge "$total" ] && [ "$nloop" -eq 0 ]; then
    for c in $(ls data/x1/gen/test/claims); do [ -f data/x1/gen/test/$c.json ] || { echo "$(date -u) reclaim $c"; rm data/x1/gen/test/claims/$c; }; done
    nclaim=$(ls data/x1/gen/test/claims | wc -l)
  fi
  if ! pgrep -f "x1b_generate.py worker" > /dev/null && [ "$nclaim" -lt "$total" ]; then
    for c in 0 1 2 3; do
      busy=0
      for p in $(pgrep -f "x1c_loop.py worker"); do
        m=$(taskset -p $p 2>/dev/null | awk '{print $NF}')
        [ "$m" = "$(printf '%x' $((1<<c)))" ] && busy=1
      done
      if [ $busy -eq 0 ]; then
        echo "$(date -u) start loop worker on core $c (done $ndone, claimed $nclaim)"
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup taskset -c $c .venv/bin/python experiments/x1c_loop.py worker models/Qwen2.5-Coder-0.5B-Instruct n_loop=50 threads=1 "$M" >> logs/x1c_loop_sup_$c.log 2>&1 &
        sleep 45
      fi
    done
  fi
  sleep 30
done
echo "$(date -u) all test jobs done"
