#!/bin/bash
# Task p5: pause every running training job (SIGSTOP), run one timing session on the then idle machine, resume them.
#   nohup bash experiments/p5_timing_session.sh TAG NAME [NAME ...] > logs/p5_session_TAG.log 2>&1 &
PIDS=$(pgrep -f p5_trunk_train.py | tr '\n' ' ')
trap '[ -n "$PIDS" ] && kill -CONT $PIDS 2>/dev/null; echo "training resumed: $PIDS"' EXIT
[ -n "$PIDS" ] && kill -STOP $PIDS
sleep 3
echo "paused: $PIDS; load: $(cat /proc/loadavg)"
bash experiments/p5_run_timing.sh "$@"
