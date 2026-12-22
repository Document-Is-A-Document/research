#!/bin/bash
# Q1 (worker q1): one decoding timing session on an otherwise idle machine. Pauses the training queues (SIGSTOP),
# runs experiments/q1c_decode.py with the given arguments, and resumes them, also if this script is interrupted.
#   nohup bash experiments/q1_timing.sh TAG "machine label" plain=... gated=... > logs/q1_decode_TAG.log 2>&1 &
trap 'pkill -CONT -f "q1a_train.py"; pkill -CONT -f "q1b_curves.py"; echo "queues resumed $(date -u +%H:%M:%S)"' EXIT
pkill -STOP -f "q1a_train.py"; pkill -STOP -f "q1b_curves.py"
echo "queues paused $(date -u +%H:%M:%S)"; sleep 3
.venv/bin/python experiments/q1c_decode.py "$@"
