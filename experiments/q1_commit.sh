#!/bin/bash
# Q1 (worker q1): commit the given files and push to the worker branch (retries; used by the run queue after each run).
#   bash experiments/q1_commit.sh "message" file [file ...]
msg=$1; shift
for f in "$@"; do [ -e "$f" ] && git add "$f"; done
for i in 1 2 3 4 5; do
  git commit -q -m "$msg

Co-Authored-By: Claude <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_0173x55zY9bGTkuexbzwvRrw" && break
  git diff --cached --quiet && break        # nothing to commit
  sleep 3
done
for i in 1 2 3 4; do git push -q -u origin main-io9rgj-q1 && break; sleep $((2 ** i)); done
