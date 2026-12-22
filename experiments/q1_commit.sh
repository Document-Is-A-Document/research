#!/bin/bash
# Q1 (worker q1): commit the given files (only those) and push to the worker branch (retries; used by the run queue
# after each run).     bash experiments/q1_commit.sh "message" file [file ...]
msg=$1; shift
files=()
for f in "$@"; do [ -e "$f" ] && files+=("$f"); done
[ ${#files[@]} -eq 0 ] && exit 0
for i in 1 2 3 4 5; do
  git add -- "${files[@]}" 2>/dev/null
  git diff --cached --quiet -- "${files[@]}" && break        # nothing to commit for these files
  git commit -q -m "$msg

Co-Authored-By: Claude <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_0173x55zY9bGTkuexbzwvRrw" -- "${files[@]}" && break
  sleep 3
done
for i in 1 2 3 4; do git push -q -u origin main-io9rgj-q1 && break; sleep $((2 ** i)); done
