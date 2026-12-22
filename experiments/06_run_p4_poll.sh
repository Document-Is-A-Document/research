#!/bin/bash
# worker p4: status + watchdog (relaunches the driver if a container restart killed it)
cd "$(dirname "$0")/.."
date -u
bash experiments/06_run_p4_launch.sh
grep -h "EVAL\|resumed" logs/06d_p4_full_*.log | tail -${1:-4} | cut -c1-330
tail -qn1 logs/06d_p4_full_*.log | cut -c1-160
ls results | grep -c "exp06h\|cpu_inference_p4"
# commit + push whatever results changed (the parent reads the branch)
.venv/bin/python experiments/06k_p4_table.py > /dev/null 2>&1
git add results experiments 2>/dev/null
git diff --cached --quiet || { git commit -qm "p4: results checkpoint $(date -u +%H:%M)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_0173x55z6RmjjUAWow99QJCc"; git push -q origin main-io9rgj-p4 2>&1 | tail -1; }
true
