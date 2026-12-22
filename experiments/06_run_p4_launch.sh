cd /home/user/research
pgrep -f 06_run_p4.sh >/dev/null && { echo already running; exit; }
nohup bash experiments/06_run_p4.sh "p4_full_d128L8 128 8 2.2e8 3e-3 1e7" "p4_full_d128L2 128 2 6.5e7 3e-3 5e6" "p4_esc64_prior 2e7" "p4_full_d64L8 64 8 4e7 3e-3 5e6" "p4_esc64_prior_40M 4e7" >> logs/06_run_p4.log 2>&1 &
echo launched
