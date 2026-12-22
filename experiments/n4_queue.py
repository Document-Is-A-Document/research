"""Tiny job queue for the n4 runs (unattended cloud container): keeps at most SLOTS commands running.

  nohup python experiments/n4_queue.py logs/n4q > logs/n4q/queue.log 2>&1 &
State lives in the directory given: jobs.txt (one job per line: NAME|shell command; lines may be appended while
the queue runs; '#' comments), slots (an integer, re-read at every poll, default 4), NAME.log / NAME.done /
NAME.failed, and a file named stop that ends the queue once the running jobs have finished.
"""
import os, subprocess, sys, time

D = sys.argv[1]
os.makedirs(D, exist_ok=True)
running = {}
while True:
    slots = 4
    try:
        slots = int(open(os.path.join(D, "slots")).read().strip())
    except Exception:
        pass
    for name, pr in list(running.items()):
        rc = pr.poll()
        if rc is not None:
            open(os.path.join(D, name + (".done" if rc == 0 else ".failed")), "w").write(f"{rc} {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}\n")
            print(time.strftime("%H:%M:%S", time.gmtime()), "finished", name, "rc", rc, flush=True)
            del running[name]
    jobs = []
    if os.path.exists(os.path.join(D, "jobs.txt")):
        for ln in open(os.path.join(D, "jobs.txt")):
            ln = ln.strip()
            if ln and not ln.startswith("#") and "|" in ln:
                jobs.append(ln.split("|", 1))
    for name, cmd in jobs:
        if len(running) >= slots:
            break
        if name in running or os.path.exists(os.path.join(D, name + ".done")) or os.path.exists(os.path.join(D, name + ".failed")):
            continue
        running[name] = subprocess.Popen(cmd, shell=True, stdout=open(os.path.join(D, name + ".log"), "w"), stderr=subprocess.STDOUT)
        print(time.strftime("%H:%M:%S", time.gmtime()), "started", name, flush=True)
    if os.path.exists(os.path.join(D, "stop")) and not running:
        break
    time.sleep(15)
