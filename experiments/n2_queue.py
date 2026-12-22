"""Task n2: restart-safe job queue for experiments/n2_train.py (the cloud container can be rebooted at any time).

  nohup .venv/bin/python experiments/n2_queue.py QUEUE_FILE [max_threads=4] > logs/n2_queue_<x>.log 2>&1 &

QUEUE_FILE: one job per line,   NAME | THREADS | arguments of n2_train.py (without threads=, machine=)
            (# starts a comment). Jobs are started in file order whenever enough of the max_threads are free.
A job is finished when results/n2_<NAME>.json holds its final evaluation ("eval", or "dev" for pilot=1 runs); such
jobs are skipped. An unfinished job is started with resume=1, so it continues from its last saved state
(data/ckpt/n2_<NAME>.state.pt, written at every full evaluation and every 10 minutes). After a reboot: run the same
command again. Output of each job is APPENDED to logs/n2_<NAME>.log.
"""
import json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
qfile = sys.argv[1]
MAXT = 4
for a in sys.argv[2:]:
    if a.startswith("max_threads="):
        MAXT = int(a.split("=")[1])
MACHINE = "machine=cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware; {t} thread(s), other jobs on the other cores"


def finished(name):
    p = os.path.join(ROOT, "results", f"n2_{name}.json")
    if not os.path.exists(p):
        return False
    try:
        R = json.load(open(p))
    except Exception:
        return False
    return "eval" in R or "dev" in R


class Attached:
    """a job that is already running (started by an earlier queue process): polled through the process table, so
    that the queue can be stopped and started again with a changed job list without disturbing running jobs."""

    def __init__(self, name):
        self.name, self.returncode = name, None

    def alive(self):
        out = subprocess.run(["pgrep", "-f", f"n2_train.py {self.name} "], capture_output=True, text=True).stdout.split()
        return len(out) > 0

    def poll(self):
        return None if self.alive() else 0


jobs = []
for line in open(qfile):
    line = line.split("#")[0].strip()
    if not line:
        continue
    name, thr, args = [x.strip() for x in line.split("|", 2)]
    jobs.append((name, int(thr), args.split()))
running = [(j[0], j[1], Attached(j[0])) for j in jobs if Attached(j[0]).alive()]      # (name, threads, handle)
print(time.strftime("%H:%M:%S"), "attached to running jobs", [r[0] for r in running], flush=True)
pending = [j for j in jobs if not finished(j[0]) and j[0] not in [r[0] for r in running]]
print(time.strftime("%H:%M:%S"), "queue", qfile, "pending", [j[0] for j in pending], "skipped", [j[0] for j in jobs if finished(j[0])], flush=True)
while pending or running:
    for r in list(running):
        if r[2].poll() is not None:
            running.remove(r)
            print(time.strftime("%H:%M:%S"), "done" if finished(r[0]) else f"EXITED code {r[2].returncode} WITHOUT a final result", r[0], flush=True)
    used = sum(r[1] for r in running)
    while pending and used + pending[0][1] <= MAXT:
        name, thr, args = pending.pop(0)
        env = dict(os.environ, OMP_NUM_THREADS=str(thr), MKL_NUM_THREADS=str(thr), NUMBA_NUM_THREADS=str(thr))
        cmd = [os.path.join(ROOT, ".venv", "bin", "python"), os.path.join(ROOT, "experiments", "n2_train.py"), name] + args + \
              [f"threads={thr}", "resume=1", MACHINE.format(t=thr)]
        log = open(os.path.join(ROOT, "logs", f"n2_{name}.log"), "a")
        log.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} UTC start/resume: {' '.join(cmd[2:])}\n"); log.flush()
        running.append((name, thr, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)))
        used += thr
        print(time.strftime("%H:%M:%S"), "started", name, "threads", thr, flush=True)
    time.sleep(5)
print(time.strftime("%H:%M:%S"), "queue empty", flush=True)
