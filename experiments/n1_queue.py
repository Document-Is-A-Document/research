"""Run the n1 training jobs with a fixed number of processes at a time (worker n1; one thread each, total <= 4).

  nohup .venv/bin/python experiments/n1_queue.py JOBFILE [parallel=4] > logs/n1_queue.log 2>&1 &
JOBFILE: one job per line, "NAME key=value ..." = the arguments of experiments/n1_train.py (lines starting with #
are skipped). The file is re-read whenever a slot is free, so jobs can be appended while the queue runs. A job whose
results/n1_<NAME>.json already holds an "eval" entry is skipped; a job that died is restarted from its checkpoint
(n1_train.py resume=1) at most twice. The queue ends when every job in the file is done. While the file
logs/n1_queue.hold exists no new job is started (used to empty the machine for a timing session).
"""
import json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
jobfile = sys.argv[1]
PAR = 4
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    if k == "parallel":
        PAR = int(v)
PY = os.path.join(ROOT, ".venv", "bin", "python")
running, tries = {}, {}


def done(name):
    p = os.path.join(ROOT, "results", f"n1_{name}.json")
    try:
        return "eval" in json.load(open(p))
    except Exception:
        return False


def jobs():
    out = []
    for line in open(jobfile):
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split())
    return out


while True:
    for name in list(running):
        rc = running[name].poll()
        if rc is not None:
            print(time.strftime("%H:%M:%S"), "finished", name, "rc", rc, flush=True)
            del running[name]
    # n1_train.py processes started by hand count as running jobs too
    ps = subprocess.run(["pgrep", "-af", "experiments/n1_train.py"], capture_output=True, text=True).stdout.splitlines()
    outside = {l.split("n1_train.py", 1)[1].split()[0] for l in ps if "n1_train.py" in l} - set(running)
    todo = [j for j in jobs() if not done(j[0]) and j[0] not in running and j[0] not in outside and tries.get(j[0], 0) < 3]
    if not todo and not running:
        break
    hold = os.path.exists(os.path.join(ROOT, "logs", "n1_queue.hold"))    # touch this file to stop new jobs from starting
    while todo and len(running) + len(outside) < PAR and not hold:
        j = todo.pop(0)
        name = j[0]
        tries[name] = tries.get(name, 0) + 1
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        log = open(os.path.join(ROOT, "logs", f"n1_{name}.log"), "a")
        running[name] = subprocess.Popen([PY, os.path.join(ROOT, "experiments", "n1_train.py")] + j + ["threads=1"], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        print(time.strftime("%H:%M:%S"), "started", name, "try", tries[name], flush=True)
    time.sleep(20)
print(time.strftime("%H:%M:%S"), "queue empty", flush=True)
