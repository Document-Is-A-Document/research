"""Worker b1: evaluate a finished lookup-core run exactly as the compiled engine computes it (sum of the exported
integer table rows; lookup_lm.deploy) on the development slice and the clean evaluation set (all / strict).

  python experiments/b1_eval_deployed.py NAME [bits=8] [threads=1]
In : results/b1_NAME.json (the run's arguments), data/ckpt/b1_NAME.pt     Out: results/b1_NAME_eval_dep<bits>.json
This re-runs experiments/b1_train.py with eval_only=1 deploy=<bits> and the arguments of the original run.
"""
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1]
kw = dict(kv.split("=", 1) for kv in sys.argv[2:])
bits, threads = kw.get("bits", "8"), kw.get("threads", "1")
a = json.load(open(os.path.join(ROOT, "results", f"b1_{name}.json")))["args"]
keep = ("d", "L", "m", "prior", "T", "n_index", "n_grad", "lut", "C", "Ch", "Catt", "K", "est", "qbits", "dev_at", "dev_n", "seed")
cmd = [sys.executable, os.path.join(ROOT, "experiments", "b1_train.py"), name] + [f"{k}={a[k]}" for k in keep if k in a and a[k] != ""]
cmd += ["eval_only=1", f"deploy={bits}", f"threads={threads}", f"machine={a.get('machine', 'unlabelled')}"]
print(" ".join(cmd), flush=True)
sys.exit(subprocess.call(cmd))
