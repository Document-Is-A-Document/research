"""Worker b1: evaluate a checkpoint of a b1 run on the development slice and the clean evaluation set (all / strict):
the final checkpoint or a snapshot, with the float tables (the PyTorch model) or exactly as the compiled engine
computes it (sum of the exported integer table rows; lookup_lm.deploy).

  python experiments/b1_eval_ckpt.py NAME [bits=8] [snap=20000000] [threads=1]
       bits = 8 / 16: integer tables; bits = 0: float32 tables through the deployed path; bits = -1: the plain PyTorch
       forward (hard assignment, tables = prototype x weight in float32). Dense models: use bits=-1.
       snap: evaluate data/ckpt/b1_NAME_tok<snap>.pt (a snapshot written during training) instead of the final checkpoint.
In : results/b1_NAME.json (the run's arguments), the checkpoint
Out: results/b1_NAME[_at<snap/1e6>M]_eval[_dep<bits>].json
This re-runs experiments/b1_train.py with eval_only=1 and the arguments of the original run.
"""
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1]
kw = dict(kv.split("=", 1) for kv in sys.argv[2:])
bits, threads, snap = int(kw.get("bits", "8")), kw.get("threads", "1"), kw.get("snap", "")
a = json.load(open(os.path.join(ROOT, "results", f"b1_{name}.json")))["args"]
keep = ("d", "L", "m", "prior", "T", "n_index", "n_grad", "lut", "C", "Ch", "Catt", "K", "est", "qbits", "dev_at", "dev_n", "seed")
cmd = [sys.executable, os.path.join(ROOT, "experiments", "b1_train.py"), name] + [f"{k}={a[k]}" for k in keep if k in a and a[k] != ""]
out = name + (f"_at{int(float(snap)) // 1000000}M" if snap else "") + "_eval" + (f"_dep{bits}" if bits >= 0 else "")
cmd += ["eval_only=1", f"deploy={bits}", f"threads={threads}", f"machine={a.get('machine', 'unlabelled')}", f"out={out}"]
if snap:
    cmd.append(f"init=data/ckpt/b1_{name}_tok{int(float(snap))}.pt")
print(" ".join(cmd), flush=True)
sys.exit(subprocess.call(cmd))
