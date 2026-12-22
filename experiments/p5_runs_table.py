"""Task p5: the list of training runs with their exact arguments and wall-clock (from results/p5_ts_*.json).
  python experiments/p5_runs_table.py
Wall-clock is elapsed time inside the training loop on a shared 4-core container (several jobs at once; the long runs
include the timing-session pauses during which the process was stopped), so tokens/s here is not a clean speed."""
import glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = dict(K=4, D=256, Lt=4, d=128, L=2, m=64, prior=1, tokens=4e7, seed=0, lr=3e-3, lr_trunk=0.0, bs=0, T=256, n_index=2e8, n_grad=6e7,
         threads=4, dense_loss=0, full_eval_at="", resume=0, eval_only=0, dev=4e5, inj_scale=1.0, gate=0, detach_in=0, aux=0.0,
         stop_after=0, grad_dedup=0, machine="unlabelled")
print("| Run | arguments that differ from the defaults (`python experiments/p5_trunk_train.py NAME ...`) | steps done | wall-clock in the loop | status |")
print("|---|---|---|---|---|")
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results", "p5_ts_*.json"))):
    q = json.load(open(f))
    A = q["args"]
    diff = " ".join(f"{k}={A[k]:g}" if isinstance(A[k], float) else f"{k}={A[k]}" for k in A
                    if k in D and A[k] != D[k] and k not in ("machine", "threads", "resume", "full_eval_at", "stop_after"))
    c = q.get("curve", [])
    last = c[-1] if c else {"step": -1, "seconds": 0}
    sec = q.get("train_seconds", last["seconds"])
    status = "finished" if "eval" in q else ("stopped on purpose after %d steps" % q["stopped_after_steps"] if "stopped_after_steps" in q
                                             else "aborted / unfinished")
    name = os.path.basename(f)[len("p5_ts_"):-5]          # the file name (aborted runs were renamed after the fact)
    rows.append((last["seconds"] if "eval" not in q else sec, f"| `{name}` | `{diff}` | {last['step'] + 1:,} of {q['steps']:,} | {sec / 60:.0f} min | {status} |"))
for _, r in rows:
    print(r)
