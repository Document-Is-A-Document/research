"""Task x1, step 5, third development round: which draft-length rule is cheapest on THIS CPU, given the measured
cost of a verification pass by number of drafted positions (not linear: results/x1_loop_<model>.json,
"pass_cost_in_the_loop_by_drafted_positions", 1 thread)? Predicted speed-up = tokens / sum over passes of cost(drafted).
Development prompts only (store prompts), as in x1d_policy_dev.py; the cost curve is a property of the machine.

  python experiments/x1d3_policy_dev_cost.py        -> results/x1_policy_dev3.json
"""
import glob, itertools, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from suffix_store import SuffixStore  # noqa: E402
import edit_drafts as ed  # noqa: E402

L = json.load(open(os.path.join(ROOT, "results", "x1_loop_Qwen2.5-Coder-0.5B-Instruct.json")))
pts = {}
for w in ("canitedit", "hefix"):
    for b, v in L["workloads"][w]["pass_cost_in_the_loop_by_drafted_positions"].items():
        a = pts.setdefault(b, [0, 0.0, 0.0]); a[0] += v["passes"]; a[1] += v["passes"] * v["mean_drafted"]; a[2] += v["passes"] * v["mean_cost_in_one_token_passes"]
xs = [0.0] + [v[1] / v[0] for b, v in pts.items() if b != "0-0"]; ys = [1.0] + [v[2] / v[0] for b, v in pts.items() if b != "0-0"]
order = np.argsort(xs); xs = [xs[i] for i in order]; ys = [ys[i] for i in order]
cost = lambda d: float(np.interp(d, xs, ys))
print("cost curve (drafted positions -> one-token passes):", [(round(x, 1), round(y, 2)) for x, y in zip(xs, ys)], flush=True)

DEV = {"canitedit": 48, "wikifix": 32}
TAIL, MAX_N, MAX_NEW, SEP = 16, 16, 512, 151665 + 7
data = {}
for w, n in DEV.items():
    items = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "x1", "gen", "store", f"store_{w}_*.json"))):
        for r in json.load(open(f))["items"]:
            items[r["index"]] = r
    dev = [items[i] for i in sorted(items) if i < n]; rest = [items[i] for i in sorted(items) if i >= n]
    seq = []
    for d in rest:
        seq += d["prompt"][-TAIL:] + d["gen"] + [SEP]
    data[w] = (dev, SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=MAX_N))


class Counting(ed.EditDrafter):
    """records the draft length of every pass"""
    def propose(self, room=None):
        d = super().propose(room)
        self.__dict__.setdefault("lens", []).append(len(d))
        return d


def run(w, use_store, **kw):
    dev, store = data[w]
    T = P = 0; C = 0.0; D = 0
    for d in dev:
        dr = Counting(d["prompt"], store=store if use_store else None, **kw)
        p, dd, Ls = ed.replay(d["prompt"], d["gen"], dr, MAX_NEW)
        T += len(d["gen"]); P += p; D += dd; C += sum(cost(x) for x in dr.lens)
    return {"tokens_per_pass": T / P, "drafted_per_pass": D / P, "predicted_speedup": T / C}


R = {"cost_curve": {"drafted": xs, "one_token_passes": ys}, "rows": []}
F1 = dict(mode="sync", first="rep", w1=16, w2=256, n_glob=3)
grid = [("baseline longest", False, dict(mode="longest", k=k)) for k in (4, 8, 16, 32, 64)]
grid += [("baseline longest + store", True, dict(mode="longest", k=k)) for k in (16, 64)]
for k, kweak, fb, first in itertools.product((16, 32, 64, 128), (None, 1, 2, 4, 8), ("none", "rep", "ins"), (None, "rep")):
    grid.append(("sync", False, dict(F1, k=k, kweak=kweak, fallback=fb, first=first)))
for k, kweak, fb in itertools.product((32, 64, 128), (None, 1, 2, 4), ("none", "rep")):
    grid.append(("sync2 + store", True, dict(F1, k=k, kweak=kweak, fallback=fb, chain=8, store_min_n=2, fwd_bonus=16)))
for lab, us, kw in grid:
    r = {"label": lab, "use_store": us, "params": kw}
    for w in DEV:
        r[w] = run(w, us, **kw)
    r["score"] = float(np.exp(np.mean([np.log(r[w]["predicted_speedup"]) for w in DEV])))
    R["rows"].append(r)
R["rows"].sort(key=lambda r: -r["score"])
for r in R["rows"][:12] + [r for r in R["rows"] if r["label"].startswith("baseline")]:
    print(f"{r['label']:26s}", {k: v for k, v in r["params"].items() if k in ("k", "kweak", "fallback", "first")},
          {w: (round(r[w]["predicted_speedup"], 2), round(r[w]["tokens_per_pass"], 2), round(r[w]["drafted_per_pass"], 1)) for w in DEV}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "x1_policy_dev3.json"), "w"), indent=1)
