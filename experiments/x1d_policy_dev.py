"""Task x1, step 5 (development): choose the parameters of the copy-pointer draft policy on DEVELOPMENT prompts only.

Development set = the first DEV store prompts of the canitedit workload (EditPackFT commits) and of the wikifix
workload (WikiText validation paragraphs) with the model's batched greedy answers; none of them is a test prompt.
The own-answer store used here is built from the OTHER store prompts of the same workload. Nothing in this script
reads a test prompt or a test output, so the policy that goes to the test replay is not tuned on the test set.

  python experiments/x1d_policy_dev.py [k=64]
Out: results/x1_policy_dev.json  (token and pass counts; hardware-independent)
"""
import glob, itertools, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from suffix_store import SuffixStore  # noqa: E402
import edit_drafts as ed  # noqa: E402

OPT = dict(k=64)
OPT.update({a.split("=")[0]: int(a.split("=")[1]) for a in sys.argv[1:]})
DEV = {"canitedit": 48, "wikifix": 32}
TAIL, MAX_N, MAX_NEW = 16, 16, 512
items = {w: {} for w in DEV}
for f in sorted(glob.glob(os.path.join(ROOT, "data", "x1", "gen", "store", "*.json"))):
    J = json.load(open(f))
    if J["workload"] in items:
        for r in J["items"]:
            items[J["workload"]][r["index"]] = r
SEP = 151665 + 7
data = {}
for w, n in DEV.items():
    dev = [items[w][i] for i in sorted(items[w]) if i < n]
    rest = [items[w][i] for i in sorted(items[w]) if i >= n]
    seq = []
    for d in rest:
        seq += d["prompt"][-TAIL:] + d["gen"] + [SEP]
    store = SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=MAX_N) if rest else None
    data[w] = (dev, store, len(rest), len(seq))
    print(w, "dev prompts", len(dev), "dev tokens", sum(len(d["gen"]) for d in dev), "store prompts", len(rest), "store tokens", len(seq), flush=True)


def run(w, use_store, **kw):
    dev, store, _, _ = data[w]
    T = P = D = 0; L0 = 0; kinds = {}
    for d in dev:
        dr = ed.EditDrafter(d["prompt"], store=store if use_store else None, **kw)
        p, dd, Ls = ed.replay(d["prompt"], d["gen"], dr, MAX_NEW)
        T += len(d["gen"]); P += p; D += dd; L0 += sum(1 for x in Ls if x == 0)
        for kk, v in dr.kinds.items():
            a = kinds.setdefault(kk, [0, 0, 0]); a[0] += v[0]; a[1] += v[1]; a[2] += v[2]
    return {"tokens": T, "passes": P, "tokens_per_pass": T / P, "drafted_per_pass": D / P, "frac_passes_L0": L0 / P,
            "speed_alpha": {str(a): T / (P + a * D) for a in (0.02, 0.05, 0.1, 0.2)}, "kinds": kinds}


K = OPT["k"]
R = {"k": K, "dev": {w: {"prompts": len(data[w][0]), "tokens": sum(len(d["gen"]) for d in data[w][0]),
                         "store_prompts": data[w][2], "store_tokens": data[w][3]} for w in DEV}, "rows": []}


def row(label, use_store=False, **kw):
    r = {"label": label, "use_store": use_store, "params": kw}
    for w in DEV:
        r[w] = run(w, use_store, **kw)
    R["rows"].append(r)
    print(f"{label:58s}" + "".join(f" | {w}: {r[w]['tokens_per_pass']:6.2f} t/p, {r[w]['drafted_per_pass']:5.1f} dr/p, L0 {r[w]['frac_passes_L0']:.2f}, a.1 {r[w]['speed_alpha']['0.1']:.2f}" for w in DEV), flush=True)


for k in sorted({4, 16, K}):
    row(f"baseline longest k={k}", mode="longest", k=k)
row(f"baseline longest k={K} + store", True, mode="longest", k=K)
base = dict(mode="sync", k=K)
row("sync default (n_glob=3,w1=8,w2=64,ins,glob2)", **base)
row("sync first=rep", **base, first="rep")
row("sync fallback=none", **base, fallback="none")
row("sync glob2=False", **base, glob2=False)
row("sync first=rep fallback=none", **base, fallback="none", first="rep")
for w1 in (0, 2, 4, 16, 32):
    row(f"sync w1={w1}", **base, w1=w1)
for w2 in (8, 16, 256, 100000):
    row(f"sync w2={w2}", **base, w2=w2)
for ng in (2, 4, 6, 8):
    row(f"sync n_glob={ng}", **base, n_glob=ng)
for ex in (4, 16, 64):
    row(f"sync expire={ex}", **base, expire=ex)
json.dump(R, open(os.path.join(ROOT, "results", "x1_policy_dev.json"), "w"), indent=1)

# second stage: combinations around the best single changes, adaptive length, store
best = max(R["rows"][4:], key=lambda r: sum(r[w]["tokens_per_pass"] for w in DEV))
print("best single:", best["label"], flush=True)
grid = []
for first, fb, w1, w2, ng in itertools.product((None, "rep"), ("ins", "none"), (4, 8, 16), (64, 256), (3, 4)):
    kw = dict(mode="sync", k=K, first=first, fallback=fb, w1=w1, w2=w2, n_glob=ng)
    r = {"params": kw}
    for w in DEV:
        r[w] = run(w, False, **kw)
    grid.append(r)
grid.sort(key=lambda r: -sum(np.log(r[w]["tokens_per_pass"]) for w in DEV))
R["grid_top"] = grid[:8]; R["grid_n"] = len(grid)
for r in grid[:8]:
    print({k: v for k, v in r["params"].items() if k not in ("mode", "k")}, [round(r[w]["tokens_per_pass"], 2) for w in DEV], flush=True)
bp = dict(grid[0]["params"])
R["chosen_for_tokens_per_pass"] = bp
for kweak in (None, 2, 4, 8, 16):
    row(f"chosen, kweak={kweak}", **bp, kweak=kweak)
for smn in (1, 2, 3, 4):
    row(f"chosen + store (store_min_n={smn})", True, **bp, store_min_n=smn)
# third stage: the cheapest policy under a cost model (a pass over 1 + d positions costs 1 + alpha * d one-token passes)
cost = []
for k, kweak, first, fb, use_store in itertools.product((8, 16, 32, 64), (None, 2, 4, 8), (None, "rep"), ("ins", "none"), (False, True)):
    kw = dict(bp, k=k, kweak=kweak, first=first, fallback=fb)
    r = {"params": kw, "use_store": use_store}
    for w in DEV:
        r[w] = run(w, use_store, **kw)
    cost.append(r)
for k, use_store in itertools.product((2, 4, 8, 16, 32, 64), (False, True)):
    r = {"params": dict(mode="longest", k=k), "use_store": use_store}
    for w in DEV:
        r[w] = run(w, use_store, mode="longest", k=k)
    cost.append(r)
R["cost_grid"] = cost
R["best_by_alpha"] = {}
for a in ("0.02", "0.05", "0.1", "0.2"):
    for fam in ("sync", "longest"):
        b = max((r for r in cost if r["params"]["mode"] == fam), key=lambda r: sum(np.log(r[w]["speed_alpha"][a]) for w in DEV))
        R["best_by_alpha"][f"{a}/{fam}"] = {"params": b["params"], "use_store": b["use_store"],
                                            **{w: {"speed": b[w]["speed_alpha"][a], "tokens_per_pass": b[w]["tokens_per_pass"], "drafted_per_pass": b[w]["drafted_per_pass"]} for w in DEV}}
        print("alpha", a, fam, {k: v for k, v in b["params"].items() if k in ("k", "kweak", "first", "fallback")}, "store" if b["use_store"] else "",
              {w: (round(b[w]["speed_alpha"][a], 2), round(b[w]["tokens_per_pass"], 2)) for w in DEV}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "x1_policy_dev.json"), "w"), indent=1)
