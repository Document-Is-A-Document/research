"""Task x1, step 5, second development round: draft chaining (store -> context), home anchor, equal-length
replacement hypothesis, priority of context matches over store matches (ctx_bonus, fwd_bonus). Same development prompts and same rule as experiments/x1d_policy_dev.py (store prompts only,
no test prompt is read). Out: results/x1_policy_dev2.json
"""
import glob, itertools, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from suffix_store import SuffixStore  # noqa: E402
import edit_drafts as ed  # noqa: E402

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
    data[w] = (dev, SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=MAX_N), len(rest), len(seq))
    print(w, "dev prompts", len(dev), "tokens", sum(len(d["gen"]) for d in dev), "store prompts", len(rest), "store tokens", len(seq), flush=True)


def run(w, use_store, **kw):
    dev, store, _, _ = data[w]
    T = P = D = L0 = 0
    for d in dev:
        if kw.get("mode") == "oracle":
            p, dd, Ls = ed.oracle_copy_replay(d["prompt"], d["gen"], kw["k"], MAX_NEW)
        else:
            p, dd, Ls = ed.replay(d["prompt"], d["gen"], ed.EditDrafter(d["prompt"], store=store if use_store else None, **kw), MAX_NEW)
        T += len(d["gen"]); P += p; D += dd; L0 += sum(1 for x in Ls if x == 0)
    return {"tokens": T, "passes": P, "tokens_per_pass": T / P, "drafted_per_pass": D / P, "frac_passes_L0": L0 / P,
            "speed_alpha": {str(a): T / (P + a * D) for a in (0.02, 0.05, 0.1, 0.2)}}


R = {"dev": {w: {"prompts": len(data[w][0]), "store_prompts": data[w][2], "store_tokens": data[w][3]} for w in DEV}, "rows": []}


def row(label, use_store=False, **kw):
    r = {"label": label, "use_store": use_store, "params": kw}
    for w in DEV:
        r[w] = run(w, use_store, **kw)
    R["rows"].append(r)
    print(f"{label:64s}" + "".join(f" | {w}: {r[w]['tokens_per_pass']:6.2f} t/p, {r[w]['drafted_per_pass']:5.1f} dr/p, L0 {r[w]['frac_passes_L0']:.2f}, a.05 {r[w]['speed_alpha']['0.05']:.2f}, a.1 {r[w]['speed_alpha']['0.1']:.2f}" for w in DEV), flush=True)
    return r


F = dict(mode="sync", first="rep", fallback="ins", w1=16, w2=256, n_glob=3)          # the frozen round-1 policy
for k in (16, 64):
    row(f"oracle copy bound k={k} (not a policy)", mode="oracle", k=k)
    row(f"baseline longest k={k}", mode="longest", k=k)
    row(f"baseline longest k={k} + store", True, mode="longest", k=k)
    row(f"round 1 (frozen) k={k}", **F, k=k)
    row(f"round 1 (frozen) k={k} + store", True, **F, k=k)
    row(f"  + chain=8 k={k} + store", True, **F, k=k, chain=8)
    row(f"  + home=8 k={k}", **F, k=k, home=8)
    row(f"  + fallback=rep k={k}", **{**F, "fallback": "rep"}, k=k)
    row(f"  + home=8, fallback=rep k={k}", **{**F, "fallback": "rep"}, k=k, home=8)
    row(f"  + chain=8, home=8, fallback=rep k={k} + store", True, **{**F, "fallback": "rep"}, k=k, chain=8, home=8)
grid = []
for chain, fb, smn, cb, fwb in itertools.product((0, 8), ("ins", "rep"), (1, 2, 3), (0, 1, 2, 4, 16), (0, 2, 4, 16)):
    kw = dict(F, k=64, chain=chain, fallback=fb, store_min_n=smn, ctx_bonus=cb, fwd_bonus=fwb)
    r = {"params": kw}
    for w in DEV:
        r[w] = run(w, True, **kw)
    grid.append(r)
grid.sort(key=lambda r: -sum(np.log(r[w]["tokens_per_pass"]) for w in DEV))
R["grid_top"] = grid[:6]; R["grid_n"] = len(grid)
for r in grid[:6]:
    print({k: v for k, v in r["params"].items() if k in ("chain", "fallback", "store_min_n", "ctx_bonus", "fwd_bonus")}, [round(r[w]["tokens_per_pass"], 2) for w in DEV], flush=True)
best = dict(grid[0]["params"]); R["chosen_for_tokens_per_pass"] = best
cost = []
for k, kweak, fb in itertools.product((16, 32, 64), (None, 2, 4, 8), ("ins", "rep", "none")):
    kw = dict(best, k=k, kweak=kweak, fallback=fb)
    r = {"params": kw}
    for w in DEV:
        r[w] = run(w, True, **kw)
    cost.append(r)
R["cost_grid"] = cost; R["best_by_alpha"] = {}
for a in ("0.02", "0.05", "0.1", "0.2"):
    b = max(cost, key=lambda r: sum(np.log(r[w]["speed_alpha"][a]) for w in DEV))
    R["best_by_alpha"][a] = {"params": b["params"], **{w: {"speed": b[w]["speed_alpha"][a], "tokens_per_pass": b[w]["tokens_per_pass"], "drafted_per_pass": b[w]["drafted_per_pass"]} for w in DEV}}
    print("alpha", a, {k: v for k, v in b["params"].items() if k in ("k", "kweak", "fallback")}, {w: (round(b[w]["speed_alpha"][a], 2), round(b[w]["tokens_per_pass"], 2)) for w in DEV}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "x1_policy_dev2.json"), "w"), indent=1)
