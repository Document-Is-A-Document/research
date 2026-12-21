"""EXP-03b: offline replay of lossless speculative decoding with free suffix-match drafts.

Input : results/exp03_gen_<model>.json.gz  (from 03a)
Method: for every test prompt the exact greedy output y is known. A speculative pass at position t
        proposes a draft d (<= k tokens) from a store, the model would verify all drafted positions in
        one pass, accept the longest prefix of d that equals y[t:], and contribute one more token of its
        own. So a pass with L accepted tokens emits min(L + 1, T - t) tokens. Counting passes this way is
        exact for greedy decoding and independent of hardware; wall-clock is NOT measured here.
Stores: context (prompt + generated so far, prompt-lookup), human (Dolly human answers to the store
        prompts), self (the model's own greedy answers to the store prompts), and combinations
        (longest match order wins; ties go to the first store listed).
Out   : results/exp03b_replay_<model>.json

  python experiments/03b_replay.py [model_name]
"""
import gzip, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from suffix_store import SuffixStore, ContextStore  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"
G = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
SEP = G["vocab"] + 7
TAIL, MAX_N = 16, 16
test, store = G["test"], G["store"]
print(name, "test prompts", len(test), "store prompts", len(store), flush=True)


def build(docs, field, max_n=MAX_N, min_n=1):
    seq = []
    for d in docs:
        seq += d["prompt"][-TAIL:] + d[field] + [SEP]
    return SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=max_n, min_n=min_n), len(seq)


def replay(items, statics, use_ctx, k, ctx_min_n=2):
    """returns per-item list of (T, passes, drafted positions, [L per pass])"""
    out = []
    for it in items:
        y, p = it["gen"], it["prompt"]
        T = len(y)
        full = list(p) + list(y)
        cs = None
        if use_ctx:
            cs = ContextStore(max_n=MAX_N, min_n=ctx_min_n); cs.extend(p)
        t, passes, drafted, Ls = 0, 0, 0, []
        while t < T:
            best, bn = [], 0
            if cs is not None:
                d, n = cs.draft(k)
                if n > bn and len(d):
                    best, bn = d, n
            ctx = full[max(0, len(p) + t - MAX_N):len(p) + t]
            for s in statics:
                d, n, _, _ = s.draft(ctx, k)
                if n > bn and len(d):
                    best, bn = d, n
            L = 0
            while L < len(best) and t + L < T and int(best[L]) == y[t + L]:
                L += 1
            adv = min(L + 1, T - t)
            if cs is not None:
                cs.extend(y[t:t + adv])
            t += adv; passes += 1; drafted += len(best); Ls.append(L)
        out.append((T, passes, drafted, Ls))
    return out


def summarise(rep, items=None):
    T = sum(r[0] for r in rep); P = sum(r[1] for r in rep); Dr = sum(r[2] for r in rep)
    Ls = np.concatenate([np.asarray(r[3]) for r in rep]) if rep else np.zeros(0)
    s = {"tokens": int(T), "passes": int(P), "mean_accepted_L": float(Ls.mean()), "speed_ratio_alpha0": T / P,
         "decision_fraction": P / T, "drafted_positions_per_pass": Dr / P,
         "frac_passes_L0": float((Ls == 0).mean()),
         "speed_ratio_alpha": {str(a): T / (P + a * Dr) for a in (0.02, 0.05, 0.1, 0.2)}}
    # per-prompt bootstrap CI of the speed ratio
    rng = np.random.default_rng(0)
    Ts = np.array([r[0] for r in rep]); Ps = np.array([r[1] for r in rep])
    bs = [Ts[i].sum() / Ps[i].sum() for i in (rng.integers(0, len(rep), len(rep)) for _ in range(500))]
    s["speed_ratio_alpha0_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    if items is not None:
        cats = {}
        for it, r in zip(items, rep):
            c = cats.setdefault(it["category"], [0, 0]); c[0] += r[0]; c[1] += r[1]
        s["by_category"] = {c: {"tokens": v[0], "speed_ratio_alpha0": v[0] / v[1]} for c, v in sorted(cats.items())}
    return s


R = {"model": name, "n_test": len(test), "n_store_prompts": len(store), "tail": TAIL, "max_n": MAX_N,
     "test_tokens": sum(len(t["gen"]) for t in test), "note": "token/pass counts only; no wall-clock; hardware-independent"}
t0 = time.time()
S_self, n_self = build(store, "gen")
S_hum, n_hum = build(store, "human")
R["store_tokens"] = {"self": n_self, "human": n_hum}
R["store_bytes"] = {"self": S_self.nbytes(), "human": S_hum.nbytes()}
print("stores built", n_self, n_hum, f"{time.time() - t0:.1f}s", flush=True)

# 1. source comparison at full store size, k sweep
R["sources"] = {}
configs = {"none": ([], False), "context": ([], True), "human": ([S_hum], False), "self": ([S_self], False),
           "self+context": ([S_self], True), "human+context": ([S_hum], True), "self+human+context": ([S_self, S_hum], True)}
for cname, (st, uc) in configs.items():
    R["sources"][cname] = {}
    for k in (4, 8, 16, 32, 64):
        if cname == "none" and k > 4:
            continue
        R["sources"][cname][str(k)] = summarise(replay(test, st, uc, k), test)
        print(cname, k, round(R["sources"][cname][str(k)]["speed_ratio_alpha0"], 3), flush=True)

# 2. minimum match order (precision of drafts vs coverage), self store, k=16
R["min_order"] = {}
for mn in (1, 2, 3, 4, 6, 8):
    s, _ = build(store, "gen", min_n=mn)
    R["min_order"][str(mn)] = summarise(replay(test, [s], False, 16))
    print("min_n", mn, round(R["min_order"][str(mn)]["speed_ratio_alpha0"], 3),
          round(R["min_order"][str(mn)]["speed_ratio_alpha"]["0.1"], 3), flush=True)

# 2b. draft-policy grid for self+context: tokens per pass and speed at several verification costs alpha
R["policy_grid"] = []
for mn in (1, 2, 3, 4, 6):
    s, _ = build(store, "gen", min_n=mn)
    for k in (2, 4, 8, 16, 32):
        sm = summarise(replay(test, [s], True, k, ctx_min_n=max(2, mn)))
        R["policy_grid"].append({"min_n": mn, "k": k, "speed_ratio_alpha0": sm["speed_ratio_alpha0"],
                                 "drafted_positions_per_pass": sm["drafted_positions_per_pass"], **sm["speed_ratio_alpha"]})
for a in ("0.02", "0.05", "0.1", "0.2"):
    b = max(R["policy_grid"], key=lambda r: r[a])
    R.setdefault("best_policy", {})[a] = {"min_n": b["min_n"], "k": b["k"], "speed": b[a]}
print("best policy", R["best_policy"], flush=True)

# 3. scaling with store size (random subsets of store prompts), k=16
R["scaling"] = {"self": [], "human": [], "self+context": []}
n_docs = len(store)
sizes = sorted({int(round(n_docs * f)) for f in (1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1)} - {0})
for nd in sizes:
    for seed in range(1 if nd == n_docs else 3):
        sub = [store[i] for i in np.random.default_rng(100 + seed).permutation(n_docs)[:nd]]
        for src, field, uc in (("self", "gen", False), ("human", "human", False), ("self+context", "gen", True)):
            s, ntok = build(sub, field)
            sm = summarise(replay(test, [s], uc, 16))
            R["scaling"][src].append({"docs": nd, "store_tokens": ntok, "seed": seed, "mean_accepted_L": sm["mean_accepted_L"],
                                      "speed_ratio_alpha0": sm["speed_ratio_alpha0"], "decision_fraction": sm["decision_fraction"]})
    print("scaling", nd, [round(x["speed_ratio_alpha0"], 3) for x in R["scaling"]["self"][-1:]], flush=True)
for src, pts in R["scaling"].items():
    x = np.log10([p["store_tokens"] for p in pts]);
    for key in ("mean_accepted_L", "speed_ratio_alpha0"):
        yv = np.array([p[key] for p in pts])
        a, b = np.polyfit(x, yv, 1)
        al, bl = np.polyfit(x, np.log10(np.maximum(yv, 1e-9)), 1)
        R.setdefault("scaling_fit", {}).setdefault(src, {})[key] = {
            "linear_per_decade": float(a), "linear_intercept": float(b),
            "power_law_exponent": float(al), "power_law_log10_intercept": float(bl)}

# 4. per-position confidence statistics (nodes D3/E1): could a token be emitted WITHOUT verification?
rows = []
for it in test:
    y, p = it["gen"], it["prompt"]; full = list(p) + list(y)
    for t in range(len(y)):
        d, n, cnt, agree = S_self.draft(full[max(0, len(p) + t - MAX_N):len(p) + t], 1)
        rows.append((n, cnt, agree, int(len(d) > 0 and int(d[0]) == y[t])))
A = np.array(rows, dtype=np.float64)
R["confidence"] = {"positions": len(A), "top1_precision_any_match": float(A[:, 3].mean()), "table": []}
for n0 in (1, 2, 3, 4, 6, 8, 12, 16):
    for c0 in (1, 2, 4, 8):
        for unanimous in (False, True):
            m = (A[:, 0] >= n0) & (A[:, 1] >= c0) & ((A[:, 2] == 1.0) | (not unanimous))
            if m.sum() == 0:
                continue
            R["confidence"]["table"].append({"min_order": n0, "min_count": c0, "unanimous": unanimous,
                                             "coverage": float(m.mean()), "precision": float(A[m, 3].mean()),
                                             "n": int(m.sum())})
R["seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", f"exp03b_replay_{name}.json"), "w"), indent=1)
print("done", round(R["seconds"]), "s")
