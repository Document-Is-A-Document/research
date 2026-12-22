"""EXP-03d: side-by-side summary of EXP-03 for two models, plus a check that the real loop (03c) made
exactly the number of passes the offline replay (03b logic) predicts on the same prompts.

Reads only existing result files; no model is run, nothing is timed here.
  python experiments/03d_compare_models.py [model_a] [model_b]
Out: results/exp03d_compare_<model_b>_vs_<model_a>.json
"""
import gzip, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from suffix_store import SuffixStore, ContextStore  # noqa: E402

A = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"
B = sys.argv[2] if len(sys.argv) > 2 else "SmolLM2-360M-Instruct"
TAIL, MAX_N = 16, 16
res = lambda f: os.path.join(ROOT, "results", f)


def replay_passes(G, n_test, k, use_store, use_ctx=True):
    """same counting rule as 03b_replay.replay; returns (tokens, passes) on the first n_test test prompts"""
    SEP = G["vocab"] + 7
    seq = []
    for d in G["store"]:
        seq += d["prompt"][-TAIL:] + d["gen"] + [SEP]
    S = SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=MAX_N)
    T_all = P_all = 0
    for it in G["test"][:n_test]:
        y, p = it["gen"], it["prompt"]; T = len(y); full = list(p) + list(y)
        cs = ContextStore(max_n=MAX_N, min_n=2); cs.extend(p)
        t = 0
        while t < T:
            best, bn = [], 0
            if use_ctx:
                d, n = cs.draft(k)
                if n > bn and len(d):
                    best, bn = d, n
            if use_store:
                d, n, _, _ = S.draft(full[max(0, len(p) + t - MAX_N):len(p) + t], k)
                if n > bn and len(d):
                    best, bn = d, n
            L = 0
            while L < len(best) and t + L < T and int(best[L]) == y[t + L]:
                L += 1
            adv = min(L + 1, T - t)
            cs.extend(y[t:t + adv]); t += adv; P_all += 1
        T_all += T
    return T_all, P_all


def nearest(points, target):
    """scaling points whose store size is closest (in log) to target, averaged over seeds"""
    docs = min({p["docs"] for p in points}, key=lambda d: abs(np.log(np.mean([p["store_tokens"] for p in points if p["docs"] == d]) / target)))
    sel = [p for p in points if p["docs"] == docs]
    return {"docs": docs, "seeds": len(sel), "store_tokens_mean": float(np.mean([p["store_tokens"] for p in sel])),
            "speed_ratio_alpha0_mean": float(np.mean([p["speed_ratio_alpha0"] for p in sel])),
            "mean_accepted_L_mean": float(np.mean([p["mean_accepted_L"] for p in sel]))}


out = {"note": "derived from existing result files only; token/pass counts are hardware-independent, timings are those of the 03c files",
       "models": {}}
for m in (A, B):
    R = json.load(open(res(f"exp03b_replay_{m}.json")))
    G = json.load(gzip.open(res(f"exp03_gen_{m}.json.gz"), "rt"))
    M = {"n_test": R["n_test"], "test_tokens": R["test_tokens"], "n_store_prompts": R["n_store_prompts"],
         "store_tokens": R["store_tokens"], "gen_machine": G.get("machine"),
         "test_tok_per_s_batch1": G.get("test_tok_per_s_batch1"), "gen_threads": G.get("threads")}
    M["k16"] = {c: {x: R["sources"][c]["16"][x] for x in ("speed_ratio_alpha0", "mean_accepted_L", "decision_fraction", "frac_passes_L0")}
                for c in ("context", "human", "self", "self+context", "human+context", "self+human+context")}
    M["self+context_k16_ci95"] = R["sources"]["self+context"]["16"]["speed_ratio_alpha0_ci95"]
    M["self+context_k16_by_category"] = {c: v["speed_ratio_alpha0"] for c, v in R["sources"]["self+context"]["16"]["by_category"].items()}
    M["scaling_fit"] = R["scaling_fit"]
    M["scaling_range_tokens"] = {s: [min(p["store_tokens"] for p in R["scaling"][s]), max(p["store_tokens"] for p in R["scaling"][s])] for s in R["scaling"]}
    M["best_policy"] = R["best_policy"]
    M["confidence_top1_precision_any_match"] = R["confidence"]["top1_precision_any_match"]
    M["confidence_unanimous_order_ge_8"] = [t for t in R["confidence"]["table"] if t["unanimous"] and t["min_order"] >= 8]
    M["loops"] = {}
    for suffix in ("", "_k16", "_k4"):
        f = res(f"exp03c_loop_{m}{suffix}.json")
        if not os.path.exists(f):
            continue
        Lp = json.load(open(f)); k = Lp["k"]
        if str(k) in M["loops"]:
            continue
        g = Lp["configs"]["greedy"]; per_pass0 = g["model_seconds"] / g["passes"]
        e = {"file": os.path.basename(f), "machine": Lp["machine"], "n_test": Lp["n_test"], "greedy_tok_per_s": g["tok_per_s"],
             "alpha_by_k_microbenchmark": Lp["alpha_by_k"], "configs": {}}
        for c, use_store in (("self+context", True), ("context", False)):
            v = Lp["configs"][c]
            T, P = replay_passes(G, Lp["n_test"], k, use_store)
            e["configs"][c] = {
                "prompts_differing_from_reference": v["prompts_differing_from_reference"],
                "tokens": v["tokens"], "passes_loop": v["passes"], "passes_replay": P, "replay_tokens": T,
                "passes_equal_replay": bool(v["passes"] == P and v["tokens"] == T),
                "tokens_per_pass": v["tokens_per_pass"], "tok_per_s": v["tok_per_s"],
                "wall_clock_speedup_vs_greedy_same_machine": v["wall_clock_speedup_vs_greedy_same_machine"],
                # marginal cost of one drafted position inside the loop, relative to a greedy one-token pass (derived from the timings above)
                "alpha_in_loop": (v["model_seconds"] / v["passes"] / per_pass0 - 1) / (v["drafted_positions"] / v["passes"])}
        e["greedy_prompts_differing_from_reference"] = g["prompts_differing_from_reference"]
        M["loops"][str(k)] = e
    M["_scaling"] = R["scaling"]
    out["models"][m] = M

# comparable store size: model A's scaling points nearest to model B's full store sizes
a, b = out["models"][A], out["models"][B]
out["comparable_store_size"] = {}
for src, key in (("self", "self"), ("human", "human"), ("self+context", "self")):
    target = b["store_tokens"][key]
    out["comparable_store_size"][src] = {
        B + "_full_store": {"store_tokens": target, "speed_ratio_alpha0": [p for p in b["_scaling"][src] if p["docs"] == b["n_store_prompts"]][0]["speed_ratio_alpha0"]},
        A + "_nearest_subset": nearest(a["_scaling"][src], target)}
for m in (A, B):
    del out["models"][m]["_scaling"]
path = res(f"exp03d_compare_{B}_vs_{A}.json")
json.dump(out, open(path, "w"), indent=1)
print(json.dumps(out, indent=1))
