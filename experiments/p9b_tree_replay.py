"""p9 step 2: offline replay of tree-shaped lossless speculation with the free ranked drafter.

For every test prompt the exact greedy output y is known (results/exp03_gen_<model>.json.gz). One weight pass at
position t verifies a TREE of drafted continuations (implementations/tree_draft.py); it accepts the longest
root path that equals y[t:], and adds one token of its own, so it emits min(L + 1, T - t) tokens. Pass and
token counts are exact for greedy decoding and hardware-independent; no wall-clock is measured here.

Trees:
  legacy_chain   the single chain of M15/M19 (suffix_store drafts) -- must reproduce results/exp03b_replay_*.json
  chain          the rank path (1,1,1,...) of the ranked drafter, re-queried at every depth
  full(w,D)      width w at every depth up to D;   comb(w,D): width w at depth 1 and one chain below each
  toppaths       the N most probable rank paths under an independence model (a fixed trie)
  bf0..bf3       the N best nodes by path probability, built per pass over the candidates that exist:
                 bf0 independence; bf1 rank distribution conditioned on the longest match length; bf2 on
                 (context match, store match) buckets; bf3 additionally on the agreement of the top level;
                 bf4 = bf2 additionally on how the previous token ranked in its own list (first / lower / absent),
                 which separates the root of a pass (it follows a miss) from nodes below an accepted draft; bf5 = bf2
                 additionally on the number of tokens in a row before the context's end that were first-candidate
                 hits (0, 1, 2, 3-4, 5-8, 9+)
  thr            bf2 with a probability threshold instead of a node budget (variable-size trees)
Everything fitted (rank tables, the choice of the best fixed shape, level priorities) is fitted on test prompts
[150:300] and evaluated on [0:150]; the reverse direction is run too, and fixed shapes are also run on all 300.

  python experiments/p9b_tree_replay.py [model_name]
Out: results/p9b_tree_replay_<model>.json (de-duplicated store, the default) or ..._origstore.json (P9_STORE=orig)
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p9_common import (ROOT, MAX_N, N_FIT_FROM, ALPHAS, SUFFIX, STORE_VERSION, load, ranked_store, legacy_store, fitted_prio, summarise,   # noqa: E402
                       paired_ratio_ci, unlimited_depth_passes, dump, td)

name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"
G = load(name)
test, EOS, MAX_NEW = G["test"], G["eos"], G["max_new"]
NS = (4, 8, 16, 32, 64, 128, 256)
NS_FINE = (1, 2, 3, 6, 12, 24, 48, 96, 192)          # extra budgets, bf2 only (to locate the optimum for each alpha)
t0 = time.time()
S = ranked_store(G)
SL = legacy_store(G)
print(name, "stores built", round(time.time() - t0, 1), "s", flush=True)
halves = {"B": test[:N_FIT_FROM], "A": test[N_FIT_FROM:], "all": test}
R = {"model": name, **G["store_info"], "n_test": len(test), "test_tokens": sum(len(t["gen"]) for t in test), "store_tokens": int(S.n_tokens),
     "max_new": MAX_NEW, "halves": {"A": f"test prompts [{N_FIT_FROM}:{len(test)}]", "B": f"test prompts [0:{N_FIT_FROM}]"},
     "alphas": list(ALPHAS),
     "note": "token/pass counts only; hardware-independent; predicted_ratio_alpha is M7 with the drafted nodes, a prediction, not a timing"}


def run(drafter, policy, items, N=None, cats=False):
    drafter.set_policy(policy)
    return summarise(td.replay(drafter, items, MAX_NEW), N=N, items=items if cats else None)


# ---------------------------------------------------------------- 1. M15 / M19 check: legacy chains on all 300 prompts
ref = json.load(open(os.path.join(ROOT, "results", f"exp03b_replay_{name}.json")))
R["m15_check"] = {}
ok = True
for src, kw in (("self+context", {"store": SL, "ctx": True}), ("context", {"store": None, "ctx": True}), ("self", {"store": SL, "ctx": False})):
    R["m15_check"][src] = {}
    for k in (4, 8, 16, 32, 64):
        d = td.TreeDrafter(None, {"kind": "legacy", "N": k}, eos=EOS, legacy=kw)
        s = run(d, {"kind": "legacy", "N": k}, test, N=k)
        want = ref["sources"][src][str(k)]
        same = s["passes"] == want["passes"] and s["tokens"] == want["tokens"]
        ok &= same
        R["m15_check"][src][str(k)] = {"passes": s["passes"], "passes_exp03b": want["passes"], "tokens_per_pass": s["tokens_per_pass"],
                                       "tokens_per_pass_exp03b": want["speed_ratio_alpha0"], "identical": bool(same)}
        print("check", src, k, s["passes"], want["passes"], "OK" if same else "DIFFERENT", flush=True)
R["m15_check"]["all_identical"] = bool(ok)
R["m15_check"]["note"] = ("exp03b used the original store; identical pass counts are expected only with P9_STORE=orig. With the "
                          "de-duplicated store the two columns show the effect of removing the duplicated prompts on the M15/M19 chain.")

# ---------------------------------------------------------------- 2. chains and fixed shapes (nothing fitted)
shapes = {}
for D in (1, 2, 4, 8, 16, 32, 64, 128):
    shapes[f"chain(D={D})"] = td.chain_paths(D)
for w, Dmax in ((2, 7), (3, 4), (4, 3), (6, 2), (8, 2), (16, 1)):
    for D in range(1, Dmax + 1):
        shapes[f"full(w={w},D={D})"] = td.full_paths(w, D)
for N in NS:
    for w in (2, 4, 8, 16):
        if N % w == 0 and N // w >= 1:
            shapes.setdefault(f"comb(w={w},D={N // w})", td.comb_paths(w, N // w))
dr = td.TreeDrafter(S, eos=EOS)
R["fixed"] = {h: {} for h in halves}
for sname, paths in shapes.items():
    trie, nn = td.make_trie(paths)
    pol = {"kind": "static", "trie": trie, "N": nn}
    per = {}
    for h in ("A", "B"):
        per[h] = td.replay(dr.set_policy(pol) or dr, halves[h], MAX_NEW)
        R["fixed"][h][sname] = summarise(per[h], N=nn)
    R["fixed"]["all"][sname] = summarise(per["B"] + per["A"], N=nn, items=test)
    print("fixed", sname, nn, round(R["fixed"]["all"][sname]["tokens_per_pass"], 3), flush=True)
dl = td.TreeDrafter(None, {"kind": "legacy", "N": 16}, eos=EOS, legacy={"store": SL, "ctx": True})
R["legacy_chain"] = {h: {} for h in halves}
for k in (1, 2, 3) + NS:                       # k = 1..3 so that the chain's own optimum is found at large alpha
    per = {h: td.replay(dl.set_policy({"kind": "legacy", "N": k}) or dl, halves[h], MAX_NEW) for h in ("A", "B")}
    for h in ("A", "B"):
        R["legacy_chain"][h][str(k)] = summarise(per[h], N=k)
    R["legacy_chain"]["all"][str(k)] = summarise(per["B"] + per["A"], N=k, items=test)
# best fixed shape within each node budget, chosen on one half and reported on the other
R["best_fixed"] = {}
for fit_h, ev_h in (("A", "B"), ("B", "A")):
    R["best_fixed"][f"fit_{fit_h}_eval_{ev_h}"] = {}
    for N in NS:
        for fam in ("chain", "full", "comb", "any"):
            c = [s for s, v in R["fixed"][fit_h].items() if v["N"] <= N and (fam == "any" or s.startswith(fam))]
            b = max(c, key=lambda s: R["fixed"][fit_h][s]["tokens_per_pass"])
            R["best_fixed"][f"fit_{fit_h}_eval_{ev_h}"].setdefault(str(N), {})[fam] = {"shape": b, **R["fixed"][ev_h][b]}

# ---------------------------------------------------------------- 3. trees chosen by expected acceptance (fitted)
R["fitted"] = {}
for fit_h, ev_h in (("A", "B"), ("B", "A")):
    tag = f"fit_{fit_h}_eval_{ev_h}"
    out = R["fitted"][tag] = {}
    fit_items, ev_items = halves[fit_h], halves[ev_h]
    d_both, d_ctx, d_store = td.TreeDrafter(S, eos=EOS), td.TreeDrafter(None, eos=EOS), td.TreeDrafter(S, eos=EOS, use_ctx=False)
    tf_both = td.teacher_forced(d_both, fit_items)
    tabs = td.fit_tables(tf_both)
    tf_ctx, tf_store = td.teacher_forced(d_ctx, fit_items), td.teacher_forced(d_store, fit_items)
    tabs_ctx, tabs_store = td.fit_tables(tf_ctx), td.fit_tables(tf_store)
    prio = fitted_prio(np.concatenate(tf_ctx), np.concatenate(tf_store))
    d_fit = td.TreeDrafter(S, eos=EOS, prio=prio)
    tabs_fit = td.fit_tables(td.teacher_forced(d_fit, fit_items))
    out["rank_table_independence"] = [float(x) for x in tabs[0][0]]
    out["rank_table_by_match_length"] = [[float(x) for x in row] for row in tabs[1]]
    for N in NS:
        o = out[str(N)] = {}
        trie, nn = td.make_trie(td.top_paths(tabs[0][0], N, max_depth=MAX_NEW))
        o["toppaths_independence_static"] = run(d_both, {"kind": "static", "trie": trie, "N": nn}, ev_items, N=N)
        depth = int(max(len(p) for p in td.top_paths(tabs[0][0], N, max_depth=MAX_NEW)))
        o["toppaths_independence_static"]["shape"] = {"max_depth": depth, "width_at_depth_1": int((trie[0] >= 0).sum())}
        for mode in (0, 1, 2, 3, 4, 5):
            o[f"bf{mode}"] = run(d_both, {"kind": "bestfirst", "table": tabs[mode], "key_mode": mode, "N": N}, ev_items, N=N,
                                 cats=(mode == 2))
        o["bf2_context_only"] = run(d_ctx, {"kind": "bestfirst", "table": tabs_ctx[2], "key_mode": 2, "N": N}, ev_items, N=N)
        o["bf2_store_only"] = run(d_store, {"kind": "bestfirst", "table": tabs_store[2], "key_mode": 2, "N": N}, ev_items, N=N)
        o["bf2_fitted_level_order"] = run(d_fit, {"kind": "bestfirst", "table": tabs_fit[2], "key_mode": 2, "N": N}, ev_items, N=N)
        print(tag, N, {k: round(v["tokens_per_pass"], 3) for k, v in o.items()}, flush=True)
    for N in NS_FINE:
        out[str(N)] = {"bf2": run(d_both, {"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": N}, ev_items, N=N)}
    # limit of large node budgets: a full tree of width w and unlimited depth (16 = every candidate the drafter lists)
    tf_ev = td.teacher_forced(d_both, ev_items)
    out["limit_unlimited_depth_width_w"] = {}
    for w in (1, 2, 4, 8, 16):
        T_, P_ = unlimited_depth_passes(tf_ev, w)
        out["limit_unlimited_depth_width_w"][str(w)] = {"tokens": T_, "passes": P_, "tokens_per_pass": T_ / P_}
    # variable-size trees: every node whose path probability is at least theta (cap 512 nodes)
    out["threshold"] = {}
    d_big = td.TreeDrafter(S, eos=EOS)
    for theta in (0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.015, 0.01, 0.007, 0.005, 0.003, 0.002, 0.001):
        out["threshold"][str(theta)] = run(d_big, {"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": 512, "min_score": theta},
                                           ev_items)
    print(tag, "threshold", {k: (round(v["tokens_per_pass"], 3), round(v["nodes_per_pass"], 1)) for k, v in out["threshold"].items()}, flush=True)

# what the fitted trees look like (bf2, tables fitted on A, passes of the replay on B)
R["tree_shape_bf2_fit_A_eval_B"] = {}
EDGES = np.array([0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0000001])
d_both = td.TreeDrafter(S, eos=EOS)
tabs = td.fit_tables(td.teacher_forced(d_both, halves["A"]))
for N in (16, 64, 256):
    acc_stats = {"w1": [], "maxdepth": [], "depth_hist": np.zeros(MAX_NEW + 1), "acc_rank_hist": np.zeros(td.MAXC), "acc_depth": [],
                 "pred": 0.0, "bin_n": np.zeros(len(EDGES) - 1), "bin_score": np.zeros(len(EDGES) - 1), "bin_acc": np.zeros(len(EDGES) - 1)}

    def on_pass(d, n, acc, path, a=acc_stats):
        if n:
            dep = d.ndep[:n]
            a["w1"].append(int((dep == 1).sum())); a["maxdepth"].append(int(dep.max()))
            a["depth_hist"] += np.bincount(dep, minlength=MAX_NEW + 1)[:MAX_NEW + 1]
        for j in range(acc):
            a["acc_rank_hist"][d.nrank[path[j]]] += 1
        a["acc_depth"].append(acc)
        if n:                                    # calibration of the path probabilities the tree was built from
            sc = d.nscore[:n]
            a["pred"] += float(sc.sum())
            b = np.clip(np.searchsorted(EDGES, sc, "right") - 1, 0, len(EDGES) - 2)
            hit = np.zeros(n)
            hit[path[:acc]] = 1.0
            np.add.at(a["bin_n"], b, 1.0); np.add.at(a["bin_score"], b, sc); np.add.at(a["bin_acc"], b, hit)
    d_both.set_policy({"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": N})
    td.replay(d_both, halves["B"], MAX_NEW, on_pass=on_pass)
    dh = acc_stats["depth_hist"]
    R["tree_shape_bf2_fit_A_eval_B"][str(N)] = {
        "mean_nodes_at_depth_1": float(np.mean(acc_stats["w1"])), "mean_max_depth": float(np.mean(acc_stats["maxdepth"])),
        "share_of_nodes_at_depth": {str(k): float(dh[k] / dh.sum()) for k in (1, 2, 3, 4)} | {"5-8": float(dh[5:9].sum() / dh.sum()),
                                                                                             "9+": float(dh[9:].sum() / dh.sum())},
        "accepted_tokens_by_rank": {str(r + 1): float(x / max(acc_stats["acc_rank_hist"].sum(), 1)) for r, x in enumerate(acc_stats["acc_rank_hist"][:8])},
        "accepted_length_hist": {str(k): float(np.mean(np.asarray(acc_stats["acc_depth"]) == k)) for k in range(0, 9)},
        "accepted_length_ge_9": float(np.mean(np.asarray(acc_stats["acc_depth"]) >= 9)),
        # a node is "accepted" when the whole path to it equals the model's tokens; its score is the model's probability of that
        "calibration": {"expected_accepted_per_pass_under_the_table": acc_stats["pred"] / len(acc_stats["acc_depth"]),
                        "measured_accepted_per_pass": float(np.mean(acc_stats["acc_depth"])),
                        "by_score_bin": [{"score_from": float(EDGES[i]), "score_to": float(EDGES[i + 1]), "nodes": int(acc_stats["bin_n"][i]),
                                          "mean_score": float(acc_stats["bin_score"][i] / max(acc_stats["bin_n"][i], 1)),
                                          "accepted_fraction": float(acc_stats["bin_acc"][i] / max(acc_stats["bin_n"][i], 1))}
                                         for i in range(len(EDGES) - 1) if acc_stats["bin_n"][i] > 0]}}
    print("shape", N, {k: v for k, v in R["tree_shape_bf2_fit_A_eval_B"][str(N)].items() if k.startswith("mean")}, flush=True)

# cross-fitted totals over all 300 prompts (each prompt evaluated with tables fitted on the other half)
R["fitted"]["cross_fitted_all_300"] = {}
ab, ba = R["fitted"]["fit_A_eval_B"], R["fitted"]["fit_B_eval_A"]
Ts_all = np.array([len(t["gen"]) for t in test])
base16 = np.array(R["legacy_chain"]["all"]["16"]["passes_per_prompt"])
for N in sorted(NS + NS_FINE):
    o = R["fitted"]["cross_fitted_all_300"][str(N)] = {}
    for pol in ab[str(N)]:
        P = np.array(ab[str(N)][pol]["passes_per_prompt"] + ba[str(N)][pol]["passes_per_prompt"])     # B prompts then A prompts = test order
        Nd = np.array(ab[str(N)][pol]["nodes_per_prompt"] + ba[str(N)][pol]["nodes_per_prompt"])
        rep = [(int(t), int(p), int(n), [0]) for t, p, n in zip(Ts_all, P, Nd)]
        s = summarise(rep, N=N, keep_per_prompt=False)
        for k in ("mean_accepted_L", "frac_passes_L0"):
            s.pop(k)
        s["ratio_to_M15_chain16_same_prompts_ci95"] = paired_ratio_ci(Ts_all, P, base16)
        o[pol] = s
o = R["fitted"]["cross_fitted_all_300"]["limit_unlimited_depth_width_w"] = {}
for w in ab["limit_unlimited_depth_width_w"]:
    T_ = ab["limit_unlimited_depth_width_w"][w]["tokens"] + ba["limit_unlimited_depth_width_w"][w]["tokens"]
    P_ = ab["limit_unlimited_depth_width_w"][w]["passes"] + ba["limit_unlimited_depth_width_w"][w]["passes"]
    o[w] = {"tokens": T_, "passes": P_, "tokens_per_pass": T_ / P_}
o = R["fitted"]["cross_fitted_all_300"]["threshold"] = {}
for th in ab["threshold"]:
    P = np.array(ab["threshold"][th]["passes_per_prompt"] + ba["threshold"][th]["passes_per_prompt"])
    Nd = np.array(ab["threshold"][th]["nodes_per_prompt"] + ba["threshold"][th]["nodes_per_prompt"])
    s = summarise([(int(t), int(p), int(n), [0]) for t, p, n in zip(Ts_all, P, Nd)], keep_per_prompt=False)
    for k in ("mean_accepted_L", "frac_passes_L0"):
        s.pop(k)
    o[th] = s

# ---------------------------------------------------------------- 4. summary tables
def best_alpha(rows):
    """rows: {label: summary}. For each alpha the label with the highest predicted ratio."""
    out = {}
    for a in ALPHAS:
        b = max(rows, key=lambda k: rows[k]["predicted_ratio_alpha"][str(a)])
        out[str(a)] = {"config": b, "predicted_ratio": rows[b]["predicted_ratio_alpha"][str(a)],
                       "tokens_per_pass": rows[b]["tokens_per_pass"], "nodes_per_pass": rows[b]["nodes_per_pass"]}
    return out


for tag in ("fit_A_eval_B", "fit_B_eval_A", "cross_fitted_all_300"):
    f = R["fitted"][tag]
    R.setdefault("best_by_alpha", {})[tag] = {
        "bf2_fixed_budget": best_alpha({f"N={N}": f[str(N)]["bf2"] for N in sorted(NS + NS_FINE)}),
        "bf2_threshold": best_alpha({f"theta={th}": v for th, v in f["threshold"].items()}),
    }
for h in ("A", "B", "all"):
    R["best_by_alpha"][f"legacy_chain_{h}"] = best_alpha({f"k={k}": v for k, v in R["legacy_chain"][h].items()})
    R["best_by_alpha"][f"plain_greedy_{h}"] = 1.0
R["seconds"] = time.time() - t0
dump(R, os.path.join(ROOT, "results", f"p9b_tree_replay_{name}{SUFFIX}.json"))
print("store version", STORE_VERSION, "| m15 check all identical:", R["m15_check"]["all_identical"])
print("done", round(R["seconds"]), "s")
