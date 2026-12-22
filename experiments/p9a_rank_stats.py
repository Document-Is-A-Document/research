"""p9 step 1: rank of the model's actual token in the free drafter's ordered candidate list.

Teacher-forced along the exact greedy outputs of the 300 test prompts (results/exp03_gen_<model>.json.gz):
at every output position the drafter (implementations/tree_draft.py) lists up to 16 candidate next tokens,
best first, and we record the rank of the token the model really produced (1..16, or absent).
Drafters: context (the prompt + output so far), store (the model's own answers to the store prompts),
both (longest match first, context before store at equal length = the rule of M15), and both_fit
(levels ordered by their measured precision; priorities fitted on one half of the prompts, statistics
reported on the other half).
Token counts only; hardware-independent.

  python experiments/p9a_rank_stats.py [model_name]
Out: results/p9a_rank_stats_<model>.json (de-duplicated store, the default) or ..._origstore.json (P9_STORE=orig)
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p9_common import ROOT, MAX_N, N_FIT_FROM, SUFFIX, load, ranked_store, fitted_prio, dump, td   # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"
G = load(name)
test = G["test"]
t0 = time.time()
S = ranked_store(G)
print(name, "store tokens", S.n_tokens, "built in", round(time.time() - t0, 1), "s", flush=True)


def hist(res):
    r = res[:, 0]
    h = np.bincount(r[r >= 0], minlength=td.MAXC).astype(np.float64)
    n = len(r)
    p = h / max(n, 1)
    return {"n": int(n), "p_rank": [float(x) for x in p], "p_absent": float((r < 0).mean()) if n else None,
            "p_rank_le": {str(k): float(p[:k].sum()) for k in (1, 2, 3, 4, 8, 16)}}


def describe(res, mcol):
    out = hist(res)
    out["mean_candidates"] = float(res[:, 1].mean())
    out["frac_no_candidate"] = float((res[:, 1] == 0).mean())
    m = res[:, mcol] if mcol is not None else np.maximum(res[:, 2], res[:, 3])
    out["by_match_length"] = {}
    for n in range(MAX_N + 1):
        sel = m == n
        if sel.sum():
            h = hist(res[sel]); h["share_of_positions"] = float(sel.mean())
            out["by_match_length"][str(n)] = h
    return out


R = {"model": name, **G["store_info"], "n_test": len(test), "test_tokens": sum(len(t["gen"]) for t in test), "store_tokens": int(S.n_tokens),
     "store_table_bytes": int(S.nbytes()), "max_candidates": td.MAXC, "max_n": MAX_N,
     "halves": {"A_fit": f"test prompts [{N_FIT_FROM}:{len(test)}]", "B_eval": f"test prompts [0:{N_FIT_FROM}]"},
     "note": "token statistics only; hardware-independent. rank r means the r-th candidate; ranks are 1-based in p_rank order",
     "drafters": {}}
A, B = test[N_FIT_FROM:], test[:N_FIT_FROM]
variants = {"context": (dict(store=None), 2), "store": (dict(store=S, use_ctx=False), 3), "both": (dict(store=S), None)}
tf = {}
for vname, (kw, mcol) in variants.items():
    d = td.TreeDrafter(eos=G["eos"], **kw)
    t1 = time.time()
    tf[vname] = td.teacher_forced(d, test)
    us = (time.time() - t1) / R["test_tokens"] * 1e6
    allr = np.concatenate(tf[vname])
    R["drafters"][vname] = {"all_300": describe(allr, mcol), "half_A": hist(np.concatenate(tf[vname][N_FIT_FROM:])),
                            "half_B": hist(np.concatenate(tf[vname][:N_FIT_FROM])),
                            "microseconds_per_lookup_this_machine": us}
    print(vname, {k: round(v, 4) for k, v in R["drafters"][vname]["all_300"]["p_rank_le"].items()},
          "absent", round(R["drafters"][vname]["all_300"]["p_absent"], 4), f"{us:.1f} us/lookup", flush=True)

# 'both': joint view by (context match, store match) buckets, and where the hit came from
allr = np.concatenate(tf["both"])
names = ["0", "1", "2", "3", "4-5", "6-8", "9-15", "16"]
joint = []
for bc in range(8):
    for bs in range(8):
        sel = (td.BUCKET[allr[:, 2]] == bc) & (td.BUCKET[allr[:, 3]] == bs)
        if sel.sum():
            h = hist(allr[sel])
            joint.append({"context_match": names[bc], "store_match": names[bs], "n": h["n"],
                          "share_of_positions": float(sel.mean()), "p_rank1": h["p_rank_le"]["1"],
                          "p_rank_le4": h["p_rank_le"]["4"], "p_rank_le16": h["p_rank_le"]["16"]})
R["drafters"]["both"]["by_context_and_store_match"] = joint
hitsrc = allr[:, 8]
R["drafters"]["both"]["hit_source_share_of_positions"] = {"context": float((hitsrc == 0).mean()), "store": float((hitsrc == 1).mean()),
                                                          "absent": float((hitsrc < 0).mean())}
conf = np.where(allr[:, 5] <= 1, 0, np.where(allr[:, 4] == allr[:, 5], 1, np.where(2 * allr[:, 4] >= allr[:, 5], 2, 3)))
R["drafters"]["both"]["by_top_level_agreement"] = {
    nm: {"n": int((conf == i).sum()), "share_of_positions": float((conf == i).mean()), "p_rank1": float((allr[conf == i, 0] == 0).mean())}
    for i, nm in enumerate(["single match", "several matches, unanimous", "majority successor", "no majority"]) if (conf == i).sum()}

# precision of each source's first candidate by its own longest match (what the fitted priority uses), all 300 prompts
R["first_candidate_precision_by_own_match_length"] = {}
for vname, col in (("context", 2), ("store", 3)):
    a = np.concatenate(tf[vname])
    R["first_candidate_precision_by_own_match_length"][vname] = {
        str(n): {"n": int((a[:, col] == n).sum()), "p_rank1": float((a[a[:, col] == n, 0] == 0).mean())}
        for n in range(1, MAX_N + 1) if (a[:, col] == n).sum()}

# both_fit: level order fitted on one half, measured on the other (both directions)
fit = {}
for hname, fit_sl, ev_sl in (("fit_A_eval_B", slice(N_FIT_FROM, None), slice(0, N_FIT_FROM)),
                             ("fit_B_eval_A", slice(0, N_FIT_FROM), slice(N_FIT_FROM, None))):
    prio = fitted_prio(np.concatenate(tf["context"][fit_sl]), np.concatenate(tf["store"][fit_sl]))
    d = td.TreeDrafter(S, eos=G["eos"], prio=prio)
    res = np.concatenate(td.teacher_forced(d, test[ev_sl]))
    base = np.concatenate(tf["both"][ev_sl])
    fit[hname] = {"priority_context": [float(x) for x in prio[0]], "priority_store": [float(x) for x in prio[1]],
                  "both_fit": describe(res, None), "both_default_same_prompts": hist(base)}
    print("both_fit", hname, {k: round(v, 4) for k, v in fit[hname]["both_fit"]["p_rank_le"].items()},
          "default order:", {k: round(v, 4) for k, v in fit[hname]["both_default_same_prompts"]["p_rank_le"].items()}, flush=True)
R["drafters"]["both_fit"] = fit
R["seconds"] = time.time() - t0
dump(R, os.path.join(ROOT, "results", f"p9a_rank_stats_{name}{SUFFIX}.json"))
print("done", round(R["seconds"]), "s")
