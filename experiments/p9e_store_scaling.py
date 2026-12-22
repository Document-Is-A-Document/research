"""p9 extra: does the gain of tree speculation over the single chain change with the size of the draft store?

Random subsets of the store prompts (as in experiments/03b_replay.py section 3); for each subset the ranked store is
rebuilt, the rank tables are fitted on one half of the test prompts and the trees are replayed on the other half
(both directions, summed = all 300 prompts). Token/pass counts only; hardware-independent.

  python experiments/p9e_store_scaling.py [model_name]
Out: results/p9e_store_scaling_<model>.json
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p9_common import ROOT, TAIL, MAX_N, N_FIT_FROM, SUFFIX, load, dump, td     # noqa: E402
from suffix_store import SuffixStore                                     # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"
G = load(name)
test, store, EOS, MAX_NEW, SEP = G["test"], G["store"], G["eos"], G["max_new"], G["sep"]
halves = (test[:N_FIT_FROM], test[N_FIT_FROM:])
n_docs = len(store)
t0 = time.time()
R = {"model": name, **G["store_info"], "n_test": len(test), "test_tokens": sum(len(t["gen"]) for t in test),
     "note": "token/pass counts only; hardware-independent; fitted trees are cross-fitted over the two halves of the test prompts",
     "points": []}
sizes = sorted({int(round(n_docs * f)) for f in (1 / 256, 1 / 64, 1 / 16, 1 / 4, 1 / 2, 1)} - {0})
for nd in sizes:
    for seed in range(1 if nd == n_docs else 3):
        sub = store if nd == n_docs else [store[i] for i in np.random.default_rng(100 + seed).permutation(n_docs)[:nd]]
        seq = []
        for d in sub:
            seq += d["prompt"][-TAIL:] + d["gen"] + [SEP]
        seq = np.asarray(seq, dtype=np.int64)
        S, SL = td.RankedStore(seq, SEP, max_n=MAX_N), SuffixStore(seq, SEP, max_n=MAX_N)
        pt = {"docs": nd, "store_tokens": int(len(seq)), "seed": seed, "tokens_per_pass": {}}
        tot = {}
        for ev, fit in ((0, 1), (1, 0)):
            d = td.TreeDrafter(S, eos=EOS)
            tabs = td.fit_tables(td.teacher_forced(d, halves[fit]))
            runs = {"bf2_N4": {"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": 4},
                    "bf2_N16": {"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": 16},
                    "bf2_N64": {"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": 64},
                    "bf2_N256": {"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": 256}}
            trie, nn = td.make_trie(td.chain_paths(16))
            runs["chain_requery_16"] = {"kind": "static", "trie": trie, "N": nn}
            for rname, pol in runs.items():
                d.set_policy(pol)
                rep = td.replay(d, halves[ev], MAX_NEW)
                a = tot.setdefault(rname, [0, 0]); a[0] += sum(r[0] for r in rep); a[1] += sum(r[1] for r in rep)
            dl = td.TreeDrafter(None, {"kind": "legacy", "N": 16}, eos=EOS, legacy={"store": SL, "ctx": True})
            rep = td.replay(dl, halves[ev], MAX_NEW)
            a = tot.setdefault("legacy_chain_16", [0, 0]); a[0] += sum(r[0] for r in rep); a[1] += sum(r[1] for r in rep)
            res = np.concatenate(td.teacher_forced(td.TreeDrafter(S, eos=EOS), halves[ev]))
            a = tot.setdefault("_rank", [0, 0, 0]); a[0] += int((res[:, 0] == 0).sum()); a[1] += int((res[:, 0] >= 0).sum()); a[2] += len(res)
        rk = tot.pop("_rank")
        pt["p_rank1"], pt["p_rank_le16"] = rk[0] / rk[2], rk[1] / rk[2]
        pt["tokens_per_pass"] = {k: v[0] / v[1] for k, v in tot.items()}
        R["points"].append(pt)
        print(nd, seed, len(seq), {k: round(v, 3) for k, v in pt["tokens_per_pass"].items()}, round(pt["p_rank1"], 3), round(pt["p_rank_le16"], 3), flush=True)
x = np.log10([p["store_tokens"] for p in R["points"]])
R["fit_per_decade_of_store_tokens"] = {}
for k in R["points"][0]["tokens_per_pass"]:
    y = np.array([p["tokens_per_pass"][k] for p in R["points"]])
    a, b = np.polyfit(x, y, 1)
    R["fit_per_decade_of_store_tokens"][k] = {"slope_tokens_per_pass_per_decade": float(a), "intercept": float(b)}
R["seconds"] = time.time() - t0
dump(R, os.path.join(ROOT, "results", f"p9e_store_scaling_{name}{SUFFIX}.json"))
print(R["fit_per_decade_of_store_tokens"])
print("done", round(R["seconds"]), "s")
