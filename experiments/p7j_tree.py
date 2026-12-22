"""p7j: multi-draft ("tree") speculation with the tiny model as drafter, offline replay (parent's addition to task p7).

  python experiments/p7j_tree.py TARGET          TARGET: 28M | 8M | 3M
For each drafter that exists (tiny = likelihood-trained, tinyA / tinyA_65k = trained for agreement with TARGET) the
RANK of the target's greedy token is recorded, teacher-forced along every reference output (rank 1..16 or absent), in
  net    the two-level model's order (rank 1 = its exact greedy token, then head candidates by head score)
  ngram  the order of the count index's candidate list (no network at all; computed once, it is the same index)
A tree is a prefix-closed set of rank paths; a pass accepts the longest prefix of the target's true rank sequence that is
in the tree and emits that many tokens plus one (implementations/p7_tree.py; layout rules as in the chain replay).
Trees of N = 4, 8, 16, 32, 64, 128 nodes:
  chain      (1,1,...,1); with the draft capped at N target tokens this IS the single-chain replay: its pass count is
             compared with results/p7_replay_<TARGET>_test.json ("chain_check")
  2 chains / 4 chains   the 2 (4) best first tokens, each continued greedily for N/2 (N/4) tokens
  comb2      greedy spine + the second-best token as a leaf at every depth
  binary     ranks 1 and 2 at every node, breadth first
  fitted     the N most frequent rank paths on the CLEAN DEV prompts (frequency of a path as a prefix of the true rank
             sequence over all start positions), evaluated on the test prompts; "fitted on strict dev" = the same fitted
             on the strict dev prompts only (clean dev contains prompts the agreement-trained drafter has seen, which
             pull its fitted tree towards long chains)
Reported on the test + extra prompts for the subsets clean (headline) / memorised / strict / all: tokens per target pass
with a 95% bootstrap interval over prompts, share of passes accepting nothing, and the predicted speed ratio
tokens / (passes * (1 + alpha * N)) for alpha = 0.02, 0.05, 0.1 (every node is a verified position; an upper bound on the
verified positions near the end of an output). Hardware-independent counts; no timing.
Out: results/p7_tree_<TARGET>.json
"""
import gzip, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import p7_common as pc  # noqa: E402
import p7_replay as pr  # noqa: E402
import p7_factory as pf  # noqa: E402
import p7_tree as pt  # noqa: E402

TARGET = sys.argv[1]
NS = (4, 8, 16, 32, 64, 128)
TOP = 16
P7 = os.path.join(ROOT, "data", "p7")
t0 = time.time()
cmap, inv = pc.compact_maps()
lay = pr.Layout(cmap, inv)
FL = json.load(open(os.path.join(ROOT, "results", "p7_prompt_flags.json")))
ck = lambda n: os.path.exists(os.path.join(ROOT, "data", "ckpt", f"p7_{n}.pt")) and "eval" in json.load(open(os.path.join(ROOT, "results", f"p7_tiny_{n}.json")))
drafters = [d for d, n in (("tiny", "tiny40M"), ("tinyA", f"tinyA_{TARGET}"), ("tinyA_65k", f"tinyA_{TARGET}_65k")) if ck(n)]
n_self_docs = len(np.load(os.path.join(P7, f"selfgen_{TARGET}.npz"))["lens"]) if os.path.exists(os.path.join(P7, f"selfgen_{TARGET}.npz")) else 0


def load_part(part):
    items = json.load(gzip.open(os.path.join(ROOT, "results", f"p7_ref_{TARGET}_{part}.json.gz"), "rt"))["items"]
    assert FL["sets"][part]["story"] == [it["story"] for it in items]
    return items


def docs_for(drafter, part, items):
    """[(typ, di, R)] for every reference output of the part; R cached."""
    nm = {"tiny": "tiny40M", "tinyA": f"tinyA_{TARGET}", "tinyA_65k": f"tinyA_{TARGET}_65k"}[drafter]
    p = os.path.join(P7, f"rank_{TARGET}_{part}_{drafter}.npz")
    st = [pt.structure(it["prompt"], it["gen"], lay) for it in items]
    if os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime(os.path.join(ROOT, "data", "ckpt", f"p7_{nm}.pt")):
        z = np.load(p)
        Rs = np.split(z["R"], z["cut"])
    else:
        tiny = pf._tiny(nm, 0)
        Rs = [tiny.rank_table(s["prompt_D"] + s["ctx_D"], len(s["prompt_D"]), s["true_D"], lay.nl_c, top=TOP) for s in st]
        np.savez(p, R=np.concatenate(Rs), cut=np.cumsum([len(r) for r in Rs])[:-1])
    return [(s["typ"], s["di"], R) for s, R in zip(st, Rs)]


def subsets(parts):
    f = {k: np.concatenate([np.asarray(FL["sets"][p][k]) for p in parts]) for k in ("dup", "near", "seen16k", "seen65k")}
    seen = f["seen65k"] if n_self_docs > 16384 else f["seen16k"]
    S = {"clean": np.flatnonzero(f["dup"] == 0), "memorised": np.flatnonzero(f["dup"] == 1),
         "strict": np.flatnonzero((f["dup"] == 0) & (f["near"] == 0) & (seen == 0)), "all": np.arange(len(f["dup"]))}
    return {k: v for k, v in S.items() if len(v)}


def summ(tree, docs, col, sub, n_nodes, t_cap=10 ** 9):
    Ts, Ps, Ls = pt.replay(tree, [docs[i] for i in sub], col=col, t_cap=t_cap)
    T, P = int(Ts.sum()), int(Ps.sum())
    return {"tokens": T, "passes": P, "tokens_per_pass": T / P, "tokens_per_pass_ci95": pc.bootstrap_ratio(Ts, Ps),
            "frac_passes_L0": float((Ls == 0).mean()), "mean_accepted_L": float(Ls.mean()), "nodes": n_nodes,
            "speed_ratio_alpha": {str(a): T / (P * (1 + a * n_nodes)) for a in (0.02, 0.05, 0.1)}}


test_parts = [p for p in ("test", "extra") if os.path.exists(os.path.join(ROOT, "results", f"p7_ref_{TARGET}_{p}.json.gz"))]
dev_items = load_part("dev")
test_items = [it for p in test_parts for it in load_part(p)]
SUBT, SUBD = subsets(test_parts), subsets(["dev"])
rep = json.load(open(os.path.join(ROOT, "results", f"p7_replay_{TARGET}_test.json"))) if os.path.exists(os.path.join(ROOT, "results", f"p7_replay_{TARGET}_test.json")) else None
R = {"target": f"roneneldan/TinyStories-{TARGET}", "top_ranks_recorded": TOP, "test_parts": test_parts,
     "subsets": {s: int(len(v)) for s, v in SUBT.items()}, "fit_on": f"{len(SUBD['clean'])} clean dev prompts ('fitted on strict dev': {len(SUBD['strict'])} strict dev prompts)",
     "note": "offline replay from teacher-forced rank sequences; hardware-independent; N = tree nodes in drafter tokens",
     "rank_distribution": {}, "trees": {}, "chain_check": {}, "fitted_trees": {}}
sources = [(d, "net", 0) for d in drafters] + [("ngram index order", "ngram", 3)]
for dname, src, col in sources:
    d0 = drafters[0] if src == "ngram" else dname
    dd = docs_for(d0, "dev", dev_items)
    dt = [x for p in test_parts for x in docs_for(d0, p, load_part(p))]
    key = dname if src == "net" else "ngram index order"
    # rank distribution of the target's token (drafter positions, clean test prompts)
    allr = np.concatenate([dt[i][2][:, col] for i in SUBT["clean"]])
    R["rank_distribution"][key] = {"positions_clean_test": int(len(allr)),
                                   "share_by_rank_1_to_16": [float((allr == r).mean()) for r in range(1, TOP + 1)],
                                   "absent_from_first_16": float((allr == 0).mean()),
                                   "cumulative_top_1_2_4_8_16": [float(((allr >= 1) & (allr <= r)).mean()) for r in (1, 2, 4, 8, 16)]}
    R["trees"][key] = {}
    R["fitted_trees"][key] = {}
    fit_seqs = [dd[i][2][:, col] for i in SUBD["clean"]]
    fit_seqs_strict = [dd[i][2][:, col] for i in SUBD["strict"]]
    for N in NS:
        fitted, freq, npos = pt.fit_tree(fit_seqs, N, top=TOP)
        fitted_s = pt.fit_tree(fit_seqs_strict, N, top=TOP)[0]
        paths = fitted.paths()
        R["fitted_trees"][key][str(N)] = {"paths": [list(p) for p in paths], "depth": max(len(p) for p in paths),
                                          "first_level_width": sum(1 for p in paths if len(p) == 1),
                                          "expected_accepted_drafter_tokens_on_dev": sum(freq[p] for p in paths) / npos}
        shapes = {"chain": (pt.chain(N), N), "2 chains": (pt.k_chains(N, 2), 10 ** 9), "comb2": (pt.comb2(N), 10 ** 9),
                  "binary": (pt.binary(N), 10 ** 9), "fitted on dev": (fitted, 10 ** 9), "fitted on strict dev": (fitted_s, 10 ** 9)}
        R["fitted_trees"][key][str(N)]["strict_fit"] = {"depth": max(len(p) for p in fitted_s.paths()),
                                                        "first_level_width": sum(1 for p in fitted_s.paths() if len(p) == 1)}
        if N >= 8:
            shapes["4 chains"] = (pt.k_chains(N, 4), 10 ** 9)
        R["trees"][key][str(N)] = {sh: {s: summ(tr, dt, col, SUBT[s], tr.n, cap) for s in SUBT} for sh, (tr, cap) in shapes.items()}
        print(TARGET, key, N, {sh: round(v["clean"]["tokens_per_pass"], 3) for sh, v in R["trees"][key][str(N)].items()}, flush=True)
        if src == "net" and rep is not None and dname in rep["single"] and str(N) in rep["single"][dname].get("clean", {}):
            R["chain_check"].setdefault(key, {})[str(N)] = {
                s: {"tree_code_passes": R["trees"][key][str(N)]["chain"][s]["passes"], "chain_replay_passes": rep["single"][dname][s][str(N)]["passes"],
                    "equal": R["trees"][key][str(N)]["chain"][s]["passes"] == rep["single"][dname][s][str(N)]["passes"]} for s in SUBT if s in rep["single"][dname]}
R["chain_check_all_equal"] = all(e["equal"] for v in R["chain_check"].values() for x in v.values() for e in x.values()) if R["chain_check"] else None
R["seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", f"p7_tree_{TARGET}.json"), "w"), indent=1)
print("chain check all equal:", R["chain_check_all_equal"], "done", round(R["seconds"]), "s", flush=True)
