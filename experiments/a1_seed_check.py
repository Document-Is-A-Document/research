"""Worker a1, item 2 (audit finding 10): how much do the headline margins depend on the training seed?

  python experiments/a1_seed_check.py [two=a1_esc64_prior,a1_esc64_prior_seed1] [full=a1_d128L2_dense_g80,a1_d128L2_dense_g80_seed1,...] [out=a1_seed_check]
In : data/dump/exp04g_<two>_{valid,test}.npz and data/dump/exp04e_<full>_{valid,test}.npz for every listed run
     (dump=1 of 04g / 04e), the cached count-tier log-probabilities written by experiments/a1_clean_tokens.py
     (data/dump/a1_kn{4,5}_idx<index tokens>_<split>_<N>.npy), results/a1_overlap_masks_wt103_bpe8k.npz
Out: results/<out>.json
For every full-softmax run: test bits/token on all and on clean tokens (outside the n = 32 overlap spans), alone
and mixed with the order-4 / order-5 count tier of the 80% index (weight fitted on validation). For every two-level
run the same two numbers. Then the two-level margin for EVERY (two-level run, full-softmax run) pair, and mean,
minimum, maximum and standard deviation over the runs. Same positions and conventions as a1_clean_tokens.py.
Hardware-independent (probabilities only).
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from overlap_mask import load_masks  # noqa: E402

A = dict(two="a1_esc64_prior,a1_esc64_prior_seed1",
         full="a1_d128L2_dense_g80,a1_d128L2_dense_g80_seed1,a1_d128L2_dense_g80_seed2,a1_d128L2_dense_g80_seed3", out="a1_seed_check")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = v
LN2 = math.log(2)
D = os.path.join(ROOT, "data", "dump")
TWO = [n for n in A["two"].split(",") if os.path.exists(os.path.join(D, f"exp04g_{n}_test.npz"))]
FULL = [n for n in A["full"].split(",") if os.path.exists(os.path.join(D, f"exp04e_{n}_test.npz"))]
meta = json.load(open(os.path.join(ROOT, "results", f"exp04g_{TWO[0]}.json")))
n_index = int(meta["index_tokens"])
lp = lambda exp, n, s: np.load(os.path.join(D, f"{exp}_{n}_{s}.npz"))["lp"].astype(np.float64)
N = {s: len(lp("exp04g", TWO[0], s)) for s in ("valid", "test")}
KN = {o: {s: np.load(os.path.join(D, f"a1_kn{o}_idx{n_index}_{s}_{N[s]}.npy")) for s in N} for o in (4, 5)}
MASKS = load_masks(os.path.join(ROOT, "results", "a1_overlap_masks_wt103_bpe8k.npz"))
clean = ~MASKS["test_n32"][1:1 + N["test"]]
allm = np.ones(N["test"], dtype=bool)
bits = lambda v, m: float(-v[m].mean() / LN2)
GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)
mixf = lambda w, a, b: np.logaddexp(np.log(max(w, 1e-12)) + a, np.log(max(1 - w, 1e-12)) + b)

seed_of = lambda n: int(json.load(open(os.path.join(ROOT, "results", f"{'exp04g' if n in TWO else 'exp04e'}_{n}.json")))["args"]["seed"])
R = {"note": "see the docstring of experiments/a1_seed_check.py. Bits/token on WikiText-103 test; clean = outside the n = 32 overlap spans.",
     "index_tokens": n_index, "test_tokens_all": int(allm.sum()), "test_tokens_clean": int(clean.sum()), "two_level_runs": {}, "full_softmax_runs": {}, "margins": {}}
T2, FS = {}, {}
for n in TWO:
    T2[n] = lp("exp04g", n, "test")
    R["two_level_runs"][n] = {"seed": seed_of(n), "all": bits(T2[n], allm), "clean": bits(T2[n], clean)}
for n in FULL:
    v, t = lp("exp04e", n, "valid"), lp("exp04e", n, "test")
    row = {"seed": seed_of(n), "all": bits(t, allm), "clean": bits(t, clean)}
    FS[n] = {"full_softmax": t}
    for o in (4, 5):
        w = float(min(GRID, key=lambda w_: -mixf(w_, KN[o]["valid"], v).mean()))
        m = mixf(w, KN[o]["test"], t)
        FS[n][f"mix_kn{o}"] = m
        row[f"mix_kn{o}"] = {"weight_from_validation": w, "all": bits(m, allm), "clean": bits(m, clean)}
    R["full_softmax_runs"][n] = row
for a in TWO:
    for b in FULL:
        R["margins"][f"{a} vs {b}"] = {k: {"all": float(((T2[a] - v) / LN2)[allm].mean()), "clean": float(((T2[a] - v) / LN2)[clean].mean())}
                                       for k, v in FS[b].items()}
def stat(vals):
    vals = np.asarray(vals, dtype=np.float64)
    return {"n": int(len(vals)), "mean": float(vals.mean()), "min": float(vals.min()), "max": float(vals.max()),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None}
R["summary"] = {
    "two_level": {s: stat([r[s] for r in R["two_level_runs"].values()]) for s in ("all", "clean")},
    "full_softmax": {s: stat([r[s] for r in R["full_softmax_runs"].values()]) for s in ("all", "clean")},
    "mix_kn4": {s: stat([r["mix_kn4"][s] for r in R["full_softmax_runs"].values()]) for s in ("all", "clean")},
    "mix_kn5": {s: stat([r["mix_kn5"][s] for r in R["full_softmax_runs"].values()]) for s in ("all", "clean")},
    "two_level_margin_over_all_pairs_positive_means_two_level_better": {
        k: {s: stat([m[k][s] for m in R["margins"].values()]) for s in ("all", "clean")} for k in ("full_softmax", "mix_kn4", "mix_kn5")}}
json.dump(R, open(os.path.join(ROOT, "results", A["out"] + ".json"), "w"), indent=1)
print("two-level:", {n: (r["seed"], round(r["all"], 4), round(r["clean"], 4)) for n, r in R["two_level_runs"].items()})
for n, r in R["full_softmax_runs"].items():
    print(f"full softmax seed {r['seed']}: all {r['all']:.4f} clean {r['clean']:.4f} | mix4 {r['mix_kn4']['all']:.4f} / {r['mix_kn4']['clean']:.4f} (w {r['mix_kn4']['weight_from_validation']}) "
          f"| mix5 {r['mix_kn5']['all']:.4f} / {r['mix_kn5']['clean']:.4f} (w {r['mix_kn5']['weight_from_validation']})")
for k, v in R["summary"]["two_level_margin_over_all_pairs_positive_means_two_level_better"].items():
    print("margin vs", k, {s: {kk: (round(x, 4) if isinstance(x, float) else x) for kk, x in st.items()} for s, st in v.items()})
