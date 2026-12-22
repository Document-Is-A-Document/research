"""Worker v1, item 1 (diagnostic): does mixing the count tier into the TWO-LEVEL model recover its deficit against
the plain mixture (full softmax + count tier)? If it does, the two-level model lacks count information (smoothing
over orders, counts for tokens outside the list); if not, the deficit is in how the network is used.

  python experiments/v1_two_level_plus_count.py [name=v1_clean_tokens_d256,a1_clean_tokens]
In : results/<name>_lp.npz (per-position natural-log probabilities of two_level, full_softmax, kn4, kn5 on validation
     and test, written by experiments/a1_clean_tokens.py)
Out: results/v1_two_level_plus_count.json. Weights fitted on ALL validation tokens (grid 0.01), reported on test.
Bits/token on the same test tokens; hardware-independent. Note the cost: such a mixture needs the two-level model's
full distribution, i.e. the vocabulary product at every token, so it is a diagnostic, not a decoder.
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from overlap_mask import load_masks  # noqa: E402

names = "v1_clean_tokens_d256,a1_clean_tokens"
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    if k == "name":
        names = v
LN2 = math.log(2)
GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)
mixf = lambda w, a, b: np.logaddexp(np.log(max(w, 1e-12)) + a, np.log(max(1 - w, 1e-12)) + b)
fit = lambda a, b: float(min(GRID, key=lambda w: -mixf(w, a, b).mean()))
bits = lambda x, m=None: float(-(x if m is None else x[m]).mean() / LN2)
R = {}
for nm in names.split(","):
    z = np.load(os.path.join(ROOT, "results", nm + "_lp.npz"))
    L = {s: {k: z[f"{s}_{k}"].astype(np.float64) for k in ("two_level", "full_softmax", "kn4", "kn5")} for s in ("valid", "test")}
    N = len(L["test"]["two_level"])
    clean = ~load_masks(os.path.join(ROOT, "results", "a1_overlap_masks_wt103_bpe8k.npz"))["test_n32"][1:1 + N]
    out = {"test_tokens": N, "clean_test_tokens": int(clean.sum()),
           "two_level": {"all": bits(L["test"]["two_level"]), "clean": bits(L["test"]["two_level"], clean)},
           "full_softmax": {"all": bits(L["test"]["full_softmax"]), "clean": bits(L["test"]["full_softmax"], clean)}}
    for o in (4, 5):
        for base in ("full_softmax", "two_level"):
            w = fit(L["valid"][f"kn{o}"], L["valid"][base])
            m = mixf(w, L["test"][f"kn{o}"], L["test"][base])
            out[f"{base}_plus_kn{o}"] = {"weight_on_count_tier": w, "all": bits(m), "clean": bits(m, clean)}
        # three-way: count tier, full softmax and two-level (weights on a 0.05 grid, validation only)
        best = None
        for wk in np.arange(0, 1.0001, 0.05):
            for wt in np.arange(0, 1.0001 - wk, 0.05):
                wf = 1 - wk - wt
                v = np.logaddexp(np.logaddexp(np.log(max(wk, 1e-12)) + L["valid"][f"kn{o}"], np.log(max(wt, 1e-12)) + L["valid"]["two_level"]),
                                 np.log(max(wf, 1e-12)) + L["valid"]["full_softmax"])
                sc = -v.mean()
                if best is None or sc < best[0]:
                    best = (sc, float(wk), float(wt), float(wf))
        _, wk, wt, wf = best
        t = np.logaddexp(np.logaddexp(np.log(max(wk, 1e-12)) + L["test"][f"kn{o}"], np.log(max(wt, 1e-12)) + L["test"]["two_level"]),
                         np.log(max(wf, 1e-12)) + L["test"]["full_softmax"])
        out[f"three_way_kn{o}"] = {"weights_count_two_level_full": [wk, wt, wf], "all": bits(t), "clean": bits(t, clean)}
    R[nm] = out
json.dump(R, open(os.path.join(ROOT, "results", "v1_two_level_plus_count.json"), "w"), indent=1)
for nm, o in R.items():
    print(nm)
    for k, v in o.items():
        if isinstance(v, dict):
            print("   ", k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
