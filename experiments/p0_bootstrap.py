"""P0: how well does the evaluation set resolve the differences in the clean table? Paired bootstrap over stories.

For a pair of models, every evaluation story contributes (bits of its tokens 2.. under model A) - (the same under
model B); stories are resampled with replacement (the bytes of the resampled stories form the denominator), 10,000
times. This measures the uncertainty that comes from WHICH stories are in the evaluation set; it says nothing about
training noise (two seeds exist for one configuration) or about anything systematic.

  python experiments/p0_bootstrap.py
In : data/p0/tok_<NAME>.npz (per-token scores of ours), data/p0/dense_<M>_perstory.json, data/p0/evalsets.json
Out: results/exp06clean_bootstrap.json
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import p0_common as pc  # noqa: E402

SEP = tc.info()["sep_id"]
E = pc.evalsets()
arr = pc.streams()["clean"]
nst = len(E["clean"])
nbytes = np.array([e["bytes"] for e in E["clean"]], dtype=np.float64)
strict = np.array([not e["neardup_flag"] for e in E["clean"]])
st = pc.story_of_target(arr, SEP)
tg, prev = arr[1:], arr[:-1]
rest = (tg != SEP) & (prev != SEP)                          # story tokens 2.. (the convention of the table)


def ours(name):
    lp = np.load(os.path.join(pc.P0, f"tok_{name}.npz"))["lp_clean"].astype(np.float64)
    return np.bincount(st[rest], weights=-lp[rest] / np.log(2), minlength=nst)


def dense(m):
    d = json.load(open(os.path.join(pc.P0, f"dense_{m}_perstory.json")))
    b = np.asarray(d["bits_tokens_2on"])
    return np.array([b[e["union"]] for e in E["clean"]])


M = {"published 1M": dense("1M"), "published 3M": dense("3M"), "two-level 20M seed 0": ours("clean_esc64_prior"),
     "two-level 20M seed 1": ours("clean_esc64_prior_seed1"), "two-level 40M": ours("clean_esc64_prior_40M"),
     "full softmax 20M": ours("clean_full_d128L2"), "full softmax 40M": ours("clean_full_d128L2_40M")}
PAIRS = [("two-level 20M seed 0", "published 1M"), ("two-level 20M seed 1", "published 1M"), ("two-level 40M", "published 1M"),
         ("full softmax 20M", "published 1M"), ("full softmax 40M", "published 1M"), ("two-level 20M seed 0", "full softmax 20M"),
         ("two-level 40M", "full softmax 40M"), ("two-level 20M seed 0", "full softmax 40M"), ("two-level 20M seed 0", "two-level 20M seed 1"),
         ("two-level 40M", "published 3M")]
rng = np.random.default_rng(0)
NB = 10000
R = {"resamples": NB, "unit": "bits/byte, A minus B (negative = A better)", "pairs": []}
for a, b in PAIRS:
    row = {"A": a, "B": b}
    for vname, mask in (("all", np.ones(nst, bool)), ("strict", strict)):
        idx = np.flatnonzero(mask)
        d, w = (M[a] - M[b])[idx], nbytes[idx]
        point = d.sum() / w.sum()
        pick = rng.integers(0, len(idx), size=(NB, len(idx)))
        bs = d[pick].sum(1) / w[pick].sum(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        row[vname] = {"stories": int(len(idx)), "difference": float(point), "ci95": [float(lo), float(hi)],
                      "share_of_resamples_with_A_better": float((bs < 0).mean())}
        assert abs(point - (M[a][idx].sum() - M[b][idx].sum()) / w.sum()) < 1e-12
    R["pairs"].append(row)
    print(f"{a:22s} - {b:18s}  all {row['all']['difference']:+.4f} [{row['all']['ci95'][0]:+.4f}, {row['all']['ci95'][1]:+.4f}]   "
          f"strict {row['strict']['difference']:+.4f} [{row['strict']['ci95'][0]:+.4f}, {row['strict']['ci95'][1]:+.4f}]", flush=True)
# the per-story sums must reproduce the table
chk = json.load(open(os.path.join(ROOT, "results", "exp06clean_ts_clean_esc64_prior.json")))["clean"]
assert abs(M["two-level 20M seed 0"].sum() / nbytes.sum() - chk["all"]["bits_per_byte_excl_first_token"]) < 1e-6
assert abs(M["two-level 20M seed 0"][strict].sum() / nbytes[strict].sum() - chk["strict_flag0"]["bits_per_byte_excl_first_token"]) < 1e-6
json.dump(R, open(os.path.join(ROOT, "results", "exp06clean_bootstrap.json"), "w"), indent=1)
