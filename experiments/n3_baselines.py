"""Worker n3: fair baselines on IDENTICAL positions (the scored targets of the standard evaluation layout).

  dense   full-softmax model of the same core (04e checkpoint, gradient training on the last 20% only)
  kn4/kn5 interpolated Kneser-Ney count tiers built on the same index split train[:n_index] the two-level models use
  mix     linear mixture dense + count tier, weight fitted on VALIDATION, reported on test
Every number is given on all scored tokens, outside / inside the verbatim-overlap spans (>= 32 tokens verbatim in
train), and on the two halves of the test split. Per-position log-probabilities are saved to data/n3/lp/.

  python experiments/n3_baselines.py dense=n3_d128L2_dense_grad20.pt index_frac=0.8 orders=4,5
Out: results/n3_baselines_<index_frac>.json.  Needs ~6 GB for the order-5 tier on 108 M tokens (one tier at a time).
"""
import gc, json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from n3_common import DN3, T, V, eval_batches, load_ckpt, load_tokens, n_scored, overlap_masks  # noqa: E402
from ngram import KneserNey  # noqa: E402
from tiny_lm import LM  # noqa: E402

A = dict(dense="n3_d128L2_dense_grad20.pt", index_frac=0.8, orders="4,5")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
LN2 = math.log(2)
train, valid, test = load_tokens()
n_index = int(len(train) * float(A["index_frac"]))
os.makedirs(os.path.join(DN3, "lp"), exist_ok=True)
ov = overlap_masks(32)
arrs = {"valid": valid, "test": test}
out_path = os.path.join(ROOT, "results", f"n3_baselines_{float(A['index_frac'])}.json")
R = json.load(open(out_path)) if os.path.exists(out_path) else {}
R.update({"index_frac": float(A["index_frac"]), "index_tokens": n_index, "dense_ckpt": A["dense"],
          "note": "bits/token on the scored targets of the standard layout (identical positions for every model); "
                  "mixture weight fitted on validation only"})


def stats(lp, sname):
    n = len(lp); m = ov[sname]
    idx = np.arange(n)
    f = lambda w: float(-(lp * w).sum() / max(w.sum(), 1) / LN2)
    return {"bits_per_token": f(np.ones(n)), "tokens_scored": int(n), "outside_overlap32": {"tokens": int((~m).sum()), "bits_per_token": f((~m).astype(float))},
            "inside_overlap32": {"tokens": int(m.sum()), "bits_per_token": f(m.astype(float))},
            "first_half": {"bits_per_token": f((idx < n // 2).astype(float))}, "second_half": {"bits_per_token": f((idx >= n // 2).astype(float))}}


# ---- dense model ------------------------------------------------------------------------------------------------------
LP = {}
sd = load_ckpt(A["dense"])
d = sd["emb.weight"].shape[1]
L = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
model = LM(V, d, L, T, 0, 0); model.load_state_dict(sd); model.eval()
t0 = time.time()
for sname, arr in arrs.items():
    lps, top1 = [], []
    with torch.no_grad():
        for x, y, sls in eval_batches(arr, 128, T):
            lsm = torch.log_softmax(model(x).double(), -1)
            lp = lsm.gather(2, y[..., None])[..., 0]
            ok = lsm.argmax(-1) == y
            for i, sl in enumerate(sls):
                lps.append(lp[i, sl].numpy()); top1.append(ok[i, sl].numpy())
    LP[("dense", sname)] = np.concatenate(lps)
    np.savez_compressed(os.path.join(DN3, "lp", f"dense_{sname}.npz"), lp=LP[("dense", sname)].astype(np.float32), exact_ok=np.concatenate(top1))
    R[f"dense_{sname}"] = stats(LP[("dense", sname)], sname)
    R[f"dense_{sname}"]["top1_acc"] = float(np.concatenate(top1).mean())
    print("dense", sname, R[f"dense_{sname}"], round(time.time() - t0), "s", flush=True)
json.dump(R, open(out_path, "w"), indent=1)

# ---- count tiers and mixtures -----------------------------------------------------------------------------------------
for order in [int(o) for o in A["orders"].split(",")]:
    t0 = time.time()
    kn = KneserNey(train[:n_index], order, V)
    for sname, arr in arrs.items():
        ns = n_scored(len(arr), T)
        lp = np.empty(ns)
        for k in range(1, order - 1):                       # targets with fewer than order-1 tokens of context: lower order
            lp[k - 1] = kn.logprob(arr, np.array([k]), order=k + 1)[0][0]
        pos = np.arange(order - 1, ns + 1)
        lp[order - 2:] = kn.logprob(arr, pos)[0]
        LP[(f"kn{order}", sname)] = lp
        np.savez_compressed(os.path.join(DN3, "lp", f"kn{order}_{float(A['index_frac'])}_{sname}.npz"), lp=lp.astype(np.float32))
        R[f"kn{order}_{sname}"] = stats(lp, sname)
    # mixture: weight on validation
    lk, lm = LP[(f"kn{order}", "valid")], LP[("dense", "valid")]
    ws = np.linspace(0.0, 1.0, 101)
    loss = [-np.logaddexp(np.log(max(w, 1e-12)) + lk, np.log(max(1 - w, 1e-12)) + lm).mean() for w in ws]
    w = float(ws[int(np.argmin(loss))])
    for sname in arrs:
        mix = np.logaddexp(np.log(max(w, 1e-12)) + LP[(f"kn{order}", sname)], np.log(max(1 - w, 1e-12)) + LP[("dense", sname)])
        np.savez_compressed(os.path.join(DN3, "lp", f"mix_dense_kn{order}_{float(A['index_frac'])}_{sname}.npz"), lp=mix.astype(np.float32))
        R[f"mix_dense_kn{order}_{sname}"] = stats(mix, sname)
        R[f"mix_dense_kn{order}_{sname}"]["kn_weight_fitted_on_validation"] = w
    R[f"kn{order}_table_bytes"] = int(kn.nbytes()); R[f"kn{order}_seconds"] = time.time() - t0
    print(f"kn{order}", "test", R[f"kn{order}_test"]["bits_per_token"], "mix test", R[f"mix_dense_kn{order}_test"]["bits_per_token"], "w", w, round(time.time() - t0), "s", flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
    del kn
    gc.collect()
