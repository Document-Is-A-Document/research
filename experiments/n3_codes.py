"""Worker n3 (EXP-N3): fit the product quantiser on gradient-split states and code the index stream.

  python experiments/n3_codes.py KEY PQNAME n_sub=2 K=4096 tree=0 iters=15 fit_n=2000000 seed=0 hi=-1 threads=2
     tree=K1 > 0: two-level tree quantiser (K1 top centroids x K/K1 children) instead of flat k-means
     resid=1: residual codes (the per-token mean state, estimated on the same gradient-split sample, is subtracted first)
     hi: code stream positions [0, hi) (default: the whole index split of index_frac=0.8)
Out: data/n3/pq_<KEY>_<PQNAME>.npz (code books), data/n3/codes_<KEY>_<PQNAME>.npy (uint16 [n, n_sub], position i =
     code of the state after token i), data/n3/pq_<KEY>_<PQNAME>.json (fit log).
The code books see gradient-split states only (data/n3/gsample_<KEY>.npz); the stream is only assigned.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from n3_common import DN3, GRAD_FROM, load_tokens  # noqa: E402
from neural_key import PQ  # noqa: E402

KEY, PQNAME = sys.argv[1], sys.argv[2]
A = dict(n_sub=2, K=4096, tree=0, iters=15, fit_n=2000000, seed=0, hi=-1, threads=2, fit=1, resid=0)
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(int(A["threads"]))
train = load_tokens()[0]
n_max = int(len(train) * GRAD_FROM)
pq_file = os.path.join(DN3, f"pq_{KEY}_{PQNAME}.npz")
t0 = time.time()
if int(A["fit"]) or not os.path.exists(pq_file):
    with np.load(os.path.join(DN3, f"gsample_{KEY}.npz")) as z:
        q8, pos = z["q8"], z["pos"]
    assert pos.min() >= n_max, "code books must be fitted on gradient-split states only"
    rng = np.random.default_rng(int(A["seed"]))
    sel = np.sort(rng.choice(len(q8), size=min(int(A["fit_n"]), len(q8)), replace=False))
    tok_s = train[pos[sel]].astype(np.int64)             # the current token of each sampled state
    pq = PQ.fit(q8[sel], n_sub=int(A["n_sub"]), K=int(A["K"]), iters=int(A["iters"]), seed=int(A["seed"]), tree=int(A["tree"]), verbose=True,
                tok=tok_s if int(A["resid"]) else None, V=8192)
    np.savez(pq_file, **pq.state())
    codes_g = pq.assign(q8[sel], tok_s)
    occ = [int(len(np.unique(codes_g[:, j]))) for j in range(pq.n_sub)]
    log = {"key": KEY, "pq": PQNAME, "args": A, "fit_states": int(len(sel)), "fit_seconds": time.time() - t0, "K": pq.K,
           "cells_used_on_fit_sample": occ, "assign_madds_per_token": pq.madds(),
           "distinct_joint_codes_on_fit_sample": int(len(np.unique(codes_g.astype(np.int64) @ (np.array([pq.K[-1] ** (pq.n_sub - 1 - j) for j in range(pq.n_sub)], dtype=np.int64)))))}
    json.dump(log, open(os.path.join(DN3, f"pq_{KEY}_{PQNAME}.json"), "w"), indent=1)
    print("fitted", log, flush=True)
with np.load(pq_file) as z:
    pq = PQ.from_state({k: z[k] for k in z.files})
d = sum(len(g) for g in pq.groups)
hi = n_max if int(A["hi"]) < 0 else int(A["hi"])
mm = np.memmap(os.path.join(DN3, f"hq_{KEY}.i8"), dtype=np.int8, mode="r", shape=(n_max, d))
out = np.empty((hi, pq.n_sub), dtype=np.uint16)
t1 = time.time()
CH = 1 << 20
for i in range(0, hi, CH):
    out[i:i + CH] = pq.assign(torch.from_numpy(np.ascontiguousarray(mm[i:min(i + CH, hi)])), train[i:min(i + CH, hi)].astype(np.int64))
    if (i // CH) % 10 == 0:
        print(f"coded {min(i + CH, hi)} of {hi} positions, {time.time() - t1:.0f} s", flush=True)
np.save(os.path.join(DN3, f"codes_{KEY}_{PQNAME}.npy"), out)
print("codes", out.shape, "seconds", round(time.time() - t1), flush=True)
