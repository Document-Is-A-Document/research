"""n7a2: build and cache the skip-context successor lists of the context-mixing head (implementations/cm_skip.py)
from the INDEX part of the stream (the same tokens as the nested index of n7a).

  python experiments/n7a2_cm_skip.py data=wt103 index_frac=0.8 K=64        |  data=ts n_index=2e8
Out: data/idx_n7/<tag>_skip/ (not in git), results/n7_skip_<tag>.json
"""
import json, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import cm_data  # noqa: E402
import cm_skip  # noqa: E402

A = dict(data="wt103", index_frac=0.8, n_index=2e8, K=64, machine="cloud CPU child container, not target hardware")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
D = cm_data.load(A["data"], index_frac=float(A["index_frac"]), n_index=int(A["n_index"]), n_grad=0)
t0 = time.time()
sk = cm_skip.build_skip(D["index"], D["V"], int(A["K"]))
cm_skip.save_skip(sk, cm_skip.skip_dir(D["tag"]))
R = {"args": A, "tag": D["tag"], "index_tokens": int(len(D["index"])), "K": int(A["K"]),
     "contexts_by_type": [int(len(sk[0][t]) - 1) for t in range(3)], "entries_by_type": [int(len(sk[2][t])) for t in range(3)],
     "bytes": cm_skip.skip_bytes(sk), "seconds": time.time() - t0, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
print(R, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"n7_skip_{D['tag']}.json"), "w"), indent=1)
