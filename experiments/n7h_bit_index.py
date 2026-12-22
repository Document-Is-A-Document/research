"""n7h (IDEAS_ROUND3 N7, form B): token-sorted successor lists with cumulative counts for the bitwise model
(implementations/cm_bit.py), derived from the nested index built by experiments/n7a_cm_index.py.

  python experiments/n7h_bit_index.py data=wt103 N=5 [code=id|freq]
code=id: the code of a token is its id; code=freq: tokens sorted by decreasing level-1 probability of the index;
code=sem|fsem: codes from experiments/n7j_code_tree.py (distributional similarity).
Out: data/cm_bit_<tag>_N<N>[_<code>]/ (not in git), results/n7_bit_index_<tag>_N<N>[_<code>].json
"""
import json, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import cm_data  # noqa: E402
import cm_index as ci  # noqa: E402
import cm_bit as cb  # noqa: E402

A = dict(data="wt103", N=5, code="id", index_frac=0.8, n_index=2e8, n_grad=6e7)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
N = int(A["N"])
D = cm_data.load(A["data"], index_frac=float(A["index_frac"]), n_index=int(A["n_index"]), n_grad=int(A["n_grad"]), need_index=False)
t0 = time.time()
idx = ci.load_cm_index(cm_data.index_dir(D["tag"], N), mmap=True)
code_of = None
if A["code"] == "freq":
    order = np.argsort(-np.asarray(idx["p1"]), kind="stable")
    code_of = np.empty(idx["V"], dtype=np.int64)
    code_of[order] = np.arange(idx["V"])
elif A["code"] != "id":                                       # codes made by experiments/n7j_code_tree.py
    code_of = np.load(os.path.join(ROOT, "data", f"n7_code_{D['tag']}_{A['code']}.npy"))
bidx = cb.build_bit_index(idx, code_of, verbose=True)
suffix = "" if A["code"] == "id" else "_" + A["code"]
out = os.path.join(ROOT, "data", f"cm_bit_{D['tag']}_N{N}{suffix}")
cb.save_bit_index(bidx, out)
R = {"args": A, "index_tokens": int(idx["index_tokens"]), "bit_index_bytes": cb.bit_index_bytes(bidx),
     "entries_by_order": {str(n): int(len(bidx["stok"][n])) for n in bidx["stok"]},
     "context_tables_bytes_shared_with_form_A": int(sum(idx["levels"][n][k].nbytes for n in idx["levels"] for k in ("keys", "meta", "dr"))),
     "seconds": time.time() - t0, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
     "machine": "cloud CPU child container, not target hardware"}
json.dump(R, open(os.path.join(ROOT, "results", f"n7_bit_index_{D['tag']}_N{N}{suffix}.json"), "w"), indent=1)
print(R, flush=True)
