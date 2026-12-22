"""n7a: build and cache the nested successor index of the context-mixing head (implementations/cm_index.py), and
score the Kneser-Ney model it is built from (the count-only baseline on exactly this index).

  python experiments/n7a_cm_index.py data=wt103 N=5 index_frac=0.8
  python experiments/n7a_cm_index.py data=ts N=5 n_index=2e8
Out: data/idx_n7/<tag>_o<N>/ (not in git), results/n7_index_<tag>_o<N>.json
The Kneser-Ney bits are probabilities (hardware-independent); seconds and memory are of the machine it ran on.
"""
import json, math, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import cm_data  # noqa: E402
import cm_index as ci  # noqa: E402

A = dict(data="wt103", N=5, index_frac=0.8, n_index=2e8, K=65, machine="cloud CPU child container, not target hardware")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
N = int(A["N"])
D = cm_data.load(A["data"], index_frac=float(A["index_frac"]), n_index=int(A["n_index"]), n_grad=0)
V = D["V"]
out_dir = cm_data.index_dir(D["tag"], N)
R = {"args": A, "tag": D["tag"], "N": N, "vocab": V, "index_tokens": int(len(D["index"])), "machine": A["machine"], "kn": {}}
t0 = time.time()


def score_kn(kn):
    """count-only baseline: interpolated Kneser-Ney of order N (and N-1 as its lower level) on the evaluation streams,
    positions 5..end as experiments/04i_count_baselines.py."""
    R["kn_build_seconds"] = time.time() - t0
    R["kn_table_bytes"] = int(kn.nbytes())
    for name, ev in D["evals"].items():
        pos = np.arange(5, len(ev))
        lp = np.concatenate([kn.logprob(ev, pos[i:i + 200000])[0] for i in range(0, len(pos), 200000)])
        R["kn"][name] = {"order": N, "bits_per_token_positions_5_to_end": float(-lp.mean() / math.log(2)), "positions": int(len(pos))}
        np.save(os.path.join(ROOT, "data", f"n7_kn{N}_{D['tag']}_{name}_lp.npy"), lp.astype(np.float32))
    print("KN", R["kn"], flush=True)


idx = ci.build_cm_index(D["index"], V, N=N, K=int(A["K"]), verbose=True, on_kn=score_kn, out_dir=out_dir)
R["build_seconds"] = time.time() - t0
R["levels"] = {str(n): {"contexts": int(len(lv["keys"])), "entries": int(len(lv["ent"])),
                        "bytes": int(lv["keys"].nbytes + lv["meta"].nbytes + lv["ent"].nbytes + lv["dr"].nbytes)}
               for n, lv in idx["levels"].items()}
R["index_bytes_total"] = ci.index_bytes(idx)
R["index_bytes_levels"] = ci.index_bytes(idx, levels_only=True)
R["index_bytes_dense_level2_table"] = int(idx["C2"].nbytes)
R["discounts"] = idx["D"]
R["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
R["seconds"] = time.time() - t0
print({k: v for k, v in R.items() if k != "args"}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"n7_index_{D['tag']}_o{N}.json"), "w"), indent=1)
