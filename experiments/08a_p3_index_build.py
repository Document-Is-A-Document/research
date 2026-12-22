"""Worker p3: build (and cache) a successor index over train[:N] and report wall-clock and peak resident memory.

  python experiments/08a_p3_index_build.py N [order=4 builder=lean|old|lean_kn threads=4 chunk=8388608 check=0 tag=]
     builder=lean     lean_index.build_index_lean (cached as data/idx/ts_bpe8k_succ<order>lean_<N>.npz)
     builder=old      escape_lm.build_index (order 4 only; the existing builder, for the same-container comparison)
     builder=lean_kn  lean_index.build_index_kn_lean (not cached; memory/time only)
     check=1          after the measurement, compare with the existing builder's cached arrays (ts_bpe8k_succ4_<N>.npz)
Peak memory = ru_maxrss of this process, read BEFORE the optional check; it includes the token slice held in RAM
(2 bytes per token). Out: results/p3_index_<builder>_o<order>_<N><tag>.json
"""
import json, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402

N = int(float(sys.argv[1]))
A = dict(order=4, builder="lean", threads=4, chunk=1 << 23, check=0, tag="", machine="cloud CPU child container, not target hardware")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = int(float(v)) if isinstance(A[k], int) else v
V = tc.info()["vocab"]
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
t0 = time.time()
tok = tc.load_slice(0, N)
t_load = time.time() - t0
rss_loaded = rss()
if A["builder"] == "lean":
    from lean_index import build_index_lean
    IDX = build_index_lean(tok, V, A["order"], A["chunk"], A["threads"])
elif A["builder"] == "lean_kn":
    from lean_index import build_index_kn_lean
    IDX = build_index_kn_lean(tok, V, A["order"], A["chunk"], A["threads"])
else:
    assert A["order"] == 4
    from escape_lm import build_index
    IDX = build_index(tok, V)
t_build = time.time() - t0 - t_load
peak = rss()
nlev = A["order"] - 1
R = {"index_tokens": N, "args": A, "token_dtype": str(tok.dtype), "index_bytes": int(sum(a.nbytes for a in IDX)),
     "bytes_per_index_token": sum(a.nbytes for a in IDX) / N,
     "successor_entries_by_context_length": [int(len(IDX[3 * i])) for i in range(nlev)],
     "distinct_contexts_by_context_length": [int(len(np.unique(IDX[3 * i]))) for i in range(nlev)],
     "load_seconds": t_load, "build_seconds": t_build, "rss_after_loading_tokens_gb": rss_loaded, "peak_rss_gb": peak}
if A["builder"] == "lean":
    p = tc.lean_index_path(N, A["order"])
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez(p, **{f"a{i}": a for i, a in enumerate(IDX)})
if A["check"]:
    old = os.path.join(ROOT, "data", "idx", f"ts_bpe8k_succ4_{N}.npz")
    z = np.load(old)
    R["identical_to_existing_builder_cache"] = bool(len(z.files) == len(IDX) and all(
        z[f"a{i}"].dtype == a.dtype and np.array_equal(z[f"a{i}"], a) for i, a in enumerate(IDX)))
R["seconds_total"] = time.time() - t0
print(R, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"p3_index_{A['builder']}_o{A['order']}_{N}{A['tag']}.json"), "w"), indent=1)
