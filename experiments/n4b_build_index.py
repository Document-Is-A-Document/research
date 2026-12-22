"""EXP-N4b: build the successor indexes of task n4 over train[:N] of the GPT-2 compact stream.

  python experiments/n4b_build_index.py hard N                 the project's standard index (worker p3's lean builder)
  python experiments/n4b_build_index.py raw  N                 hard index, raw counts at every level (control)
  python experiments/n4b_build_index.py soft N [teacher=8M k=16 p_src=0.003 lam=0 min_w=0,0,0 top=64 parts=1,2 tag=]
        teacher-compiled soft index, the exact generalisation of the standard index (soft_index.build_soft_cont_index:
        expected counts at the 3-token level, soft continuation counts below). lam > 0: mixed with the token that
        actually followed. min_w: pruning thresholds for contexts of 1,2,3 tokens; several variants in one
        aggregation as min_w=a,b,c/d,e,f/... (names get the suffix _w<a>-<b>-<c>).
  python experiments/n4b_build_index.py softraw N [...]         soft index with raw expected counts at every level
Out: data/idx/n4_<name>.npz and results/n4_index_<name>.json: entries, contexts, bytes (as stored and trimmed to the
64 successors per context that the lookup can read), build time, peak memory, and network-free diagnostics on 400,000
held-out stream tokens that follow the gradient region (never trained on, not the evaluation set): how often the
true next token is in the 64- and 16-candidate list, and the bits/token of the "count head": the two-level
distribution with no network at all (6 fitted scalars; n4_common.heldout_diagnostics), fitted on the first 200,000
of those tokens and scored on the other 200,000. Index variants are chosen on these numbers, never on the evaluation set.
"""
import json, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import n4_common as nc  # noqa: E402
import soft_index as si  # noqa: E402

KIND, N = sys.argv[1], int(float(sys.argv[2]))
A = dict(teacher="8M", k=16, p_src=0.003, lam=0.0, min_w="0,0,0", top=64, parts="1,2", tag="", n_grad=2e7, chunk=2e6)
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
V = nc.info()["compact_vocab"]
assert N <= nc.GRAD_START
t0 = time.time()
held = nc.load_slice(nc.GRAD_START + int(A["n_grad"]), 400_001).astype(np.int64)
built = []                                                    # (name, IDX, extra)
if KIND == "hard":
    built.append((f"hard_{N}", nc.hard_index(N, V), {"builder": "lean_index.build_index_lean (worker p3), identical to escape_lm.build_index"}))
else:
    tok = nc.load_slice(0, N)
    MW = [tuple(float(x) for x in v.split(",")) for v in str(A["min_w"]).split("/")]
    parts = tuple(int(x) for x in str(A["parts"]).split(","))
    if KIND == "raw":
        IDX, n_before = si.build_weighted_index(tok, N, V, si.rows_hard(tok), top=int(A["top"]), parts=(1, 1, parts[-1]), verbose=True)
        built.append((f"raw_{N}", IDX, {"entries_before_pruning": n_before}))
    else:
        store = nc.TeacherStore(A["teacher"])
        assert store.covered(0, N - 1), "teacher rows for the index region are missing (run n4a)"
        rows = si.rows_soft(tok, store.fetch, k_use=int(A["k"]), p_src=float(A["p_src"]), lam=float(A["lam"]))
        base = A["tag"] or f"{KIND}{A['teacher']}_{N}_k{int(A['k'])}" + (f"_lam{A['lam']}" if A["lam"] else "")
        if KIND == "softraw":
            assert len(MW) == 1
            IDX, n_before = si.build_weighted_index(tok, N, V, rows, top=int(A["top"]), min_w=MW[0], parts=(1, parts[0], parts[1]), verbose=True)
            LI = [IDX]
        else:
            H = nc.hard_index(N, V)                           # the unigram fill of the standard index of the same corpus
            LI, n_before = si.build_soft_cont_index(tok, N, V, rows, (H[9], H[10]), top=int(A["top"]), min_w=MW, parts=parts, chunk=int(A["chunk"]), verbose=True)
            del H
        for mw, IDX in zip(MW, LI):
            built.append((base + (f"_w{mw[0]:g}-{mw[1]:g}-{mw[2]:g}" if len(MW) > 1 or any(mw) else ""), IDX, {"entries_before_pruning": n_before, "args": dict(A, min_w=list(mw))}))
    del tok
build_s = time.time() - t0
for name, IDX, extra in built:
    if KIND != "hard":
        nc.save_index(name, IDX)
    st, st64 = si.index_stats(IDX), si.index_stats(si.trim_index(IDX, 64))
    cov = nc.heldout_diagnostics(IDX, held, V)
    R = {"name": name, "kind": KIND, "index_tokens": N, **st, "bytes_per_index_token": st["bytes"] / N,
         "bytes_trimmed_to_64_per_context": st64["bytes"], "entries_trimmed_to_64": st64["entries"],
         "build_seconds_all_variants_of_this_call": build_s, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
         "heldout": cov, **extra}
    print(json.dumps(R, indent=1), flush=True)
    json.dump(R, open(os.path.join(ROOT, "results", f"n4_index_{name}.json"), "w"), indent=1)
