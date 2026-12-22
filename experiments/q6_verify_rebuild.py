"""Task q6: at full scale, main index + delta overlay against an index REBUILT from scratch on old + new text.

  python experiments/q6_verify_rebuild.py [dom=d2] [N=1e6]
Rebuilds escape_lm.build_index on train[:2e8] + added[:N] (peak ~9 GB: run with nothing else large in memory) and
compares, for every position of three streams and m=64, the candidates, the count features and the context lengths
returned by the two paths.  Out: results/q6_verify_rebuild_<dom>_<N>.json
"""
import json, os, resource, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q6_common as qc  # noqa: E402
from q6_common import mw, tc, ROOT, V  # noqa: E402
from escape_lm import build_index, batch_shortlists  # noqa: E402

A = dict(dom="d2", N=1e6)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], float) else v
N = int(A["N"])
Dd = qc.load_domain(A["dom"])
new = np.ascontiguousarray(Dd["added"][:N])
old, _ = tc.load_train(qc.N_INDEX)
t0 = time.time()
REF = build_index(np.concatenate([old, new]), V)
rebuild_s = time.time() - t0
IDX, CNT = qc.main_index()
t0 = time.time()
D = mw.DeltaIndex(IDX, CNT, V, qc.M_)
D.add(new, left_context=old[-3:])
uni, uls, OV = D.overlay()
write_s = time.time() - t0
del old
R = {"domain": A["dom"], "added_tokens": N, "rebuild_seconds": rebuild_s, "write_seconds": write_s, "delta": D.stats,
     "unigram_fill_identical": bool(np.array_equal(uni, REF[9]) and np.array_equal(uls, REF[10])), "streams": {}}
ok = R["unigram_fill_identical"]
for name, s in (("domain_eval", Dd["eval"]), ("original_eval", qc.load_domain("ts")["eval"]), ("added_text_sample", new[:400_000])):
    s = np.asarray(s[:len(s) // 512 * 512]).astype(np.int64).reshape(-1, 512)
    a = batch_shortlists(s, qc.M_, V, *REF)
    b = mw.batch_shortlists_ov(s, qc.M_, V, *IDX[:9], uni, uls, *OV)
    c = batch_shortlists(s, qc.M_, V, *IDX)
    same = [bool(np.array_equal(p, q)) for p, q in zip(a, b)]
    R["streams"][name] = {"positions": int(s.size), "candidates_identical": same[0], "features_identical": same[1],
                          "context_lengths_identical": same[2],
                          "positions_whose_candidates_differ_from_the_unwritten_main_index": float((a[0] != c[0]).any(-1).mean())}
    ok = ok and all(same)
R["identical"] = bool(ok)
R["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(R, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"q6_verify_rebuild_{A['dom']}_{N}.json"), "w"), indent=1)
assert ok
