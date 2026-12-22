"""Task q6 reference rows: counts alone (interpolated Kneser-Ney, order 4, implementations/ngram.py) on each domain's
evaluation set, with the same text in the counts as the two-level model has in its index.

  python experiments/q6_count_baselines.py new   [doms=d1,d2,d3] [sizes=1e5,1e6,1e7,5e7]   counts of the new text only (pairs with condition c)
  python experiments/q6_count_baselines.py old                                           counts of train[:2e8] only (pairs with condition a); ~9 GB
  python experiments/q6_count_baselines.py both  [doms=...] [sizes=1e6,1e7]               counts of train[:2e8] + new text (pairs with condition b); ~9 GB each
Scoring as experiments/06c_tinystories_index_kn.py: every evaluation token after the first, context = the preceding 3
tokens (the stream is padded on the left with separators).  Out: results/q6_count_<mode>.json
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q6_common as qc  # noqa: E402
from q6_common import tc, ROOT, V  # noqa: E402
from ngram import KneserNey  # noqa: E402

mode = sys.argv[1]
A = dict(doms="d1,d2,d3", sizes="1e5,1e6,1e7,5e7" if mode == "new" else "1e6,1e7", order=4)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
ORDER = int(A["order"])
out = os.path.join(ROOT, "results", f"q6_count_{mode}.json")
R = json.load(open(out)) if os.path.exists(out) else {"order": ORDER, "mode": mode, "rows": []}
done = {(r["domain"], r["added_tokens"]) for r in R["rows"]}


def score(kn, D):
    ev = D["eval"]
    evx = np.concatenate([np.full(ORDER - 1, qc.SEP, dtype=np.int64), ev])
    pos = np.arange(ORDER, len(evx))
    lp = np.concatenate([kn.logprob(evx, pos[i:i + 100000])[0] for i in range(0, len(pos), 100000)])
    E = {"lp": lp, "top1": np.zeros(len(lp))}
    r = qc.summarize(E, D, two_level=False)
    r.pop("top1")
    return r


doms = A["doms"].split(",")
if mode == "old":
    t0 = time.time()
    tr, _ = tc.load_train(qc.N_INDEX)
    kn = KneserNey(tr, ORDER, V)
    row = {"domain": "all", "added_tokens": 0, "build_seconds": time.time() - t0,
           "original_eval": score(kn, qc.load_domain("ts"))}
    for dom in doms:
        row[dom] = score(kn, qc.load_domain(dom))
        print(dom, row[dom]["bpb"], flush=True)
    print("original", row["original_eval"]["bpb"], flush=True)
    R["rows"] = [row]
    json.dump(R, open(out, "w"), indent=1)
    sys.exit()
Dt = qc.load_domain("ts")
old = tc.load_train(qc.N_INDEX)[0] if mode == "both" else None
for dom in doms:
    D = qc.load_domain(dom)
    for N in [int(float(s)) for s in A["sizes"].split(",")]:
        if (dom, N) in done or N > len(D["added"]):
            continue
        t0 = time.time()
        new = np.ascontiguousarray(D["added"][:N])
        kn = KneserNey(np.concatenate([old, new]) if mode == "both" else new, ORDER, V)
        row = {"domain": dom, "added_tokens": N, "build_seconds": time.time() - t0, "domain_eval": score(kn, D),
               "original_eval": score(kn, Dt)}
        del kn
        print(dom, N, "domain", round(row["domain_eval"]["bpb"], 4), "original", round(row["original_eval"]["bpb"], 4),
              round(time.time() - t0), "s", flush=True)
        R["rows"].append(row)
        json.dump(R, open(out, "w"), indent=1)
