"""EXP-q2f (worker q2): how often the true next token is among the first m candidates of the successor shortlist,
per vocabulary, on the evaluation stories (index statistics only: no network, hardware-independent).

  python experiments/q2f_coverage.py NAME [order=4] [mmax=1024]
Every evaluation token after the leading separator; candidates as bigvocab.cands_n (longest context first, at most
m per context length, then shorter contexts, then frequent unigrams). The list for a smaller m is NOT a prefix of the
list for a larger m (each context length contributes at most m entries), so every m is computed separately.
Processed in chunks of 4,096 positions (a first version held [n, 1024] arrays at once and, run beside two index
builds, got those killed by the memory limit: see the worker notes).
Out: results/expq2_coverage_<NAME>_o<order>.json
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import bigvocab as bv  # noqa: E402
import q2_common as qc  # noqa: E402

NAME = sys.argv[1]
A = dict(order=4, mmax=1024)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = int(float(v))
M = qc.meta(NAME)
sep, order = M["sep_id"], A["order"]
ev = qc.stream(NAME, "eval").astype(np.int64)
toklen = qc.toklen(NAME).astype(np.float64)
IDX = bv.load_index(qc.index_dir(NAME, order))
n = len(ev) - 1
y = ev[1:]
w = toklen[y]
cont = y != sep
R = {"name": NAME, "vocab": M["vocab"], "order": order, "tokens": int(n), "by_m": {}}
t0 = time.time()
m, CH, ov = 16, 4096, order - 1
while m <= A["mmax"]:
    inl = np.zeros(n, dtype=bool); lv = np.full(n, -1, dtype=np.int64); rank = np.zeros(n, dtype=np.int64)
    for a in range(0, n, CH):
        lo = max(0, a - ov)                                    # the positions before a only supply context
        b = min(n, a + CH)
        cand, feat, lev = bv.batch_shortlists_n(ev[None, lo:b], m, *IDX)
        hit = cand[0, a - lo:] == y[a:b, None]
        inl[a:b] = hit.any(1)
        rank[a:b] = hit.argmax(1)
        lv[a:b] = np.where(inl[a:b], np.take_along_axis(lev[0, a - lo:], rank[a:b, None], 1)[:, 0], -1)
    R["by_m"][str(m)] = {"true_token_in_list": float(inl.mean()), "true_token_in_list_content_tokens": float(inl[cont].mean()),
                         "true_token_in_list_byte_weighted": float((inl * w).sum() / w.sum()),
                         "found_at_context_length": {str(k): float((lv == k).mean()) for k in range(order)},
                         "mean_rank_when_in_list": float(rank[inl].mean())}
    print(m, R["by_m"][str(m)], round(time.time() - t0, 1), "s", flush=True)
    m *= 2
json.dump(R, open(os.path.join(ROOT, "results", f"expq2_coverage_{NAME}_o{order}.json"), "w"), indent=1)
