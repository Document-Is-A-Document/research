"""Worker n3 (EXP-N3): build the keyed successor lists of one source over the index split (counts only; one pass).

  python experiments/n3_lists.py SRCID kind=pat pat="t-2,t0;t-1" [cls=C256] index_frac=0.8 top=64
  python experiments/n3_lists.py SRCID kind=nk key=K2 pq=pq4096 levels="J;c0;c1" index_frac=0.8 top=64
     pat    : levels separated by ';', each a list of t<offset> (token) / c<offset> (word class) with offset <= 0;
              t0 is the current token x[t]. "t-2,t0" = skip-gram (x[t-2], *, x[t]); "c-2,c-1,t0" = class context.
     levels : 'J' = all sub-codes jointly, 'c<j>' = sub-code j, 't' = current token, 'p' = previous token, joined by ','.
     top    : rows kept per key (the head reads at most R <= top rows).
     lag    : (neural keys) key position i by the code of position i - lag instead of its own
     minc   : rows with a smaller count are not stored (one value, or one per level "2,2,1"); shares use full totals.
The lists are counted on train[:n_index] only: position i (< n_index - 1) files token i+1 under the key of position i.
Out: data/n3/xl_<SRCID>_<index_frac>.npz (+ meta), a line of statistics in results/n3_lists.json.
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from keyed_index import NOKEY, build_keyed_lists, concat_levels, make_patterns, parse_patterns, pattern_keys  # noqa: E402
from n3_common import DN3, V, load_classes, load_pq, load_tokens, save_xl, xl_path  # noqa: E402
from neural_key import code_keys, parse_levels  # noqa: E402

SRC = sys.argv[1]
A = dict(kind="pat", pat="", cls="", key="", pq="", levels="J;c0;c1", index_frac=0.8, top=64, minc="1", lag=0)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
train = load_tokens()[0]
n_index = int(len(train) * float(A["index_frac"]))
tok = np.ascontiguousarray(train[:n_index])              # uint16 (memory)
nxt = tok[1:]
MINC = [int(v) for v in A["minc"].split(",")]             # rows with a smaller count are not stored; one value or one per level


def valid_part(K, nx):
    """drop positions without a key (they are a prefix of the stream for every key kind used here)."""
    bad = np.flatnonzero(K == NOKEY)
    if len(bad) == 0:
        return K, nx
    if bad[-1] == len(bad) - 1:
        return K[len(bad):], nx[len(bad):]
    ok = K != NOKEY
    return K[ok], nx[ok]
t0 = time.time()
stats = []
levels = []
if A["kind"] == "pat":
    spec = parse_patterns(A["pat"])
    cls = load_classes(A["cls"])
    pat = make_patterns(spec)
    meta = {"kind": "pat", "pat": A["pat"], "cls": A["cls"]}
    for l in range(len(spec)):                           # one level at a time (memory)
        K, nx = valid_part(pattern_keys(tok[:-1], cls, *make_patterns([spec[l]]))[:, 0], nxt)
        mc = MINC[l] if len(MINC) > 1 else MINC[0]
        lv = build_keyed_lists(K, nx, V, int(A["top"]), mc)
        levels.append(lv)
        stats.append({"level": A["pat"].split(";")[l], "positions": int(len(K)), "keys": int(len(np.unique(lv[0]))), "rows": int(len(lv[0])), "min_count_stored": mc})
        del K, nx
elif A["kind"] == "nk":
    pq = load_pq(A["key"], A["pq"])
    codes = np.load(os.path.join(DN3, f"codes_{A['key']}_{A['pq']}.npy"), mmap_mode="r")
    assert len(codes) >= n_index - 1, "code the index stream first (n3_codes.py)"
    LAG = int(A["lag"])                                   # position i is keyed by the code of position i - lag
    codes = np.asarray(codes[:n_index - 1 - LAG])
    first_prev = -1 if LAG == 0 else int(tok[LAG - 1])
    tok = tok[LAG:]; nxt = tok[1:]
    lv_spec = parse_levels(A["levels"])
    prev = (np.r_[first_prev, tok[:-2].astype(np.int64)]
            if "p" in A["levels"].replace(";", ",").split(",") else None)                                     # token before each position
    meta = {"kind": "nk", "key": A["key"], "pq": A["pq"], "levels": A["levels"], "lag": LAG}
    for l, parts in enumerate(lv_spec):
        K, nx = valid_part(code_keys(codes, tok[:-1], [parts], pq.K, prev)[:, 0], nxt)
        mc = MINC[l] if len(MINC) > 1 else MINC[0]
        lv = build_keyed_lists(K, nx, V, int(A["top"]), mc)
        levels.append(lv)
        stats.append({"level": ",".join(parts), "positions": int(len(K)), "keys": int(len(np.unique(lv[0]))), "rows": int(len(lv[0])), "min_count_stored": mc})
        del K, nx
else:
    raise ValueError(A["kind"])
XL = concat_levels(levels)
import resource  # noqa: E402
meta.update({"index_frac": float(A["index_frac"]), "index_tokens": n_index, "top": int(A["top"]), "min_count_stored": A["minc"], "levels_stats": stats,
             "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
             "bytes": int(sum(a.nbytes for a in XL)), "build_seconds": time.time() - t0})
save_xl(xl_path(SRC, A["index_frac"]), XL, meta)
print(SRC, json.dumps(meta), flush=True)
logf = os.path.join(ROOT, "results", "n3_lists.json")
log = json.load(open(logf)) if os.path.exists(logf) else {}
log[f"{SRC}@{float(A['index_frac'])}"] = meta
json.dump(log, open(logf, "w"), indent=1)
