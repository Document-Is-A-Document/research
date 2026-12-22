"""Skip-context successor lists for the context-mixing head (worker n7): three truncated count lists per position.

For the prediction of x_{t+1}:
  type 0: context (x_{t-1})          (x_t skipped)
  type 1: context (x_{t-2}, x_t)     (x_{t-1} skipped)
  type 2: context (x_{t-2}, x_{t-1}) (x_t skipped)
Each context keeps its K most frequent successors (count order) with q(-log(count / total count of the context)).
Built from the INDEX part of the stream only. Layout (see cm_head._skip_features):
  first[typ] uint32 offsets; keys[typ] uint32 sorted context ids a * V + b (type 0: indexed directly by the token);
  ent[typ] uint16 [E, 2] (token, q); dir[typ] uint32 [V + 1] (first key index of each first token a).
"""
import os
import numpy as np
from cm_index import quant

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _lists(ctx, nxt, V, K):
    """ctx, nxt: int64 arrays (one row per training position). Returns (unique ctx ids, first offsets, ent)."""
    key = ctx * V + nxt
    del ctx, nxt
    u, cnt = np.unique(key, return_counts=True)
    del key
    c = u // V
    w = (u % V).astype(np.uint16)
    del u
    new = np.r_[True, c[1:] != c[:-1]]
    gid = np.cumsum(new) - 1
    tot = np.add.reduceat(cnt.astype(np.float64), np.flatnonzero(new))
    o = np.lexsort((-cnt, gid))                                  # inside a context: most frequent first
    c, w, cnt, gid = c[o], w[o], cnt[o], gid[o]
    del o
    start = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1]])
    rank = np.arange(len(gid)) - start[gid]
    keep = rank < K
    ent = np.zeros((int(keep.sum()), 2), dtype=np.uint16)
    ent[:, 0] = w[keep]
    ent[:, 1] = quant(-np.log(cnt[keep] / tot[gid[keep]]))
    g2 = gid[keep]
    first = np.zeros(len(tot) + 1, dtype=np.uint32)
    first[1:] = np.cumsum(np.bincount(g2, minlength=len(tot)))
    return c[start], first, ent


def build_skip(train, V, K=64):
    tok = np.ascontiguousarray(train).astype(np.int64)
    firsts, keys, ents, dirs = [], [], [], []
    for typ in range(3):
        if typ == 0:
            ctx, nxt = tok[:-2], tok[2:]
        elif typ == 1:
            ctx, nxt = tok[:-3] * V + tok[2:-1], tok[3:]
        else:
            ctx, nxt = tok[:-3] * V + tok[1:-2], tok[3:]
        cu, first, ent = _lists(ctx, nxt, V, K)
        if typ == 0:                                             # direct table over the vocabulary
            f0 = np.zeros(V + 1, dtype=np.uint32)
            n = np.zeros(V, dtype=np.int64)
            n[cu] = np.diff(first.astype(np.int64))
            f0[1:] = np.cumsum(n)
            firsts.append(f0); keys.append(np.zeros(1, dtype=np.uint32)); dirs.append(np.zeros(V + 1, dtype=np.uint32))
        else:
            firsts.append(first); keys.append(cu.astype(np.uint32))
            dirs.append(np.searchsorted(cu, np.arange(V + 1, dtype=np.int64) * V).astype(np.uint32))
        ents.append(ent)
    return tuple(firsts), tuple(keys), tuple(ents), tuple(dirs)


def skip_bytes(sk):
    return int(sum(a.nbytes for part in sk for a in part))


def skip_dir(tag):
    return os.path.join(ROOT, "data", "idx_n7", f"{tag}_skip")


def save_skip(sk, path):
    os.makedirs(path, exist_ok=True)
    for name, part in zip(("first", "keys", "ent", "dir"), sk):
        for typ, a in enumerate(part):
            np.save(os.path.join(path, f"{name}{typ}.npy"), a)


def load_skip(path):
    return tuple(tuple(np.ascontiguousarray(np.load(os.path.join(path, f"{name}{typ}.npy"))) for typ in range(3))
                 for name in ("first", "keys", "ent", "dir"))
