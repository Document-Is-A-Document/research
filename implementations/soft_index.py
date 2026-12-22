"""Successor index with WEIGHTED successors (task n4: teacher-compiled soft index).

The project's hard index (escape_lm.build_index) lists, for every context of 1..3 tokens seen in the index corpus,
the tokens that followed it, most frequent first, with the log of their count share. Here every corpus position t
contributes a weighted SET of successors instead of the one token that followed:

    soft   : the teacher's K most probable next tokens at position t with their probabilities (expected counts)
    mixed  : (1 - lam) * teacher + lam * [the token that actually followed]
    raw    : the token that actually followed, weight 1 (a hard index with raw counts at every level; the control
             that separates "soft labels" from "raw instead of continuation counts": the project's standard index
             uses raw counts only at the 3-token-context level and Kneser-Ney continuation counts below)

    weight(c, w) = sum over positions t whose last n-1 tokens are c of the weight of w at t
    share(c, w)  = weight(c, w) / (number of positions whose last n-1 tokens are c)

The output has exactly the layout of escape_lm.build_index (ck2,nt2,ls2, ck3,nt3,ls3, ck4,nt4,ls4, unigram order,
unigram log share): keys = ngram.keys_at of the context, successors by decreasing weight, ls = log share. So
escape_lm.batch_shortlists, the Head model and the compiled engines read it unchanged, and decoding cost is the same.
Lists are cut to `top` entries per context (the lookup never reads more than m) and entries below `min_w` are dropped.
Memory: the aggregation is done in `parts` passes over disjoint ranges of the context key, each pass in chunks merged
into a running sorted table (the merge is worker p3's lean_index._merge idea, extended to weights).
"""
import numpy as np
from ngram import keys_at, _mix, _P


def _pair_key(ck, w):
    with np.errstate(over="ignore"):
        return _mix(ck * _P + (w.astype(np.uint64) + np.uint64(1)))


def _reduce(pk, ck, nt, ws):
    """sort rows by pair key and sum the weights of equal pairs."""
    o = np.argsort(pk, kind="stable")
    pk = pk[o]
    st = np.flatnonzero(np.r_[True, pk[1:] != pk[:-1]])
    return pk[st], ck[o][st], nt[o][st], np.add.reduceat(ws[o].astype(np.float64), st)


def _merge(A, B):
    """A, B: (sorted unique pair keys, ck, nt, weight sums) -> merged, weights of common pairs added."""
    ka, kb = A[0], B[0]
    i = np.searchsorted(ka, kb)
    ic = np.minimum(i, max(len(ka) - 1, 0))
    found = ka[ic] == kb if len(ka) else np.zeros(len(kb), dtype=bool)
    A[3][ic[found]] += B[3][found]
    new = ~found
    nn = int(new.sum())
    if nn == 0:
        return A
    at = i[new] + np.arange(nn, dtype=np.int64)
    old = np.ones(len(ka) + nn, dtype=bool)
    old[at] = False
    out = []
    for a, b in zip(A, B):
        o = np.empty(len(a) + nn, dtype=a.dtype)
        o[at] = b[new]
        o[old] = a
        out.append(o)
    return tuple(out)


def weighted_level(tok, n_index, ctx_len, rows_fn, V, top=64, min_w=0.0, parts=1, chunk=2_000_000):
    """One level of the index. rows_fn(s, e) -> (rel [R] int64, succ [R] int, w [R] float): weighted successors of the
    stream positions s + rel (positions s .. e-1; e <= n_index - 1 so that the successor lies inside the index region).
    Returns ck (uint64, ascending), nt (int32), ls (float32 log share), and the number of entries before pruning."""
    SENT = np.int32(V)                                         # pseudo-successor counting the occurrences of a context
    lo_t, hi_t = ctx_len - 1, n_index - 1                      # contexts end at t in [lo_t, hi_t)
    outs, n_before = [], 0
    for part in range(parts):
        acc = None
        for s in range(lo_t, hi_t, chunk):
            e = min(hi_t, s + chunk)
            ckp = keys_at(tok, np.arange(s, e, dtype=np.int64), ctx_len)
            sel = None
            if parts > 1:
                sel = (ckp >> np.uint64(40)) % np.uint64(parts) == np.uint64(part)   # a range-free split by key bits
            rel, succ, w = rows_fn(s, e)
            if sel is not None:
                k = sel[rel]
                rel, succ, w = rel[k], succ[k], w[k]
                cs = ckp[sel]
            else:
                cs = ckp
            ck = np.concatenate([ckp[rel], cs])
            nt = np.concatenate([np.asarray(succ, dtype=np.int32), np.full(len(cs), SENT, dtype=np.int32)])
            ws = np.concatenate([np.asarray(w, dtype=np.float32), np.ones(len(cs), dtype=np.float32)])
            run = _reduce(_pair_key(ck, nt), ck, nt, ws)
            acc = run if acc is None else _merge(acc, run)
        _, ck, nt, ws = acc
        del acc
        o = np.lexsort((-ws, ck))                              # by context; within it by decreasing weight
        ck, nt, ws = ck[o], nt[o], ws[o]
        del o
        newc = np.r_[True, ck[1:] != ck[:-1]]
        grp = np.cumsum(newc) - 1                              # context number of every row
        is_s = nt == SENT
        occ = np.zeros(int(grp[-1]) + 1)
        occ[grp[is_s]] = ws[is_s]                              # occurrences of each context (every context has a sentinel)
        ck, nt, ws, grp = ck[~is_s], nt[~is_s], ws[~is_s], grp[~is_s]
        n_before += len(ck)
        newc = np.r_[True, grp[1:] != grp[:-1]] if len(grp) else np.zeros(0, dtype=bool)
        rank = np.arange(len(ck)) - np.flatnonzero(newc)[np.cumsum(newc) - 1] if len(ck) else np.zeros(0, dtype=np.int64)
        keep = (ws >= min_w) & (rank < top)                    # lists are sorted by decreasing weight: a prefix is kept
        ls = np.log(np.maximum(ws[keep], 1e-30) / occ[grp[keep]]).astype(np.float32)
        outs.append((ck[keep], nt[keep], ls))
        del ck, nt, ws, grp, keep, rank, newc, is_s
    if parts == 1:
        return outs[0][0], outs[0][1], outs[0][2], n_before
    ck = np.concatenate([o[0] for o in outs]); nt = np.concatenate([o[1] for o in outs]); ls = np.concatenate([o[2] for o in outs])
    o = np.argsort(ck, kind="stable")                         # stable: keeps the weight order inside each context
    return ck[o], nt[o], ls[o], n_before


def unigram_fill(tok, n_index, V):
    cnt = np.bincount(np.asarray(tok[:n_index]), minlength=V).astype(np.float64)
    order_u = np.argsort(-cnt, kind="stable")
    order_u = order_u[cnt[order_u] > 0].astype(np.int32)
    return order_u, np.log(cnt[order_u] / cnt.sum()).astype(np.float32)


def rows_hard(tok):
    def f(s, e):
        return np.arange(e - s, dtype=np.int64), np.asarray(tok[s + 1:e + 1]).astype(np.int32), np.ones(e - s, dtype=np.float32)
    return f


def rows_soft(tok, t_ids, t_p, k_use=16, p_src=0.0, lam=0.0, offset=0):
    """Teacher rows: t_ids/t_p [N,K] (row i = distribution of the token after stream position offset+i), the first
    k_use columns, entries with probability >= p_src. lam > 0 adds the token that actually followed with weight lam
    and scales the teacher by 1 - lam (the mixed index)."""
    def f(s, e):
        ids = np.asarray(t_ids[s - offset:e - offset, :k_use]).astype(np.int32)
        p = np.asarray(t_p[s - offset:e - offset, :k_use]).astype(np.float32)
        ok = p >= max(p_src, 1e-12)
        rel = np.broadcast_to(np.arange(e - s, dtype=np.int64)[:, None], ids.shape)[ok]
        succ, w = ids[ok], p[ok]
        if lam > 0:
            rel = np.concatenate([rel, np.arange(e - s, dtype=np.int64)])
            succ = np.concatenate([succ, np.asarray(tok[s + 1:e + 1]).astype(np.int32)])
            w = np.concatenate([w * np.float32(1 - lam), np.full(e - s, lam, dtype=np.float32)])
        return rel, succ, w
    return f


def build_weighted_index(tok, n_index, V, rows_fn, top=64, min_w=0.0, parts=(1, 1, 1), chunk=2_000_000, verbose=False):
    """Index in the layout of escape_lm.build_index from weighted successors. min_w / parts may be per-level tuples
    (contexts of 1, 2, 3 tokens). Returns (IDX, entries before pruning per level)."""
    import time
    mw = min_w if isinstance(min_w, (tuple, list)) else (min_w,) * 3
    IDX, nb = [], []
    for li, c in enumerate((1, 2, 3)):
        t0 = time.time()
        ck, nt, ls, n0 = weighted_level(tok, n_index, c, rows_fn, V, top, mw[li], parts[li], chunk)
        IDX += [ck, nt, ls]; nb.append(n0)
        if verbose:
            print(f"level ctx={c}: {len(ck)} entries kept of {n0}, {time.time() - t0:.0f} s", flush=True)
    IDX += list(unigram_fill(tok, n_index, V))
    return IDX, nb


def trim_index(IDX, m):
    """Keep the first m successors of every context (the lookup of escape_lm._one never reads beyond them)."""
    out = []
    for li in range(3):
        ck, nt, ls = IDX[3 * li:3 * li + 3]
        first = np.flatnonzero(np.r_[True, ck[1:] != ck[:-1]])
        grp = np.cumsum(np.r_[True, ck[1:] != ck[:-1]]) - 1
        keep = np.arange(len(ck)) - first[grp] < m
        out += [ck[keep], nt[keep], ls[keep]]
    return out + list(IDX[9:])


def index_stats(IDX):
    """entries and contexts per level, bytes (as stored: 8-byte key, 4-byte token, 4-byte log share per entry)."""
    R = {"entries": [], "contexts": [], "bytes": int(sum(a.nbytes for a in IDX))}
    for li in range(3):
        ck = IDX[3 * li]
        R["entries"].append(int(len(ck)))
        R["contexts"].append(int((ck[1:] != ck[:-1]).sum() + 1) if len(ck) else 0)
    return R
