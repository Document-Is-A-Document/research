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


def _reduce(pk, ck, nt, ws, rep):
    """sort rows by pair key and sum the weights of equal pairs (rep: a stream position where the context ends)."""
    o = np.argsort(pk, kind="stable")
    pk = pk[o]
    st = np.flatnonzero(np.r_[True, pk[1:] != pk[:-1]])
    return pk[st], ck[o][st], nt[o][st], np.add.reduceat(ws[o].astype(np.float64), st), rep[o][st]


def _merge(A, B):
    """A, B: (sorted unique pair keys, ck, nt, weight sums, rep) -> merged, weights of common pairs added."""
    if A is None:
        return B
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


def _aggregate(tok, n_index, ctx_len, rows_fn, V, part=0, parts=1, chunk=2_000_000, lo_t=None):
    """Expected successor counts of the contexts of ctx_len tokens that end at stream positions lo_t .. n_index-2
    (the successor lies inside the index region), restricted to the contexts of one key partition.
    Returns (ck, nt, ws, rep) for the distinct (context, successor) pairs, in pair-key order; the pseudo-successor
    V carries the number of occurrences of each context. rep = a position where the context ends."""
    SENT = np.int32(V)
    lo_t = ctx_len - 1 if lo_t is None else lo_t
    hi_t = n_index - 1
    acc = None
    for s in range(lo_t, hi_t, chunk):
        e = min(hi_t, s + chunk)
        posn = np.arange(s, e, dtype=np.int64)
        ckp = keys_at(tok, posn, ctx_len)
        rel, succ, w = rows_fn(s, e)
        if parts > 1:
            sel = (ckp >> np.uint64(40)) % np.uint64(parts) == np.uint64(part)      # a split by key bits
            k = sel[rel]
            rel, succ, w = rel[k], succ[k], w[k]
            srel = np.flatnonzero(sel)
        else:
            srel = np.arange(e - s, dtype=np.int64)
        ck = np.concatenate([ckp[rel], ckp[srel]])
        nt = np.concatenate([np.asarray(succ, dtype=np.int32), np.full(len(srel), SENT, dtype=np.int32)])
        ws = np.concatenate([np.asarray(w, dtype=np.float32), np.ones(len(srel), dtype=np.float32)])
        rep = (np.concatenate([rel, srel]) + s).astype(np.uint32)
        acc = _merge(acc, _reduce(_pair_key(ck, nt), ck, nt, ws, rep))
    return acc[1:]


def _finish_multi(ck, nt, ws, V, top, min_ws, norm="occurrences"):
    """Distinct (context, successor, weight) rows -> the stored level, once per threshold in min_ws (one sort):
    contexts ascending, successors by decreasing weight, at most `top` per context, weights >= min_w; ls = log share.
    norm="occurrences": share = weight / occurrences of the context (the pseudo-successor V must be present);
    norm="list": share = weight / sum of the weights of the context's successors (before trimming).
    Returns ([(ck, nt, ls) per threshold], entries before pruning)."""
    o = np.lexsort((-ws, ck))                                  # by context; within it by decreasing weight
    ck, nt, ws = ck[o], nt[o], ws[o]
    del o
    grp = np.cumsum(np.r_[True, ck[1:] != ck[:-1]]) - 1        # context number of every row
    is_s = nt == np.int32(V)
    if norm == "occurrences":
        den = np.zeros(int(grp[-1]) + 1)
        den[grp[is_s]] = ws[is_s]
    ck, nt, ws, grp = ck[~is_s], nt[~is_s], ws[~is_s], grp[~is_s]
    if norm == "list":
        den = np.bincount(grp, weights=ws)
    newc = np.r_[True, grp[1:] != grp[:-1]] if len(grp) else np.zeros(0, dtype=bool)
    rank = np.arange(len(ck)) - np.flatnonzero(newc)[np.cumsum(newc) - 1] if len(ck) else np.zeros(0, dtype=np.int64)
    ls = np.log(np.maximum(ws, 1e-30) / den[grp]).astype(np.float32)
    inside = rank < top
    del rank, newc, grp
    out = []
    for mw in min_ws:
        keep = inside & (ws >= mw)                             # lists are sorted by decreasing weight: a prefix is kept
        out.append((ck[keep], nt[keep], ls[keep]))
    return out, len(ck)


def _finish(ck, nt, ws, V, top, min_w, norm="occurrences"):
    out, n = _finish_multi(ck, nt, ws, V, top, [min_w], norm)
    return (*out[0], n)


def _concat_levels(outs):
    if len(outs) == 1:
        return outs[0][0], outs[0][1], outs[0][2]
    ck = np.concatenate([o[0] for o in outs]); nt = np.concatenate([o[1] for o in outs]); ls = np.concatenate([o[2] for o in outs])
    o = np.argsort(ck, kind="stable")                         # stable: keeps the weight order inside each context
    return ck[o], nt[o], ls[o]


def weighted_level(tok, n_index, ctx_len, rows_fn, V, top=64, min_w=0.0, parts=1, chunk=2_000_000):
    """One level with RAW expected counts. rows_fn(s, e) -> (rel [R] int64, succ [R] int, w [R] float): weighted
    successors of the stream positions s + rel (positions s .. e-1).
    Returns ck (uint64, ascending), nt (int32), ls (float32 log share), and the number of entries before pruning."""
    outs, n_before = [], 0
    for part in range(parts):
        ck, nt, ws, _ = _aggregate(tok, n_index, ctx_len, rows_fn, V, part, parts, chunk)
        r = _finish(ck, nt, ws, V, top, min_w)
        outs.append(r[:3]); n_before += r[3]
    return (*_concat_levels(outs), n_before)


def _derive(tok, ck, nt, ws, rep, ctx_len, V):
    """From the raw expected counts of contexts of ctx_len tokens: rows for the contexts one token shorter,
    weight min(1, E) per (longer context, successor): the soft form of the Kneser-Ney continuation count
    N1+(. c w) = number of distinct one-token-longer contexts after which w was seen (E >= 1 for a seen hard successor)."""
    ns = nt != np.int32(V)
    sk = keys_at(tok, rep[ns].astype(np.int64), ctx_len - 1)
    return _reduce(_pair_key(sk, nt[ns]), sk, nt[ns], np.minimum(ws[ns], 1.0), rep[ns])


def build_soft_cont_index(tok, n_index, V, rows_fn, unigram, top=64, min_w=(0.0, 0.0, 0.0), parts=(1, 2), chunk=2_000_000, verbose=False):
    """The exact generalisation of the project's standard index (escape_lm.build_index) to weighted successors:
        contexts of 3 tokens : raw expected counts E3(c, w), share = E3 / occurrences of c
        contexts of 2 tokens : W2(c, w) = sum over the distinct 3-token contexts (u c) of min(1, E3((u c), w))
        contexts of 1 token  : W1(c, w) = sum over the distinct 2-token contexts (u c) of min(1, E2((u c), w))
        (W shares are normalised over the context's list, as the standard index does with continuation counts)
    With one-hot rows (rows_hard) every array equals the standard index (tests). `unigram` = (order, log share)
    arrays of the fill, taken from the standard index of the same corpus. parts = (partitions of the 2-token, of the
    3-token aggregation). min_w = thresholds for the contexts of (1, 2, 3) tokens: entries whose aggregated weight is
    below them are dropped (pruning happens after the lower levels were derived from the unpruned counts).
    min_w may also be a LIST of such triples: then one aggregation yields one index per triple.
    Returns (IDX, entries before pruning), or a list of IDX and the entries before pruning."""
    import time
    t0 = time.time()
    many = isinstance(min_w[0], (tuple, list))
    MW = list(min_w) if many else [min_w]
    lv3, d2, nb3 = [[] for _ in MW], None, 0
    for part in range(parts[1]):
        ck, nt, ws, rep = _aggregate(tok, n_index, 3, rows_fn, V, part, parts[1], chunk)
        d2 = _merge(d2, _derive(tok, ck, nt, ws, rep, 3, V))
        del rep
        r, n3 = _finish_multi(ck, nt, ws, V, top, [mw[2] for mw in MW])
        for i in range(len(MW)):
            lv3[i].append(r[i])
        nb3 += n3
        del r
        del ck, nt, ws
    L4 = [_concat_levels(x) for x in lv3]
    del lv3
    if verbose:
        print(f"3-token contexts: {[len(x[0]) for x in L4]} entries kept of {nb3}, {time.time() - t0:.0f} s", flush=True)
    L3, nb2 = _finish_multi(d2[1], d2[2], d2[3], V, top, [mw[1] for mw in MW], norm="list")
    del d2
    if verbose:
        print(f"2-token contexts: {[len(x[0]) for x in L3]} entries kept of {nb2}, {time.time() - t0:.0f} s", flush=True)
    d1 = None
    for part in range(parts[0]):
        ck, nt, ws, rep = _aggregate(tok, n_index, 2, rows_fn, V, part, parts[0], chunk, lo_t=2)
        d1 = _merge(d1, _derive(tok, ck, nt, ws, rep, 2, V))
        del ck, nt, ws, rep
    L2, nb1 = _finish_multi(d1[1], d1[2], d1[3], V, top, [mw[0] for mw in MW], norm="list")
    if verbose:
        print(f"1-token contexts: {[len(x[0]) for x in L2]} entries kept of {nb1}, {time.time() - t0:.0f} s", flush=True)
    out = [[L2[i][0], L2[i][1], L2[i][2], L3[i][0], L3[i][1], L3[i][2], L4[i][0], L4[i][1], L4[i][2], unigram[0], unigram[1]] for i in range(len(MW))]
    return (out if many else out[0]), [nb1, nb2, nb3]


def unigram_fill(tok, n_index, V):
    cnt = np.bincount(np.asarray(tok[:n_index]), minlength=V).astype(np.float64)
    order_u = np.argsort(-cnt, kind="stable")
    order_u = order_u[cnt[order_u] > 0].astype(np.int32)
    return order_u, np.log(cnt[order_u] / cnt.sum()).astype(np.float32)


def rows_hard(tok):
    def f(s, e):
        return np.arange(e - s, dtype=np.int64), np.asarray(tok[s + 1:e + 1]).astype(np.int32), np.ones(e - s, dtype=np.float32)
    return f


def rows_soft(tok, t_ids, t_p=None, k_use=16, p_src=0.0, lam=0.0):
    """Teacher rows. Either arrays t_ids/t_p [N,K] (row i = distribution of the token after stream position i) or,
    with t_p=None, a callable t_ids(s, e) -> (ids [e-s,K], p [e-s,K]) (n4_common.TeacherStore.fetch). The first
    k_use columns are used, entries with probability >= p_src. lam > 0 adds the token that actually followed with
    weight lam and scales the teacher by 1 - lam (the mixed index)."""
    fetch = t_ids if t_p is None else (lambda s, e: (t_ids[s:e], t_p[s:e]))

    def f(s, e):
        ids, p = fetch(s, e)
        ids = np.asarray(ids[:, :k_use]).astype(np.int32)
        p = np.asarray(p[:, :k_use]).astype(np.float32)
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
