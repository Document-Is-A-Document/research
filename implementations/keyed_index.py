"""Successor lists filed under an arbitrary context key (worker n3, EXP-N3).

The literal index of escape_lm keys successor lists by the last 1-3 tokens. Here the key is any 64-bit function of
the context: a product-quantised code of a network state (the "neural key"), or a hash of a token / word-class
pattern with gaps (the non-neural controls: skip-grams, class n-grams). Everything downstream (lists, candidate
slots, per-candidate features) is the same code for every kind of key, so the arms differ only in the key.

build_keyed_lists(keys, nxt, V, top)        -> (ck, nt, ls, lc): rows sorted by key, successors by count
concat_levels(levels)                       -> (xk, xn, xl, xc, xoff): several lists in one set of arrays
pattern_keys(tok, cls, pat_*)               -> uint64 [N, n_lev] keys of token/class patterns at every position
batch_keyed_shortlists(x, qk, m, c, R, ...) -> cand, feat, lev, src, xf for every position of a batch

Candidate set of a position (always m distinct tokens, the head is set-based):
  the first m-c candidates of the literal index (escape_lm order: longest context first),
  then up to c tokens from the keyed lists (level 0 first, each list by count) that are not among those
  (optionally only rows with at least a minimum count / share),
  then literal candidates m-c+1, ... until the set has m tokens.
Per candidate w:
  feat, lev : literal log-share and context order if w is among the first m literal candidates, else 0 and lev = 4
  src       : 0 = literal slot, 1 + l = taken from keyed level l
  xf[3l..]  : for every keyed level l, whether w is among the first R successors of the position's key at that
              level, and if so its log share and log(1 + count) there (zeros otherwise). Computed for EVERY
              candidate, literal or keyed.
Only tokens at positions <= t and keys of positions <= t are read for position t.
"""
import numpy as np
from numba import njit, prange
from escape_cache_lm import _index_cands

NOKEY = np.uint64(0xFFFFFFFFFFFFFFFF)       # "no key at this level for this position" (never looked up)
KEY_BITS = 50                               # keys are < 2**50: hashes are truncated, small integer keys pass unchanged
NXF = 3                                     # features per keyed level: found, log share, log(1 + count)
_PU = np.uint64(0x9E3779B97F4A7C15)
_MU = np.uint64(0xBF58476D1CE4E5B9)


def build_keyed_lists(keys, nxt, V, top=0):
    """keys: uint64 [N] (< 2**50) context key of each position, nxt: [N] the token that followed it.
    Returns ck (uint64 key of each row), nt (int32 successor), ls (float32 log share = log(count / all counts of the
    key)), lc (float32 log(1 + count)). Rows are sorted by key; within a key by count descending, ties by token id.
    top > 0 keeps only the first `top` rows of every key (shares still refer to the key's full total)."""
    bt = max(1, int(np.ceil(np.log2(V))))
    assert KEY_BITS + bt <= 64
    keys = np.asarray(keys, dtype=np.uint64)
    assert len(keys) == len(nxt)
    if len(keys) == 0:
        return (np.zeros(0, np.uint64), np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.float32))
    assert int(keys.max()) < (1 << KEY_BITS), "keys must be below 2**50 (use trunc_key)"
    comp = (keys << np.uint64(bt)) | np.asarray(nxt).astype(np.uint64)
    comp.sort()
    new = np.empty(len(comp), dtype=bool)
    new[0] = True
    np.not_equal(comp[1:], comp[:-1], out=new[1:])
    first = np.flatnonzero(new)
    del new
    pair = comp[first]
    cnt = np.diff(np.r_[first, len(comp)]).astype(np.int64)
    del comp, first
    ukey = pair >> np.uint64(bt)
    tok = (pair & np.uint64((1 << bt) - 1)).astype(np.int32)
    del pair
    gnew = np.r_[True, ukey[1:] != ukey[:-1]]
    gstart = np.flatnonzero(gnew)
    gid = np.cumsum(gnew) - 1
    tot = np.add.reduceat(cnt.astype(np.float64), gstart)
    # order within a key: count descending, then token id (rows are already grouped by key and sorted by token)
    o = np.argsort((gid.astype(np.uint64) << np.uint64(32)) | (np.uint64(0xFFFFFFFF) - cnt.astype(np.uint64)), kind="stable")
    ukey, tok, cnt, gid = ukey[o], tok[o], cnt[o], gid[o]
    del o
    if top:
        keep = (np.arange(len(ukey)) - gstart[gid]) < top
        ukey, tok, cnt, gid = ukey[keep], tok[keep], cnt[keep], gid[keep]
    ls = np.log(cnt / tot[gid]).astype(np.float32)
    lc = np.log1p(cnt.astype(np.float64)).astype(np.float32)
    return np.ascontiguousarray(ukey), np.ascontiguousarray(tok), ls, lc


def concat_levels(levels):
    """levels: list of (ck, nt, ls, lc) -> (xk, xn, xl, xc, xoff); level l occupies rows xoff[l]:xoff[l+1]."""
    if not levels:
        return (np.zeros(0, np.uint64), np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.float32),
                np.zeros(1, np.int64))
    xoff = np.cumsum([0] + [len(l[0]) for l in levels]).astype(np.int64)
    return (np.concatenate([l[0] for l in levels]), np.concatenate([l[1] for l in levels]),
            np.concatenate([l[2] for l in levels]), np.concatenate([l[3] for l in levels]), xoff)


def no_levels():
    return concat_levels([])


# ---- keys of token / class patterns (non-neural controls) -----------------------------------------------------------
def make_patterns(spec):
    """spec: list of levels, each a list of (offset <= 0, kind) with kind 't' (token id) or 'c' (class id of the token);
    offset 0 is the current token x[t]. Returns flat arrays (pat_off, pat_kind, pat_start) for the numba routines.
    Example: [[(-2, 't'), (0, 't')]] is the skip-gram context (x[t-2], *, x[t])."""
    off, kind, start = [], [], [0]
    for lv in spec:
        assert len(lv) > 0
        for o, k in lv:
            assert o <= 0 and k in ("t", "c")
            off.append(-o); kind.append(1 if k == "c" else 0)
        start.append(len(off))
    return np.asarray(off, np.int64), np.asarray(kind, np.int64), np.asarray(start, np.int64)


def parse_patterns(text):
    """'t-2,t0;c-2,c-1,t0' -> [[(-2,'t'),(0,'t')], [(-2,'c'),(-1,'c'),(0,'t')]] (levels separated by ';')."""
    spec = []
    for lv in text.split(";"):
        spec.append([(int(e[1:]), e[0]) for e in lv.split(",")])
        assert all(o <= 0 for o, _ in spec[-1])
    return spec


@njit(cache=True)
def _pat_key(tok, t, l, cls, pat_off, pat_kind, pat_start):
    h = np.uint64(0)
    for j in range(pat_start[l], pat_start[l + 1]):
        s = t - pat_off[j]
        if s < 0:
            return NOKEY
        v = tok[s]
        if pat_kind[j] == 1:
            v = cls[v]
        h = h * _PU + (np.uint64(v) + np.uint64(1) + (np.uint64(pat_kind[j]) << np.uint64(20)) + (np.uint64(pat_off[j]) << np.uint64(24)))
    h = h + np.uint64(pat_start[l + 1] - pat_start[l])     # depends on the pattern only, not on its level number
    h = h ^ (h >> np.uint64(31))
    h = h * _MU
    h = h ^ (h >> np.uint64(29))
    return h >> np.uint64(64 - KEY_BITS)


@njit(parallel=True, cache=True)
def pattern_keys(tok, cls, pat_off, pat_kind, pat_start):
    """tok [N] -> uint64 [N, n_lev]: key of every pattern for the context ending at each position (NOKEY where the
    pattern reaches before the start of the array)."""
    N = tok.shape[0]
    n_lev = pat_start.shape[0] - 1
    out = np.empty((N, n_lev), dtype=np.uint64)
    for t in prange(N):
        for l in range(n_lev):
            out[t, l] = _pat_key(tok, t, l, cls, pat_off, pat_kind, pat_start)
    return out


@njit(parallel=True, cache=True)
def pattern_keys_batch(x, cls, pat_off, pat_kind, pat_start):
    """x [B, T] -> uint64 [B, T, n_lev]; every row is its own context (nothing before the window start is read)."""
    B, T_ = x.shape
    n_lev = pat_start.shape[0] - 1
    out = np.empty((B, T_, n_lev), dtype=np.uint64)
    for b in prange(B):
        for t in range(T_):
            for l in range(n_lev):
                out[b, t, l] = _pat_key(x[b], t, l, cls, pat_off, pat_kind, pat_start)
    return out


# ---- candidates and features ----------------------------------------------------------------------------------------
@njit(cache=True)
def _pos_keyed(toks, t, qk, m, c, R, min_lc, min_ls, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, xk, xn, xl, xc, xoff,
               stamp, bpos, seen, xs, xv, xcv, bc, bf, bl, ex, exl, cand, feat, lev, src, xf):
    """candidates and features of ONE position t (reads toks[0..t] and the keys qk [n_lev] of position t only).
    stamp, bpos, seen [V], xs, xv, xcv [n_lev, V], bc, bf, bl [m], ex, exl [c]: scratch arrays that persist between
    positions (stamp ids are the position numbers, so t must not repeat within one use of the scratch arrays).
    cand, feat, lev, src [m] and xf [m, 3 n_lev] are the outputs. Used by the batch routine below and by the decoding
    engine (implementations/tiny_infer_keyed.py), so both see the same candidates."""
    n_lev = xoff.shape[0] - 1
    ml = m - c
    nb = _index_cands(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, bpos, bc, bf, bl)
    ke = 0
    for l in range(n_lev):
        q = qk[l]
        if q == NOKEY:
            continue
        lo = xoff[l]; hi = xoff[l + 1]
        i = lo + np.searchsorted(xk[lo:hi], q)
        j = i
        while j < hi and xk[j] == q and j < i + R:
            w = xn[j]
            xs[l, w] = t; xv[l, w] = xl[j]; xcv[l, w] = xc[j]
            if ke < c and xc[j] >= min_lc and xl[j] >= min_ls and seen[w] != t and not (stamp[w] == t and bpos[w] < ml):
                seen[w] = t; ex[ke] = w; exl[ke] = l; ke += 1
            j += 1
    k = 0
    for i in range(min(ml, nb)):                          # the best literal candidates
        w = bc[i]
        seen[w] = t; cand[k] = w; src[k] = 0; k += 1
    for i in range(ke):                                   # keyed candidates
        cand[k] = ex[i]; src[k] = 1 + exl[i]; k += 1
    for i in range(ml, nb):                               # further literal candidates until the set is full
        if k >= m:
            break
        w = bc[i]
        if seen[w] != t:
            seen[w] = t; cand[k] = w; src[k] = 0; k += 1
    w = 0
    while k < m:                                          # only if the literal index has fewer than m tokens (toy vocabularies)
        if seen[w] != t:
            seen[w] = t; cand[k] = w; src[k] = 0; k += 1
        w += 1
    for j in range(m):
        w = cand[j]
        if stamp[w] == t:
            feat[j] = bf[bpos[w]]; lev[j] = bl[bpos[w]]
        else:
            feat[j] = 0.0; lev[j] = 4
        for l in range(n_lev):
            if xs[l, w] == t and qk[l] != NOKEY:
                xf[j, NXF * l] = 1.0; xf[j, NXF * l + 1] = xv[l, w]; xf[j, NXF * l + 2] = xcv[l, w]
            else:
                xf[j, NXF * l] = 0.0; xf[j, NXF * l + 1] = 0.0; xf[j, NXF * l + 2] = 0.0


@njit(cache=True)
def _row_keyed(toks, qk, m, c, R, min_lc, min_ls, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, xk, xn, xl, xc, xoff,
               cand, feat, lev, src, xf):
    T_ = toks.shape[0]
    n_lev = xoff.shape[0] - 1
    stamp = np.full(V, -1, dtype=np.int64); bpos = np.zeros(V, dtype=np.int64)
    seen = np.full(V, -1, dtype=np.int64)
    xs = np.full((max(n_lev, 1), V), -1, dtype=np.int64)
    xv = np.zeros((max(n_lev, 1), V), dtype=np.float32); xcv = np.zeros((max(n_lev, 1), V), dtype=np.float32)
    bc = np.zeros(m, dtype=np.int64); bf = np.zeros(m, dtype=np.float32); bl = np.zeros(m, dtype=np.int64)
    ex = np.zeros(max(c, 1), dtype=np.int64); exl = np.zeros(max(c, 1), dtype=np.int64)
    for t in range(T_):                                   # everything below reads toks[0..t] and qk[t] only
        _pos_keyed(toks, t, qk[t], m, c, R, min_lc, min_ls, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, xk, xn, xl, xc, xoff,
                   stamp, bpos, seen, xs, xv, xcv, bc, bf, bl, ex, exl, cand[t], feat[t], lev[t], src[t], xf[t])


@njit(parallel=True, cache=True)
def batch_keyed_shortlists(x, qk, m, c, R, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, xk, xn, xl, xc, xoff,
                           min_lc=0.0, min_ls=-1e30):
    """x [B,T] int64, qk [B,T,n_lev] uint64 -> cand [B,T,m] (m distinct tokens), feat, lev (0..4), src (0 = literal,
    1 + level), xf [B,T,m,3*n_lev]. c = slots reserved for keyed candidates, R = rows read per keyed list.
    min_lc, min_ls: a keyed row can become a CANDIDATE only if its log(1 + count) >= min_lc and its log share >= min_ls
    (defaults: no restriction); features are computed for all rows read."""
    B, T_ = x.shape
    n_lev = xoff.shape[0] - 1
    cand = np.zeros((B, T_, m), dtype=np.int64); feat = np.zeros((B, T_, m), dtype=np.float32)
    lev = np.zeros((B, T_, m), dtype=np.int64); src = np.zeros((B, T_, m), dtype=np.int64)
    xf = np.zeros((B, T_, m, NXF * max(n_lev, 1)), dtype=np.float32)
    for b in prange(B):
        _row_keyed(x[b], qk[b], m, c, R, np.float32(min_lc), np.float32(min_ls), V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, xk, xn, xl, xc, xoff,
                   cand[b], feat[b], lev[b], src[b], xf[b])
    return cand, feat, lev, src, xf
