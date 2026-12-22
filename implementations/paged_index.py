"""Paged successor index for the two-level short-list head (worker n6).

The unpaged index of escape_lm.build_index is one table per context length. Here the index portion of the stream is
split into GROUPS of position ranges (topic shards, a backbone, or one group holding everything) and every group has
its own tables. A query names the groups that are "in RAM" and gets the candidate list of the UNION of those groups:

  for context length n = 3, 2, 1 (longest first):
      count(w) = sum over loaded groups of the number of positions p in the group with stream[p-n..p-1] = context
                 and stream[p] = w            (raw counts: additive over groups, so paging is exact)
      take the (at most m) most frequent successors (ties: smaller token id first), skipping tokens already listed;
      feature = ln(count(w) / sum_w count(w)), level = n
  then the globally most frequent tokens (a fixed list that is always in RAM), level 0, until m candidates.

With every group loaded this is the candidate list of ONE table built on the whole index portion (tests). It differs
from escape_lm.build_index in one respect: the levels below the longest use raw counts instead of Kneser-Ney
continuation counts, because continuation counts (numbers of distinct left neighbours) do not add up across shards.

build_group_tables(train, V, groups)        -> TAB (per level: keys, next tokens, counts, group offsets)
paged_batch_shortlists(x, pos0, m, V, block, sel, nsel, fixed, *TAB, uni, uls) -> cand, feat, lev
"""
import numpy as np
from numba import njit, prange
from ngram import keys_all

_PU = np.uint64(0x9E3779B97F4A7C15)
_MU = np.uint64(0xBF58476D1CE4E5B9)


def build_group_tables(train, V, groups, log=None):
    """groups: list of int64 arrays [k, 2] of position ranges [lo, hi) of `train`.
    Returns (CK1, NW1, CN1, OFF1, CK2, NW2, CN2, OFF2, CK3, NW3, CN3, OFF3): for context length L, group g owns rows
    OFF_L[g] : OFF_L[g+1], sorted by (context key, next token); CN = count of that (context, next token) in the group."""
    train = np.ascontiguousarray(train)
    TAB = []
    for L in (1, 2, 3):
        keys = keys_all(train, L)                       # keys[i] = key of the L-gram ending at position i + L - 1
        cks, nws, cns, off = [], [], [], [0]
        for g in groups:
            g = np.asarray(g, dtype=np.int64).reshape(-1, 2)
            if len(g) == 1:
                lo, hi = max(int(g[0, 0]), L), int(g[0, 1])
                ck = keys[lo - L:hi - L]; w = train[lo:hi]
            else:
                pos = np.concatenate([np.arange(max(int(lo), L), int(hi)) for lo, hi in g]) if len(g) else np.zeros(0, np.int64)
                ck = keys[pos - L]; w = train[pos]
            with np.errstate(over="ignore"):
                comb = ck * _PU + w.astype(np.uint64)
            _, first, cnt = np.unique(comb, return_index=True, return_counts=True)
            del comb
            ck, w = ck[first], w[first]
            o = np.lexsort((w, ck))
            cks.append(ck[o]); nws.append(w[o].astype(np.uint16)); cns.append(cnt[o].astype(np.uint32))
            off.append(off[-1] + len(o))
        TAB += [np.concatenate(cks), np.concatenate(nws), np.concatenate(cns), np.asarray(off, dtype=np.int64)]
        del keys, cks, nws, cns
        if log:
            log(f"level {L}: {off[-1]} rows in {len(groups)} groups")
    return tuple(TAB)


def table_bytes(TAB, groups=None):
    """bytes of the rows of the given groups (all groups if None): 8 (key) + 2 (token) + 4 (count) per row."""
    n = 0
    for L in range(3):
        off = TAB[4 * L + 3]
        n += int(off[-1]) if groups is None else int(sum(off[g + 1] - off[g] for g in groups))
    return 14 * n


def unigram_fill(train, V):
    """tokens by frequency in the index portion (most frequent first) and their log shares: the always-loaded tail of every list."""
    c = np.bincount(train, minlength=V).astype(np.float64)
    order = np.argsort(-c, kind="stable").astype(np.int32)
    return order, np.log(np.maximum(c[order], 0.5) / c.sum()).astype(np.float32)


@njit(cache=True, inline="always")
def _key(toks, t, n):
    h = np.uint64(0)
    for j in range(n - 1, -1, -1):
        h = h * _PU + (np.uint64(toks[t - j]) + np.uint64(1))
    h = h + np.uint64(n)
    h = h ^ (h >> np.uint64(31))
    h = h * _MU
    return h ^ (h >> np.uint64(29))


@njit(cache=True, inline="always")
def _lb(a, lo, hi, q):
    while lo < hi:
        mid = (lo + hi) >> 1
        if a[mid] < q:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def paged_one(toks, t, m, V, groups, ng, CK1, NW1, CN1, OFF1, CK2, NW2, CN2, OFF2, CK3, NW3, CN3, OFF3, uni, uls,
              acc, touched, comp, stamp, sid, cand, feat, lev):
    """candidate list for the token after position t of `toks` from the union of groups[:ng]. Returns the number of
    table rows read (a measure of lookup work)."""
    c = 0
    rows = 0
    for n in (3, 2, 1):
        if t - n + 1 < 0:
            continue
        if n == 3:
            CK, NW, CN, OFF = CK3, NW3, CN3, OFF3
        elif n == 2:
            CK, NW, CN, OFF = CK2, NW2, CN2, OFF2
        else:
            CK, NW, CN, OFF = CK1, NW1, CN1, OFF1
        q = _key(toks, t, n)
        nt = 0
        total = 0
        for gi in range(ng):
            g = groups[gi]
            hi = OFF[g + 1]
            i = _lb(CK, OFF[g], hi, q)
            while i < hi and CK[i] == q:
                w = NW[i]
                if acc[w] == 0:
                    touched[nt] = w; nt += 1
                acc[w] += CN[i]; total += CN[i]
                i += 1; rows += 1
        if nt == 0:
            continue
        for i in range(nt):
            w = touched[i]
            comp[i] = acc[w] * V + (V - 1 - w)           # sort key: count descending, token id ascending
            acc[w] = 0
        take = min(m, nt)
        if nt > take:
            top = np.partition(comp[:nt], nt - take)[nt - take:]
        else:
            top = comp[:nt].copy()
        top.sort()
        for i in range(take - 1, -1, -1):
            w = V - 1 - (top[i] % V)
            if stamp[w] != sid:
                stamp[w] = sid
                cand[c] = w; feat[c] = np.log(np.float64(top[i] // V) / np.float64(total)); lev[c] = n
                c += 1
                if c >= m:
                    return rows
    for i in range(uni.shape[0]):
        w = uni[i]
        if stamp[w] != sid:
            stamp[w] = sid
            cand[c] = w; feat[c] = uls[i]; lev[c] = 0
            c += 1
            if c >= m:
                break
    return rows


@njit(parallel=True, cache=True)
def paged_batch_shortlists(x, pos0, m, V, block, sel, nsel, fixed, CK1, NW1, CN1, OFF1, CK2, NW2, CN2, OFF2, CK3, NW3, CN3, OFF3, uni, uls):
    """x[B, T] token windows; pos0[b] = stream position of x[b, 0]. The list at (b, t) is for the token at stream
    position pos0[b] + t + 1, which lies in block (pos0[b] + t + 1) // block; the loaded groups are
    sel[block, :nsel[block]] (the last row is used beyond the end: pass a one-row sel for a fixed set) plus `fixed`.
    Returns cand, feat, lev [B, T, m] and rows_read [B, T]."""
    B, T_ = x.shape
    cand = np.zeros((B, T_, m), dtype=np.int64); feat = np.zeros((B, T_, m), dtype=np.float32)
    lev = np.zeros((B, T_, m), dtype=np.int64); rows = np.zeros((B, T_), dtype=np.int64)
    nfix = fixed.shape[0]
    for b in prange(B):
        acc = np.zeros(V, dtype=np.int64); touched = np.zeros(V, dtype=np.int64); comp = np.zeros(V, dtype=np.int64)
        stamp = np.full(V, -1, dtype=np.int64)
        groups = np.zeros(sel.shape[1] + nfix, dtype=np.int64)
        groups[:nfix] = fixed
        last = -1
        ng = nfix
        for t in range(T_):
            j = (pos0[b] + t + 1) // block
            if j >= sel.shape[0]:
                j = sel.shape[0] - 1
            if j != last:
                ng = nfix
                for i in range(nsel[j]):
                    groups[ng] = sel[j, i]; ng += 1
                last = j
            rows[b, t] = paged_one(x[b], t, m, V, groups, ng, CK1, NW1, CN1, OFF1, CK2, NW2, CN2, OFF2, CK3, NW3, CN3, OFF3,
                                   uni, uls, acc, touched, comp, stamp, t, cand[b, t], feat[b, t], lev[b, t])
    return cand, feat, lev, rows
