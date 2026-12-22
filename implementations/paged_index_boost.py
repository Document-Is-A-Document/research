"""Weighted variant of the paged candidate lists (worker n6): the counts of the SELECTED groups are multiplied by an
integer weight before they are added to the counts of the always-loaded groups. With the whole index as the
always-loaded group and the topic shards as the selected ones this is "the full index with the topical counts
boosted": count(w) = count_full(w) + boost * count_selected_shards(w). Everything else is paged_index.paged_one
(same ordering, same feature = ln share of the weighted count, same unigram fill). Weight 1 for both = the unweighted
lists (tests/test_paged_index_boost.py).
"""
import numpy as np
from numba import njit, prange
from paged_index import _key, _lb


@njit(cache=True)
def paged_one_w(toks, t, m, V, groups, ng, nfix, wsel, wfix, CK1, NW1, CN1, OFF1, CK2, NW2, CN2, OFF2, CK3, NW3, CN3, OFF3, uni, uls,
                acc, touched, comp, stamp, sid, cand, feat, lev):
    """as paged_index.paged_one; groups[:nfix] are the always-loaded groups (weight wfix), the rest have weight wsel."""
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
            wgt = wfix if gi < nfix else wsel
            hi = OFF[g + 1]
            i = _lb(CK, OFF[g], hi, q)
            while i < hi and CK[i] == q:
                w = NW[i]
                if acc[w] == 0:
                    touched[nt] = w; nt += 1
                acc[w] += CN[i] * wgt; total += CN[i] * wgt
                i += 1; rows += 1
        if nt == 0:
            continue
        for i in range(nt):
            w = touched[i]
            comp[i] = acc[w] * V + (V - 1 - w)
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
def paged_batch_shortlists_w(x, pos0, m, V, block, sel, nsel, fixed, wsel, wfix, CK1, NW1, CN1, OFF1, CK2, NW2, CN2, OFF2, CK3, NW3, CN3, OFF3, uni, uls):
    """paged_index.paged_batch_shortlists with integer weights wsel (selected groups) and wfix (always-loaded groups)."""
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
            rows[b, t] = paged_one_w(x[b], t, m, V, groups, ng, nfix, wsel, wfix, CK1, NW1, CN1, OFF1, CK2, NW2, CN2, OFF2, CK3, NW3, CN3, OFF3,
                                     uni, uls, acc, touched, comp, stamp, t, cand[b, t], feat[b, t], lev[b, t])
    return cand, feat, lev, rows


def build_tables_with_whole(train, V, groups, whole):
    """paged_index.build_group_tables(train, V, groups + [whole]) with a lower memory peak: the table of the one very
    large group (the whole index) is built first, on its own, and appended to the shard tables level by level.
    Same result (tests/test_paged_index_boost.py)."""
    from paged_index import build_group_tables
    big = list(build_group_tables(train, V, [whole]))
    small = list(build_group_tables(train, V, groups))
    out = []
    for L in range(3):
        ck = np.concatenate([small[4 * L], big[4 * L]]); small[4 * L] = big[4 * L] = None
        nw = np.concatenate([small[4 * L + 1], big[4 * L + 1]]); small[4 * L + 1] = big[4 * L + 1] = None
        cn = np.concatenate([small[4 * L + 2], big[4 * L + 2]]); small[4 * L + 2] = big[4 * L + 2] = None
        off = np.concatenate([small[4 * L + 3], small[4 * L + 3][-1] + big[4 * L + 3][1:]])
        out += [ck, nw, cn, off]
    return tuple(out)
