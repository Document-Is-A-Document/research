"""Longest verbatim overlap of many short token sequences (queries) with one long token stream (worker q9).

    longest_overlaps(stream, queries, lo=0, hi=None, ks=(12, 6, 3, 1), anchored=False)
        -> length, query_pos, stream_pos   (one entry per query)

length[j] is the length of the longest contiguous run of tokens of query j that occurs verbatim in stream[lo:hi]
(exact, 0 if no token of the query occurs); query_pos / stream_pos say where one such run starts (-1 if none).
With anchored=True only runs that start at the first token of the query count (the longest PREFIX of the query that
occurs in the stream): this is "how far does this text follow something that is in the stream".

Method: one pass over the stream per stage. A stage with anchor length k puts every k-gram of the still unmatched
queries into a hash table (64-bit polynomial hash, chained), slides a rolling hash over the stream, verifies every
hash hit token by token, and extends each verified hit to the right; a hit whose alignment can be extended to the
left is skipped, because the same alignment is handled where it starts. A stage is exact for all queries whose
longest run has >= k tokens; the others go to the next stage with a smaller k (the last stage has k = 1).
Memory: the stream is only read (a memory map is fine); the table has 4 slots per query k-gram.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _scan(stream, lo, hi, q, qoff, active, k, anchored, best_len, best_qpos, best_spos):
    """one stage; updates best_* in place for the active queries; returns the number of maximal matches seen."""
    MULT = np.uint64(0x9E3779B97F4A7C15)
    MIX = np.uint64(0xD6E8FEB86659FD93)
    ONE = np.uint64(1)
    nq = len(qoff) - 1
    n_ent = 0
    for j in range(nq):
        if active[j]:
            L = qoff[j + 1] - qoff[j]
            if L >= k:
                n_ent += 1 if anchored else (L - k + 1)
    if n_ent == 0 or hi - lo < k:
        return 0
    bits = 10
    while (1 << bits) < 4 * n_ent:
        bits += 1
    shift = np.uint64(64 - bits)
    head = np.full(1 << bits, -1, np.int32)
    nxt = np.empty(n_ent, np.int32)
    eh = np.empty(n_ent, np.uint64)
    ep = np.empty(n_ent, np.int64)
    eq = np.empty(n_ent, np.int32)
    e = 0
    for j in range(nq):
        if not active[j]:
            continue
        s0 = qoff[j]
        L = qoff[j + 1] - s0
        if L < k:
            continue
        last = 1 if anchored else L - k + 1
        for p in range(last):
            h = np.uint64(0)
            for d in range(k):
                h = h * MULT + np.uint64(q[s0 + p + d]) + ONE
            slot = np.int64(((h ^ (h >> np.uint64(29))) * MIX) >> shift)
            eh[e] = h
            ep[e] = s0 + p
            eq[e] = j
            nxt[e] = head[slot]
            head[slot] = e
            e += 1
    pw = ONE                                             # MULT ** (k - 1)
    for d in range(k - 1):
        pw = pw * MULT
    h = np.uint64(0)
    for d in range(k):
        h = h * MULT + np.uint64(stream[lo + d]) + ONE
    i = lo
    found = 0
    while True:
        slot = np.int64(((h ^ (h >> np.uint64(29))) * MIX) >> shift)
        e = head[slot]
        while e >= 0:
            if eh[e] == h:
                p = ep[e]
                ok = True
                for d in range(k):
                    if stream[i + d] != q[p + d]:
                        ok = False
                        break
                if ok:
                    j = eq[e]
                    s0 = qoff[j]
                    if anchored or p == s0 or i == lo or stream[i - 1] != q[p - 1]:
                        n = k
                        qe = qoff[j + 1]
                        while p + n < qe and i + n < hi and stream[i + n] == q[p + n]:
                            n += 1
                        found += 1
                        if n > best_len[j]:
                            best_len[j] = n
                            best_qpos[j] = p - s0
                            best_spos[j] = i
            e = nxt[e]
        i += 1
        if i + k > hi:
            break
        h = (h - (np.uint64(stream[i - 1]) + ONE) * pw) * MULT + np.uint64(stream[i + k - 1]) + ONE
    return found


def longest_overlaps(stream, queries, lo=0, hi=None, ks=(12, 6, 3, 1), anchored=False, verbose=False):
    """see the module docstring. stream: 1-d integer array (or memory map); queries: list of 1-d integer sequences."""
    stream = np.asarray(stream)
    hi = len(stream) if hi is None else min(int(hi), len(stream))
    lo = int(lo)
    ks = sorted({int(k) for k in ks} | {1}, reverse=True)
    lens = np.array([len(x) for x in queries], np.int64)
    qoff = np.zeros(len(queries) + 1, np.int64)
    qoff[1:] = np.cumsum(lens)
    q = np.zeros(max(int(qoff[-1]), 1), stream.dtype)
    for j, x in enumerate(queries):
        q[qoff[j]:qoff[j + 1]] = np.asarray(x, dtype=stream.dtype)
    best_len = np.zeros(len(queries), np.int64)
    best_qpos = np.full(len(queries), -1, np.int64)
    best_spos = np.full(len(queries), -1, np.int64)
    for k in ks:
        active = best_len == 0
        if not active.any():
            break
        n = _scan(stream, lo, hi, q, qoff, active, k, anchored, best_len, best_qpos, best_spos)
        if verbose:
            print(f"  stage k={k}: {int(active.sum())} queries, {n} maximal matches", flush=True)
    return best_len, best_qpos, best_spos


def common_prefix(a, b):
    """number of leading tokens two sequences share."""
    n = min(len(a), len(b))
    a = np.asarray(a[:n]); b = np.asarray(b[:n])
    d = np.nonzero(a != b)[0]
    return int(d[0]) if len(d) else int(n)
