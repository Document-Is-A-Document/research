"""Verbatim-overlap mask (worker n3; worker a1 provides implementations/overlap_mask.py, this is the stand-in required
by experiments/tasks/COMMON.md until that file is on the main branch).

overlap_mask(train, test, n=32) -> bool [len(test)]: True for every test position that lies inside a window of n
consecutive tokens which occurs verbatim somewhere in train. Every n-token window of train is hashed (64-bit
polynomial hash, finalised with a mixer; false matches have probability ~ len(train) * len(test) / 2**64, i.e. none
at these sizes), the hashes are sorted, and every test window is looked up by binary search.
"""
import numpy as np

_P = np.uint64(0x9E3779B97F4A7C15)
_M = np.uint64(0xBF58476D1CE4E5B9)


def window_hashes(tok, n):
    """64-bit hash of tok[i:i+n] for i = 0 .. len(tok)-n."""
    tok = np.asarray(tok)
    N = len(tok) - n + 1
    if N <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(N, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h *= _P
            h += tok[j:j + N].astype(np.uint64) + np.uint64(1)
        h ^= h >> np.uint64(31)
        h *= _M
        h ^= h >> np.uint64(29)
    return h


def overlap_mask(train, test, n=32):
    ht = window_hashes(train, n)
    ht.sort()
    hq = window_hashes(test, n)
    mask = np.zeros(len(test), dtype=bool)
    if len(ht) == 0 or len(hq) == 0:
        return mask
    i = np.searchsorted(ht, hq)
    i[i == len(ht)] = 0
    hit = np.flatnonzero(ht[i] == hq)                       # start positions of test windows found in train
    if len(hit):
        d = np.zeros(len(test) + 1, dtype=np.int64)         # union of [s, s+n) over the hits
        np.add.at(d, hit, 1); np.add.at(d, hit + n, -1)
        mask = np.cumsum(d)[:-1] > 0
    return mask
