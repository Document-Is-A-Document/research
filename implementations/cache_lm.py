"""A plain document cache (unigram + bigram over the recent tokens) as a zero-RAM comparison for topic paging
(worker n6). Causal: the statistics of position p use stream tokens before p only.

cache_probs(stream, W, reset_at) -> pu, pb, nb, n   (one value per position p)
  window = stream[max(p - W, r_p) : p], r_p = last reset position <= p (pass an empty array for none)
  n[p]  = window length
  pu[p] = (occurrences of stream[p] in the window) / n[p]                                   (0 if n = 0)
  nb[p] = number of window positions i >= window start + 1 with stream[i-1] == stream[p-1]   (successors of the previous token)
  pb[p] = (those with stream[i] == stream[p]) / nb[p]                                        (0 if nb = 0)
mix(lp_base, pu, pb, nb, n, l1, l2) -> ln of  (1 - a - b) P_base + a pu + b pb  with a = l1 if n > 0 else 0 and
  b = l2 if nb > 0 else 0: a proper distribution at every position because each part is one.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def cache_probs(stream, W, reset_at):
    N = len(stream)
    pu = np.zeros(N); pb = np.zeros(N)
    nb = np.zeros(N, dtype=np.int64); n = np.zeros(N, dtype=np.int64)
    ri = 0
    for p in range(N):
        start = max(0, p - W)
        while ri < len(reset_at) and reset_at[ri] <= p:
            ri += 1
        if ri > 0 and reset_at[ri - 1] > start:
            start = reset_at[ri - 1]
        n[p] = p - start
        if p == start:
            continue
        w = stream[p]
        c = 0
        for i in range(start, p):
            if stream[i] == w:
                c += 1
        pu[p] = c / (p - start)
        prev = stream[p - 1]
        cb = 0; cn = 0
        for i in range(start + 1, p):
            if stream[i - 1] == prev:
                cn += 1
                if stream[i] == w:
                    cb += 1
        nb[p] = cn
        if cn > 0:
            pb[p] = cb / cn
    return pu, pb, nb, n


def mix(lp_base, pu, pb, nb, n, l1, l2):
    a = np.where(n > 0, l1, 0.0); b = np.where(nb > 0, l2, 0.0)
    return np.log((1 - a - b) * np.exp(lp_base.astype(np.float64)) + a * pu + b * pb)
