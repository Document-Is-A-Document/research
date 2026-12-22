"""Memory-lean construction of the count tier and of the successor index (worker p3).

The existing builders (ngram.KneserNey, escape_lm.build_index, escape_lm.build_index_kn) start with
    np.unique(keys_all(tok, order), return_index=True, return_counts=True)
over the whole stream: 8 bytes of key, 8 of permutation and the sort's scratch space per stream token (8.6 GB peak for
200M tokens). Everything after that step works on the UNIQUE n-grams, which are far fewer on repetitive text.

Here that first step is done chunk by chunk and merged into one running sorted table (key, first position, count), so
the peak is set by the number of distinct n-grams and the chunk size, not by the stream length. All later steps are
the same operations as in ngram.KneserNey (with narrower temporaries), so the resulting arrays are identical, element
for element, to the existing builders' (tests/test_lean_index.py). Optionally the tables that only Kneser-Ney scoring
needs (G, Cnt, C, T, U) are skipped when only the successor index is wanted.

    unique_first_count(tok, order)            == np.unique(keys_all(tok, order), return_index=True, return_counts=True)
    KneserNeyLean(tok, order, V, ...)         same attributes as ngram.KneserNey
    build_index_lean(train, V, order=4)       == escape_lm.build_index(train, V) for order=4; order=5 adds the
                                                 4-token-context level in front (arrays: ck2,nt2,ls2, ..., ck_order,...)
    build_index_kn_lean(train, V, order=4)    == escape_lm.build_index_kn(train, V) for order=4
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from ngram import KneserNey, keys_all, keys_at


def _chunk_unique(tok, s, e, order, pdt):
    K = keys_all(tok[s:e + order - 1], order)              # n-grams starting at s .. e-1
    u, f, c = np.unique(K, return_index=True, return_counts=True)
    return u, (f + s).astype(pdt), c.astype(pdt)


def _merge(A, B):
    """A, B = (sorted unique keys, first position, count); every position in A is smaller than every one in B."""
    ka, pa, ca = A
    kb, pb, cb = B
    i = np.searchsorted(ka, kb)
    ic = np.minimum(i, len(ka) - 1)
    found = ka[ic] == kb
    ca[ic[found]] += cb[found]                              # kb is unique, so no index repeats
    new = ~found
    nn = int(new.sum())
    if nn == 0:
        return ka, pa, ca
    at = i[new] + np.arange(nn, dtype=np.int64)             # slots of the new keys in the merged array
    del i, ic, found
    old = np.ones(len(ka) + nn, dtype=bool)
    old[at] = False
    out = []
    for a, b in ((ka, kb), (pa, pb), (ca, cb)):
        o = np.empty(len(a) + nn, dtype=a.dtype)
        o[at] = b[new]
        o[old] = a
        out.append(o)
    return tuple(out)


def unique_first_count(tok, order, chunk=1 << 23, threads=1):
    """Sorted distinct keys of all `order`-grams of tok, the index of the first occurrence of each, and its count:
    equal to np.unique(keys_all(tok, order), return_index=True, return_counts=True) (dtypes of the last two differ:
    uint32 when the stream is shorter than 2**32)."""
    n = len(tok) - order + 1
    pdt = np.uint32 if len(tok) < 2 ** 32 else np.int64
    bounds = [(s, min(n, s + chunk)) for s in range(0, n, chunk)]
    acc = None
    with ThreadPoolExecutor(max(1, threads)) as ex:
        for g in range(0, len(bounds), max(1, threads)):
            for run in ex.map(lambda b: _chunk_unique(tok, b[0], b[1], order, pdt), bounds[g:g + max(1, threads)]):
                acc = run if acc is None else _merge(acc, run)
    return acc


class KneserNeyLean(KneserNey):
    """ngram.KneserNey with the same attributes, built with a bounded-memory first step.
    tables=False skips G, Cnt, C, T, U (then logprob() is unavailable; enough for build_index_lean)."""

    def __init__(self, tok, order, vocab, keep_successors=False, keep_positions=False, tables=True, chunk=1 << 23, threads=1):
        self.N, self.V = order, vocab
        self.G, self.Cnt, self.D = {}, {}, {}
        self.C, self.T, self.U = {}, {}, {}
        self.succ = {}
        self.succ_pos = {}
        uniq, rep, cnt = unique_first_count(tok, order, chunk, threads)
        rep = rep.astype(np.int64)
        rep += order - 1                                      # an end position of each unique gram
        for n in range(order, 0, -1):
            n1, n2 = int((cnt == 1).sum()), int((cnt == 2).sum())
            self.D[n] = n1 / (n1 + 2 * n2) if n1 + n2 > 0 else 0.5
            if tables:
                self.G[n], self.Cnt[n] = uniq, cnt.astype(np.uint32)
            if n > 1:
                ck = keys_at(tok, rep - 1, n - 1)
                if tables:
                    cu, inv = np.unique(ck, return_inverse=True)
                    self.C[n] = cu
                    self.T[n] = np.bincount(inv, weights=cnt, minlength=len(cu)).astype(np.float64)
                    self.U[n] = np.bincount(inv, minlength=len(cu)).astype(np.float64)
                    del inv, cu
                if keep_successors:
                    o = np.lexsort((-cnt.astype(np.int64), ck))    # by context, most frequent successor first
                    self.succ[n] = (ck[o], tok[rep[o]].astype(np.int32), cnt[o].astype(np.uint32))
                    if keep_positions:
                        self.succ_pos[n] = rep[o]
                    del o
                del ck
                sk = keys_at(tok, rep, n - 1)                 # suffix (n-1)-gram of each unique n-gram
                del uniq, cnt
                uniq, first, cnt = np.unique(sk, return_index=True, return_counts=True)
                rep = rep[first]
                del sk, first
            else:
                self.T[1], self.U[1] = float(cnt.sum()), float(len(cnt))
                if keep_successors:
                    o = np.argsort(-cnt.astype(np.int64), kind="stable")
                    self.top_unigrams = tok[rep[o]].astype(np.int32)
                    if keep_positions:
                        self.top_unigram_pos = rep[o]


def _shares(kn, n):
    ck, nt, cn = kn.succ[n]
    new = np.r_[True, ck[1:] != ck[:-1]]
    tot = np.add.reduceat(cn.astype(np.float64), np.flatnonzero(new))
    return [ck, nt, np.log(cn / tot[np.cumsum(new) - 1]).astype(np.float32)]


def build_index_lean(train, V, order=4, chunk=1 << 23, threads=1):
    """Successor lists with log count shares for contexts of 1 .. order-1 tokens, then the unigram fill.
    order=4 returns the same 11 arrays as escape_lm.build_index; order=5 returns 14 (the 4-token contexts last
    among the levels: ck2,nt2,ls2, ck3,nt3,ls3, ck4,nt4,ls4, ck5,nt5,ls5, unigram order, unigram log share).
    As in the existing index, the top level holds raw counts and every lower level continuation counts."""
    train = np.ascontiguousarray(train)
    kn = KneserNeyLean(train, order, V, keep_successors=True, tables=False, chunk=chunk, threads=threads)
    IDX = []
    cnt_by_tok = np.zeros(V)
    np.add.at(cnt_by_tok, kn.succ[2][1], kn.succ[2][2])
    for n in range(2, order + 1):
        IDX += _shares(kn, n)
        del kn.succ[n]
    order_u = np.asarray(kn.top_unigrams, dtype=np.int32)
    IDX += [order_u, np.log(np.maximum(cnt_by_tok[order_u], 0.5) / cnt_by_tok.sum()).astype(np.float32)]
    return IDX


def build_index_kn_lean(train, V, order=4, chunk=1 << 23, threads=1, lp_chunk=5_000_000):
    """escape_lm.build_index_kn (per-candidate feature = log interpolated Kneser-Ney probability at the order of the
    context the candidate was found under) with the lean first step."""
    train = np.ascontiguousarray(train)
    kn = KneserNeyLean(train, order, V, keep_successors=True, keep_positions=True, chunk=chunk, threads=threads)
    IDX = []
    for n in range(2, order + 1):
        ck, nt, cn = kn.succ[n]
        pos = kn.succ_pos[n]
        lp = np.empty(len(pos), dtype=np.float32)
        for i in range(0, len(pos), lp_chunk):
            lp[i:i + lp_chunk] = kn.logprob(train, pos[i:i + lp_chunk], order=n)[0]
        IDX += [ck, nt, lp]
        del kn.succ_pos[n]
    order_u = np.asarray(kn.top_unigrams, dtype=np.int32)
    IDX += [order_u, kn.logprob(train, kn.top_unigram_pos, order=1)[0].astype(np.float32)]
    return IDX
