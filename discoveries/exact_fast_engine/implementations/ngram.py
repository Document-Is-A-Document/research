"""Count-based n-gram tier (nodes G3, E3, H4): interpolated Kneser-Ney over a token stream, held in
sorted 64-bit key arrays (binary-search lookups; a hash table would give the same answers).

KN(order N, one absolute discount per level estimated as n1/(n1+2*n2)):
  top level uses raw counts, lower levels use continuation counts N1+(. g) (distinct left neighbours).
  p_n(w|c) = [max(c_n(c,w) - D_n, 0) + D_n * U_n(c) * p_{n-1}(w|c')] / T_n(c)     if T_n(c) > 0
           = p_{n-1}(w|c')                                                          otherwise
  p_0(w)   = 1/V
n-grams are identified by a 64-bit hash of their tokens (collision probability ~N^2/2^65, negligible
at 1e8 n-grams); results therefore are exact up to that.
"""
import numpy as np

_P = np.uint64(0x9E3779B97F4A7C15)
_M = np.uint64(0xBF58476D1CE4E5B9)


def _mix(h):
    h = h ^ (h >> np.uint64(31))
    h = h * _M
    return h ^ (h >> np.uint64(29))


def keys_at(tok, pos, n):
    """64-bit key of the n-gram ending at each position in `pos` (all pos >= n-1). n = 0 -> constant key."""
    h = np.zeros(len(pos), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n - 1, -1, -1):                       # oldest token first
            h = h * _P + (tok[pos - j].astype(np.uint64) + np.uint64(1))
        return _mix(h + np.uint64(n))


def keys_all(tok, n):
    """keys of the n-grams ending at positions n-1 .. len(tok)-1 (slice based, no gather)."""
    N = len(tok)
    h = np.zeros(N - n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n - 1, -1, -1):
            h = h * _P + (tok[n - 1 - j:N - j].astype(np.uint64) + np.uint64(1))
        return _mix(h + np.uint64(n))


class KneserNey:
    def __init__(self, tok, order, vocab, keep_successors=False, keep_positions=False):
        self.N, self.V = order, vocab
        self.G, self.Cnt, self.D = {}, {}, {}                 # per level: sorted gram keys, counts, discount
        self.C, self.T, self.U = {}, {}, {}                   # per level: sorted context keys, totals, distinct
        self.succ = {}                                        # per level: (sorted ctx keys per gram, next token, count)
        self.succ_pos = {}
        tok = np.ascontiguousarray(tok)
        K = keys_all(tok, order)
        uniq, first, cnt = np.unique(K, return_index=True, return_counts=True)
        del K
        rep = first.astype(np.int64) + (order - 1)            # an end position of each unique gram
        del first
        for n in range(order, 0, -1):
            cnt = cnt.astype(np.int64)
            n1, n2 = int((cnt == 1).sum()), int((cnt == 2).sum())
            self.D[n] = n1 / (n1 + 2 * n2) if n1 + n2 > 0 else 0.5
            self.G[n], self.Cnt[n] = uniq, cnt.astype(np.uint32)
            if n > 1:
                ck = keys_at(tok, rep - 1, n - 1)
                cu, inv = np.unique(ck, return_inverse=True)
                self.C[n] = cu
                self.T[n] = np.bincount(inv, weights=cnt, minlength=len(cu)).astype(np.float64)
                self.U[n] = np.bincount(inv, minlength=len(cu)).astype(np.float64)
                if keep_successors:
                    o = np.lexsort((-cnt, ck))                # by context, most frequent successor first
                    self.succ[n] = (ck[o], tok[rep[o]].astype(np.int32), cnt[o].astype(np.uint32))
                    if keep_positions:
                        self.succ_pos[n] = rep[o]             # an end position of each listed n-gram in `tok`
                del ck, inv
                sk = keys_at(tok, rep, n - 1)                 # suffix (n-1)-gram of each unique n-gram
                uniq, first, cnt = np.unique(sk, return_index=True, return_counts=True)
                rep = rep[first]
                del sk, first
            else:
                self.T[1], self.U[1] = float(cnt.sum()), float(len(cnt))
                if keep_successors:
                    o = np.argsort(-cnt, kind="stable")
                    self.top_unigrams = tok[rep[o]].astype(np.int32)
                    if keep_positions:
                        self.top_unigram_pos = rep[o]

    def nbytes(self):
        b = 0
        for d in (self.G, self.Cnt, self.C, self.T, self.U):
            b += sum(a.nbytes for a in d.values() if hasattr(a, "nbytes"))
        return b

    def n_grams(self):
        return {n: len(self.G[n]) for n in self.G}

    @staticmethod
    def _lookup(sorted_keys, q):
        i = np.searchsorted(sorted_keys, q)
        i[i == len(sorted_keys)] = 0
        return i, sorted_keys[i] == q

    def logprob(self, tok, pos, order=None):
        """natural-log probability of tok[pos] given the preceding tokens, for positions pos >= N-1.
        Also returns the highest level at which the full n-gram was seen (0 = unseen token)."""
        N = order or self.N
        pos = np.asarray(pos, dtype=np.int64)
        p = np.full(len(pos), 1.0 / self.V)
        hit = np.zeros(len(pos), dtype=np.int8)
        for n in range(1, N + 1):
            i, ok = self._lookup(self.G[n], keys_at(tok, pos, n))
            c = np.where(ok, self.Cnt[n][i], 0).astype(np.float64)
            hit[ok] = n
            if n == 1:
                p = (np.maximum(c - self.D[1], 0) + self.D[1] * self.U[1] * p) / self.T[1]
            else:
                j, okc = self._lookup(self.C[n], keys_at(tok, pos - 1, n - 1))
                T = np.where(okc, self.T[n][j], 1.0); U = np.where(okc, self.U[n][j], 0.0)
                pn = (np.maximum(c - self.D[n], 0) + self.D[n] * U * p) / T
                p = np.where(okc, pn, p)
        return np.log(p), hit

    def successors(self, ctx, m):
        """Shortlist of up to m candidate next tokens for the context `ctx` (list of ints, most recent last):
        successors of the longest matching context first (by count), then shorter contexts, then frequent
        unigrams. Returns (tokens, order of longest matching context, count share of the first candidate)."""
        out, seen, top_order, share = [], set(), 0, 0.0
        c = np.asarray(ctx[-(self.N - 1):], dtype=np.int64) if self.N > 1 else np.zeros(0, dtype=np.int64)
        for n in range(min(self.N, len(c) + 1), 1, -1):
            ck, nt, cn = self.succ[n]
            q = keys_at(c, np.array([len(c) - 1]), n - 1)[0]
            lo = int(np.searchsorted(ck, q, "left")); hi = int(np.searchsorted(ck, q, "right"))
            if hi <= lo:
                continue
            if top_order == 0:
                top_order = n - 1
                share = float(cn[lo]) / float(cn[lo:hi].sum(dtype=np.float64))
            for t in nt[lo:min(hi, lo + m)]:
                t = int(t)
                if t not in seen:
                    seen.add(t); out.append(t)
                    if len(out) >= m:
                        return out, top_order, share
        for t in self.top_unigrams[:2 * m]:
            t = int(t)
            if t not in seen:
                seen.add(t); out.append(t)
                if len(out) >= m:
                    break
        return out, top_order, share
