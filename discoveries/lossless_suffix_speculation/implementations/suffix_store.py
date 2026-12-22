"""Suffix-match draft stores for lossless speculative decoding (nodes A1, A2, D3, H1).

SuffixStore  : static store over a token corpus. For n = 1..max_n every position is keyed by a
               64-bit hash of the n tokens ending there; lookups are binary searches in sorted
               hash arrays. Longest match wins; the draft is the continuation after the match
               whose next token is the most frequent among all matches.
ContextStore : the same idea over the running context (prompt + tokens generated so far),
               i.e. prompt-lookup decoding, kept incrementally in Python dicts.
"""
import numpy as np

_P = np.uint64(0x9E3779B97F4A7C15)
_M = np.uint64(0xBF58476D1CE4E5B9)


def _mix(h):
    h = h ^ (h >> np.uint64(31))
    h = h * _M
    return h ^ (h >> np.uint64(29))


class SuffixStore:
    def __init__(self, tokens, sep, max_n=8, min_n=1):
        """tokens: 1-D int array, documents separated by the id `sep` (never produced by a query)."""
        self.tok = np.asarray(tokens, dtype=np.int64)
        self.sep, self.max_n, self.min_n = int(sep), max_n, min_n
        t = (self.tok + 1).astype(np.uint64)
        N = len(t)
        self.sorted_h, self.order = {}, {}
        h = np.zeros(N, dtype=np.uint64)
        pw = np.uint64(1)
        with np.errstate(over="ignore"):
            for n in range(1, max_n + 1):
                # h[i] = sum_{j<n} t[i-j] * P^j  (window of n tokens ending at i)
                shifted = np.zeros(N, dtype=np.uint64)
                shifted[n - 1:] = t[: N - n + 1]
                h = h + shifted * pw
                pw = pw * _P
                if n < min_n:
                    continue
                hm = _mix(h + np.uint64(n))
                valid = np.arange(n - 1, N - 1)          # need a continuation token at i+1
                valid = valid[self.tok[valid + 1] != self.sep]
                hv = hm[valid]
                o = np.argsort(hv, kind="stable")
                self.sorted_h[n] = hv[o]
                self.order[n] = valid[o].astype(np.int64)
        self._pows = [np.uint64(1)]
        with np.errstate(over="ignore"):
            for _ in range(max_n):
                self._pows.append(self._pows[-1] * _P)

    def nbytes(self):
        return self.tok.nbytes + sum(a.nbytes for a in self.sorted_h.values()) + sum(a.nbytes for a in self.order.values())

    def query_hashes(self, ctx):
        """hashes of the last n tokens of ctx for n = 1..max_n (None where ctx is too short)."""
        out = {}
        h = np.uint64(0)
        L = len(ctx)
        with np.errstate(over="ignore"):
            for n in range(1, self.max_n + 1):
                if n > L:
                    break
                h = h + np.uint64(int(ctx[L - n]) + 1) * self._pows[n - 1]
                out[n] = _mix(h + np.uint64(n))
        return out

    def draft(self, ctx, k, cap=64):
        """Return (draft tokens (<=k), match order n, number of matches, agreement fraction)."""
        qh = self.query_hashes(ctx)
        for n in range(min(self.max_n, len(ctx)), self.min_n - 1, -1):
            if n not in qh:
                continue
            sh = self.sorted_h[n]
            lo = int(np.searchsorted(sh, qh[n], "left"))
            hi = int(np.searchsorted(sh, qh[n], "right"))
            if hi <= lo:
                continue
            pos = self.order[n][lo:min(hi, lo + cap)]
            nxt = self.tok[pos + 1]
            vals, cnt = np.unique(nxt, return_counts=True)
            j = int(np.argmax(cnt))
            p = int(pos[np.nonzero(nxt == vals[j])[0][-1]])  # most recent occurrence of the modal successor
            seg = self.tok[p + 1:p + 1 + k]
            cut = np.nonzero(seg == self.sep)[0]
            if len(cut):
                seg = seg[:cut[0]]
            return seg, n, hi - lo, float(cnt[j]) / len(nxt)
        return np.zeros(0, dtype=np.int64), 0, 0, 0.0


class ContextStore:
    """Incremental n-gram index over the running context (prompt-lookup decoding)."""

    def __init__(self, max_n=8, min_n=2):
        self.max_n, self.min_n = max_n, min_n
        self.toks = []
        self.idx = [dict() for _ in range(max_n + 1)]   # idx[n][tuple of n tokens] = last end position

    def extend(self, new):
        for x in new:
            self.toks.append(int(x))
            i = len(self.toks) - 1
            # register n-grams ending at i-1 (their continuation, token i, now exists)
            e = i - 1
            for n in range(self.min_n, self.max_n + 1):
                if e - n + 1 < 0:
                    break
                self.idx[n][tuple(self.toks[e - n + 1:e + 1])] = e

    def draft(self, k):
        L = len(self.toks)
        for n in range(min(self.max_n, L), self.min_n - 1, -1):
            e = self.idx[n].get(tuple(self.toks[L - n:]))
            if e is not None:
                return np.asarray(self.toks[e + 1:e + 1 + k], dtype=np.int64), n
        return np.zeros(0, dtype=np.int64), 0
