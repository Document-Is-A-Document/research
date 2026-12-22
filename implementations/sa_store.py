"""Suffix-match draft store over a large token corpus, as a suffix array on REVERSED contexts (task p7).

Same idea and same draft rule as suffix_store.SuffixStore (longest matching context of at most max_n tokens wins; among
the matches the draft is the continuation after the most recent one whose next token is the most frequent next token),
but 4 bytes of index per corpus token instead of 16 bytes per token and per order, so that the whole TinyStories train
file (hundreds of millions of tokens) fits in memory. Tokens are uint16.

Special ids in the corpus
  sep  end of a document that really ended: a draft may run INTO it (it is returned as the last draft token; the caller
       turns it into the target's end-of-story layout) but never past it; a context never ends with it.
  cut  end of a document that was cut off (a generation that hit its length limit): drafts stop BEFORE it and the
       position before it is not a context (nothing is known about what followed).
Differences from SuffixStore, on purpose: (1) contexts whose successor is `sep` are kept, so a draft can predict the
end of a story; (2) when a context has more than `cap` matches, SuffixStore takes the first `cap` in corpus order, this
store takes `cap` evenly spaced over the matches in suffix-array order. With at most `cap` matches and no `sep` among
the successors the two stores return the same draft (tests/test_sa_store.py).
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit


@njit(cache=True)
def _bucket_fill(tok, pad, sep, cut, V):
    N = tok.shape[0]
    cnt = np.zeros(V + 1, dtype=np.int64)
    for i in range(pad, N - 1):
        a = tok[i]
        if a != sep and a != cut and tok[i + 1] != cut:
            cnt[a + 1] += 1
    off = np.cumsum(cnt)
    sa = np.empty(off[V], dtype=np.uint32)
    w = off[:V].copy()
    for i in range(pad, N - 1):
        a = tok[i]
        if a != sep and a != cut and tok[i + 1] != cut:
            sa[w[a]] = i
            w[a] += 1
    return sa, off


def _refine(tok, sa, lo, hi, max_n):
    """sort sa[lo:hi] (positions with the same last token, increasing) by the max_n-1 tokens before the last one."""
    p = sa[lo:hi].astype(np.int64)
    keys = []
    for j0 in range(1, max_n, 4):                      # most significant group first
        K = np.zeros(len(p), dtype=np.uint64)
        for j in range(j0, j0 + 4):
            K <<= np.uint64(16)
            if j < max_n:
                K |= tok[p - j].astype(np.uint64)
        keys.append(K)
    sa[lo:hi] = p[np.lexsort(keys[::-1])]              # lexsort: last key is the primary one


@njit(cache=True)
def _cmp(tok, i, q, L, depth):
    """compare the context ending at corpus position i with the query (q[L-1], q[L-2], ...), to `depth` tokens.
    returns (sign of corpus - query, number of equal tokens)."""
    for j in range(depth):
        a = tok[i - j]; b = q[L - 1 - j]
        if a != b:
            return (-1 if a < b else 1), j
    return 0, depth


@njit(cache=True)
def _lower(tok, sa, q, L, depth, lo, hi, upper):
    """first index in sa[lo:hi] whose context (to `depth` tokens) is >= the query (> if upper)."""
    while lo < hi:
        mid = (lo + hi) >> 1
        s, _ = _cmp(tok, sa[mid], q, L, depth)
        if s < 0 or (upper and s == 0):
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _draft(tok, sa, off, q, L, k, max_n, min_n, cap, sep, cut, out):
    """returns (draft length written to out, match order n, number of matches, share of the modal successor)."""
    depth = min(L, max_n)
    if depth < min_n or L == 0:
        return 0, 0, 0, 0.0
    a = q[L - 1]
    if a + 1 >= off.shape[0]:
        return 0, 0, 0, 0.0
    b0, b1 = off[a], off[a + 1]
    if b1 <= b0:
        return 0, 0, 0, 0.0
    ins = _lower(tok, sa, q, L, depth, b0, b1, False)
    n = 1
    if ins < b1:
        _, c = _cmp(tok, sa[ins], q, L, depth)
        n = max(n, c)
    if ins > b0:
        _, c = _cmp(tok, sa[ins - 1], q, L, depth)
        n = max(n, c)
    if n < min_n:
        return 0, 0, 0, 0.0
    lo = _lower(tok, sa, q, L, n, b0, b1, False)
    hi = _lower(tok, sa, q, L, n, lo, b1, True)
    cnt = hi - lo
    m = min(cnt, cap)
    # modal successor among m matches (all of them, or evenly spaced), ties -> smallest token id; most recent position
    nxt = np.empty(m, dtype=np.int64); pos = np.empty(m, dtype=np.int64)
    for j in range(m):
        p = sa[lo + (j * cnt) // m]
        pos[j] = p; nxt[j] = tok[p + 1]
    best_tok, best_c, best_p = -1, 0, -1
    for j in range(m):
        c = 0; pm = -1
        for i in range(m):
            if nxt[i] == nxt[j]:
                c += 1
                if pos[i] > pm:
                    pm = pos[i]
        if c > best_c or (c == best_c and nxt[j] < best_tok):
            best_tok, best_c, best_p = nxt[j], c, pm
    w = 0
    p = best_p + 1
    while w < k and p < tok.shape[0]:
        t = tok[p]
        if t == cut:
            break
        out[w] = t; w += 1
        if t == sep:
            break
        p += 1
    return w, n, cnt, best_c / m


@njit(cache=True)
def _occurs(tok, sa, off, seq, e, L, max_n, pad):
    """does seq[e-L+1 .. e] occur in the corpus (as a context that has a continuation)? Runs longer than max_n are checked
    by comparing the tokens before every max_n-token match directly."""
    a = seq[e]
    if a < 0 or a + 1 >= off.shape[0]:
        return False
    b0, b1 = off[a], off[a + 1]
    depth = min(L, max_n)
    lo = _lower(tok, sa, seq, e + 1, depth, b0, b1, False)
    hi = _lower(tok, sa, seq, e + 1, depth, lo, b1, True)
    if hi <= lo:
        return False
    if L <= max_n:
        return True
    for i in range(lo, hi):
        p = sa[i]
        if p - (L - 1) < pad:
            continue
        ok = True
        for j in range(max_n, L):
            if tok[p - j] != seq[e - j]:
                ok = False
                break
        if ok:
            return True
    return False


@njit(cache=True)
def longest_runs(tok, sa, off, seq, max_n, pad):
    """M[e] = length of the longest run of seq ending at e that occurs in the corpus (seq must not contain sep / cut, so a
    run never crosses a document boundary). Uses M[e] <= M[e-1] + 1."""
    n = seq.shape[0]
    M = np.zeros(n, dtype=np.int64)
    prev = 0
    for e in range(n):
        L = min(prev + 1, e + 1)
        while L > 0 and not _occurs(tok, sa, off, seq, e, L, max_n, pad):
            L -= 1
        M[e] = L; prev = L
    return M


class SAStore:
    def __init__(self, tokens, sep=0, cut=65535, max_n=16, threads=3, vocab=None):
        """tokens: 1-D integer array (< 65535), documents terminated by `sep` (really ended) or `cut` (cut off)."""
        self.sep, self.cut, self.max_n = int(sep), int(cut), int(max_n)
        self.tok = np.concatenate([np.full(max_n, sep, dtype=np.uint16), np.asarray(tokens).astype(np.uint16)])
        V = int(vocab or (int(self.tok.max()) + 1))
        if self.cut < V:
            V = self.cut + 1
        self.sa, self.off = _bucket_fill(self.tok, max_n, np.uint16(self.sep), np.uint16(self.cut), V)
        b = np.flatnonzero(np.diff(self.off) > 1)
        b = b[np.argsort(-(self.off[b + 1] - self.off[b]), kind="stable")]         # big buckets first
        job = lambda a: _refine(self.tok, self.sa, int(self.off[a]), int(self.off[a + 1]), self.max_n)
        if threads > 1 and len(b) > 1:
            with ThreadPoolExecutor(threads) as ex:
                list(ex.map(job, b))
        else:
            for a in b:
                job(a)
        self._out = np.zeros(4096, dtype=np.int64)

    @classmethod
    def from_arrays(cls, tok, sa, off, sep=0, cut=65535, max_n=16):
        s = cls.__new__(cls)
        s.tok, s.sa, s.off, s.sep, s.cut, s.max_n = tok, sa, off, int(sep), int(cut), int(max_n)
        s._out = np.zeros(4096, dtype=np.int64)
        return s

    def save(self, path):
        np.savez(path, tok=self.tok, sa=self.sa, off=self.off, meta=np.array([self.sep, self.cut, self.max_n]))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        m = z["meta"]
        return cls.from_arrays(z["tok"], z["sa"], z["off"], int(m[0]), int(m[1]), int(m[2]))

    def n_tokens(self):
        return int(len(self.tok) - self.max_n)

    def nbytes(self):
        return int(self.tok.nbytes + self.sa.nbytes + self.off.nbytes)

    def draft(self, ctx, k, cap=64, min_n=1):
        """ctx: the context so far (only its last max_n tokens are used). Returns (draft tokens (<= k; the last one may
        be `sep`), match order n, number of matches, share of the modal successor)."""
        q = np.asarray(ctx[-self.max_n:], dtype=np.int64)
        w, n, cnt, share = _draft(self.tok, self.sa, self.off, q, len(q), k, self.max_n, min_n, cap,
                                  np.uint16(self.sep), np.uint16(self.cut), self._out)
        return self._out[:w].copy(), int(n), int(cnt), float(share)
