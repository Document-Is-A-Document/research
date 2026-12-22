"""Dynamic interpolated Kneser-Ney (order 5) over a changing SET OF POSITION RANGES of a token stream (worker n6).

Purpose: score, exactly, "the Kneser-Ney order-5 model estimated on the n-grams of the currently loaded shards" while
the loaded set changes every few tokens (topic paging), without rebuilding the model. The model of a position set S is
defined as in implementations/ngram.py with the 5-gram multiset { stream[p-4..p] : p in S, p >= 4 }:
  level 5 uses raw counts; level n < 5 uses continuation counts (number of distinct left extensions of the n-gram
  among the counted (n+1)-grams); one absolute discount per level, D_n = n1 / (n1 + 2 n2) from the count-of-counts
  of that level; p_0 = 1/V.
For a contiguous S = [a, b) this is exactly ngram.KneserNey(stream[a-4:b], 5, V) (tests/test_paged_kn.py).

Inserting or deleting ONE occurrence of a 5-gram updates all tables in O(1):
  c5[abcde] +-1 ; T5[abcd] +-1
  if abcde appeared/disappeared:   U5[abcd], c4[bcde], T4[bcd] +-1
    if bcde appeared/disappeared:  U4[bcd],  c3[cde],  T3[cd]  +-1
      if cde appeared/disappeared: U3[cd],   c2[de],   T2[d]   +-1
        if de appeared/disappeared: U2[d],   c1[e],    T1      +-1   (and U1 if e appeared/disappeared)
The counts-of-counts n1, n2 of each level are maintained on every count change, so the discounts are exact too.

Storage: open-addressing hash tables keyed by the 64-bit n-gram hash of ngram.py for 5-, 4- and 3-grams, dense
V x V arrays for bigrams, length-V arrays for unigrams. Deleted entries keep their key with zero fields; the table is
rebuilt (cleared and refilled from the current ranges) when it gets full.
"""
import numpy as np
from numba import njit

_PU = np.uint64(0x9E3779B97F4A7C15)
_MU = np.uint64(0xBF58476D1CE4E5B9)
# scalar slots
_T1, _U1, _USED5, _USED4, _USED3 = 0, 1, 2, 3, 4
_N1, _N2 = 10, 20           # sc[_N1 + n], sc[_N2 + n] for n = 1..5


@njit(cache=True, inline="always")
def _key(toks, t, n):
    h = np.uint64(0)
    for j in range(n - 1, -1, -1):
        h = h * _PU + (np.uint64(toks[t - j]) + np.uint64(1))
    h = h + np.uint64(n)
    h = h ^ (h >> np.uint64(31))
    h = h * _MU
    h = h ^ (h >> np.uint64(29))
    if h == np.uint64(0):
        h = np.uint64(1)
    return h


@njit(cache=True, inline="always")
def _slot(keys, key, mask):
    i = np.int64(key & mask)
    while keys[i] != np.uint64(0) and keys[i] != key:
        i = (i + 1) & np.int64(mask)
    return i


@njit(cache=True, inline="always")
def _bucket(sc, n, old, new):
    if old == 1:
        sc[_N1 + n] -= 1
    elif old == 2:
        sc[_N2 + n] -= 1
    if new == 1:
        sc[_N1 + n] += 1
    elif new == 2:
        sc[_N2 + n] += 1


@njit(cache=True)
def update_range(tok, lo, hi, sign, V, k5, c5, k4, t5, u5, c4, k3, t4, u4, c3, bt3, bu3, bc2, t2, u2, c1, sc):
    """add (sign=+1) or remove (sign=-1) the 5-grams ending at positions lo..hi-1 (positions < 4 are skipped)."""
    m5, m4, m3 = np.uint64(len(k5) - 1), np.uint64(len(k4) - 1), np.uint64(len(k3) - 1)
    if lo < 4:
        lo = 4
    for p in range(lo, hi):
        key = _key(tok, p, 5)
        i5 = _slot(k5, key, m5)
        if k5[i5] == np.uint64(0):
            k5[i5] = key; sc[_USED5] += 1
        old = np.int64(c5[i5]); new = old + sign
        c5[i5] = new
        _bucket(sc, 5, old, new)
        key = _key(tok, p - 1, 4)
        i4c = _slot(k4, key, m4)
        if k4[i4c] == np.uint64(0):
            k4[i4c] = key; sc[_USED4] += 1
        t5[i4c] += sign
        if (sign > 0 and new == 1) or (sign < 0 and new == 0):          # the 5-gram appeared / disappeared
            u5[i4c] += sign
            key = _key(tok, p, 4)
            i4 = _slot(k4, key, m4)
            if k4[i4] == np.uint64(0):
                k4[i4] = key; sc[_USED4] += 1
            old = np.int64(c4[i4]); new = old + sign
            c4[i4] = new
            _bucket(sc, 4, old, new)
            key = _key(tok, p - 1, 3)
            i3c = _slot(k3, key, m3)
            if k3[i3c] == np.uint64(0):
                k3[i3c] = key; sc[_USED3] += 1
            t4[i3c] += sign
            if (sign > 0 and new == 1) or (sign < 0 and new == 0):      # the 4-gram appeared / disappeared
                u4[i3c] += sign
                key = _key(tok, p, 3)
                i3 = _slot(k3, key, m3)
                if k3[i3] == np.uint64(0):
                    k3[i3] = key; sc[_USED3] += 1
                old = np.int64(c3[i3]); new = old + sign
                c3[i3] = new
                _bucket(sc, 3, old, new)
                cd = np.int64(tok[p - 2]) * V + np.int64(tok[p - 1])
                bt3[cd] += sign
                if (sign > 0 and new == 1) or (sign < 0 and new == 0):  # the trigram appeared / disappeared
                    bu3[cd] += sign
                    de = np.int64(tok[p - 1]) * V + np.int64(tok[p])
                    old = np.int64(bc2[de]); new = old + sign
                    bc2[de] = new
                    _bucket(sc, 2, old, new)
                    d = np.int64(tok[p - 1])
                    t2[d] += sign
                    if (sign > 0 and new == 1) or (sign < 0 and new == 0):   # the bigram appeared / disappeared
                        u2[d] += sign
                        e = np.int64(tok[p])
                        old = c1[e]; new = old + sign
                        c1[e] = new
                        _bucket(sc, 1, old, new)
                        sc[_T1] += sign
                        if (sign > 0 and new == 1) or (sign < 0 and new == 0):
                            sc[_U1] += sign


@njit(cache=True)
def _discounts(sc):
    D = np.empty(6)
    D[0] = 0.0
    for n in range(1, 6):
        n1, n2 = sc[_N1 + n], sc[_N2 + n]
        D[n] = n1 / (n1 + 2.0 * n2) if n1 + n2 > 0 else 0.5
    return D


@njit(cache=True)
def score_range(q, lo, hi, V, out, hit, k5, c5, k4, t5, u5, c4, k3, t4, u4, c3, bt3, bu3, bc2, t2, u2, c1, sc):
    """out[p - lo] = ln P(q[p] | q[p-4..p-1]) under the current model, hit[p - lo] = highest level at which the
    n-gram ending at p is present (0 = token unseen). Requires lo >= 4."""
    m5, m4, m3 = np.uint64(len(k5) - 1), np.uint64(len(k4) - 1), np.uint64(len(k3) - 1)
    D = _discounts(sc)
    for p in range(lo, hi):
        e = np.int64(q[p]); d = np.int64(q[p - 1]); c = np.int64(q[p - 2])
        pr = 1.0 / V
        h = 0
        if sc[_T1] > 0:
            cnt = float(c1[e])
            if cnt > 0:
                h = 1
            pr = (max(cnt - D[1], 0.0) + D[1] * sc[_U1] * pr) / sc[_T1]
        if t2[d] > 0:
            cnt = float(bc2[d * V + e])
            if cnt > 0:
                h = 2
            pr = (max(cnt - D[2], 0.0) + D[2] * u2[d] * pr) / t2[d]
        cd = c * V + d
        if bt3[cd] > 0:
            i = _slot(k3, _key(q, p, 3), m3)
            cnt = float(c3[i]) if k3[i] != np.uint64(0) else 0.0
            if cnt > 0:
                h = 3
            pr = (max(cnt - D[3], 0.0) + D[3] * bu3[cd] * pr) / bt3[cd]
        i = _slot(k3, _key(q, p - 1, 3), m3)
        if k3[i] != np.uint64(0) and t4[i] > 0:
            j = _slot(k4, _key(q, p, 4), m4)
            cnt = float(c4[j]) if k4[j] != np.uint64(0) else 0.0
            if cnt > 0:
                h = 4
            pr = (max(cnt - D[4], 0.0) + D[4] * u4[i] * pr) / t4[i]
        i = _slot(k4, _key(q, p - 1, 4), m4)
        if k4[i] != np.uint64(0) and t5[i] > 0:
            j = _slot(k5, _key(q, p, 5), m5)
            cnt = float(c5[j]) if k5[j] != np.uint64(0) else 0.0
            if cnt > 0:
                h = 5
            pr = (max(cnt - D[5], 0.0) + D[5] * u5[i] * pr) / t5[i]
        out[p - lo] = np.log(pr)
        hit[p - lo] = h


def _pow2(x):
    return 1 << int(np.ceil(np.log2(max(x, 1024))))


class PagedKN:
    """Kneser-Ney order 5 over a changing set of position ranges of `tok` (see module docstring).

    max_tokens: the largest number of positions that will be loaded at once (sizes the hash tables)."""

    def __init__(self, tok, V, max_tokens):
        assert V * V < 2 ** 31
        self.tok, self.V = np.ascontiguousarray(tok), int(V)
        cap5 = _pow2(2.2 * max_tokens)
        cap4 = _pow2(2.6 * max_tokens)          # 4-gram table holds contexts of 5-grams and the 4-grams themselves
        cap3 = _pow2(1.6 * max_tokens)
        self.k5, self.c5 = np.zeros(cap5, np.uint64), np.zeros(cap5, np.uint32)
        self.k4, self.t5, self.u5, self.c4 = np.zeros(cap4, np.uint64), np.zeros(cap4, np.uint32), np.zeros(cap4, np.uint16), np.zeros(cap4, np.uint16)
        self.k3, self.t4, self.u4, self.c3 = np.zeros(cap3, np.uint64), np.zeros(cap3, np.uint32), np.zeros(cap3, np.uint16), np.zeros(cap3, np.uint16)
        self.bt3, self.bu3, self.bc2 = np.zeros(V * V, np.uint32), np.zeros(V * V, np.uint16), np.zeros(V * V, np.uint16)
        self.t2, self.u2, self.c1 = np.zeros(V, np.int64), np.zeros(V, np.int64), np.zeros(V, np.int64)
        self.sc = np.zeros(32, np.int64)
        self.ranges = {}                        # id -> (lo, hi) currently loaded
        self.loaded_tokens = 0
        self.stats = {"tokens_inserted": 0, "tokens_deleted": 0, "rebuilds": 0}

    def _tables(self):
        return (self.k5, self.c5, self.k4, self.t5, self.u5, self.c4, self.k3, self.t4, self.u4, self.c3,
                self.bt3, self.bu3, self.bc2, self.t2, self.u2, self.c1, self.sc)

    def nbytes(self):
        return sum(a.nbytes for a in self._tables())

    def clear(self):
        for a in self._tables():
            a[:] = 0
        self.ranges = {}
        self.loaded_tokens = 0

    def _upd(self, lo, hi, sign):
        update_range(self.tok, lo, hi, sign, self.V, *self._tables())
        n = hi - max(lo, 4)
        self.loaded_tokens += sign * n
        self.stats["tokens_inserted" if sign > 0 else "tokens_deleted"] += n

    def _full(self):
        return (self.sc[_USED5] > 0.7 * len(self.k5) or self.sc[_USED4] > 0.7 * len(self.k4) or self.sc[_USED3] > 0.7 * len(self.k3))

    def set_ranges(self, new):
        """new: dict id -> (lo, hi) of the position ranges that must be loaded now (ids are any hashable; a given id
        must always name the same range). Applies the difference to the current state, or rebuilds when that is cheaper."""
        cur = self.ranges
        rem = [k for k in cur if k not in new]
        add = [k for k in new if k not in cur]
        n_rem = sum(cur[k][1] - cur[k][0] for k in rem); n_add = sum(new[k][1] - new[k][0] for k in add)
        n_new = sum(hi - lo for lo, hi in new.values())
        if n_rem + n_add > n_new or self._full():
            self.clear()
            self.stats["rebuilds"] += 1
            for k in sorted(new, key=lambda k: new[k][0]):
                self._upd(new[k][0], new[k][1], 1)
        else:
            for k in rem:
                self._upd(cur[k][0], cur[k][1], -1)
            for k in add:
                self._upd(new[k][0], new[k][1], 1)
        self.ranges = dict(new)
        return n_add, n_rem

    def logprob(self, q, lo, hi):
        """natural-log probabilities of q[lo:hi] (lo >= 4) under the current model, and the highest level seen."""
        out = np.empty(hi - lo); hit = np.zeros(hi - lo, np.int8)
        score_range(np.ascontiguousarray(q), lo, hi, self.V, out, hit, *self._tables())
        return out, hit

    def table_entries(self):
        """live entries per level of the merged model: [5-grams, 4-grams, 3-grams, 2-grams, 1-grams] and contexts."""
        return {"g5": int((self.c5 > 0).sum()), "g4": int((self.c4 > 0).sum()), "g3": int((self.c3 > 0).sum()),
                "g2": int((self.bc2 > 0).sum()), "g1": int((self.c1 > 0).sum()),
                "ctx5": int((self.t5 > 0).sum()), "ctx4": int((self.t4 > 0).sum()), "ctx3": int((self.bt3 > 0).sum()),
                "ctx2": int((self.t2 > 0).sum())}
