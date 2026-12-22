"""Tests for implementations/paged_kn.py: the dynamic Kneser-Ney model over a set of position ranges must equal
(1) ngram.KneserNey built on the same contiguous tokens, (2) a dictionary reference built from the 5-gram multiset of
a non-contiguous position set, and (3) itself after any sequence of insertions and deletions."""
import os, sys
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from ngram import KneserNey  # noqa: E402
from paged_kn import PagedKN  # noqa: E402


def ref_from_grams(grams, V, N=5):
    """Kneser-Ney from a multiset of N-grams (dict reference; lower levels are suffixes of the level above)."""
    cnt = {N: Counter(grams)}
    for n in range(N - 1, 0, -1):
        c = Counter()
        for g in cnt[n + 1]:
            c[g[1:]] += 1
        cnt[n] = c
    D, T, U = {}, {}, {}
    for n in range(1, N + 1):
        n1 = sum(1 for v in cnt[n].values() if v == 1); n2 = sum(1 for v in cnt[n].values() if v == 2)
        D[n] = n1 / (n1 + 2 * n2) if n1 + n2 else 0.5
        T[n], U[n] = defaultdict(float), defaultdict(float)
        for g, v in cnt[n].items():
            T[n][g[:-1]] += v; U[n][g[:-1]] += 1

    def p(w, ctx, n=N):
        if n == 0:
            return 1.0 / V
        c = tuple(ctx[len(ctx) - (n - 1):]) if n > 1 else ()
        lower = p(w, ctx, n - 1)
        if T[n].get(c, 0) == 0:
            return lower
        return (max(cnt[n].get(c + (w,), 0) - D[n], 0) + D[n] * U[n][c] * lower) / T[n][c]
    return p


def _stream(seed, n=6000, V=12):
    rng = np.random.default_rng(seed)
    # a Markov-ish stream so that higher-order n-grams repeat
    t = np.zeros(n, dtype=np.uint16)
    for i in range(1, n):
        t[i] = (t[i - 1] * 3 + rng.integers(0, 3)) % V if rng.random() < 0.8 else rng.integers(0, V)
    return t


def test_contiguous_equals_ngram_module():
    V = 12
    tok, q = _stream(0), _stream(1, 800)
    a, b = 1000, 5000
    kn = KneserNey(tok[a - 4:b], 5, V)
    ref, hit_ref = kn.logprob(q, np.arange(4, len(q)))
    m = PagedKN(tok, V, 8000)
    m.set_ranges({0: (a, b)})
    lp, hit = m.logprob(q, 4, len(q))
    assert np.allclose(lp, ref, rtol=0, atol=1e-11)
    assert np.array_equal(hit, hit_ref)


def test_whole_stream_equals_ngram_module():
    V = 12
    tok, q = _stream(2), _stream(3, 500)
    kn = KneserNey(tok, 5, V)
    ref, _ = kn.logprob(q, np.arange(4, len(q)))
    m = PagedKN(tok, V, 8000)
    m.set_ranges({i: (lo, lo + 500) for i, lo in enumerate(range(0, len(tok), 500))})
    lp, _ = m.logprob(q, 4, len(q))
    assert np.allclose(lp, ref, rtol=0, atol=1e-11)


def test_noncontiguous_equals_dict_reference():
    V = 12
    tok, q = _stream(4), _stream(5, 300)
    ranges = {0: (200, 700), 1: (1500, 1900), 2: (3000, 3050), 3: (5200, 6000)}
    grams = [tuple(int(x) for x in tok[p - 4:p + 1]) for lo, hi in ranges.values() for p in range(max(lo, 4), hi)]
    ref = ref_from_grams(grams, V)
    m = PagedKN(tok, V, 4000)
    m.set_ranges(ranges)
    lp, _ = m.logprob(q, 4, len(q))
    want = np.array([np.log(ref(int(q[p]), [int(x) for x in q[p - 4:p]])) for p in range(4, len(q))])
    assert np.allclose(lp, want, rtol=0, atol=1e-11)
    # probabilities sum to one over the vocabulary for a few contexts
    for p in (10, 57, 123):
        qq = np.tile(q[p - 4:p + 1], (V, 1)).astype(np.uint16)
        qq[:, 4] = np.arange(V)
        tot = sum(np.exp(m.logprob(row, 4, 5)[0][0]) for row in qq)
        assert abs(tot - 1) < 1e-10


def test_insert_delete_sequences_reach_the_same_state():
    V = 12
    tok, q = _stream(6), _stream(7, 400)
    blocks = {i: (lo, min(lo + 250, len(tok))) for i, lo in enumerate(range(0, len(tok), 250))}
    rng = np.random.default_rng(0)
    m = PagedKN(tok, V, 3000)
    for step in range(40):
        ids = rng.choice(len(blocks), size=rng.integers(1, 9), replace=False)
        sel = {int(i): blocks[int(i)] for i in ids}
        m.set_ranges(sel)
        fresh = PagedKN(tok, V, 3000)
        fresh.set_ranges(sel)
        a, ha = m.logprob(q, 4, len(q)); b, hb = fresh.logprob(q, 4, len(q))
        assert np.array_equal(a, b) and np.array_equal(ha, hb), step
        assert m.table_entries() == fresh.table_entries()
        assert np.array_equal(m.sc[10:26], fresh.sc[10:26])          # counts-of-counts
        assert m.loaded_tokens == fresh.loaded_tokens
    assert m.stats["tokens_deleted"] > 0 and m.stats["rebuilds"] > 0


def test_tables_survive_filling_up():
    """tombstones from deleted ranges must trigger a rebuild before the hash tables are full."""
    V = 12
    tok, q = _stream(8, 20000, V=12), _stream(9, 200)
    m = PagedKN(tok, V, 600)
    for lo in range(0, 19000, 300):
        m.set_ranges({lo: (lo, lo + 600), lo + 1: (lo + 600, lo + 610)})
    fresh = PagedKN(tok, V, 600)
    fresh.set_ranges(m.ranges)
    assert np.array_equal(m.logprob(q, 4, len(q))[0], fresh.logprob(q, 4, len(q))[0])
