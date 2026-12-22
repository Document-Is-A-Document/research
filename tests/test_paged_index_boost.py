"""Weighted paged lists: weight 1 equals the unweighted lists; a boost equals a brute-force weighted count."""
import os, sys
from collections import Counter
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from paged_index import build_group_tables, paged_batch_shortlists, unigram_fill  # noqa: E402
from paged_index_boost import paged_batch_shortlists_w, build_tables_with_whole  # noqa: E402

V, M = 40, 8


def _stream(seed, n=5000):
    rng = np.random.default_rng(seed)
    t = np.zeros(n, dtype=np.uint16)
    for i in range(1, n):
        t[i] = (t[i - 1] * 3 + rng.integers(0, 4)) % V if rng.random() < 0.8 else rng.integers(0, V)
    return t


def test_weighted_lists():
    train, q = _stream(0), _stream(1, 200)
    gs = [np.array([[lo, min(lo + 250, len(train))]]) for lo in range(0, len(train), 250)] + [np.array([[0, len(train)]])]
    full = len(gs) - 1
    TAB = build_group_tables(train, V, gs)
    uni, uls = unigram_fill(train, V)
    x = q[:128][None].astype(np.int64)
    pos0 = np.zeros(1, dtype=np.int64)
    sel, nsel, fixed = np.array([[2, 7, 11]], dtype=np.int32), np.array([3], dtype=np.int32), np.array([full], dtype=np.int64)
    a = paged_batch_shortlists(x, pos0, M, V, 16, sel, nsel, fixed, *TAB, uni, uls)
    b = paged_batch_shortlists_w(x, pos0, M, V, 16, sel, nsel, fixed, 1, 1, *TAB, uni, uls)
    for u, v in zip(a, b):
        assert np.array_equal(u, v)
    BOOST = 5
    cand, feat, lev, _ = paged_batch_shortlists_w(x, pos0, M, V, 16, sel, nsel, fixed, BOOST, 1, *TAB, uni, uls)
    assert not np.array_equal(cand, a[0])
    for t in (9, 50, 127):
        want, seen = [], set()
        for n in (3, 2, 1):
            c = Counter()
            for g, wgt in [(full, 1)] + [(int(k), BOOST) for k in sel[0]]:
                lo, hi = gs[g][0]
                for p in range(max(lo, n), hi):
                    if tuple(train[p - n:p]) == tuple(int(v) for v in x[0, t - n + 1:t + 1]):
                        c[int(train[p])] += wgt
            tot = sum(c.values())
            for w, k in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:M]:
                if w not in seen:
                    seen.add(w); want.append((w, np.log(k / tot), n))
        want = want[:M]
        k = len(want)
        assert [int(w) for w in cand[0, t, :k]] == [w for w, _, _ in want]
        assert np.allclose(feat[0, t, :k], [f for _, f, _ in want], atol=1e-6)
        assert [int(v) for v in lev[0, t, :k]] == [n for _, _, n in want]
        assert len(set(cand[0, t].tolist())) == M


def test_whole_index_table_built_separately_is_identical():
    train = _stream(3)
    gs = [np.array([[lo, min(lo + 400, len(train))]]) for lo in range(0, len(train), 400)]
    whole = np.array([[0, len(train)]])
    a = build_group_tables(train, V, gs + [whole])
    b = build_tables_with_whole(train, V, gs, whole)
    assert len(a) == len(b) == 12
    for u, v in zip(a, b):
        assert u.dtype == v.dtype and np.array_equal(u, v)
