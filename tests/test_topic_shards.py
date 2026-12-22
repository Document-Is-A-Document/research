"""Tests for implementations/topic_shards.py (worker n6): the causal context vector, the working-set selection rules,
and the shard bookkeeping."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from topic_shards import (window_vectors, select_blocks, select_blocks_hold, max_shards_in_budget, greedy_fill,  # noqa: E402
                          shard_groups, random_articles, spherical_kmeans, split_oversize, centroids, lsa, article_term_counts)

V, r, BLOCK, W = 30, 5, 8, 24


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((V, r)).astype(np.float32); idf = (rng.random(V) + 0.5).astype(np.float32)
    C = rng.standard_normal((12, r)).astype(np.float32); C /= np.linalg.norm(C, axis=1, keepdims=True)
    st = rng.integers(50, 150, 12).astype(np.int64)
    s = rng.integers(0, V, 300).astype(np.int64)
    return P, idf, C, st, s


def test_window_vectors_match_a_direct_computation_and_reset():
    P, idf, C, st, s = _setup()
    resets = np.array([0, 100, 104], dtype=np.int64)
    Q = window_vectors(s, BLOCK, W, idf, P, resets)
    assert Q.shape[0] == (len(s) + BLOCK - 1) // BLOCK and not Q[0].any()
    for j in (1, 5, 12, 13, 14, 20, 37):
        end = j * BLOCK
        start = max(0, end - W, max(x for x in resets if x <= end))
        cnt = np.bincount(s[start:end], minlength=V)
        q = (np.log1p(cnt) * idf) @ P.astype(np.float64)
        q = q / np.linalg.norm(q) if np.linalg.norm(q) > 0 else q
        assert np.allclose(Q[j], q, atol=1e-5), j
    assert not Q[13].any()                                     # block 13 starts at 104 = a reset: empty window
    # causal: changing the stream from position p on leaves every block that starts at or before p unchanged
    s2 = s.copy(); s2[150:] = (s2[150:] + 1) % V
    Q2 = window_vectors(s2, BLOCK, W, idf, P, resets)
    assert np.array_equal(Q[:150 // BLOCK + 1], Q2[:150 // BLOCK + 1]) and not np.array_equal(Q, Q2)


def test_selection_budget_stickiness_and_hold():
    P, idf, C, st, s = _setup(1)
    resets = np.array([0, 96, 200], dtype=np.int64)
    Q = window_vectors(s, BLOCK, W, idf, P, resets)
    budget = 400.0
    smax = max_shards_in_budget(st, budget)
    a, na = select_blocks(Q, C, st, budget, 1.0, smax)
    b, nb_ = select_blocks(Q, C, st, budget, 3.0, smax)
    h, nh = select_blocks_hold(Q, C, st, budget, 3.0, smax)
    for sel, n in ((a, na), (b, nb_), (h, nh)):
        assert n.max() <= smax and n.min() >= 1
        for j in range(len(n)):
            assert st[sel[j, :n[j]]].sum() <= budget and (sel[j, n[j]:] == -1).all()
    # stateless selection = the ranking's greedy prefix
    for j in (3, 17, 30):
        order = np.argsort(-(C @ Q[j]), kind="stable")
        want, _ = greedy_fill(order, st, budget)
        assert sorted(want) == a[j, :na[j]].tolist()
    change = lambda sel, n: sum(set(sel[j, :n[j]].tolist()) != set(sel[j - 1, :n[j - 1]].tolist()) for j in range(1, len(n)))
    assert change(b, nb_) < change(a, na)                      # hysteresis changes the set less often
    empty = [j for j in range(1, len(Q)) if not Q[j].any()]
    assert empty                                               # blocks that start exactly at a reset
    for j in empty:
        assert np.array_equal(h[j], h[j - 1])                  # hold: an empty context keeps the previous set
    assert any(not np.array_equal(a[j], a[j - 1]) for j in empty)  # without hold, an empty context falls back to shard order


def test_shard_bookkeeping_and_clustering():
    rng = np.random.default_rng(2)
    lo = np.arange(0, 1000, 50); hi = lo + 50
    assign = np.array([0, 0, 1, 2, 2, 2, 1, 0, 3, 3] * 2)
    g = shard_groups(lo, hi, assign)
    assert len(g) == 4 and g[0].tolist() == [[0, 100], [350, 400], [500, 600], [850, 900]]
    assert sum(int((x[:, 1] - x[:, 0]).sum()) for x in g) == 1000
    arts = random_articles(hi - lo, 0.2, 1000, 0)
    assert 150 <= sum(int(hi[a] - lo[a]) for a in arts) <= 200 and arts == random_articles(hi - lo, 0.2, 1000, 0)
    assert random_articles(hi - lo, 0.0, 1000, 0) == []
    # documents drawn from 3 disjoint vocabularies are separated by LSA + k-means; oversize clusters are split
    tok = np.concatenate([rng.integers(10 * (i % 3), 10 * (i % 3) + 10, 60) for i in range(90)]).astype(np.uint16)
    bounds = np.arange(0, len(tok) + 1, 60)
    idf, P, X = lsa(article_term_counts(tok, bounds, V), 4, 0)
    a = spherical_kmeans(X, 3, 0, iters=10)
    assert all(len(set(a[i::3].tolist())) == 1 for i in range(3)) and len(set(a.tolist())) == 3
    tokens = np.full(90, 60)
    a2 = split_oversize(X, tokens, a, 700.0, 0)
    assert np.bincount(a2, weights=tokens).max() <= 700 and a2.max() + 1 > 3
    Cc = centroids(X, a2)
    assert np.allclose(np.linalg.norm(Cc, axis=1), 1, atol=1e-5)
