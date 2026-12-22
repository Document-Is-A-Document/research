"""Tests of implementations/overlap.py: the compiled longest-overlap search against a brute-force reference."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from overlap import longest_overlaps, common_prefix


def brute(stream, q, lo, hi, anchored):
    """longest run of q (starting anywhere, or at q[0] if anchored) that occurs in stream[lo:hi]."""
    s = list(stream[lo:hi]); q = list(q)
    best = 0
    for p in range(1 if anchored else len(q)):
        for i in range(len(s)):
            n = 0
            while p + n < len(q) and i + n < len(s) and s[i + n] == q[p + n]:
                n += 1
            best = max(best, n)
    return best


def make(seed, n_stream=3000, n_q=40, alphabet=4):
    r = np.random.default_rng(seed)
    stream = r.integers(0, alphabet, n_stream).astype(np.uint16)
    qs = []
    for j in range(n_q):
        L = int(r.integers(0, 40))
        x = r.integers(0, alphabet, L).astype(np.uint16)
        if L >= 12 and j % 3 == 0:                 # plant a long copy of a piece of the stream inside the query
            a = int(r.integers(0, n_stream - 30)); m = int(r.integers(5, min(L, 30)))
            s = int(r.integers(0, L - m + 1))
            x[s:s + m] = stream[a:a + m]
        qs.append(x)
    return stream, qs


def test_matches_brute_force_everywhere():
    for seed in range(4):
        stream, qs = make(seed)
        for ks in [(12, 6, 3, 1), (8,), (5, 2), (1,)]:
            L, qp, sp = longest_overlaps(stream, qs, ks=ks)
            for j, x in enumerate(qs):
                assert L[j] == brute(stream, x, 0, len(stream), False), (seed, ks, j)
                if L[j]:                            # the reported position really is a match of that length
                    assert (stream[sp[j]:sp[j] + L[j]] == x[qp[j]:qp[j] + L[j]]).all()
                else:
                    assert qp[j] == -1 and sp[j] == -1


def test_stream_slice_and_boundaries():
    stream, qs = make(7, n_stream=2000)
    for lo, hi in [(0, 700), (650, 1400), (1990, 2000), (0, 3), (500, 500)]:
        L, qp, sp = longest_overlaps(stream, qs, lo=lo, hi=hi)
        for j, x in enumerate(qs):
            assert L[j] == brute(stream, x, lo, hi, False), (lo, hi, j)
            if L[j]:
                assert lo <= sp[j] and sp[j] + L[j] <= hi
    # a query equal to the end of the stream, and one equal to the whole slice
    L, _, sp = longest_overlaps(stream, [stream[-25:], stream[100:160]], lo=100, hi=2000)
    assert L[0] == 25 and L[1] == 60


def test_anchored_prefix():
    for seed in range(3):
        stream, qs = make(seed + 20, alphabet=3)
        qs.append(stream[40:75].copy())            # a query whose whole length is in the stream
        for ks in [(8, 4, 2, 1), (3,), (1,)]:
            L, qp, sp = longest_overlaps(stream, qs, ks=ks, anchored=True)
            for j, x in enumerate(qs):
                assert L[j] == brute(stream, x, 0, len(stream), True), (seed, ks, j)
                if L[j]:
                    assert qp[j] == 0 and (stream[sp[j]:sp[j] + L[j]] == x[:L[j]]).all()
        assert L[-1] == 35


def test_absent_tokens_and_empty_queries():
    stream = np.array([1, 2, 3, 1, 2, 3, 4], np.uint16)
    L, qp, sp = longest_overlaps(stream, [np.array([9, 9, 9]), np.array([], np.int64), np.array([9, 2, 3, 4, 9]),
                                          np.array([1, 2, 3, 4])])
    assert list(L) == [0, 0, 3, 4]
    assert qp[2] == 1 and sp[2] == 4 and sp[3] == 3


def test_common_prefix():
    assert common_prefix([1, 2, 3], [1, 2, 4, 5]) == 2
    assert common_prefix([1, 2], [1, 2, 4]) == 2
    assert common_prefix([], [1]) == 0
    assert common_prefix([5], [6]) == 0
