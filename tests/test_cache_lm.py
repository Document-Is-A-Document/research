"""Tests for implementations/cache_lm.py: the cache parts are distributions over the vocabulary and causal."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from cache_lm import cache_probs, mix  # noqa: E402


def test_cache_parts_sum_to_one_and_are_causal():
    rng = np.random.default_rng(0)
    V, N, W = 7, 300, 40
    s = rng.integers(0, V, N).astype(np.int64)
    resets = np.array([0, 90, 200], dtype=np.int64)
    pu, pb, nb, n = cache_probs(s, W, resets)
    for p in (1, 50, 91, 95, 201, 250, 299):
        su = sb = 0.0
        for w in range(V):
            s2 = s.copy(); s2[p] = w
            u2, b2, nb2, n2 = cache_probs(s2, W, resets)
            su += u2[p]; sb += b2[p]
            assert nb2[p] == nb[p] and n2[p] == n[p]                 # availability does not depend on the target
        assert abs(su - 1) < 1e-12 and (nb[p] == 0 or abs(sb - 1) < 1e-12)
    assert n[90] == 0 and n[91] == 1 and n[200] == 0                 # window restarts at a reset
    s3 = s.copy(); s3[150:] = (s3[150:] + 3) % V
    u3, b3, nb3, n3 = cache_probs(s3, W, resets)
    assert np.array_equal(u3[:150], pu[:150]) and np.array_equal(b3[:150], pb[:150])
    # the mixture is a distribution: mixing a uniform base gives probabilities that sum to 1
    p = 250
    tot = 0.0
    for w in range(V):
        s2 = s.copy(); s2[p] = w
        u2, b2, nb2, n2 = cache_probs(s2, W, resets)
        tot += np.exp(mix(np.full(N, np.log(1 / V)), u2, b2, nb2, n2, 0.1, 0.2)[p])
    assert abs(tot - 1) < 1e-12
