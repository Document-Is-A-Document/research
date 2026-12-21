"""Tests for implementations/ngram.py against a dictionary-based reference Kneser-Ney."""
import os, sys
from collections import Counter, defaultdict
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from ngram import KneserNey  # noqa: E402


def ref_kn(tok, N, V):
    """reference: same definition as the module docstring, built with dicts.
    Lower-level grams are those that occur as a suffix of a counted higher-level gram."""
    tok = [int(x) for x in tok]
    cnt = {N: Counter(tuple(tok[i - N + 1:i + 1]) for i in range(N - 1, len(tok)))}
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

    def p(w, ctx, n):
        if n == 0:
            return 1.0 / V
        c = tuple(ctx[len(ctx) - (n - 1):]) if n > 1 else ()
        lower = p(w, ctx, n - 1)
        if T[n].get(c, 0) == 0:
            return lower
        return (max(cnt[n].get(c + (w,), 0) - D[n], 0) + D[n] * U[n][c] * lower) / T[n][c]
    return p


@pytest.mark.parametrize("N,seed", [(1, 0), (2, 0), (3, 1), (5, 2)])
def test_matches_reference_and_normalises(N, seed):
    rng = np.random.default_rng(seed)
    V = 7
    train = rng.integers(0, V - 1, size=3000).astype(np.uint16)   # token V-1 never appears in training
    test = rng.integers(0, V, size=400).astype(np.uint16)
    kn = KneserNey(train, N, V)
    p = ref_kn(train, N, V)
    pos = np.arange(max(N - 1, 0), len(test))
    lp, _ = kn.logprob(test, pos)
    ref = np.array([np.log(p(int(test[i]), [int(x) for x in test[:i]], N)) for i in pos])
    assert np.allclose(lp, ref, rtol=1e-9, atol=1e-12)
    # distribution sums to one for a few contexts
    for i in pos[:20]:
        buf = np.concatenate([test[:i], np.arange(V, dtype=np.uint16)])
        tot = 0.0
        for w in range(V):
            b = np.concatenate([test[:i], np.array([w], dtype=np.uint16)])
            tot += float(np.exp(kn.logprob(b, np.array([i]))[0][0]))
        assert tot == pytest.approx(1.0, abs=1e-9)


def test_successors_shortlist():
    tok = np.array([1, 2, 3, 1, 2, 3, 1, 2, 4, 5, 2, 6, 0, 0, 0, 0], dtype=np.uint16)
    kn = KneserNey(tok, 3, 8, keep_successors=True)
    s, order, share = kn.successors([1, 2], 3)
    assert order == 2 and s[0] == 3 and s[1] == 4 and share == pytest.approx(2 / 3)
    assert 6 in kn.successors([9, 2], 4)[0]             # backs off to the bigram context "2"
    s, order, _ = kn.successors([7, 7], 2)              # unseen context -> frequent unigrams
    assert order == 0 and len(s) == 2


def test_kn_feature_index_matches_logprob():
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
    from escape_lm import build_index, build_index_kn
    rng = np.random.default_rng(3)
    V = 9
    train = rng.integers(0, V, size=5000).astype(np.uint16)
    A, B = build_index(train, V), build_index_kn(train, V)
    kn = KneserNey(train, 4, V)
    for lvl, n in enumerate((2, 3, 4)):
        ck, nt, lp = B[3 * lvl], B[3 * lvl + 1], B[3 * lvl + 2]
        assert (ck == A[3 * lvl]).all() and (nt == A[3 * lvl + 1]).all()      # same candidates, same order
        # check a sample of entries against a direct evaluation: find an occurrence of (context, token)
        for i in rng.integers(0, len(ck), 40):
            # brute force: locate a position whose n-gram has this context key and successor
            from ngram import keys_at
            pos = np.arange(n - 1, len(train))
            hit = pos[(keys_at(train, pos - 1, n - 1) == ck[i]) & (train[pos] == nt[i])]
            assert len(hit)
            ref = kn.logprob(train, hit[:1], order=n)[0][0]
            assert lp[i] == pytest.approx(ref, rel=1e-5, abs=1e-6)
    assert (B[9] == A[9]).all() and np.all(B[10] < 0)
