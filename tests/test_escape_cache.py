"""Cache-extended two-level head: leak safety of the candidate builder, reference check, proper distribution."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from escape_lm import build_index, batch_shortlists  # noqa: E402
from escape_cache_lm import CacheHead, batch_cache_shortlists  # noqa: E402

V, T, M = 60, 48, 12


@pytest.fixture(scope="module")
def idx():
    rng = np.random.default_rng(0)
    return build_index(rng.integers(0, V, size=8000).astype(np.uint16), V)


def _windows(seed, B=6):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, V, size=(B, T)).astype(np.int64)
    x[1] = rng.integers(0, 5, size=T)            # many repeats: all cache sources fire
    x[2, T // 2:] = x[2, :T - T // 2]            # a repeated passage
    return x


@pytest.mark.parametrize("c,recent", [(0, 0), (4, 0), (4, 1), (8, 1), (M, 1)])
def test_no_future_leak(idx, c, recent):
    """changing every token after position t must not change candidates or features of positions <= t."""
    x = _windows(1)
    ref = batch_cache_shortlists(x, M, c, recent, V, *idx)
    rng = np.random.default_rng(2)
    for t in (0, 1, 2, 5, 17, T // 2, T - 2):
        x2 = x.copy()
        x2[:, t + 1:] = (x[:, t + 1:] + rng.integers(1, V, size=x[:, t + 1:].shape)) % V     # every later token differs
        assert (x2[:, t + 1:] != x[:, t + 1:]).all()
        out = batch_cache_shortlists(x2, M, c, recent, V, *idx)
        for a, b in zip(ref, out):
            assert np.array_equal(a[:, :t + 1], b[:, :t + 1]), (c, recent, t)
        assert any(not np.array_equal(a[:, t + 1:], b[:, t + 1:]) for a, b in zip(ref, out))   # the test can see changes


def test_candidates_match_python_reference(idx):
    x = _windows(3)
    c = 5
    cand, feat, lev, src, cf = batch_cache_shortlists(x, M, c, 1, V, *idx)
    bc, bf, bl = batch_shortlists(x, M, V, *idx)
    for b in range(x.shape[0]):
        for t in range(T):
            w = list(x[b, :t + 1])
            ref, rsrc = [], []
            def add(tok, s):
                if tok not in ref and len(ref) < c:
                    ref.append(tok); rsrc.append(s)
            for s in range(t - 1, 0, -1):
                if w[s] == w[t] and w[s - 1] == w[t - 1]:
                    add(w[s + 1], 1)
            for s in range(t - 1, -1, -1):
                if w[s] == w[t]:
                    add(w[s + 1], 2)
            for s in range(t, -1, -1):
                add(w[s], 3)
            for tok in bc[b, t]:
                if tok not in ref and len(ref) < M:
                    ref.append(int(tok)); rsrc.append(0)
            assert list(cand[b, t]) == ref and list(src[b, t]) == rsrc
            assert len(set(ref)) == M
            base = {int(tok): j for j, tok in enumerate(bc[b, t])}
            for j, tok in enumerate(ref):
                if tok in base:
                    assert feat[b, t, j] == bf[b, t, base[tok]] and lev[b, t, j] == bl[b, t, base[tok]]
                else:
                    assert feat[b, t, j] == 0 and lev[b, t, j] == 4
                n0 = w.count(tok)
                n1 = sum(1 for s in range(t) if w[s] == w[t] and w[s + 1] == tok)
                n2 = sum(1 for s in range(1, t) if w[s] == w[t] and w[s - 1] == w[t - 1] and w[s + 1] == tok)
                exp = [np.log(1 + n2), np.log(1 + n1), np.log(1 + n0), float(n0 > 0),
                       0.2 * np.log(1 + t - (len(w) - 1 - w[::-1].index(tok))) if n0 else 0.0]
                assert np.allclose(cf[b, t, j], exp, atol=1e-5)


def test_no_cache_slots_equals_index_shortlist(idx):
    x = _windows(4)
    cand, feat, lev, src, cf = batch_cache_shortlists(x, M, 0, 0, V, *idx)
    bc, bf, bl = batch_shortlists(x, M, V, *idx)
    assert np.array_equal(cand, bc) and np.array_equal(feat, bf) and np.array_equal(lev, bl) and not src.any()


@pytest.mark.parametrize("c,feats", [(4, True), (4, False), (0, True)])
def test_proper_distribution(idx, c, feats):
    torch.manual_seed(0)
    model = CacheHead(V, 32, 1, T, M, idx, c=c, feats=feats, recent=True).eval()
    for n, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.5)
    x = torch.from_numpy(_windows(5, B=3))
    tot = torch.zeros(x.shape, dtype=torch.float64)
    with torch.no_grad():
        for w in range(V):
            tot += model.logp(x, torch.full_like(x, w))[0].double().exp()
    assert torch.allclose(tot, torch.ones_like(tot), atol=1e-4)
