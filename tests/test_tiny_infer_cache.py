"""Decoding path of the cache head (tiny_infer_cache): candidates/features equal the training-time builder, read no
future token, and the compiled engine emits the PyTorch exact greedy token."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from escape_lm import build_index, build_index_kn  # noqa: E402
from escape_cache_lm import CacheHead, batch_cache_shortlists  # noqa: E402
import tiny_infer_cache as tic  # noqa: E402

V, T, M = 60, 48, 12


@pytest.fixture(scope="module")
def idx():
    rng = np.random.default_rng(0)
    return build_index(rng.integers(0, V, size=8000).astype(np.uint16), V)


def _windows(seed, B=6):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, V, size=(B, T)).astype(np.int64)
    x[1] = rng.integers(0, 5, size=T)
    x[2, T // 2:] = x[2, :T - T // 2]
    return x


@pytest.mark.parametrize("c,recent", [(0, 0), (4, 0), (4, 1), (M, 1)])
def test_cands_at_equals_training_builder(idx, c, recent):
    x = _windows(7)
    ref = batch_cache_shortlists(x, M, c, recent, V, *idx)
    for b in range(x.shape[0]):
        out = tic.rows_reference(x[b], M, c, recent, V, *idx)
        for a, o in zip(ref, out):
            assert np.array_equal(a[b], o), (c, recent, b)


@pytest.mark.parametrize("c,recent", [(0, 0), (4, 1), (M, 1)])
def test_cands_at_no_future_leak(idx, c, recent):
    """the decoding-time builder at position t must give the same result whatever follows position t."""
    x = _windows(8)[1:3]
    rng = np.random.default_rng(9)
    for b in range(x.shape[0]):
        ref = tic.rows_reference(x[b], M, c, recent, V, *idx)
        for t in (0, 1, 5, 17, T // 2, T - 2):
            x2 = x[b].copy()
            x2[t + 1:] = (x2[t + 1:] + rng.integers(1, V, size=T - t - 1)) % V
            out = tic.rows_reference(x2, M, c, recent, V, *idx)
            for a, o in zip(ref, out):
                assert np.array_equal(a[:t + 1], o[:t + 1])
            assert any(not np.array_equal(a[t + 1:], o[t + 1:]) for a, o in zip(ref, out))


def test_kn_index_same_candidates_and_training_side_leak_free():
    """build_index_kn keeps the candidate lists of build_index (only the stored value differs), and its values do
    not depend on anything outside the array it is given (the index part of the stream)."""
    rng = np.random.default_rng(3)
    tok = rng.integers(0, V, size=9000).astype(np.uint16)
    a, b = build_index(tok[:6000], V), build_index_kn(tok[:6000], V)
    for i in (0, 1, 3, 4, 6, 7, 9):
        assert np.array_equal(a[i], b[i])
    for i in (2, 5, 8, 10):
        assert np.isfinite(b[i]).all() and (b[i] <= 1e-6).all()
    tok2 = tok.copy(); tok2[6000:] = (tok2[6000:] + 1) % V
    b2 = build_index_kn(tok2[:6000], V)
    assert all(np.array_equal(p, q) for p, q in zip(b, b2))


@pytest.mark.parametrize("c,recent,feats,kn", [(4, 1, True, False), (0, 0, True, False), (5, 0, False, False), (6, 1, True, True)])
def test_cache_engine_matches_pytorch_exact_greedy(c, recent, feats, kn):
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    Vs, d, L, Tm, m = 40, 64, 2, 32, 8
    train = rng.integers(0, Vs, size=6000).astype(np.uint16)
    IDX = (build_index_kn if kn else build_index)(train, Vs)
    model = CacheHead(Vs, d, L, Tm, m, IDX, c=c, feats=feats, recent=bool(recent)).eval()
    for n, p in model.named_parameters():
        if p.requires_grad:
            torch.nn.init.normal_(p, std=0.4)
    n_tail = 0
    for trial in range(6):
        with torch.no_grad():
            model.esc.bias.fill_(9.0 if trial % 2 else -9.0)   # escape fires on (almost) all / none of the positions
        W, heads, ew, eb, a, off, wc, soff0 = tic.load_escape_cache(model.state_dict())
        prompt = rng.integers(0, 6 if trial < 2 else Vs, size=5).astype(np.int64)     # small alphabet: cache sources fire
        out, tails = tic.generate_escape_cache(prompt, Tm - 5, m, c, recent, 0, *W, heads, ew, eb, a, off, wc, soff0, *IDX)
        n_tail += tails
        ref = list(prompt)
        with torch.no_grad():
            for _ in range(Tm - 5):
                x = torch.tensor([ref]); y = torch.zeros_like(x)
                ref.append(int(model.logp(x, y)[4][0, -1]))
        assert list(out) == ref
        out2, tails2 = tic.generate_escape_cache(prompt, Tm - 5, m, c, recent, 1, *W, heads, ew, eb, a, off, wc, soff0, *IDX)
        assert list(out2) == ref and tails2 == Tm - 5
        # the whole generated sequence in one teacher-forced PyTorch pass gives the same exact-greedy tokens
        with torch.no_grad():
            x = torch.tensor([ref[:-1]]); et = model.logp(x, torch.zeros_like(x))[4][0]
        assert [int(v) for v in et[4:]] == ref[5:]
    assert 0 < n_tail < 6 * (Tm - 5)
