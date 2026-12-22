"""Trunk + local decoder (implementations/trunk_lm.py, trunk_infer.py; worker p5).
Model: K = 0 is escape_lm.Head; the model starts as the tiny model; the cheap training loss equals Head.logp (values
and gradients); the distribution sums to 1; causality is exact (changing tokens after position t changes no output at
positions <= t, in the trunk states, the injected vectors, the hidden states and the whole distribution)."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from escape_lm import Head, build_index  # noqa: E402
from trunk_lm import TrunkHead  # noqa: E402

V, M = 60, 6
_IDX = []


def _index():
    if not _IDX:
        rng = np.random.default_rng(3)
        train = np.minimum(rng.pareto(1.1, size=20000).astype(np.int64), V - 1).astype(np.uint16)
        _IDX.append(build_index(train, V))
    return _IDX[0]


def _model(K, T=24, d=32, L=2, D=64, Lt=2, seed=0, std=0.3, **kw):
    torch.manual_seed(seed)
    m = TrunkHead(V, d, L, T, M, _index(), K, D, Lt, True, **kw)
    if std:
        for n, p in m.named_parameters():
            if p.requires_grad:
                torch.nn.init.normal_(p, std=std)
    return m.eval()


def _tokens(B, T, seed=0):
    return torch.from_numpy(np.minimum(np.random.default_rng(seed).pareto(1.1, size=(B, T + 1)).astype(np.int64), V - 1))


def test_k0_is_head():
    torch.manual_seed(5)
    ref = Head(V, 32, 2, 24, M, _index(), 0, True).eval()
    m = _model(0, std=0, seed=5)
    assert all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), m.head.state_dict().values()))
    w = _tokens(3, 24)
    with torch.no_grad():
        for a, b in zip(ref.logp(w[:, :-1], w[:, 1:]), m.logp(w[:, :-1], w[:, 1:])):
            assert torch.equal(a, b)


@pytest.mark.parametrize("K", [1, 2, 4, 8])
def test_starts_as_the_tiny_model(K):
    torch.manual_seed(7)
    ref = Head(V, 32, 2, 24, M, _index(), 0, True).eval()
    m = _model(K, std=0, seed=7)                       # same seed: same local weights; the injection starts at zero
    w = _tokens(3, 24)
    with torch.no_grad():
        assert torch.allclose(ref.logp(w[:, :-1], w[:, 1:])[0], m.logp(w[:, :-1], w[:, 1:])[0], atol=1e-6)


@pytest.mark.parametrize("K", [0, 1, 2, 4, 8])
def test_training_loss_equals_head_logp(K):
    m = _model(K, seed=K)
    w = _tokens(4, 24, seed=K)
    x, y = w[:, :-1], w[:, 1:]
    full = m.logp(x, y)
    fast, in_sl = m.logp_train(x, y)
    assert torch.equal(in_sl, full[1]) and 0 < in_sl.float().mean() < 1          # both branches exercised
    assert torch.allclose(fast, full[0], atol=2e-4, rtol=1e-4)
    ps = [p for p in m.parameters() if p.requires_grad]
    g1 = torch.autograd.grad(-fast.mean(), ps)
    g2 = torch.autograd.grad(-full[0].mean(), ps)
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b, atol=2e-4, rtol=2e-3), float((a - b).abs().max())
    with torch.no_grad():
        ld = m.log_dist(x)
    assert torch.allclose(ld.gather(2, y[..., None])[..., 0], full[0], atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("K", [0, 1, 2, 4, 8])
def test_distribution_sums_to_one(K):
    m = _model(K, seed=10 + K)
    ld = m.log_dist(_tokens(3, 24, seed=1)[:, :-1])
    assert torch.allclose(torch.logsumexp(ld.double(), -1), torch.zeros(3, 24, dtype=torch.float64), atol=1e-4)


@pytest.mark.parametrize("K", [1, 2, 4, 8])
@pytest.mark.parametrize("T_", [24, 21])                     # a whole number of blocks, and a ragged end
def test_causality(K, T_):
    m = _model(K, seed=20 + K)
    x = _tokens(2, T_, seed=2)[:, :-1]
    with torch.no_grad():
        e = m.head.lm.emb(x)
        base = (m.trunk_states(e), m.injection(e), m.hidden(x), m.log_dist(x))
        for t in range(T_ - 1):
            x2 = x.clone()
            x2[:, t + 1:] = (x[:, t + 1:] + 1 + torch.randint(0, V - 1, x[:, t + 1:].shape)) % V     # every later token changed
            assert (x2[:, t + 1:] != x[:, t + 1:]).all()
            e2 = m.head.lm.emb(x2)
            G, inj, h, ld = m.trunk_states(e2), m.injection(e2), m.hidden(x2), m.log_dist(x2)
            nb = (t + 1) // K                                  # blocks that lie entirely in x_0..x_t
            assert torch.equal(G[:, :nb], base[0][:, :nb])
            assert torch.equal(inj[:, :t + 1], base[1][:, :t + 1])
            assert torch.allclose(h[:, :t + 1], base[2][:, :t + 1], atol=1e-5)
            assert torch.allclose(ld[:, :t + 1], base[3][:, :t + 1], atol=1e-4)
        # and the trunk is really used: the injection at the last position reacts to a token K positions back
        if T_ >= 2 * K:
            x3 = x.clone(); x3[:, T_ - K - 1] = (x[:, T_ - K - 1] + 1) % V
            assert not torch.allclose(m.injection(m.head.lm.emb(x3))[:, -1], base[1][:, -1], atol=1e-4)


# ------------------------------------------------------------------------------------------- compiled decoding
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import trunk_infer as tr  # noqa: E402


def _pytorch_greedy(model, prompt, n_new):
    """exact greedy tokens of the PyTorch model: the growing sequence is fed again for every new token."""
    ref = list(int(v) for v in prompt)
    with torch.no_grad():
        for _ in range(n_new):
            x = torch.tensor([ref]); y = torch.zeros_like(x)
            ref.append(int(model.logp(x, y)[4][0, -1]))
    return ref


@pytest.mark.parametrize("K", [1, 2, 4, 8])
@pytest.mark.parametrize("P", [1, 5, 8])
def test_engines_reproduce_pytorch_greedy(K, P):
    T, d, D = 32, 64, 96
    model = _model(K, T=T, d=d, L=2, D=D, Lt=2, seed=30 + K, std=0.4)
    IDX = _index()
    E = tf.prepare_index_escape(*IDX)
    rng = np.random.default_rng(K + P)
    n_tail = 0
    for trial in range(4):
        with torch.no_grad():
            model.head.esc.bias.fill_(9.0 if trial % 2 else -9.0)     # escape fires on (almost) all / none of the positions
        LW, heads, ew, eb, a, off, TW, theads, win, proj, K_ = tr.load_trunk(model.state_dict())
        assert K_ == K
        prompt = rng.integers(0, V, size=P).astype(np.int64)
        ref = _pytorch_greedy(model, prompt, T - P)
        out, tails, calls = tr.generate_trunk(prompt, T - P, M, 0, K, 1, *LW, heads, ew, eb, a, off, *TW, theads, win, proj, *IDX)
        assert list(out) == ref
        assert calls == (T - 1) // K
        n_tail += tails
        out1, tails1, _ = tr.generate_trunk(prompt, T - P, M, 1, K, 1, *LW, heads, ew, eb, a, off, *TW, theads, win, proj, *IDX)
        assert list(out1) == ref and tails1 == T - P
        FL, FT, winT, projT = tr.prepare_fast(LW, TW, win, proj)
        for SC in (tf.NO_SCREEN, tf.prepare_screen(FL[0])):
            for mode in (0, 1):
                outf, tailsf, callsf, _ = tr.generate_trunk_fast(prompt, T - P, M, mode, K, 1, *FL, heads, ew, eb, a, off,
                                                                *FT, theads, winT, projT, *E, *SC)
                assert list(outf) == ref and callsf == calls
                assert tailsf == (tails if mode == 0 else T - P)
    assert 0 < n_tail < 4 * (T - P)


@pytest.mark.parametrize("K", [1, 2, 4, 8])
@pytest.mark.parametrize("n", [32, 27])
def test_engine_hidden_states_match_pytorch(K, n):
    """teacher-forced: the local decoder's final hidden state at every position, both engines against PyTorch; and
    the trunk matters (the same pass without the trunk gives different states from the first complete block on)."""
    T, d, D = 32, 64, 96
    model = _model(K, T=T, d=d, L=2, D=D, Lt=2, seed=70 + K, std=0.3)
    LW, heads, ew, eb, a, off, TW, theads, win, proj, _ = tr.load_trunk(model.state_dict())
    FL, FT, winT, projT = tr.prepare_fast(LW, TW, win, proj)
    x = _tokens(1, n, seed=6)[:, :-1]
    with torch.no_grad():
        H = model.hidden(x)[0].numpy()
    toks = x[0].numpy()
    Hr = tr.hidden_states_trunk(toks, K, 1, *LW, heads, *TW, theads, win, proj)
    Hf = tr.hidden_states_trunk_fast(toks, K, 1, *FL, heads, *FT, theads, winT, projT)
    scale = max(1.0, float(np.abs(H).max()))
    assert np.allclose(Hr, H, rtol=2e-3, atol=2e-3 * scale)
    assert np.allclose(Hf, H, rtol=2e-3, atol=2e-3 * scale)
    H0 = tr.hidden_states_trunk(toks, K, 0, *LW, heads, *TW, theads, win, proj)
    assert np.allclose(H0[:K - 1], H[:K - 1], rtol=2e-3, atol=2e-3 * scale)          # before the first complete block: equal
    assert np.abs(H0[K - 1:] - H[K - 1:]).max(1).min() > 0.05                         # afterwards: every position differs


def test_engine_trunk_states_match_pytorch():
    K, T, d, D = 4, 32, 64, 96
    model = _model(K, T=T, d=d, L=1, D=D, Lt=3, seed=41, std=0.3)
    LW, heads, ew, eb, a, off, TW, theads, win, proj, _ = tr.load_trunk(model.state_dict())
    FL, FT, winT, projT = tr.prepare_fast(LW, TW, win, proj)
    x = _tokens(1, T, seed=4)[:, :-1]
    with torch.no_grad():
        G = model.trunk_states(model.head.lm.emb(x))[0].numpy()
    Gf = tr.trunk_states_fast(x[0].numpy(), K, FL[0], *FT, theads, winT)
    assert Gf.shape == G.shape and np.allclose(Gf, G, rtol=2e-3, atol=2e-3)


def test_k0_engines_equal_the_two_level_engines():
    T, d = 32, 64
    model = _model(0, T=T, d=d, L=2, seed=50, std=0.4)
    IDX = _index()
    E = tf.prepare_index_escape(*IDX)
    LW, heads, ew, eb, a, off, TW, theads, win, proj, K = tr.load_trunk(model.state_dict())
    assert K == 0
    W2, heads2, ew2, eb2, a2, off2 = ti.load_escape(model.head.state_dict())
    FL, FT, winT, projT = tr.prepare_fast(LW, TW, win, proj)
    rng = np.random.default_rng(9)
    for trial in range(4):
        prompt = rng.integers(0, V, size=6).astype(np.int64)
        for mode in (0, 1, 2):
            ref, tails = ti.generate_escape(prompt, T - 6, M, mode, *W2, heads2, ew2, eb2, a2, off2, *IDX)
            out, t1, c = tr.generate_trunk(prompt, T - 6, M, mode, 0, 1, *LW, heads, ew, eb, a, off, *TW, theads, win, proj, *IDX)
            assert list(out) == list(ref) and t1 == tails and c == 0
            outf, t2, c2, _ = tr.generate_trunk_fast(prompt, T - 6, M, mode, 0, 1, *FL, heads, ew, eb, a, off, *FT, theads,
                                                    winT, projT, *E, *tf.NO_SCREEN)
            assert list(outf) == list(ref) and t2 == tails and c2 == 0


@pytest.mark.parametrize("K", [2, 4])
def test_engine_causality_prefix_property(K):
    """Greedy decoding from a prompt, then decoding again from prompt + the first n generated tokens, continues with
    the same tokens: no state of the trunk or the local decoder at position t depends on anything after t."""
    T, d, D = 32, 64, 96
    model = _model(K, T=T, d=d, L=2, D=D, Lt=2, seed=60 + K, std=0.4)
    IDX = _index()
    LW, heads, ew, eb, a, off, TW, theads, win, proj, _ = tr.load_trunk(model.state_dict())
    args = (*LW, heads, ew, eb, a, off, *TW, theads, win, proj, *IDX)
    prompt = np.random.default_rng(K).integers(0, V, size=5).astype(np.int64)
    full, _, _ = tr.generate_trunk(prompt, T - 5, M, 0, K, 1, *args)
    for n in (1, 2, 3, 4, 7, 11):
        again, _, _ = tr.generate_trunk(full[:5 + n].copy(), T - 5 - n, M, 0, K, 1, *args)
        assert list(again) == list(full)


@pytest.mark.parametrize("kw", [dict(inj_scale=0.25), dict(gate=True), dict(inj_scale=0.5, gate=True, detach_in=True)])
def test_injection_options(kw):
    """scaled / gated / detached injection: starts as the tiny model, same loss as Head.logp, causal, and the engines
    (which receive the scale and the gate folded into P) reproduce PyTorch."""
    K, T, d, D = 4, 32, 64, 96
    torch.manual_seed(11)
    ref = Head(V, d, 2, T, M, _index(), 0, True).eval()
    m0 = _model(K, T=T, d=d, D=D, std=0, seed=11, **kw)
    w = _tokens(3, T, seed=3)
    x, y = w[:, :-1], w[:, 1:]
    with torch.no_grad():
        assert torch.allclose(ref.logp(x, y)[0], m0.logp(x, y)[0], atol=1e-6)
    model = _model(K, T=T, d=d, D=D, seed=80, std=0.4, **kw)
    full = model.logp(x, y)[0]
    assert torch.allclose(model.logp_train(x, y)[0], full, atol=2e-4, rtol=1e-4)
    with torch.no_grad():
        base = model.log_dist(x)
        x2 = x.clone(); x2[:, 17:] = (x[:, 17:] + 1) % V
        assert torch.allclose(model.log_dist(x2)[:, :17], base[:, :17], atol=1e-4)
        H = model.hidden(x[:1])[0].numpy()
    if kw.get("detach_in"):                                  # no gradient reaches the embedding through the trunk input
        e = model.head.lm.emb(x).detach().requires_grad_(True)
        (g_e,) = torch.autograd.grad(model.injection(e).sum(), e, allow_unused=True)
        assert g_e is None or not g_e.abs().sum()
    LW, heads, ew, eb, a, off, TW, theads, win, proj, K_ = tr.load_trunk(model.state_dict())
    FL, FT, winT, projT = tr.prepare_fast(LW, TW, win, proj)
    toks = x[0].numpy()
    scale = max(1.0, float(np.abs(H).max()))
    assert np.allclose(tr.hidden_states_trunk(toks, K, 1, *LW, heads, *TW, theads, win, proj), H, rtol=2e-3, atol=2e-3 * scale)
    assert np.allclose(tr.hidden_states_trunk_fast(toks, K, 1, *FL, heads, *FT, theads, winT, projT), H, rtol=2e-3, atol=2e-3 * scale)
    IDX = _index()
    prompt = toks[:6].copy()
    out, _, _ = tr.generate_trunk(prompt, T - 6, M, 0, K, 1, *LW, heads, ew, eb, a, off, *TW, theads, win, proj, *IDX)
    assert list(out) == _pytorch_greedy(model, prompt, T - 6)


def test_auxiliary_head_is_training_only_and_causal():
    K, T = 4, 24
    m = _model(K, T=T, seed=90, std=0.3, gate=True, detach_in=True, aux=True)
    w = _tokens(3, T, seed=5)
    x, y = w[:, :-1], w[:, 1:]
    lp, in_sl, lpa = m.logp_train(x, y, aux=True)
    assert lpa.shape == (3, T - K + 1) and torch.isfinite(lpa).all()
    assert torch.allclose(lp, m.logp(x, y)[0], atol=2e-4, rtol=1e-4)                  # the model's own loss is unchanged
    # the auxiliary loss sends no gradient into the embedding, the escape unit, the prior scalars or the local core
    ps = dict(m.named_parameters())
    g = torch.autograd.grad(-lpa.mean(), [p for p in ps.values() if p.requires_grad], allow_unused=True)
    for (name, _), gi in zip([(n, p) for n, p in ps.items() if p.requires_grad], g):
        touched = gi is not None and bool(gi.abs().sum() > 0)
        assert touched == (name.startswith("trunk.") or name.startswith("win.") or name.startswith("aux")), name
    # causal: the auxiliary prediction at position t does not change when later tokens change
    with torch.no_grad():
        t = 13
        w2 = w.clone(); w2[:, t + 2:] = (w[:, t + 2:] + 1) % V                         # x_{t+1} = y_t kept
        lpa2 = m.logp_train(w2[:, :-1], w2[:, 1:], aux=True)[2]
        assert torch.allclose(lpa2[:, :t - (K - 1) + 1], lpa[:, :t - (K - 1) + 1], atol=1e-5)
    # a model built without the auxiliary head loads the same checkpoint
    m2 = _model(K, T=T, seed=91, std=0.3, gate=True, detach_in=True)
    m2.load_compat(m.state_dict())
    with torch.no_grad():
        assert torch.allclose(m2.logp(x, y)[0], m.logp(x, y)[0], atol=1e-6)


def test_load_compat_for_models_without_trunk():
    m = _model(0, seed=3)
    m2 = _model(0, seed=4)
    m2.load_compat(m.state_dict())
    w = _tokens(2, 24)
    with torch.no_grad():
        assert torch.equal(m2.logp(w[:, :-1], w[:, 1:])[0], m.logp(w[:, :-1], w[:, 1:])[0])
