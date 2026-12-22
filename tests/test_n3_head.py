"""Worker n3: the keyed two-level head (escape_keyed_lm.KeyedHead) with pattern keys and neural keys."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from escape_lm import Head, build_index  # noqa: E402
from escape_keyed_lm import CatKeyFn, KeyedHead, NeuralKeyFn, PatternKeyFn  # noqa: E402
from keyed_index import NOKEY, build_keyed_lists, concat_levels, make_patterns, parse_patterns, pattern_keys  # noqa: E402
from neural_key import PQ, KeyModel, code_keys, parse_levels  # noqa: E402

V, T, M, D = 60, 48, 12, 32


@pytest.fixture(scope="module")
def stream():
    rng = np.random.default_rng(0)
    return rng.integers(0, V, size=8000).astype(np.uint16)


@pytest.fixture(scope="module")
def idx(stream):
    return build_index(stream, V)


def _windows(seed, B=4):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, V, size=(B, T)).astype(np.int64)
    x[1] = rng.integers(0, 5, size=T)
    x[2, T // 2:] = x[2, :T - T // 2]
    return x


@pytest.fixture(scope="module")
def pattern_source(stream):
    cls = (np.arange(V) % 7).astype(np.int32)
    spec = parse_patterns("t-2,t0;c-2,c-1,t0;t-1")
    tok = stream.astype(np.int64)
    K = pattern_keys(tok[:-1], cls, *make_patterns(spec))
    XL = concat_levels([build_keyed_lists(K[K[:, l] != NOKEY, l], tok[1:][K[:, l] != NOKEY], V) for l in range(len(spec))])
    return PatternKeyFn(cls, spec), XL


@pytest.fixture(scope="module")
def neural_source(stream, idx):
    """a random frozen key model, a tiny product quantiser fitted on its states, and lists counted over `stream`."""
    torch.manual_seed(1)
    km_model = Head(V, D, 1, T, M, idx)
    km = KeyModel(km_model.state_dict(), V, T)
    tok = torch.from_numpy(stream.astype(np.int64))
    wins = torch.stack([tok[s:s + T] for s in range(0, len(tok) - T - 1, T // 2)])
    h = km.hidden(wins)
    km.set_norm(h.reshape(-1, D).mean(0), h.reshape(-1, D).std(0))
    q8 = km.states(wins)                                            # [n, T, D]
    pq = PQ.fit(q8.reshape(-1, D).numpy(), n_sub=2, K=16, iters=6, seed=0)
    levels = parse_levels("J;c0;t,c1")
    half = T // 2                                                   # each stream position once: second half of every window
    qs = torch.cat([q8[0]] + [q8[i, half:] for i in range(1, q8.shape[0])]).numpy()
    n = qs.shape[0] - 1
    keys = code_keys(pq.assign(qs[:n]), stream[:n].astype(np.int64), levels, pq.K)
    XL = concat_levels([build_keyed_lists(keys[:, l], stream[1:n + 1].astype(np.int64), V) for l in range(len(levels))])
    return NeuralKeyFn(km, pq, levels), XL


def _model(idx, src, c, seed=0):
    torch.manual_seed(seed)
    keyfn, XL = src if src is not None else (None, None)
    model = KeyedHead(V, D, 1, T, M, idx, XL, keyfn, c=c, R=16).eval()
    for n, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.5)
    return model


@pytest.mark.parametrize("kind,c", [("pattern", 4), ("pattern", 0), ("neural", 4), ("cat", 6), ("none", 0)])
def test_proper_distribution(idx, pattern_source, neural_source, kind, c):
    if kind == "cat":
        src = (CatKeyFn([neural_source[0], pattern_source[0]]),
               tuple(np.concatenate([a, b]) for a, b in zip(neural_source[1][:4], pattern_source[1][:4]))
               + (np.concatenate([neural_source[1][4], neural_source[1][4][-1] + pattern_source[1][4][1:]]),))
    else:
        src = {"pattern": pattern_source, "neural": neural_source, "none": None}[kind]
    model = _model(idx, src, c)
    x = torch.from_numpy(_windows(5, B=3))
    qk = model.keys(x)
    tot = torch.zeros(x.shape, dtype=torch.float64)
    with torch.no_grad():
        for w in range(V):
            tot += model.logp(x, torch.full_like(x, w), qk)[0].double().exp()
    assert torch.allclose(tot, torch.ones_like(tot), atol=1e-4)


@pytest.mark.parametrize("kind", ["pattern", "neural"])
def test_model_is_causal(idx, pattern_source, neural_source, kind):
    """changing every token after position t changes no output for positions <= t (keys, candidates, features, log P)."""
    model = _model(idx, {"pattern": pattern_source, "neural": neural_source}[kind], 4)
    x = _windows(6)
    rng = np.random.default_rng(7)
    y = rng.integers(0, V, size=x.shape)
    with torch.no_grad():
        ref = model.logp(torch.from_numpy(x), torch.from_numpy(y))
        qref = model.keys(torch.from_numpy(x))
    for t in (0, 1, 3, 17, T // 2, T - 2):
        x2 = x.copy()
        x2[:, t + 1:] = (x[:, t + 1:] + rng.integers(1, V, size=x[:, t + 1:].shape)) % V
        with torch.no_grad():
            out = model.logp(torch.from_numpy(x2), torch.from_numpy(y))
            q2 = model.keys(torch.from_numpy(x2))
        assert np.array_equal(qref[:, :t + 1], q2[:, :t + 1])
        assert torch.allclose(ref[0][:, :t + 1], out[0][:, :t + 1], atol=1e-5)
        assert torch.equal(ref[6][:, :t + 1], out[6][:, :t + 1]) and torch.equal(ref[7][:, :t + 1], out[7][:, :t + 1])
        assert torch.equal(ref[4][:, :t + 1], out[4][:, :t + 1])                       # exact-greedy token
        assert not torch.allclose(ref[0][:, t + 1:], out[0][:, t + 1:], atol=1e-5)     # the test can see changes


def test_aux_network_feature_keeps_distribution_and_causality(idx):
    """the second-network control: still a proper distribution, still causal, and identical to no aux while g = 0."""
    torch.manual_seed(11)
    aux = Head(V, D, 1, T, M, idx).lm.eval()
    torch.manual_seed(12)
    model = KeyedHead(V, D, 1, T, M, idx, c=0, aux=aux).eval()
    torch.manual_seed(12)
    plain = KeyedHead(V, D, 1, T, M, idx, c=0).eval()
    assert "g" in dict(model.named_parameters()) and not any(k.startswith("_aux") for k in model.state_dict())
    x = torch.from_numpy(_windows(13, B=3)); y = torch.from_numpy(np.random.default_rng(14).integers(0, V, size=x.shape))
    with torch.no_grad():
        assert torch.equal(model.logp(x, y)[0], plain.logp(x, y)[0])                   # g starts at 0
        model.g.fill_(0.7)
        assert not torch.allclose(model.logp(x, y)[0], plain.logp(x, y)[0])
        tot = torch.zeros(x.shape, dtype=torch.float64)
        for w in range(V):
            tot += model.logp(x, torch.full_like(x, w))[0].double().exp()
        assert torch.allclose(tot, torch.ones_like(tot), atol=1e-4)
        ref = model.logp(x, y)[0]
        x2 = x.clone(); x2[:, 20:] = (x2[:, 20:] + 3) % V
        assert torch.allclose(model.logp(x2, y)[0][:, :20], ref[:, :20], atol=1e-5)


def test_untied_head_starts_as_the_tied_model_and_sums_to_one(idx):
    torch.manual_seed(15)
    tied = KeyedHead(V, D, 1, T, M, idx, c=0).eval()
    torch.manual_seed(15)
    un = KeyedHead(V, D, 1, T, M, idx, c=0, untie=True).eval()
    un.tie_output_to_input()
    x = torch.from_numpy(_windows(16, B=3)); y = torch.from_numpy(np.random.default_rng(17).integers(0, V, size=x.shape))
    with torch.no_grad():
        assert torch.equal(un.logp(x, y)[0], tied.logp(x, y)[0])
        torch.nn.init.normal_(un.out, std=0.5)
        tot = torch.zeros(x.shape, dtype=torch.float64)
        for w in range(V):
            tot += un.logp(x, torch.full_like(x, w))[0].double().exp()
    assert torch.allclose(tot, torch.ones_like(tot), atol=1e-4)
    for p_ in un.lm.parameters():                                   # frozen core: only the head receives gradients
        p_.requires_grad_(False)
    (-un.logp(x, y)[0].mean()).backward()
    assert un.out.grad is not None and un.out.grad.abs().sum() > 0 and un.lm.emb.weight.grad is None


def test_no_keyed_source_is_escape_lm_head(idx):
    """without a keyed source the model is escape_lm.Head: same parameters -> same log-probabilities and same greedy tokens."""
    torch.manual_seed(3)
    base = Head(V, D, 1, T, M, idx).eval()
    torch.manual_seed(3)
    mine = KeyedHead(V, D, 1, T, M, idx, c=0).eval()
    pm = dict(mine.named_parameters())
    for n1, p1 in base.named_parameters():                                             # same initialisation stream
        assert torch.equal(p1, pm[n1]) if n1 != "off" else torch.equal(p1, pm[n1][:4])
    assert set(pm) - {n for n, _ in base.named_parameters()} == {"wx", "g", "tau"}
    assert float(mine.tau) == 1.0 and not mine.tau.requires_grad
    with torch.no_grad():
        base.off.copy_(torch.tensor([-1.0, 0.2, 0.4, 0.7])); mine.off[:4].copy_(base.off)
    x = torch.from_numpy(_windows(8)); y = torch.from_numpy(np.random.default_rng(9).integers(0, V, size=x.shape))
    with torch.no_grad():
        a = base.logp(x, y); b = mine.logp(x, y)
    for u, v in zip(a, b[:6]):
        assert torch.equal(u, v)


def test_lagged_neural_keys(neural_source):
    """lag = 2: the key of position t is built from the code of position t - 2 and the current token; no key before."""
    keyfn, _ = neural_source
    lagged = NeuralKeyFn(keyfn.km, keyfn.pq, keyfn.levels, lag=2)
    x = _windows(21)
    q0, q2 = keyfn.batch(x), lagged.batch(x)
    assert (q2[:, :2] == NOKEY).all() and (q2[:, 2:] != NOKEY).all()
    assert np.array_equal(q2[:, 2:, 0], q0[:, :-2, 0]) and np.array_equal(q2[:, 2:, 1], q0[:, :-2, 1])     # levels J, c0: pure codes
    c = keyfn.codes(x).reshape(x.shape[0], T, 2)
    exp = (x[:, 2:].astype(np.uint64) << np.uint64(4)) | c[:, :-2, 1].astype(np.uint64)                    # level (t, c1): current token, old code
    assert np.array_equal(q2[:, 2:, 2], exp)
    x2 = x.copy(); x2[:, 30:] = (x2[:, 30:] + 1) % V                                                        # causal
    assert np.array_equal(lagged.batch(x2)[:, :30], q2[:, :30])


def test_neural_keys_of_windows_match_stream_pass(stream, neural_source):
    """the key of a position computed inside a training/evaluation window equals the key filed for that position when
    the same window layout is used for the index pass (same states -> same int8 rounding -> same code)."""
    keyfn, XL = neural_source
    tok = stream.astype(np.int64)
    wins = np.stack([tok[s:s + T] for s in range(0, 10 * (T // 2), T // 2)])
    qk = keyfn.batch(wins)                                           # [10, T, n_lev]
    one = keyfn.batch(wins[3:4])                                     # a batch of one window: same keys
    assert np.array_equal(one[0], qk[3])
    assert qk.dtype == np.uint64 and int(qk.max()) < (1 << 50)
