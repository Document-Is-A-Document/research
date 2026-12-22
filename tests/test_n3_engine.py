"""Worker n3: the compiled decoding path of the keyed head reproduces the PyTorch model's exact greedy tokens."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_keyed as tk  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402
from escape_keyed_lm import CatKeyFn, KeyedHead, NeuralKeyFn, PatternKeyFn  # noqa: E402
from keyed_index import NOKEY, build_keyed_lists, concat_levels, make_patterns, parse_patterns, pattern_keys  # noqa: E402
from neural_key import PQ, KeyModel, code_keys, parse_levels  # noqa: E402

V, T, M, D = 40, 32, 8, 64


@pytest.fixture(scope="module")
def stream():
    return np.random.default_rng(1).integers(0, V, size=6000).astype(np.uint16)


@pytest.fixture(scope="module")
def idx(stream):
    return build_index(stream, V)


def _pattern_source(stream):
    cls = (np.arange(V) % 5).astype(np.int32)
    spec = parse_patterns("t-2,t0;c-2,c-1,t0")
    tok = stream.astype(np.int64)
    K = pattern_keys(tok[:-1], cls, *make_patterns(spec))
    XL = concat_levels([build_keyed_lists(K[K[:, l] != NOKEY, l], tok[1:][K[:, l] != NOKEY], V) for l in range(len(spec))])
    return PatternKeyFn(cls, spec), XL


def _neural_source(stream, key_state, tree, levels="J;c0;t,c1", resid=False):
    km = KeyModel(key_state, V, T)
    tok = torch.from_numpy(stream.astype(np.int64))
    half = T // 2
    wins = torch.stack([tok[s:s + T] for s in range(0, len(tok) - T - 1, half)])
    h = km.hidden(wins)
    km.set_norm(h.reshape(-1, D).mean(0), h.reshape(-1, D).std(0))
    q8 = km.states(wins)
    pq = PQ.fit(q8.reshape(-1, D).numpy(), n_sub=2, K=16, iters=6, seed=0, tree=tree,
                tok=wins.reshape(-1).numpy() if resid else None, V=V)
    lv = parse_levels(levels)
    qs = torch.cat([q8[0]] + [q8[i, half:] for i in range(1, q8.shape[0])]).numpy()
    n = qs.shape[0] - 1
    st = stream[:n].astype(np.int64)
    keys = code_keys(pq.assign(qs[:n], st), st, lv, pq.K, np.r_[-1, st[:-1]])
    XL = concat_levels([build_keyed_lists(keys[keys[:, l] != NOKEY, l], stream[1:n + 1].astype(np.int64)[keys[:, l] != NOKEY], V) for l in range(len(lv))])
    return NeuralKeyFn(km, pq, lv), XL


def _randomise(model, seed):
    torch.manual_seed(seed)
    for n, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.4)
    return model.eval()


def _check(model, key_mode, rng, c, R, expect_both_branches=True):
    n_tail = 0
    for trial in range(4):
        with torch.no_grad():
            model.esc.bias.fill_(9.0 if trial % 2 else -9.0)          # escape fires on (almost) all / none of the positions
        args = tk.engine_args(model, key_mode)
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        out, tails = tk.generate_keyed(prompt, T - 5, M, c, R, np.float32(model.min_lc), np.float32(model.min_ls), 0, *args)
        n_tail += tails
        ref = list(prompt)
        with torch.no_grad():
            for _ in range(T - 5):                                    # the growing sequence through the PyTorch model
                x = torch.tensor([ref]); y = torch.zeros_like(x)
                ref.append(int(model.logp(x, y)[4][0, -1]))
        assert list(out) == ref, (trial, list(out), ref)
        out2, tails2 = tk.generate_keyed(prompt, T - 5, M, c, R, np.float32(model.min_lc), np.float32(model.min_ls), 1, *args)
        assert list(out2) == ref and tails2 == T - 5
    if expect_both_branches:
        assert 0 < n_tail < 4 * (T - 5)


@pytest.mark.parametrize("min_count,min_share", [(1, 0.0), (3, 0.02)])
def test_engine_pattern_source(stream, idx, min_count, min_share):
    keyfn, XL = _pattern_source(stream)
    model = _randomise(KeyedHead(V, D, 2, T, M, idx, XL, keyfn, c=3, R=8, min_count=min_count, min_share=min_share), 1)
    _check(model, None, np.random.default_rng(2), 3, 8)


@pytest.mark.parametrize("tree", [0, 4])
def test_engine_neural_source_two_cores(stream, idx, tree):
    torch.manual_seed(5)
    key_model = _randomise(Head(V, D, 1, T, M, idx), 6)
    keyfn, XL = _neural_source(stream, key_model.state_dict(), tree)
    model = _randomise(KeyedHead(V, D, 2, T, M, idx, XL, keyfn, c=3, R=8), 7)
    _check(model, None, np.random.default_rng(3), 3, 8)


def test_engine_residual_codes_and_previous_token_keys(stream, idx):
    key_model = _randomise(Head(V, D, 1, T, M, idx), 13)
    keyfn, XL = _neural_source(stream, key_model.state_dict(), 0, "p,t,c0;t,J;t,c1;c0", resid=True)
    assert keyfn.pq.tq is not None
    model = _randomise(KeyedHead(V, D, 2, T, M, idx, XL, keyfn, c=3, R=8), 14)
    _check(model, None, np.random.default_rng(7), 3, 8)


def test_engine_neural_source_one_core(stream, idx):
    """keys from the head core's own state (frozen-core variant, learned logit scale tau): key model = the model's own core."""
    base = _randomise(KeyedHead(V, D, 2, T, M, idx, c=0), 8)
    keyfn, XL = _neural_source(stream, base.state_dict(), 0, "J;c0;c1")
    model = KeyedHead(V, D, 2, T, M, idx, XL, keyfn, c=3, R=8, learn_tau=True, untie=True)     # separate output embeddings
    _randomise(model, 9)
    assert "out" in model.state_dict() and not torch.equal(model.out, model.lm.emb.weight)
    with torch.no_grad():
        model.tau.fill_(0.6)
    with torch.no_grad():                                             # the head core IS the key core
        for k, v in keyfn.km.lm.state_dict().items():
            model.lm.state_dict()[k].copy_(v)
    _check(model, 2, np.random.default_rng(4), 3, 8)


def test_engine_neural_plus_pattern(stream, idx):
    key_model = _randomise(Head(V, D, 1, T, M, idx), 10)
    nfn, NXL = _neural_source(stream, key_model.state_dict(), 0, "J;c0")
    pfn, PXL = _pattern_source(stream)
    XL = tuple(np.concatenate([a, b]) for a, b in zip(NXL[:4], PXL[:4])) + (np.concatenate([NXL[4], NXL[4][-1] + PXL[4][1:]]),)
    model = _randomise(KeyedHead(V, D, 2, T, M, idx, XL, CatKeyFn([nfn, pfn]), c=4, R=8), 11)
    _check(model, None, np.random.default_rng(5), 4, 8)


def test_engine_without_keyed_source_equals_escape_engine(stream, idx):
    base = _randomise(Head(V, D, 2, T, M, idx), 12)
    mine = KeyedHead(V, D, 2, T, M, idx, c=0).eval()
    sd = mine.state_dict()
    for k, v in base.state_dict().items():
        if k == "off":
            sd[k][:4] = v
        else:
            sd[k] = v
    mine.load_state_dict(sd)
    rng = np.random.default_rng(6)
    W, heads, ew, eb, a, off = ti.load_escape(base.state_dict())
    for trial in range(3):
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        ref, tails_ref = ti.generate_escape(prompt, T - 5, M, 0, *W, heads, ew, eb, a, off, *idx)
        out, tails = tk.generate_keyed(prompt, T - 5, M, 0, 8, np.float32(0), np.float32(-1e30), 0, *tk.engine_args(mine))
        assert list(out) == list(ref) and tails == tails_ref
