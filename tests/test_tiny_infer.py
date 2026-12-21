"""The numba single-stream engine must reproduce the PyTorch model (hidden states, greedy tokens, shortlist)."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tiny_infer as ti  # noqa: E402
from tiny_lm import LM  # noqa: E402
from ngram import KneserNey  # noqa: E402


@pytest.mark.parametrize("mem_in,mem_out", [(0, 0), (8, 0), (8, 8)])
def test_engine_matches_pytorch(mem_in, mem_out):
    torch.manual_seed(0)
    V, d, L, T = 50, 64, 2, 24
    m = LM(V, d, L, T, mem_in, mem_out).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.3)
    x = torch.randint(0, V, (1, T))
    with torch.no_grad():
        H = m.hidden(x)[0].numpy()
    W, heads = ti.load(m.state_dict())
    toks = x[0].numpy().astype(np.int64)
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32); Vc = np.zeros_like(Kc)
    for t in range(T):
        h = ti.step(toks, t, *W, Kc, Vc, heads)
        assert np.allclose(h, H[t], rtol=2e-3, atol=2e-3), t
    # greedy generation, full vocabulary
    e = np.zeros(1, dtype=np.uint64); z = np.zeros(1, dtype=np.int32)
    out = ti.generate(toks[:6], T - 6, 0, *W, heads, e, z, e, z, e, z, np.zeros(1, dtype=np.int32))
    ref = list(toks[:6])
    with torch.no_grad():
        for _ in range(T - 6):
            ref.append(int(m(torch.tensor([ref]))[0, -1].argmax()))
    assert list(out) == ref


def test_shortlist_matches_python_reference():
    rng = np.random.default_rng(0)
    tok = rng.integers(0, 12, size=4000).astype(np.uint16)
    kn = KneserNey(tok, 4, 12, keep_successors=True)
    stamp = np.zeros(12, dtype=np.int64); out = np.zeros(8, dtype=np.int64)
    ctx = rng.integers(0, 12, size=200).astype(np.int64)
    for t in range(3, 200):
        c = ti.shortlist(ctx, t, 5, kn.succ[2][0], kn.succ[2][1], kn.succ[3][0], kn.succ[3][1], kn.succ[4][0], kn.succ[4][1],
                         kn.top_unigrams, stamp, t + 1, out)
        ref, _, _ = kn.successors(ctx[:t + 1], 5)
        assert list(out[:c]) == ref


def test_escape_engine_matches_pytorch_exact_greedy():
    from escape_lm import Head, build_index
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    V, d, L, T, m = 40, 64, 2, 32, 6
    train = rng.integers(0, V, size=6000).astype(np.uint16)
    IDX = build_index(train, V)
    model = Head(V, d, L, T, m, IDX, mem_in=8, prior=True).eval()
    for n, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.4)
    n_tail = 0
    for trial in range(5):
        with torch.no_grad():
            model.esc.bias.fill_(9.0 if trial % 2 else -9.0)   # escape fires on (almost) all / none of the positions
        W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        out, tails = ti.generate_escape(prompt, T - 5, m, 0, *W, heads, ew, eb, a, off, *IDX)
        n_tail += tails
        # reference: feed the growing sequence through the PyTorch model and take its exact greedy token
        ref = list(prompt)
        with torch.no_grad():
            for _ in range(T - 5):
                x = torch.tensor([ref]); y = torch.zeros_like(x)
                ref.append(int(model.logp(x, y)[4][0, -1]))
        assert list(out) == ref
        out2, tails2 = ti.generate_escape(prompt, T - 5, m, 1, *W, heads, ew, eb, a, off, *IDX)
        assert list(out2) == ref and tails2 == T - 5
    assert 0 < n_tail < 5 * (T - 5)          # both branches exercised


def test_engine_with_zero_layers():
    torch.manual_seed(0)
    V, d, T = 30, 32, 16
    m = LM(V, d, 0, T).eval()
    x = torch.randint(0, V, (1, T))
    with torch.no_grad():
        H = m.hidden(x)[0].numpy()
    W, heads = ti.load(m.state_dict())
    Kc = np.zeros((0, heads, T, d // heads), dtype=np.float32); Vc = np.zeros_like(Kc)
    toks = x[0].numpy().astype(np.int64)
    for t in range(T):
        assert np.allclose(ti.step(toks, t, *W, Kc, Vc, heads), H[t], rtol=1e-4, atol=1e-4)
