"""Bitwise context mixing over a code tree (worker n7, form B): untrained model == Kneser-Ney, proper distribution,
causality, compiled == dense PyTorch reference, gradient == autograd, best-first search == argmax, decoder == reference."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import cm_index as ci  # noqa: E402
import cm_bit as cb  # noqa: E402
import cm_bit_fast as cbf  # noqa: E402
from ngram import KneserNey  # noqa: E402

V = 60                                                       # not a power of two: 4 codes of the 6-bit tree are empty


def _stream(seed, n, vocab=V - 5):
    rng = np.random.default_rng(seed)
    nxt = rng.integers(0, vocab, size=(vocab, vocab, 3))
    out = np.zeros(n, dtype=np.int64)
    out[:2] = rng.integers(0, vocab, 2)
    for i in range(2, n):
        out[i] = nxt[out[i - 2], out[i - 1], rng.integers(0, 3)] if rng.random() < 0.8 else min(int(rng.zipf(1.3)) - 1, vocab - 1)
    return out


@pytest.fixture(scope="module", params=[(5, 0), (3, 1)])
def setup(request):
    N, perm = request.param
    train = _stream(0, 30000).astype(np.uint16)
    idx = ci.build_cm_index(train, V, N=N, K=17, chunk=7000)
    code_of = np.random.default_rng(5).permutation(V) if perm else None
    bidx = cb.build_bit_index(idx, code_of)
    kn = KneserNey(train, N, V)
    return N, train, idx, bidx, kn


def _model(idx, bidx, cache, seed=None, **kw):
    m = cb.BitModel(idx, bidx, cache=cache, **kw)
    if seed is not None:
        rng = np.random.default_rng(seed)
        m.Wt += 0.25 * rng.standard_normal(m.Wt.shape)
    return m


def test_bit_index_structure(setup):
    N, train, idx, bidx, kn = setup
    for n in range(2, N + 1):
        meta = idx["levels"][n]["meta"]
        st, g = bidx["stok"][n], bidx["gcum"][n].astype(np.int64)
        assert len(st) == meta[-1, 0] and len(g) == len(st) + 1
        for i in np.random.default_rng(n).integers(0, len(meta) - 1, 300):
            a, b = int(meta[i, 0]), int(meta[i + 1, 0])
            assert (np.diff(st[a:b].astype(np.int64)) > 0).all()                 # sorted by code, distinct
            assert g[b] - g[a] == meta[i, 1]                                     # counts add up to T
            ent = idx["levels"][n]["ent"][a:b]
            assert sorted(bidx["code_of"][ent[:, 0].astype(np.int64)].tolist()) == st[a:b].tolist()


def test_untrained_model_is_kneser_ney_and_sums_to_one(setup):
    N, train, idx, bidx, kn = setup
    ev = _stream(1, 400)
    for cache in (0, 1):
        m = _model(idx, bidx, cache)
        for t in (N + 3, 57, 200, 333):
            lp = m.logps(ev, t, 0)
            assert abs(np.exp(lp).sum() - 1.0) < 1e-12
            seqs = np.repeat(ev[None, :t + 2], V, 0).copy()
            seqs[:, t + 1] = np.arange(V)
            flat = seqs.reshape(-1)
            ref, _ = kn.logprob(flat, np.arange(V) * (t + 2) + t + 1)
            assert np.abs(lp - ref).max() < 1e-10


@pytest.mark.parametrize("cache", [0, 1])
def test_compiled_equals_dense_reference_and_sums_to_one(setup, cache):
    N, train, idx, bidx, kn = setup
    ev = _stream(2, 600)
    m = _model(idx, bidx, cache, seed=3)
    ref = cb.BitRef(m)
    for t, w0 in ((0, 0), (1, 0), (2, 1), (40, 0), (131, 64), (300, 173), (599, 480)):
        lp = m.logps(ev, t, w0)
        r = ref.logp(ev, t, w0).numpy()
        assert np.isfinite(lp).all() and abs(np.exp(lp).sum() - 1.0) < 1e-9
        assert np.abs(lp - r).max() < 1e-9
        tk, blp, nexp = m.argmax(ev, t, w0)
        assert tk == int(np.argmax(r)) and abs(blp - r.max()) < 1e-9 and nexp >= 1


def test_families_can_be_switched_off(setup):
    N, train, idx, bidx, kn = setup
    ev = _stream(2, 300)
    for use in (("depth",), ("st", "tu"), ("node", "top", "cu", "cf", "cf2"), ("tok",), cb.FAMILIES):
        m = _model(idx, bidx, 1, seed=4, use=use, DN=3)
        r = cb.BitRef(m).logp(ev, 200, 100).numpy()
        assert np.abs(m.logps(ev, 200, 100) - r).max() < 1e-9


@pytest.mark.parametrize("cache", [0, 1])
def test_pass_equals_reference_and_is_causal(setup, cache):
    N, train, idx, bidx, kn = setup
    ev = _stream(6, 700)
    m = _model(idx, bidx, cache, seed=7)
    ref = cb.BitRef(m)
    T, sf = 64, 32
    starts = np.array([0, 32, 300], dtype=np.int64)
    st = m.run_pass(2, ev, starts, T, sf)
    row = 0
    for s0 in starts:
        for q in range(sf, T):
            t = s0 + q
            if q % 7 == 0:
                r = ref.logp(ev, t, s0).numpy()
                assert abs(st[row, 0] - r[ev[t + 1]]) < 1e-9
                assert (st[row, 2] > 0.5) == (int(np.argmax(r)) == ev[t + 1])
            row += 1
    # causality: tokens after position t do not change anything at positions <= t
    ev2 = ev.copy()
    cut = 50
    ev2[cut + 1:] = (ev2[cut + 1:] * 7 + 3) % (V - 5)
    a = m.run_pass(2, ev, starts[:1], T, sf)
    b = m.run_pass(2, ev2, starts[:1], T, sf)
    n_same = cut - sf                                    # positions sf..cut-1 predict tokens <= cut (unchanged)
    assert np.array_equal(a[:n_same], b[:n_same])
    assert not np.array_equal(a[n_same:, 0], b[n_same:, 0])
    for t in (10, 30, cut):
        assert np.array_equal(m.logps(ev, t, 0), m.logps(ev2, t, 0))


@pytest.mark.parametrize("cache,use", [(0, None), (1, None), (1, cb.FAMILIES)])
def test_update_step_equals_autograd(setup, cache, use):
    N, train, idx, bidx, kn = setup
    ev = _stream(8, 300)
    m = _model(idx, bidx, cache, seed=9, **({} if use is None else {"use": use}))
    ref = cb.BitRef(m)
    T, sf, lr, acc0 = 64, 63, 0.05, 1.0
    for s0 in (0, 100, 200):
        t = s0 + sf
        Wt = torch.tensor(m.Wt.copy(), requires_grad=True)
        loss = -ref.logp(ev, t, s0, Wt)[ev[t + 1]]
        g = torch.autograd.grad(loss, Wt)[0].numpy()
        before = m.Wt.copy()
        AC = np.full_like(m.Wt, acc0)
        st = m.run_pass(1, ev, np.array([s0]), T, sf, AC=AC, lr=lr)
        assert abs(st[0, 0] + float(loss)) < 1e-9
        want = -lr * g / np.sqrt(acc0 + g * g)
        assert np.abs((m.Wt - before) - want).max() < 1e-9
        assert np.abs(g).max() > 1e-3
        assert np.abs(AC - (acc0 + g * g)).max() < 1e-9


@pytest.mark.parametrize("cache", [0, 1])
def test_decoder_equals_reference_greedy(setup, cache):
    N, train, idx, bidx, kn = setup
    ev = _stream(10, 500)
    for seed in (11, 12):
        m = _model(idx, bidx, cache, seed=seed)
        ref = cb.BitRef(m)
        for s0 in (0, 200, 400):
            prompt = ev[s0:s0 + 6]
            out, st = m.generate(prompt, 14, 0)
            toks = list(prompt)
            for _ in range(14):
                r = ref.logp(np.array(toks), len(toks) - 1, 0).numpy()
                toks.append(int(np.argmax(r)))
            assert out.tolist() == toks
            assert st[1] == 14 and st[0] >= 14
            out1, st1 = m.generate(prompt, 14, 1)                 # descent: a valid token sequence, B nodes per token
            assert out1[:6].tolist() == list(prompt) and (out1 < V).all() and st1[0] == 14 * m.B


def test_exact_ties_go_to_the_lowest_token_id(setup):
    N, train, idx, bidx, kn = setup
    m = _model(idx, bidx, 0)
    m.Wt[:] = 0.0                                             # every branch 1/2: all tokens of full depth tie
    ev = _stream(2, 50)
    lp = m.logps(ev, 20, 0)
    tk, blp, nexp = m.argmax(ev, 20, 0)
    assert tk == int(np.argmax(lp)) and abs(blp - lp.max()) < 1e-12


def test_training_reduces_heldout_loss(setup):
    N, train, idx, bidx, kn = setup
    tr, ev = _stream(20, 30000), _stream(21, 6000)
    T, sf = 64, 32
    for cache in (0, 1):
        m = _model(idx, bidx, cache)
        st_ev = np.arange(0, len(ev) - T - 1, 32)
        base = -m.run_pass(0, ev, st_ev, T, sf)[:, 0].mean()
        AC = np.full_like(m.Wt, 1.0)
        m.run_pass(1, tr, np.arange(0, len(tr) - T - 1, 32), T, sf, AC=AC, lr=0.02)
        after = -m.run_pass(0, ev, st_ev, T, sf)[:, 0].mean()
        assert after < base - 0.01


@pytest.mark.parametrize("cache", [0, 1])
def test_fast_decoder_equals_reference_decoder(setup, cache):
    N, train, idx, bidx, kn = setup
    ev = _stream(30, 4000)
    for seed, kw in ((31, {}), (32, {"use": cb.FAMILIES}), (33, {"use": ("st", "top"), "DN": 2}), (None, {})):
        m = _model(idx, bidx, cache, seed=seed, **kw)
        ws = cbf.workspace(m, max_len=64)
        fx = cbf.prepare_fast(m, D0=(3 if seed == 31 else 6 if seed == 32 else 2), L0=(4 if seed != 33 else 10 ** 6))
        assert (seed == 33) == (cbf.fast_bytes(fx) < 2000)                      # seed 33: no list is long enough for a table
        for s0 in range(0, 3900, 130):
            prompt = ev[s0:s0 + 5 + s0 % 7]
            for mode in (0, 1):
                out, st = m.generate(prompt, 40, mode)
                outf, stf = cbf.generate_fast(m, fx, ws, prompt, 40, mode)          # the workspace is reused between calls
                assert outf.tolist() == out.tolist()
                assert stf[1] == 40 and (mode == 0 or stf[0] == st[0])
        assert not ws[0].any()                                                  # window counts restored
        if seed == 31:                                                          # replay = one-step predictions
            seq = ev[100:140]
            out, st = cbf.generate_fast(m, fx, ws, seq, 30, 4)
            hits = sum(int(cbf.generate_fast(m, fx, ws, seq[:k], 1, 0)[0][-1] == seq[k]) for k in range(10, 40))
            assert out.tolist() == seq.tolist() and st[3] == hits and st[1] == 30
            assert cb.reference_check(m, m.generate(seq[:6], 12, 0)[0], 6) == 0


def test_paths_and_core_under_the_model(setup):
    """BitModel.paths reproduces run_pass; with a core added to the node logits the model is still a proper
    distribution and causal, and starts exactly at the mixer."""
    import cm_bit_core as cbc
    N, train, idx, bidx, kn = setup
    ev = _stream(40, 400)
    m = _model(idx, bidx, 1, seed=41)
    T = 32
    starts = np.array([0, 100], dtype=np.int64)
    nodes, zs, bits = m.paths(ev, starts, T, 0)
    lp = np.where(nodes >= 0, np.where(bits > 0, -np.log1p(np.exp(-zs)), -np.log1p(np.exp(zs))), 0.0).sum(1)
    assert np.abs(lp - m.run_pass(0, ev, starts, T, 0)[:, 0]).max() < 1e-9
    torch.manual_seed(0)
    core = cbc.CoreBit(V, m.B, 16, 1, T)
    x = torch.from_numpy(np.stack([ev[s:s + T] for s in starts]))
    tn, tz, tb = torch.from_numpy(nodes), torch.from_numpy(zs), torch.from_numpy(bits)
    with torch.no_grad():
        assert (core.logp(x, tn, tz, tb).numpy() - lp).__abs__().max() < 1e-5          # U = 0, c = 0, alpha = 1: the mixer
        core.U.weight.normal_(std=0.5); core.c.weight.normal_(std=0.5); core.alpha.fill_(0.7)
        got = core.logp(x, tn, tz, tb).numpy()
        h = core.lm.hidden(x).reshape(-1, 16)
        ref = cb.BitRef(m)
        for b_, t_ in ((0, 5), (0, 31), (1, 17)):
            A, Rw, Mk, live = ref.node_tables(ev, starts[b_] + t_, starts[b_])
            W = (torch.as_tensor(m.Wt)[torch.as_tensor(Rw)] * torch.as_tensor(Mk)[:, :, None]).sum(1)
            zmix = (W[:, :m.F] * torch.as_tensor(A)).sum(1) + W[:, m.F]                 # mixer logit of every node
            ids = torch.arange(1 << m.B)
            z = core.node_logits(h[b_ * T + t_][None].expand(1 << m.B, -1), ids[:, None], zmix[:, None])[:, 0]
            lv = torch.as_tensor(live)
            lr = torch.where(lv, torch.nn.functional.logsigmoid(z), torch.full_like(z, -float("inf")))
            ll = torch.where(lv, torch.nn.functional.logsigmoid(-z), torch.zeros_like(z))
            full = torch.zeros(1, dtype=torch.float64)
            for d in range(m.B):
                sl = slice(1 << d, 2 << d)
                full = torch.stack([full + ll[sl], full + lr[sl]], 1).reshape(-1)
            full = full[:V][torch.as_tensor(bidx["code_of"])].numpy()
            assert abs(np.exp(full).sum() - 1.0) < 1e-6                                  # float32 core, float64 tree
            assert abs(full[ev[starts[b_] + t_ + 1]] - got[b_ * T + t_]) < 1e-5
        ev2 = ev.copy(); ev2[21:] = (ev2[21:] * 5 + 1) % (V - 5)                         # causality of the whole model
        n2, z2, b2 = m.paths(ev2, starts[:1], T, 0)
        x2 = torch.from_numpy(ev2[None, :T])
        got2 = core.logp(x2, torch.from_numpy(n2), torch.from_numpy(z2), torch.from_numpy(b2)).numpy()
        assert np.abs(got2[:20] - got[:20]).max() < 1e-6 and np.abs(got2[20:] - got[20:T]).max() > 1e-3
