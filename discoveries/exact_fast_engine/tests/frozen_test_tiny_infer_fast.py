"""The fast engine (implementations/tiny_infer_fast.py) must reproduce the reference engine (tiny_infer.py) token for
token and hidden state for hidden state, and PyTorch as tests/test_tiny_infer.py requires of the reference."""
import math
import os, sys
import numpy as np
import pytest
import torch
from numba import njit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
from tiny_lm import LM  # noqa: E402
from ngram import KneserNey  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402

V_SMALL = 300


def _model(V, d, L, T, mem_in, mem_out, seed, std=None):
    torch.manual_seed(seed)
    m = LM(V, d, L, T, mem_in, mem_out).eval()
    if std is not None:
        for p in m.parameters():
            torch.nn.init.normal_(p, std=std)
    return m


def _ref_hidden(W, heads, toks, T):
    L, d = W[4].shape[0], W[0].shape[1]
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32); Vc = np.zeros_like(Kc)
    return np.stack([ti.step(toks, t, *W, Kc, Vc, heads) for t in range(len(toks))])


_IDX = {}


def _index(V):
    if V not in _IDX:
        rng = np.random.default_rng(7)
        # Zipf-like tokens so that contexts repeat and shortlists have varied lengths
        train = np.minimum((rng.pareto(1.1, size=60000)).astype(np.int64), V - 1).astype(np.uint16)
        _IDX[V] = (train, build_index(train, V))
    return _IDX[V]


@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("L", [0, 1, 2, 4])
@pytest.mark.parametrize("mem_in,mem_out", [(0, 0), (8, 0), (8, 8)])
def test_fast_matches_reference_and_pytorch(d, L, mem_in, mem_out):
    V, T = V_SMALL, 40
    m = _model(V, d, L, T, mem_in, mem_out, seed=d + 10 * L + mem_in + mem_out, std=0.2 if L else None)
    rng = np.random.default_rng(d + L)
    toks = rng.integers(0, V, size=T).astype(np.int64)
    with torch.no_grad():
        H = m.hidden(torch.from_numpy(toks)[None])[0].numpy()
    W, heads = ti.load(m.state_dict())
    FW = tf.prepare(W)
    Href = _ref_hidden(W, heads, toks, T)
    Hf = tf.hidden_states_fast(toks, *FW, heads)
    scale = max(1.0, float(np.abs(Href).max()))
    assert np.abs(Hf - Href).max() <= 1e-3 * scale                       # old vs new
    assert np.allclose(Hf, H, rtol=2e-3, atol=2e-3 * scale)               # new vs PyTorch
    # greedy generation, full vocabulary: token for token, old vs new vs PyTorch
    e = np.zeros(1, dtype=np.uint64); z = np.zeros(1, dtype=np.int32)
    P = 6
    old = ti.generate(toks[:P], T - P, 0, *W, heads, e, z, e, z, e, z, np.zeros(1, dtype=np.int32))
    S0 = tf.prepare_index(e, z, e, z, e, z, np.zeros(1, dtype=np.int32))
    new = tf.generate_fast(toks[:P], T - P, 0, *FW, heads, *S0, *tf.NO_SCREEN)
    SC = tf.prepare_screen(FW[0])
    assert list(tf.generate_fast(toks[:P], T - P, 0, *FW, heads, *S0, *SC)) == list(old)      # int8-screened product
    assert list(new) == list(old)
    ref = list(toks[:P])
    with torch.no_grad():
        for _ in range(T - P):
            ref.append(int(m(torch.tensor([ref]))[0, -1].argmax()))
    assert list(new) == ref
    # shortlist generation and teacher-forced statistics: old vs new
    train, IDX = _index(V)
    S_old = (IDX[0], IDX[1], IDX[3], IDX[4], IDX[6], IDX[7], IDX[9])
    for bits in (None, 3):
        S_new = tf.prepare_index(*S_old, bits=bits)
        for msize in (4, 16, 64):
            for s in (0, 5):
                prompt = train[s * 100:s * 100 + P].astype(np.int64)
                assert list(tf.generate_fast(prompt, T - P, msize, *FW, heads, *S_new, *tf.NO_SCREEN)) == \
                    list(ti.generate(prompt, T - P, msize, *W, heads, *S_old))
    seq = train[1000:1000 + T + 1].astype(np.int64)
    MS = np.array([2, 8, 32], dtype=np.int64)
    assert (tf.teacher_forced_fast(seq, MS, *FW, heads, *S_new) == ti.teacher_forced(seq, MS, *W, heads, *S_old)).all()


@pytest.mark.parametrize("d,L,mem_in", [(64, 1, 0), (64, 2, 8), (128, 2, 0), (128, 0, 0), (256, 4, 0), (128, 1, 8)])
def test_escape_fast_matches_reference(d, L, mem_in):
    V, T, m = V_SMALL, 40, 12
    train, IDX = _index(V)
    torch.manual_seed(d + L)
    rng = np.random.default_rng(d + L)
    model = Head(V, d, L, T, m, IDX, mem_in=mem_in, prior=True).eval()
    for n, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.3)
    E = tf.prepare_index_escape(*IDX)
    n_tail = 0
    P = 5
    for trial in range(6):
        with torch.no_grad():
            model.esc.bias.fill_([-9.0, 9.0, 2.0][trial % 3])      # escape fires on none / all / some positions
        W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
        FW = tf.prepare(W)
        prompt = train[trial * 500:trial * 500 + P].astype(np.int64)
        for mode in (0, 1, 2, 4, 5, 6, 7, 8):
            out, tails = ti.generate_escape(prompt, T - P, m, mode, *W, heads, ew, eb, a, off, *IDX)
            for SC in (tf.NO_SCREEN, tf.prepare_screen(FW[0])):
                outf, tailsf, _ = tf.generate_escape_fast(prompt, T - P, m, mode, *FW, heads, ew, eb, a, off, *E, *SC)
                assert list(outf) == list(out), (trial, mode)
                assert tailsf == tails
            if mode == 0:
                n_tail += tails
                exact = list(out)
            if mode in (1, 8):
                assert list(out) == exact and tails == T - P       # tail everywhere = exact greedy
            if mode == 4:
                assert tails == 0
        # PyTorch reference for exact greedy
        ref = list(prompt)
        with torch.no_grad():
            for _ in range(T - P):
                xx = torch.tensor([ref]); yy = torch.zeros_like(xx)
                ref.append(int(model.logp(xx, yy)[4][0, -1]))
        assert exact == ref
    assert 0 < n_tail < 6 * (T - P)


def test_lookup_matches_searchsorted():
    rng = np.random.default_rng(3)
    for n, bits in ((1, 4), (5, 1), (1000, 6), (1000, 10), (50000, 12), (50000, 24)):
        ck = np.sort(rng.integers(0, 2 ** 63, size=n, dtype=np.int64).astype(np.uint64) * np.uint64(2) + np.uint64(1))
        ck = np.sort(np.concatenate([ck, ck[: n // 3], ck[: n // 7]]))                 # runs of equal keys
        if n == 1000:
            ck = np.sort(np.concatenate([ck, np.full(700, ck[n // 2])]))               # one very long run
        dr, sh = tf.build_dir(ck, bits)
        qs = np.concatenate([ck[rng.integers(0, len(ck), 3000)], rng.integers(0, 2 ** 63, size=3000, dtype=np.int64).astype(np.uint64) * np.uint64(2),
                             np.array([0, 1, 2 ** 64 - 1, 2 ** 63], dtype=np.uint64), ck[:3] - np.uint64(1), ck[-3:] + np.uint64(1)])
        ref = np.searchsorted(ck, qs)
        got = np.array([tf._lower(ck, dr, sh, q) for q in qs])
        assert (got == ref).all()


def test_shortlist_fast_matches_python_reference():
    rng = np.random.default_rng(0)
    tok = rng.integers(0, 12, size=4000).astype(np.uint16)
    kn = KneserNey(tok, 4, 12, keep_successors=True)
    S = tf.prepare_index(kn.succ[2][0], kn.succ[2][1], kn.succ[3][0], kn.succ[3][1], kn.succ[4][0], kn.succ[4][1], kn.top_unigrams)
    stamp = np.zeros(12, dtype=np.int64); out = np.zeros(8, dtype=np.int64)
    ctx = rng.integers(0, 12, size=200).astype(np.int64)
    for t in range(0, 200):
        c = tf.shortlist_fast(ctx, t, 5, *S, stamp, t + 1, out)
        if t >= 3:
            ref, _, _ = kn.successors(ctx[:t + 1], 5)
            assert list(out[:c]) == ref
        stamp2 = np.zeros(12, dtype=np.int64); out2 = np.zeros(8, dtype=np.int64)
        c2 = ti.shortlist(ctx, t, 5, kn.succ[2][0], kn.succ[2][1], kn.succ[3][0], kn.succ[3][1], kn.succ[4][0], kn.succ[4][1],
                          kn.top_unigrams, stamp2, t + 1, out2)
        assert c == c2 and list(out[:c]) == list(out2[:c2])


def test_erf_gelu_exp_accuracy():
    xs = np.concatenate([np.linspace(-12, 12, 200001), np.array([-1e4, -40, -4.0001, -4, 4, 4.0001, 40, 1e4, 0.0, 1e-30, -1e-30])]).astype(np.float32)
    got = np.array([tf._erf32(x) for x in xs[::7]], dtype=np.float64)
    ref = np.array([math.erf(float(x)) for x in xs[::7]])
    assert np.abs(got - ref).max() < 1e-7
    for x in (4.0, 5.0, 100.0):
        assert tf._erf32(np.float32(x)) == np.float32(1.0) and tf._erf32(np.float32(-x)) == np.float32(-1.0)
    u = xs.copy()
    tf._gelu_inplace(u)
    g_torch = torch.nn.functional.gelu(torch.from_numpy(xs)).numpy()
    g_old = ti._gelu(xs)
    exact = np.array([0.5 * float(v) * (1 + math.erf(float(v) / math.sqrt(2))) for v in xs])
    fin = np.abs(xs) <= 12
    assert np.abs(u[fin] - exact[fin]).max() < 6e-7                   # float32 rounding of the expression at |x| ~ 5
    assert np.abs(u[fin] - g_old[fin]).max() < 5e-7                   # old engine's GELU
    # PyTorch's own float32 GELU is 1.1e-6 away from the exact value (and 1.2e-6 from the old engine) near x = 3.4
    assert np.abs(u[fin] - g_torch[fin]).max() <= max(1e-6, 1.01 * np.abs(g_old[fin] - g_torch[fin]).max())
    assert np.abs(u[np.abs(xs) <= 2] - g_torch[np.abs(xs) <= 2]).max() < 1e-6
    assert np.allclose(u[~fin], g_torch[~fin], rtol=1e-6)
    # exp used by the attention softmax and by the tail log-sum-exp
    x = np.concatenate([-np.logspace(-8, 2.2, 5000), [0.0, -104.0]])
    got = np.array([tf._exp64(v) for v in x])
    ok = x >= -104
    assert np.abs(got[ok] / np.exp(x[ok]) - 1).max() < 1e-9
    assert (got[~ok] < 1e-44).all()
    sc = (x[ok] + 3.0).astype(np.float32)
    ref32 = np.exp((sc - np.float32(3.0)).astype(np.float64))        # the float32 subtraction is the reference's too
    tf._exp_shift(sc, len(sc), np.float32(3.0))
    assert np.abs(sc / ref32 - 1)[ref32 > 1e-37].max() < 2e-7


@njit
def _old_tail_expression(z, e, bv, zmax):
    """the lines of tiny_infer.generate_escape, verbatim, compiled by numba as they are there."""
    lse = zmax + np.log(np.exp(z - zmax).sum())
    return e > bv and e + zmax - lse > bv


def test_tail_decision_equals_reference():
    """_tail_wins must return exactly what the reference float32 formula returns, including near ties."""
    rng = np.random.default_rng(5)
    w64 = np.zeros(8192); stats = np.zeros(1, dtype=np.int64)
    n_true = n_band = 0
    N = 600
    for trial in range(N):
        scale = [0.1, 1.0, 5.0, 30.0][trial % 4]
        z = (rng.standard_normal(8192) * scale + rng.uniform(-50, 50)).astype(np.float32)
        z[rng.integers(0, 8192, 64)] = np.float32(-1e30)                  # masked candidates
        zmax = z.max()
        logS = float(np.log(np.exp(z.astype(np.float64) - float(zmax)).sum()))
        bv = np.float32(rng.uniform(-20, 20))
        kind = trial % 5
        if kind == 0:
            e = np.float32(bv + logS + rng.uniform(-3, 3))                # generic
        elif kind == 1:
            e = np.float32(bv + logS + rng.uniform(-2e-3, 2e-3))          # inside or near the band
        elif kind == 2:
            e = np.nextafter(np.float32(bv + logS), np.float32(rng.choice([-np.inf, np.inf])))   # one float32 away from a tie
        elif kind == 3:
            e = np.float32(bv + rng.uniform(-1e-5, 1e-5))                 # around the necessary condition e > bv
        else:
            e = np.float32(bv - abs(rng.standard_normal()))               # escape cannot win
        before = stats[0]
        for force in (False, True):
            got = tf._tail_wins(z, e, bv, zmax, w64, stats, force)
            ref = tf._tail_ref(z, e, bv, zmax)
            assert bool(ref) == bool(_old_tail_expression(z, e, bv, zmax))   # the reference is tiny_infer's expression
            assert bool(got) == bool(ref), (trial, kind, force)
        n_true += int(ref); n_band += int(stats[0] > before)
    assert 50 < n_true < N - 50                                           # both outcomes exercised
    assert n_band > 20                                                    # the fallback path is exercised
    kinds_generic = N // 5
    assert n_band < N - kinds_generic                                     # ...and generic cases do not need it


def test_real_sized_models_token_for_token():
    """d=128, L=2, T=128, vocabulary 8,192 with default (trained-like scale) initialisation: 4 x 122 tokens,
    full softmax, shortlist and two-level modes."""
    V, d, L, T, m = 8192, 128, 2, 128, 64
    rng = np.random.default_rng(11)
    train = np.minimum((rng.pareto(0.9, size=300000)).astype(np.int64), V - 1).astype(np.uint16)
    IDX = build_index(train, V)
    S_old = (IDX[0], IDX[1], IDX[3], IDX[4], IDX[6], IDX[7], IDX[9])
    S_new = tf.prepare_index(*S_old)
    E = tf.prepare_index_escape(*IDX)
    torch.manual_seed(3)
    model = Head(V, d, L, T, m, IDX, mem_in=0, prior=True).eval()
    with torch.no_grad():
        for b in model.lm.blocks:                                   # make the layers matter (default init is near-identity)
            for p in b.parameters():
                p.mul_(3.0)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W)
    P = 6
    n_tail = n_full = n_scr = 0
    SCR = tf.prepare_screen(FW[0])
    for s in range(4):
        prompt = train[s * 1000:s * 1000 + P].astype(np.int64)
        for SC in (tf.NO_SCREEN, SCR):
            for msize in (0, 64):
                assert list(tf.generate_fast(prompt, T - P, msize, *FW, heads, *S_new, *SC)) == list(ti.generate(prompt, T - P, msize, *W, heads, *S_old))
            for mode in (0, 1, 2, 5, 6):
                out, tails = ti.generate_escape(prompt, T - P, m, mode, *W, heads, ew, eb, a, off, *IDX)
                outf, tailsf, st = tf.generate_escape_fast(prompt, T - P, m, mode, *FW, heads, ew, eb, a, off, *E, *SC)
                assert list(outf) == list(out) and tails == tailsf
                n_tail += tails if mode == 0 else 0
                if mode == 1 and SC is SCR:
                    n_full += st[1]; n_scr += tails
    toks = train[5000:5000 + T].astype(np.int64)
    assert np.abs(tf.hidden_states_fast(toks, *FW, heads) - _ref_hidden(W, heads, toks, T)).max() < 1e-3
    assert n_full < n_scr                 # the int8 bounds decide at least some tails without the float32 product


def test_screen_bound_and_argmax_are_exact():
    """prepare_screen's bound must hold for every row, and the screened argmax must be bit-identical to the
    exhaustive loop of exact dot products (ties -> lowest index), also with near-ties and duplicated rows."""
    rng = np.random.default_rng(9)
    for d, V, kind in ((128, 8192, "normal"), (64, 3000, "normal"), (256, 2000, "heavy"), (128, 4000, "dups"), (32, 500, "tiny")):
        if kind == "heavy":
            emb = (rng.standard_t(2, size=(V, d)) * rng.lognormal(0, 2, size=(V, 1))).astype(np.float32)
        elif kind == "tiny":
            emb = (rng.standard_normal((V, d)) * 1e-12).astype(np.float32)
        else:
            emb = (rng.standard_normal((V, d)) * 0.02).astype(np.float32)
        if kind == "dups":
            emb[100:200] = emb[0:100]                                   # exact ties
            emb[200:300] = np.nextafter(emb[0:100], np.float32(1))      # near ties
            emb[300] = 0.0                                              # zero row
        bits = 16 if kind == "heavy" or d == 64 else 8
        Qt, sw, cw = tf.prepare_screen(emb, bits)
        embT = np.ascontiguousarray(emb.T)
        assert Qt.dtype == (np.int8 if bits == 8 else np.int16) and Qt.shape == (d, V)
        zs = np.zeros(V, dtype=np.float32); hi = np.zeros(V, dtype=np.float32); stats = np.zeros(3, dtype=np.int64)
        n_eval = 0
        for trial in range(12):
            h = (rng.standard_normal(d) * [1.0, 30.0, 1e-3][trial % 3]).astype(np.float32)
            if trial % 4 == 3:
                h = emb[rng.integers(0, V)] * np.float32(50)             # aligned with one row
            if trial == 11:
                h[:] = 0
            tf._screen_raw(Qt, h, zs)
            hn = np.float32(tf._norm2(h) * 1.00001)
            LB = tf._screen_bounds(zs, sw, cw, hn, hi)
            ep = (hi.astype(np.float64) - zs.astype(np.float64))[::7]
            assert LB == (zs - cw * hn).max()                            # the vectorised running maximum
            exact = np.array([tf._dot8(emb[w], h) for w in range(0, V, 7)], dtype=np.float64)
            assert (np.abs(exact - zs[::7].astype(np.float64)) <= ep).all()
            # and against the float64 product (the bound is on the real-number value too)
            assert (np.abs(emb[::7].astype(np.float64) @ h.astype(np.float64) - zs[::7]) <= ep).all()
            stats[:] = 0
            got = tf._argmax_screened(emb, h, hi, LB, stats)
            ref = tf._argmax_rows(emb, h)
            assert got[0] == ref[0] and got[1] == ref[1]
            # the rows evaluated exactly are bit-identical to the unscreened logits, so both paths agree, ties included
            zfull = np.zeros(V, dtype=np.float32); tf._full_logits(embT, h, zfull)
            assert (zfull[::7] == exact.astype(np.float32)).all()
            assert got[0] == tf._argmax(zfull) and got[1] == zfull[got[0]]
            assert tf._argmax(zfull) == int(np.argmax(zfull))
            assert tf._full_argmax_screened(emb, Qt, sw, cw, h, zs, hi, stats) == got[0]
            n_eval += stats[2] // 2 if trial != 11 else 0               # h = 0: every row ties, all are evaluated
            # masked rows (as the tail does)
            mask = rng.integers(0, V, 64); mask[0] = ref[0]
            tf._screen_raw(Qt, h, zs)
            zs[mask] = np.float32(-np.inf)
            LB = tf._screen_bounds(zs, sw, cw, hn, hi)
            got = tf._argmax_screened(emb, h, hi, LB, stats)
            keep = np.ones(V, dtype=bool); keep[mask] = False
            idx = np.flatnonzero(keep)
            ref2 = tf._argmax_rows(np.ascontiguousarray(emb[idx]), h)
            assert got[0] == idx[ref2[0]] and got[1] == ref2[1]
        if kind == "normal" and d == 128:
            assert n_eval < 12 * V // 20                                 # screening removes > 95% of the exact rows


def test_tail_screened_equals_unscreened():
    """_tail_screened must return the decision and the token of the unscreened path, near ties included."""
    rng = np.random.default_rng(13)
    V, d, m = 8192, 128, 64
    emb = (rng.standard_normal((V, d)) * 0.05).astype(np.float32)
    embT = np.ascontiguousarray(emb.T)
    Qt, sw, cw = tf.prepare_screen(emb)
    zs = np.zeros(V, dtype=np.float32); ep = np.zeros(V, dtype=np.float32); z = np.zeros(V, dtype=np.float32)
    w64 = np.zeros(V); stats = np.zeros(3, dtype=np.int64); st2 = np.zeros(3, dtype=np.int64)
    cwmax = cw.max()
    n_true = 0
    N = 300
    for trial in range(N):
        h = (rng.standard_normal(d) * [1.0, 4.0, 12.0][trial % 3]).astype(np.float32)
        cand = rng.integers(0, V, m).astype(np.int64)
        tf._full_logits(embT, h, z)
        z[cand] = np.float32(-1e30)
        tb = tf._argmax(z)
        logS = float(np.log(np.exp(z.astype(np.float64) - float(z[tb])).sum()))
        bv = np.float32(rng.uniform(-5, 5))
        kind = trial % 4
        if kind == 0:
            e = np.float32(bv + logS + rng.uniform(-2, 2))
        elif kind == 1:
            e = np.float32(bv + logS + rng.uniform(-0.05, 0.05))         # inside the int8 bound: full product needed
        elif kind == 2:
            e = np.float32(bv + logS + rng.uniform(-2e-3, 2e-3))         # inside the float32 band
        else:
            e = np.float32(bv - 0.1)
        for force in (False, True):
            ref = tf._tail_wins(z, e, bv, z[tb], w64, st2, force)
            got, tbs = tf._tail_screened(emb, embT, Qt, sw, cw, cwmax, h, zs, ep, cand, m, e, bv, w64, stats, force)
            assert tbs == tb
            assert bool(got) == bool(ref), (trial, kind, force)
        n_true += int(ref)
    assert 30 < n_true < N - 30
    assert 0 < stats[1] < 2 * N * 0.8                                    # some, not all, needed the full product
    # int16 screen: same decisions, and the bound decides the cases the int8 bound could not
    Q16 = tf.prepare_screen(emb, 16)
    st16 = np.zeros(3, dtype=np.int64)
    rng = np.random.default_rng(13)
    for trial in range(60):
        h = (rng.standard_normal(d) * 4.0).astype(np.float32)
        cand = rng.integers(0, V, m).astype(np.int64)
        tf._full_logits(embT, h, z)
        z[cand] = np.float32(-1e30)
        tb = tf._argmax(z)
        logS = float(np.log(np.exp(z.astype(np.float64) - float(z[tb])).sum()))
        bv = np.float32(rng.uniform(-5, 5))
        e = np.float32(bv + logS + rng.uniform(-0.05, 0.05))
        ref = tf._tail_wins(z, e, bv, z[tb], w64, st2, False)
        got, tbs = tf._tail_screened(emb, embT, *Q16, Q16[2].max(), h, zs, ep, cand, m, e, bv, w64, st16, False)
        assert tbs == tb and bool(got) == bool(ref)
    assert st16[1] < 20


def test_vector_max_and_argmax():
    rng = np.random.default_rng(21)
    for n in (1, 2, 31, 32, 63, 64, 65, 127, 128, 300, 8192, 8200):
        for trial in range(6):
            a = rng.standard_normal(n).astype(np.float32)
            if trial == 1:
                a[:] = np.float32(-1e30)
            if trial == 2 and n > 2:
                a[rng.integers(0, n, 3)] = a.max()                       # repeated maximum: first index wins
            if trial == 3:
                a[n - 1] = np.float32(1e30)
            if trial == 4:
                a = -np.abs(a) - np.float32(5)
            assert tf._max(a, n) == a.max()
            assert tf._argmax(a) == int(np.argmax(a))
            if n > 3:
                assert tf._max(a, n - 3) == a[:n - 3].max()
