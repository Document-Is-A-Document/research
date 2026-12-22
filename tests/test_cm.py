"""Context-mixing head (worker n7): index == Kneser-Ney, causality, proper distribution, compiled decoder == PyTorch."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import cm_index as ci  # noqa: E402
import cm_head as ch  # noqa: E402
import cm_infer as cinf  # noqa: E402
import cm_infer_fast as cfast  # noqa: E402
import cm_skip  # noqa: E402
from ngram import KneserNey  # noqa: E402

V = 60


def _stream(seed, n, vocab=V - 5):
    """tokens from a random sparse trigram process (so that contexts repeat); the last 5 ids never occur."""
    rng = np.random.default_rng(seed)
    nxt = rng.integers(0, vocab, size=(vocab, vocab, 3))
    out = np.zeros(n, dtype=np.int64)
    out[:2] = rng.integers(0, vocab, 2)
    for i in range(2, n):
        out[i] = nxt[out[i - 2], out[i - 1], rng.integers(0, 3)] if rng.random() < 0.8 else min(int(rng.zipf(1.3)) - 1, vocab - 1)
    return out


@pytest.fixture(scope="module", params=[5, 3])
def setup(request):
    N = request.param
    train = _stream(0, 30000).astype(np.uint16)
    idx = ci.build_cm_index(train, V, N=N, K=17, chunk=7000)
    idx["_skip"] = cm_skip.build_skip(train, V, K=6)
    kn = KneserNey(train, N, V)
    return N, train, idx, kn


def _feat(idx, N, m=16, **kw):
    return ch.Features(idx, ch.make_cfg(m=m, N=N, h2bits=6, h3bits=7, **kw), idx["_skip"] if kw.get("skip") else None)


def _rand_model(N, m, seed, cache=False, layers=1, use=("tok", "h2", "h3", "tu", "ntr", "candw"), esc_bias=0.0, skip=False, lean=False):
    torch.manual_seed(seed)
    model = ch.CMHead(V, m, N, h2bits=6, h3bits=7, use=use, cache=cache, layers=layers, skip=skip, lean=lean)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
        model.u0[model.FE] += esc_bias
    return model.double()


def test_level_values_equal_kneser_ney(setup):
    N, train, idx, kn = setup
    ev = _stream(1, 4000)
    pos = np.arange(N, len(ev))
    ref, _ = kn.logprob(ev, pos)
    lps, cs = ci.level_values(kn, ev, pos, N)
    assert np.abs(lps[N - 1] - ref).max() < 1e-12
    for k in range(1, N):                                     # the lower levels are the truncated-order models
        assert np.abs(lps[k - 1] - kn.logprob(ev, pos, order=k)[0]).max() < 1e-12


def test_index_structure(setup):
    N, train, idx, kn = setup
    C2 = idx["C2"]
    for n in range(2, N + 1):
        lv = idx["levels"][n]
        ent, meta, keys = lv["ent"], lv["meta"], lv["keys"]
        assert (np.diff(keys.astype(np.float64)) > 0).all() and meta[-1, 0] == len(ent)
        for i in np.random.default_rng(n).integers(0, len(keys), 200):
            a, b = int(meta[i, 0]), int(meta[i + 1, 0])
            assert b > a and (np.diff(ent[a:b, 1].astype(np.int64)) >= 0).all()      # most probable first
            assert len(set(ent[a:b, 0].tolist())) == b - a
    # level 2: nested counts equal the dense table, context statistics consistent
    lv = idx["levels"][2]
    c2 = lv["ent"][:, ci.cnt_col(2, 2, N)].astype(np.int64)
    assert c2.sum() == C2.sum() and (c2 > 0).all()
    assert np.allclose(C2.sum(1), idx["T2"]) and ((C2 > 0).sum(1) == idx["U2"]).all()
    assert abs(idx["p1"].sum() - 1) < 1e-12


def test_tail_distribution_and_top_list(setup):
    N, train, idx, kn = setup
    ev = _stream(2, 3000)
    k2 = KneserNey(train, N, V)
    for c in range(V):
        q = ci.q2_row(c, idx["C2"], idx["T2"], idx["U2"], idx["D"][2], idx["p1"])
        assert abs(q.sum() - 1) < 1e-12 and (q > 0).all()
        o = np.argsort(-q, kind="stable")[:idx["K"]]
        assert (q[o] == idx["topq"][c]).all() and (q[idx["top"][c]] == idx["topq"][c]).all()
    # q2 is the level-2 distribution of the Kneser-Ney model
    pos = np.arange(2, len(ev))
    ref = k2.logprob(ev, pos, order=2)[0]
    got = np.log([ci.q2_row(int(ev[p - 1]), idx["C2"], idx["T2"], idx["U2"], idx["D"][2], idx["p1"])[ev[p]] for p in pos])
    assert np.abs(ref - got).max() < 1e-10


def test_candidate_statistics_equal_kneser_ney(setup):
    """for a target inside the candidate set, the level-N input of its slot is log p_KN(y | context) (quantised),
    the lower-level inputs are the truncated-order models, and the candidates are distinct."""
    N, train, idx, kn = setup
    ev = _stream(3, 3000)
    T = 64
    f = _feat(idx, N, m=16)
    starts = np.arange(0, len(ev) - T - 1, T)
    b = f.batch(ev, starts, T, N)                             # positions with a full context only
    n_in = 0
    for bi, s in enumerate(starts):
        pos = s + np.arange(N, T) + 1                         # index of the target token
        refs = [kn.logprob(ev, pos, order=k)[0] for k in range(1, N + 1)]
        for i in range(T - N):
            cand = b["cand"][bi, i]
            assert len(set(cand.tolist())) == 16
            slot = b["tgt"][bi, i]
            if slot < 16:
                n_in += 1
                assert cand[slot] == ev[pos[i]]
                for k in range(N):
                    # (each stored value and each backoff weight is rounded to 1/LPQ)
                    assert abs(b["X"][bi, i, slot, k] - refs[k][i]) < 0.5 * (k + 1) / ci.LPQ + 1e-5, (k, i)
            else:
                assert ev[pos[i]] not in cand.tolist()
    assert n_in > 500


def test_causal(setup):
    N, train, idx, kn = setup
    ev = _stream(4, 600)
    T = 96
    for kw in (dict(), dict(cache=1, cc1=3, cc2=2), dict(cache=1, cc1=2, cc2=3, cpol=1), dict(cache=1, cc1=2, cc2=4, cpol=2, cthr=4000, cmin=2),
               dict(skip=1), dict(skip=1, cache=1, cc1=3, tail=0)):
        f = _feat(idx, N, m=16, **kw)
        model = _rand_model(N, 16, 0, cache=bool(kw.get("cache")), skip=bool(kw.get("skip")))
        a = f.batch(ev, np.array([5, 300]), T, 0)
        la = model.forward(*[torch.from_numpy(a[k].reshape((-1,) + a[k].shape[2:])) for k in ("X", "codes", "sel", "escf")]).reshape(2, T, -1)
        for t0 in (0, 1, 2, 7, 40, T - 2):
            ev2 = ev.copy()
            for s in (5, 300):
                ev2[s + t0 + 1:s + T + 1] = (ev2[s + t0 + 1:s + T + 1] + 1 + np.arange(T - t0)) % (V - 5)
            b = f.batch(ev2, np.array([5, 300]), T, 0)
            for k in ("X", "codes", "sel", "escf", "cand"):
                assert (a[k][:, :t0 + 1] == b[k][:, :t0 + 1]).all(), (k, t0)
            assert (a["aux"][:, :t0 + 1, [0, 1, 3]] == b["aux"][:, :t0 + 1, [0, 1, 3]]).all()
            assert (a["tgt"][:, :t0] == b["tgt"][:, :t0]).all()
            lb = model.forward(*[torch.from_numpy(b[k].reshape((-1,) + b[k].shape[2:])) for k in ("X", "codes", "sel", "escf")]).reshape(2, T, -1)
            assert (la[:, :t0 + 1] == lb[:, :t0 + 1]).all()
            assert not (a["X"][:, t0 + 1:] == b["X"][:, t0 + 1:]).all()          # the test can see a change


@pytest.mark.parametrize("kw", [dict(), dict(cache=1, cc1=3, cc2=2), dict(cache=1, cc1=0, cc2=4, cpol=1), dict(cache=1, cc1=2, cc2=5, cpol=2),
                                dict(tail=0), dict(skip=1, cache=1, cc1=2), dict(m=4, cache=1, cc1=2, cc2=1, cpol=1)])
def test_probabilities_sum_to_one(setup, kw):
    N, train, idx, kn = setup
    ev = _stream(5, 400)
    kw = dict(kw)
    m = kw.pop("m", 16)
    f = _feat(idx, N, m=m, **kw)
    model = _rand_model(N, m, 1, cache=bool(kw.get("cache")), layers=2, skip=bool(kw.get("skip")))
    rng = np.random.default_rng(0)
    for trial in range(12):
        s = int(rng.integers(0, 200)); T = int(rng.integers(1, 80))
        tot = 0.0
        heads = 0
        for w in range(V):
            e2 = ev.copy()
            e2[s + T] = w                                     # the target of the last position of the window
            lp = model.logp(f.batch(e2, np.array([s]), T, T - 1))
            tot += float(lp["lp"].exp())
            heads += int(lp["in_head"])
        assert heads == m
        assert abs(tot - 1) < 1e-9, tot


@pytest.mark.parametrize("kw,layers,esc", [(dict(), 1, 0.0), (dict(), 1, 3.0), (dict(cache=1, cc1=3, cc2=2), 1, 2.0),
                                           (dict(cache=1, cc1=2, cc2=2, cpol=1), 2, 2.0), (dict(), 2, 6.0),
                                           (dict(cache=1, cc1=2, cc2=4, cpol=2, cthr=3000), 1, 2.0),
                                           (dict(skip=1), 1, 2.0), (dict(skip=1, cache=1, cc1=3, cc2=1), 2, 3.0),
                                           (dict(tail=0, cache=1, cc1=3), 1, 3.0), (dict(m=4, cache=1, cc1=2, cc2=1, cpol=1), 1, 1.0),
                                           (dict(lean=1), 1, 2.0), (dict(lean=1, cache=1, cc1=3, cc2=2, skip=1), 2, 2.0)])
def test_decoder_equals_pytorch(setup, kw, layers, esc):
    N, train, idx, kn = setup
    kw = dict(kw)
    m = kw.pop("m", 16)
    f = _feat(idx, N, m=m, **kw)
    model = _rand_model(N, m, 2, cache=bool(kw.get("cache")), layers=layers, esc_bias=esc, skip=bool(kw.get("skip")), lean=bool(kw.get("lean")))
    Wd = cfast.round_weights32(ch.export_weights(model))        # the deployed model has float32-representable weights
    WT = cinf.pack_weights(Wd, model)
    model = ch.from_arrays(Wd, WT[0], V, m, N, 6, 7, bool(kw.get("cache")), bool(kw.get("skip")))
    FX = cfast.prepare_fast(f, Wd)
    ev = _stream(6, 3000)
    P, NEW = 8, 56
    n_tail = n_chk = n_tok = 0
    for s in range(0, 2400, 150):
        prompt = ev[s:s + P]
        toks, nchk, ntail = cinf.cm_generate(prompt, NEW, 0, *f.args(), idx["top"], idx["topq"], *WT)
        head, _, _ = cinf.cm_generate(prompt, NEW, 2, *f.args(), idx["top"], idx["topq"], *WT)
        ft, fchk, ftail = cfast.cm_generate_fast(prompt, NEW, 0, *f.args(), idx["top"], idx["topq"], WT[0], *FX)
        fh, _, _ = cfast.cm_generate_fast(prompt, NEW, 2, *f.args(), idx["top"], idx["topq"], WT[0], *FX)
        assert (ft == toks).all() and (fh == head).all() and (fchk, ftail) == (nchk, ntail), s      # the fast decoder
        if s == 0:                                              # replay mode: every prediction equals a one-step generation
            seq = np.ascontiguousarray(ev[s:s + 40])
            for mode in (0, 2):
                rt, _, ncorr = cfast.cm_generate_fast(seq, 30, mode + 4, *f.args(), idx["top"], idx["topq"], WT[0], *FX)
                one = [cinf.cm_generate(np.ascontiguousarray(seq[:t + 1]), 1, mode, *f.args(), idx["top"], idx["topq"], *WT)[0][-1] for t in range(9, 39)]
                assert (rt == seq).all() and ncorr == sum(int(o == seq[t + 1]) for o, t in zip(one, range(9, 39)))
        assert ch.reference_check(model, f, idx, toks, P) == 0, s
        assert ch.reference_check(model, f, idx, head, P, head_only=True) == 0, s
        n_tail += ntail; n_chk += nchk; n_tok += NEW
    if esc >= 2.0:
        assert n_tail > 0 and n_chk > n_tail               # both branches of the tail test are exercised
    if esc == 0.0:
        assert n_chk < n_tok


def test_lean_build_writes_the_same_index(tmp_path):
    train = _stream(0, 30000).astype(np.uint16)
    a = ci.build_cm_index(train, V, N=4, K=17, chunk=7000)
    ci.build_cm_index(train, V, N=4, K=17, chunk=5000, out_dir=str(tmp_path))
    b = ci.load_cm_index(str(tmp_path))
    for k in ("p1", "lq1", "uni", "T2", "U2", "C2", "top", "topq"):
        assert (a[k] == b[k]).all()
    for n in range(2, 5):
        for k in ("keys", "meta", "ent", "dr"):
            assert (a["levels"][n][k] == b["levels"][n][k]).all()
        assert a["levels"][n]["shift"] == b["levels"][n]["shift"]
    assert a["D"] == b["D"] and ci.index_bytes(a) == ci.index_bytes(b)


import cm_train as cmt  # noqa: E402


def _rand_arrays(N, m, seed, h2bits=6, h3bits=7):
    rng = np.random.default_rng(seed)
    W = cmt.init_weights(V, m, N, h2bits, h3bits)
    for k in W:
        W[k] += 0.3 * rng.standard_normal(W[k].shape)
    return W


@pytest.mark.parametrize("kw,layers", [(dict(), 1), (dict(cache=1, cc1=3, cc2=2), 2), (dict(cache=1, cc1=1, cc2=3, cpol=1), 1),
                                       (dict(skip=1, cache=1, cc1=2), 1), (dict(skip=1, tail=0), 2), (dict(lean=1, cache=1, cc1=2), 1)])
def test_compiled_evaluation_and_gradient_equal_pytorch(setup, kw, layers):
    """cm_train's log-probabilities equal the PyTorch reference model's, and one compiled update step moves every
    parameter along the autograd gradient of the same loss."""
    N, train, idx, kn = setup
    m = 16
    f = _feat(idx, N, m=m, **kw)
    cache, skip = bool(kw.get("cache")), bool(kw.get("skip"))
    lean = bool(kw.get("lean"))
    fl = cmt.make_flags(use=("tok", "h2", "h3", "tu", "ntr", "candw"), layers=layers, cache=cache, skip=skip, lean=lean)
    W = _rand_arrays(N, m, 3)
    if layers == 1:
        W["G"][:] = 1.0                                         # no second layer: the gates are the constant 1
    model = ch.from_arrays(W, fl, V, m, N, 6, 7, cache, skip)
    ev = _stream(7, 1500)
    starts = np.array([0, 200, 777])
    T, sf = 96, 40
    st = cmt.run_pass(0, ev, starts, T, sf, f, W, fl)
    b = f.batch(ev, starts, T, sf)
    r = model.logp(b)
    assert np.abs(st[:, 0] - r["lp"].detach().numpy()).max() < 1e-9
    assert (st[:, 1] == r["in_head"].numpy()).all() and np.abs(st[:, 2] - r["pesc"].detach().numpy()).max() < 1e-9
    y = np.stack([ev[s + sf + 1:s + T + 1] for s in starts]).reshape(-1)
    assert (st[:, 3] == (r["head_tok"].numpy() == y)).all() and (st[:, 4] == (r["exact_tok"].numpy() == y)).all()
    assert (st[:, 5] == r["need_tail"].numpy()).all()
    # one position, Adagrad with a huge accumulator: delta = -lr * g / sqrt(acc0)
    one = np.array([300])
    b1 = f.batch(ev, one, T, T - 1)
    loss = model.logp(b1)["nll_head"].sum()
    model.zero_grad()
    loss.backward()
    W2 = {k: v.copy() for k, v in W.items()}
    AC = cmt.init_acc(W2, 1e12)
    cmt.run_pass(1, ev, one, T, T - 1, f, W2, fl, AC, lr=1.0)
    d = lambda k: (W[k] - W2[k]) * 1e6
    gr = lambda p: (p.grad.to_dense() if p.grad.is_sparse else p.grad).numpy() if p.grad is not None else 0.0
    F = model.F
    on = np.r_[np.ones(N), np.full(3, float(cache)), np.full(3, float(skip))]  # inputs that are ever non-zero
    if lean:
        on[:N - 1] = 0
    pairs = [(d("w0"), gr(model.w0)), (d("u0"), gr(model.u0)), (d("Wtok"), gr(model.Wtok.weight)), (d("Utok"), gr(model.Utok.weight)),
             (d("Wh2"), gr(model.Wh2.weight)), (d("Uh3"), gr(model.Uh3.weight)), (d("Wntr"), gr(model.Wntr.weight)),
             (d("Wc"), gr(model.Wc.weight)), (d("Btok"), gr(model.Btok.weight)[:, 0]), (d("Bd"), gr(model.Bd.weight)[:, 0]),
             (d("R"), gr(model.R)), (d("Wtu")[1], gr(model.Wtu[1].weight)), (d("Utu")[0], gr(model.Utu[0].weight)),
             (d("A")[0], gr(model.A[0].weight)[:, 0] if not lean else 0.0), (d("A")[N - 2], gr(model.A[N - 2].weight)[:, 0] if not lean else 0.0)]
    if cache:
        pairs.append((d("Bc"), gr(model.Bc.weight)[:, 0]))
        pairs.append((d("Wcw"), gr(model.Wcw.weight)))
    if skip:
        pairs.append((d("Bs")[1], gr(model.Bs[1].weight)[:, 0]))
    if layers == 2:
        pairs.append((d("G"), gr(model.V2.weight)))
    for a, g in pairs:
        if a.ndim and a.shape[-1] == F:
            g = g * on
        assert np.abs(a - g).max() < 1e-5 * max(1.0, np.abs(g).max()), (np.abs(a - g).max(), np.abs(g).max())
    assert np.abs(gr(model.Wtok.weight)).max() > 0


def test_compiled_training_reduces_loss(setup):
    N, train, idx, kn = setup
    m = 16
    f = _feat(idx, N, m=m, cache=1, cc1=2, cc2=2)
    fl = cmt.make_flags(use=("tok", "h2", "tu", "ntr", "candw"), cache=True)
    W = cmt.init_weights(V, m, N, 6, 7)
    AC = cmt.init_acc(W, 1.0)
    gradient, held = _stream(8, 40000), _stream(9, 6000)
    hs = np.arange(0, len(held) - 130, 64)
    before = -cmt.run_pass(0, held, hs, 128, 64, f, W, fl)[:, 0].mean()
    cmt.run_pass(1, gradient, np.arange(0, len(gradient) - 130, 64), 128, 64, f, W, fl, AC, lr=0.02)
    after = -cmt.run_pass(0, held, hs, 128, 64, f, W, fl)[:, 0].mean()
    assert after < before - 0.01, (before, after)
    # the trained arrays decode: compiled greedy == PyTorch greedy
    model = ch.from_arrays(W, fl, V, m, N, 6, 7, True, False)
    toks, _, _ = cinf.cm_generate(held[:8], 40, 0, *f.args(), idx["top"], idx["topq"], *cmt.to_decoder(W, fl))
    assert ch.reference_check(model, f, idx, toks, 8) == 0


@pytest.mark.parametrize("kw", [dict(), dict(tail=0), dict(cache=1, cc1=4, cc2=3), dict(cache=1, cc1=3, cc2=4, cpol=2, tail=0),
                                dict(m=3, cache=1, cc1=2, cc2=1, cpol=1), dict(m=5)])
def test_tail_is_the_count_model_outside_the_candidates(setup, kw):
    """dense reference tail == Kneser-Ney (order N) resp. its level-2 distribution; the tail mass, the tail target term
    and the best tail token of the fast path agree with the dense reference."""
    N, train, idx, kn = setup
    ev = _stream(10, 1200)
    kw = dict(kw)
    m = kw.pop("m", 16)
    f = _feat(idx, N, m=m, **kw)
    T = 100
    starts = np.array([3, 400, 900])
    b = f.batch(ev, starts, T, 0)
    n1 = n0 = n_tail = 0
    for bi, s in enumerate(starts):
        for p in list(range(0, 8)) + list(range(20, T, 7)):
            t = s + p
            ttype = int(b["aux"][bi, p, 3])
            n1 += ttype; n0 += 1 - ttype
            q = f.dense_tail(ev, t, s, ttype)
            assert abs(q.sum() - 1) < 1e-11 and (q > 0).all()
            if p >= N:                                          # full context inside the window: compare with ngram.py
                e2 = np.tile(ev[t - N + 1:t + 2], (V, 1)); e2[:, -1] = np.arange(V)
                flat = e2.reshape(-1)
                ref = kn.logprob(flat, np.arange(N, len(flat), N + 1), order=N if ttype == 1 else 2)[0]
                assert np.abs(np.log(q) - ref).max() < 1e-10
            cand = b["cand"][bi, p]
            Z = q.sum() - q[cand].sum()
            assert abs(b["aux"][bi, p, 0] - Z) < 1e-11 * max(1.0, 1 / Z), (p, ttype)
            y = int(ev[t + 1])
            if b["tgt"][bi, p] == m:
                n_tail += 1
                assert abs(b["aux"][bi, p, 2] - np.log(q[y] / Z)) < 1e-9
            qs = q.copy(); qs[cand] = -1
            bw = int(b["aux"][bi, p, 4])
            assert bw not in cand.tolist() and abs(np.exp(b["aux"][bi, p, 5]) - qs.max()) < 1e-13 and q[bw] >= qs.max() * (1 - 1e-12)
    assert n_tail > 20
    if kw.get("tail", 1) == 0:
        assert n1 == 0
    else:
        assert n1 > 0 and (n0 == 0 or bool(kw.get("cache")))    # only unresolved cache candidates force the level-2 tail
        if m == 3:
            assert n0 > 0                                       # ... and with a tiny candidate set that does happen


def test_context_lookup_with_crowded_buckets():
    """cm_head._find must find every key and reject every absent key whatever the bucket size (regression: with more
    than 8 keys per bucket the last candidate of the binary search was skipped)."""
    from cm_head import _find
    rng = np.random.default_rng(0)
    for n, bits in ((5000, 4), (5000, 9), (300, 1), (40000, 12), (7, 3)):
        keys = np.unique(rng.integers(0, 2 ** 63, size=n, dtype=np.uint64) * np.uint64(2) + np.uint64(1))
        dr, shift = ci.build_dir(keys, bits)
        for i in range(len(keys)):
            assert _find(keys, dr, shift, keys[i]) == i
        for q in np.r_[keys[:2000] + np.uint64(1), keys[:2000] - np.uint64(1), np.uint64(0), np.uint64(2 ** 64 - 1)]:
            assert _find(keys, dr, shift, q) == -1 or keys[_find(keys, dr, shift, q)] == q
        absent = np.setdiff1d(keys[:3000] + np.uint64(1), keys)
        assert all(_find(keys, dr, shift, q) == -1 for q in absent)


def test_core_under_the_mixer_is_causal_and_proper(setup):
    """cm_core.CoreMix (tiny transformer core + frozen mixer head + count tail): probabilities sum to 1 over the
    vocabulary; changing tokens after position t changes no output at positions <= t."""
    from cm_core import CoreMix
    N, train, idx, kn = setup
    m, T = 16, 24
    f = _feat(idx, N, m=m, cache=1, cc1=3, skip=1)
    mixer = _rand_model(N, m, 5, cache=True, skip=True)
    torch.manual_seed(0)
    model = CoreMix(V, 16, 1, T, mixer)
    ev = _stream(11, 300)
    s = 40
    x = torch.from_numpy(ev[s:s + T][None])
    with torch.no_grad():
        a = model.logp(x, f.batch(ev, np.array([s]), T, 0))
        tot = 0.0
        for w in range(V):
            e2 = ev.copy(); e2[s + T] = w
            tot += float(model.logp(x, f.batch(e2, np.array([s]), T, 0))["lp"][-1].exp())
        assert abs(tot - 1) < 1e-9, tot
        for t0 in (0, 3, 11, T - 2):
            e2 = ev.copy()
            e2[s + t0 + 1:s + T + 1] = (e2[s + t0 + 1:s + T + 1] + 1 + np.arange(T - t0)) % (V - 5)
            b = model.logp(torch.from_numpy(e2[s:s + T][None]), f.batch(e2, np.array([s]), T, 0))
            assert (a["lp"][:t0] == b["lp"][:t0]).all() and (a["pesc"][:t0 + 1] == b["pesc"][:t0 + 1]).all()
            assert (a["head_tok"][:t0 + 1] == b["head_tok"][:t0 + 1]).all() and not (a["pesc"][t0 + 1:] == b["pesc"][t0 + 1:]).all()
