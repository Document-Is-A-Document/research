"""Worker n3: keyed successor lists, pattern keys, word classes, overlap mask, product quantiser."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from escape_lm import build_index, batch_shortlists  # noqa: E402
from keyed_index import (NOKEY, NXF, batch_keyed_shortlists, build_keyed_lists, concat_levels, make_patterns, no_levels,  # noqa: E402
                         parse_patterns, pattern_keys, pattern_keys_batch)
from n3_overlap import overlap_mask  # noqa: E402
from neural_key import PQ, code_keys, kmeans, parse_levels  # noqa: E402
from word_classes import _class_counts, _objective, _sweep, bigram_csr, exchange_classes  # noqa: E402

V, T, M = 60, 48, 12


@pytest.fixture(scope="module")
def stream():
    rng = np.random.default_rng(0)
    return rng.integers(0, V, size=8000).astype(np.uint16)


@pytest.fixture(scope="module")
def idx(stream):
    return build_index(stream, V)


def _windows(seed, B=6):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, V, size=(B, T)).astype(np.int64)
    x[1] = rng.integers(0, 5, size=T)
    x[2, T // 2:] = x[2, :T - T // 2]
    return x


def _ref_lists(keys, nxt):
    """dictionary reference: key -> list of (token, count) by count descending, ties by token id."""
    d = {}
    for k, w in zip(keys.tolist(), nxt.tolist()):
        d.setdefault(k, {}).setdefault(w, 0)
        d[k][w] += 1
    return {k: sorted(v.items(), key=lambda e: (-e[1], e[0])) for k, v in d.items()}


def test_build_keyed_lists_matches_dictionary():
    rng = np.random.default_rng(1)
    keys = rng.integers(0, 40, size=5000).astype(np.uint64) * np.uint64(1 << 40) + rng.integers(0, 3, size=5000).astype(np.uint64)
    nxt = rng.integers(0, V, size=5000)
    ref = _ref_lists(keys, nxt)
    for top in (0, 3):
        ck, nt, ls, lc = build_keyed_lists(keys, nxt, V, top)
        assert np.all(ck[1:] >= ck[:-1])
        got = {}
        for k, w, s, c in zip(ck.tolist(), nt.tolist(), ls.tolist(), lc.tolist()):
            got.setdefault(k, []).append((w, s, c))
        assert set(got) == set(ref)
        for k, rows in ref.items():
            rows_t = rows[:top] if top else rows
            tot = sum(c for _, c in rows)
            assert [w for w, _, _ in got[k]] == [w for w, _ in rows_t]
            assert np.allclose([s for _, s, _ in got[k]], [np.log(c / tot) for _, c in rows_t], atol=1e-6)
            assert np.allclose([c for _, _, c in got[k]], [np.log1p(c) for _, c in rows_t], atol=1e-6)


def test_build_keyed_lists_min_count_and_general_path(monkeypatch):
    rng = np.random.default_rng(5)
    keys = rng.integers(0, 30, size=4000).astype(np.uint64) + np.uint64(1 << 45)
    nxt = rng.integers(0, 12, size=4000).astype(np.uint16)
    ref = _ref_lists(keys, nxt)
    ck, nt, ls, lc = build_keyed_lists(keys, nxt, 12, 0, 3)
    got = {}
    for k, w, s_ in zip(ck.tolist(), nt.tolist(), ls.tolist()):
        got.setdefault(k, []).append((w, s_))
    for k, rows in ref.items():
        tot = sum(c for _, c in rows)
        keep = [(w, c) for w, c in rows if c >= 3]
        assert [w for w, _ in got.get(k, [])] == [w for w, _ in keep]
        assert np.allclose([s_ for _, s_ in got.get(k, [])], [np.log(c / tot) for _, c in keep], atol=1e-6)
    # a vocabulary too large for the packed sort takes the general path: same lists
    a = build_keyed_lists(keys, nxt, 12, 5)
    b = build_keyed_lists(keys, nxt, 1 << 14, 5)
    for u, v in zip(a, b):
        assert np.array_equal(u, v)


def test_pattern_keys_stream_equals_batch_and_reads_no_future(stream):
    cls = (np.arange(V) % 7).astype(np.int32)
    spec = parse_patterns("t-2,t0;c-2,c-1,t0;t-1;c-3,c-2,c-1,c0")
    pat = make_patterns(spec)
    tok = stream[:500].astype(np.int64)
    ks = pattern_keys(tok, cls, *pat)
    kb = pattern_keys_batch(tok[None, :], cls, *pat)[0]
    assert np.array_equal(ks, kb)
    assert (ks[0, 0] == NOKEY) and (ks[1, 0] == NOKEY) and (ks[2, 0] != NOKEY)       # (x[t-2], *, x[t]) needs t >= 2
    assert ks[0, 2] == NOKEY and ks[1, 2] != NOKEY and ks[2, 3] == NOKEY and ks[3, 3] != NOKEY
    assert int(ks[ks != NOKEY].max()) < (1 << 50)
    # the skip-gram key ignores the skipped token and depends on the others
    t2 = tok.copy(); t2[100] = (t2[100] + 1) % V
    k2 = pattern_keys(t2, cls, *pat)
    assert k2[101, 0] == ks[101, 0] and k2[100, 0] != ks[100, 0] and k2[102, 0] != ks[102, 0]
    assert k2[101, 2] != ks[101, 2] and k2[100, 2] == ks[100, 2]                      # (x[t-1], *) skips the current token
    # class patterns: replacing a token by another of the same class leaves a pure class key unchanged
    t3 = tok.copy(); t3[200] = (t3[200] + 7) % V
    if cls[t3[200]] == cls[tok[200]]:
        k3 = pattern_keys(t3, cls, *pat)
        assert k3[200, 3] == ks[200, 3] and k3[201, 3] == ks[201, 3]
    # no future: changing tokens after t leaves keys up to t unchanged
    t4 = tok.copy(); t4[300:] = (t4[300:] + 3) % V
    assert np.array_equal(pattern_keys(t4, cls, *pat)[:300], ks[:300])
    # the same pattern gives the same key whatever its level number
    pat_b = make_patterns(parse_patterns("c-2,c-1,t0;t-2,t0"))
    kb2 = pattern_keys(tok, cls, *pat_b)
    assert np.array_equal(kb2[:, 0], ks[:, 1]) and np.array_equal(kb2[:, 1], ks[:, 0])


def _keyed(stream, spec, cls, top=0):
    pat = make_patterns(spec)
    tok = stream.astype(np.int64)
    K = pattern_keys(tok[:-1], cls, *pat)
    levels = []
    for l in range(len(spec)):
        ok = K[:, l] != NOKEY
        levels.append(build_keyed_lists(K[ok, l], tok[1:][ok], V, top))
    return concat_levels(levels), pat


@pytest.mark.parametrize("c,R", [(0, 8), (4, 8), (4, 64), (M, 64)])
def test_keyed_no_future_leak(stream, idx, c, R):
    cls = (np.arange(V) % 7).astype(np.int32)
    spec = parse_patterns("t-2,t0;c-2,c-1,t0;t-1")
    XL, pat = _keyed(stream, spec, cls)
    x = _windows(1)
    ref = batch_keyed_shortlists(x, pattern_keys_batch(x, cls, *pat), M, c, R, V, *idx, *XL)
    rng = np.random.default_rng(2)
    for t in (0, 1, 2, 5, 17, T // 2, T - 2):
        x2 = x.copy()
        x2[:, t + 1:] = (x[:, t + 1:] + rng.integers(1, V, size=x[:, t + 1:].shape)) % V
        out = batch_keyed_shortlists(x2, pattern_keys_batch(x2, cls, *pat), M, c, R, V, *idx, *XL)
        for a, b in zip(ref, out):
            assert np.array_equal(a[:, :t + 1], b[:, :t + 1]), (c, R, t)
        assert any(not np.array_equal(a[:, t + 1:], b[:, t + 1:]) for a, b in zip(ref, out))


def test_keyed_candidates_match_python_reference(stream, idx):
    cls = (np.arange(V) % 7).astype(np.int32)
    spec = parse_patterns("t-2,t0;c-2,c-1,t0;t-1")
    XL, pat = _keyed(stream, spec, cls)
    xk, xn, xl, xc, xoff = XL
    x = _windows(3)
    c, R = 5, 9
    qk = pattern_keys_batch(x, cls, *pat)
    cand, feat, lev, src, xf = batch_keyed_shortlists(x, qk, M, c, R, V, *idx, *XL)
    bc, bf, bl = batch_shortlists(x, M, V, *idx)
    for b in range(x.shape[0]):
        for t in range(T):
            lit = [int(w) for w in bc[b, t]]
            top = lit[:M - c]
            rows = []                                   # per level: the first R (token, log share, log1p count) rows of the key
            for l in range(len(spec)):
                q = qk[b, t, l]
                r = []
                if q != NOKEY:
                    lo, hi = int(xoff[l]), int(xoff[l + 1])
                    i = lo + int(np.searchsorted(xk[lo:hi], q))
                    j = i
                    while j < hi and xk[j] == q and j < i + R:
                        r.append((int(xn[j]), float(xl[j]), float(xc[j]))); j += 1
                rows.append(r)
            extra, esrc = [], []
            for l, r in enumerate(rows):
                for w, _, _ in r:
                    if len(extra) < c and w not in top and w not in extra:
                        extra.append(w); esrc.append(1 + l)
            ref = top + extra
            rsrc = [0] * len(top) + esrc
            for w in lit[M - c:]:
                if len(ref) < M and w not in ref:
                    ref.append(w); rsrc.append(0)
            assert list(cand[b, t]) == ref and list(src[b, t]) == rsrc
            assert len(set(ref)) == M
            base = {w: j for j, w in enumerate(lit)}
            for j, w in enumerate(ref):
                if w in base:
                    assert feat[b, t, j] == bf[b, t, base[w]] and lev[b, t, j] == bl[b, t, base[w]]
                else:
                    assert feat[b, t, j] == 0 and lev[b, t, j] == 4
                for l, r in enumerate(rows):
                    d = {ww: (s, cc) for ww, s, cc in r}
                    exp = [1.0, d[w][0], d[w][1]] if w in d else [0.0, 0.0, 0.0]
                    assert np.allclose(xf[b, t, j, NXF * l:NXF * l + NXF], exp, atol=1e-6)


def test_candidate_thresholds(stream, idx):
    """min count / min share restrict which keyed rows become candidates; features are unaffected."""
    cls = (np.arange(V) % 7).astype(np.int32)
    spec = parse_patterns("t-2,t0;t-1")
    XL, pat = _keyed(stream, spec, cls)
    xk, xn, xl, xc, xoff = XL
    x = _windows(11)
    qk = pattern_keys_batch(x, cls, *pat)
    c, R = 6, 32
    base = batch_keyed_shortlists(x, qk, M, c, R, V, *idx, *XL)
    lim = batch_keyed_shortlists(x, qk, M, c, R, V, *idx, *XL, np.log1p(3) - 1e-4, np.log(0.05) - 1e-6)
    bc, _, _ = batch_shortlists(x, M, V, *idx)
    n_lim = 0
    for b in range(x.shape[0]):
        for t in range(T):
            top = [int(w) for w in bc[b, t, :M - c]]
            ok = []
            for l in range(len(spec)):
                q = qk[b, t, l]
                if q == NOKEY:
                    continue
                lo, hi = int(xoff[l]), int(xoff[l + 1])
                i = lo + int(np.searchsorted(xk[lo:hi], q)); j = i
                while j < hi and xk[j] == q and j < i + R:
                    w = int(xn[j])
                    if round(float(np.expm1(xc[j]))) >= 3 and float(np.exp(xl[j])) >= 0.05 - 1e-6 and w not in top and w not in ok and len(ok) < c:
                        ok.append(w)
                    j += 1
            got = [int(w) for w, s_ in zip(lim[0][b, t], lim[3][b, t]) if s_ > 0]
            assert got == ok
            n_lim += len(got)
            d1 = {int(w): lim[4][b, t, j] for j, w in enumerate(lim[0][b, t])}
            d0 = {int(w): base[4][b, t, j] for j, w in enumerate(base[0][b, t])}
            for w in set(d1) & set(d0):
                assert np.array_equal(d1[w], d0[w])
    assert 0 < n_lim < (base[3] > 0).sum()


def test_no_keyed_slots_equals_index_shortlist(stream, idx):
    x = _windows(4)
    bc, bf, bl = batch_shortlists(x, M, V, *idx)
    cand, feat, lev, src, xf = batch_keyed_shortlists(x, np.zeros(x.shape + (0,), np.uint64), M, 0, 8, V, *idx, *no_levels())
    assert np.array_equal(cand, bc) and np.array_equal(feat, bf) and np.array_equal(lev, bl) and not src.any()
    cls = (np.arange(V) % 7).astype(np.int32)
    XL, pat = _keyed(stream, parse_patterns("t-2,t0"), cls)
    cand, feat, lev, src, xf = batch_keyed_shortlists(x, pattern_keys_batch(x, cls, *pat), M, 0, 8, V, *idx, *XL)
    assert np.array_equal(cand, bc) and np.array_equal(feat, bf) and np.array_equal(lev, bl) and not src.any()
    assert xf[..., 0].any()                              # features are still computed for the literal candidates


def test_exchange_sweep_equals_brute_force():
    """one numba exchange sweep makes exactly the moves of a brute-force sweep (objective recomputed from scratch for
    every token and every target class); the objective never decreases; the incremental class counts stay exact."""
    rng = np.random.default_rng(0)
    Vt, C = 40, 4
    true = np.arange(Vt) % C
    members = [np.flatnonzero(true == k) for k in range(C)]
    trans = np.array([[0.02, 0.9, 0.04, 0.04], [0.04, 0.02, 0.9, 0.04], [0.04, 0.04, 0.02, 0.9], [0.9, 0.04, 0.04, 0.02]])
    cl, toks = 0, []
    for _ in range(20000):
        toks.append(rng.choice(members[cl])); cl = rng.choice(C, p=trans[cl])
    tok = np.asarray(toks)
    sp, sn, sc, pp, pn, pc = bigram_csr(tok, Vt)
    F = lambda c: _objective(_class_counts(c.astype(np.int64), C, sp, sn, sc), C)
    order = np.argsort(-np.bincount(tok, minlength=Vt), kind="stable").astype(np.int64)
    cls0 = np.zeros(Vt, dtype=np.int64); cls0[order] = np.arange(Vt) % C
    brute = cls0.copy()
    for w in order:
        vals = []
        for b in range(C):
            c2 = brute.copy(); c2[w] = b
            vals.append(F(c2))
        b = int(np.argmax(vals))
        if vals[b] > vals[brute[w]] + 1e-7:
            brute[w] = b
    fast = cls0.copy()
    N = _class_counts(fast, C, sp, sn, sc); L = N.sum(1).copy(); R = N.sum(0).copy()
    moved = _sweep(order, fast, C, N, L, R, sp, sn, sc, pp, pn, pc)
    assert moved > 0 and np.array_equal(fast, brute)
    assert np.allclose(N, _class_counts(fast, C, sp, sn, sc)) and np.allclose(L, N.sum(1)) and np.allclose(R, N.sum(0))
    cls, hist = exchange_classes(tok, Vt, C, sweeps=8)
    assert all(b >= a - 1e-6 for a, b in zip(hist, hist[1:])) and hist[-1] > hist[0]
    assert abs(F(cls) - hist[-1]) < 1e-6 * abs(hist[-1])
    assert cls.min() >= 0 and cls.max() < C


def test_overlap_mask():
    rng = np.random.default_rng(0)
    train = rng.integers(0, 50, size=5000)
    test = rng.integers(0, 50, size=600)
    test[100:140] = train[1000:1040]                    # 40 copied tokens: windows of 32 starting at 100..108 match
    test[300:331] = train[2000:2031]                    # 31 copied tokens: too short for n = 32
    m = overlap_mask(train, test, 32)
    ref = np.zeros(len(test), dtype=bool)
    tr = {tuple(train[i:i + 32]) for i in range(len(train) - 31)}
    for i in range(len(test) - 31):
        if tuple(test[i:i + 32]) in tr:
            ref[i:i + 32] = True
    assert np.array_equal(m, ref) and m[100:140].all() and not m[300:331].any() and m.sum() == 40
    assert not overlap_mask(train, test[:10], 32).any()


def test_kmeans_and_pq():
    torch.manual_seed(0)
    cen = torch.randn(8, 6) * 10
    x = (cen[torch.randint(0, 8, (4000,))] + 0.3 * torch.randn(4000, 6))
    c = kmeans(x, 8, iters=20, seed=1)
    d = torch.cdist(cen, c).min(1).values
    assert (d < 0.5).sum() >= 6                          # most planted centres are found (Lloyd can merge / split a pair)
    q8 = torch.clamp(torch.round(torch.randn(3000, 8) * 24), -127, 127).to(torch.int8).numpy()
    for tree in (0, 4):
        pq = PQ.fit(q8, n_sub=2, K=16, iters=8, seed=0, tree=tree)
        codes = pq.assign(q8)
        assert codes.shape == (3000, 2) and codes.min() >= 0 and codes.max() < 16
        assert pq.K == [16, 16]
        pq2 = PQ.from_state(pq.state())
        assert np.array_equal(pq2.assign(q8), codes)                                   # save / load round trip
        assert np.array_equal(pq.assign(q8[:7]), codes[:7])                            # row-wise: no dependence on the batch
        if not tree:                                                                   # flat: brute-force nearest centroid
            for j in range(2):
                xs = torch.from_numpy(q8[:200, pq.groups[j]]).float()
                assert np.array_equal(torch.cdist(xs, pq.cents[j]).argmin(1).numpy(), codes[:200, j])
            assert pq.madds() == 2 * 16 * 4
        else:
            assert pq.madds() == 2 * (4 + 4) * 4
    prev = np.r_[-1, np.arange(2999) % V]
    keys = code_keys(codes, np.arange(3000) % V, parse_levels("J;c0;c1;t,J;t,c1;p,t,c0"), pq.K, prev)
    assert keys.shape == (3000, 6) and keys[0, 5] == NOKEY and int(keys[1:].max()) < (1 << 50) and int(keys[:, :5].max()) < (1 << 50)
    assert np.array_equal(keys[1:, 5], (prev[1:].astype(np.uint64) << np.uint64(18)) | ((np.arange(1, 3000) % V).astype(np.uint64) << np.uint64(4)) | codes[1:, 0].astype(np.uint64))
    # residual codes: the per-token mean is removed before quantising; assignment needs the tokens
    tokr = np.arange(3000) % 11
    pqr = PQ.fit(q8, n_sub=2, K=16, iters=8, seed=0, tok=tokr, V=11)
    cr = pqr.assign(q8, tokr)
    assert pqr.tq.shape == (11, 8) and np.array_equal(PQ.from_state(pqr.state()).assign(q8, tokr), cr)
    xs = torch.from_numpy(q8[:200]).float() - pqr.tq[torch.from_numpy(tokr[:200])]
    assert np.array_equal(torch.cdist(xs[:, pqr.groups[0]], pqr.cents[0]).argmin(1).numpy(), cr[:200, 0])
    assert np.array_equal(keys[:, 0], codes[:, 0].astype(np.uint64) * 16 + codes[:, 1].astype(np.uint64))
    assert np.array_equal(keys[:, 1], codes[:, 0].astype(np.uint64)) and np.array_equal(keys[:, 2], codes[:, 1].astype(np.uint64))
    assert np.array_equal(keys[:, 3] & np.uint64(255), keys[:, 0]) and np.array_equal(keys[:, 3] >> np.uint64(8), (np.arange(3000) % V).astype(np.uint64))
