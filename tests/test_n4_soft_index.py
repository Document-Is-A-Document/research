"""Task n4: weighted successor index (implementations/soft_index.py) against a dictionary reference; the raw hard
special case against the project's standard index at the level where both use raw counts; partitioned build equals
the one-pass build; pruning; and that escape_lm.batch_shortlists reads the result (causally)."""
import os, sys
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from ngram import keys_at  # noqa: E402
import soft_index as si  # noqa: E402
from escape_lm import build_index, batch_shortlists  # noqa: E402

V, N, K = 50, 6000, 6


def _data(seed=0):
    rng = np.random.default_rng(seed)
    tok = rng.zipf(1.5, N) % V
    tok = tok.astype(np.uint16)
    ids = np.stack([rng.permutation(V)[:K] for _ in range(N)]).astype(np.uint16)
    p = rng.dirichlet(np.ones(K) * 0.5, N).astype(np.float32) * 0.9
    p = -np.sort(-p, axis=1)
    return tok, ids, p.astype(np.float16)


def _levels(IDX):
    out = []
    for li in range(3):
        ck, nt, ls = IDX[3 * li:3 * li + 3]
        d = defaultdict(list)
        for k, w, l in zip(ck.tolist(), nt.tolist(), ls.tolist()):
            d[k].append((w, l))
        out.append(d)
    return out


def _reference(tok, n_index, c, rows):
    """dict: context key -> {successor: weight}, and occurrences per context."""
    wsum, occ = defaultdict(lambda: defaultdict(float)), defaultdict(int)
    keys = keys_at(tok, np.arange(c - 1, n_index - 1), c).tolist()
    for t, k in zip(range(c - 1, n_index - 1), keys):
        occ[k] += 1
        for w, x in rows(t):
            wsum[k][w] += x
    return wsum, occ


def _check(IDX, tok, n_index, rows, top=10 ** 9, min_w=0.0):
    lv = _levels(IDX)
    for li, c in enumerate((1, 2, 3)):
        wsum, occ = _reference(tok, n_index, c, rows)
        ck = IDX[3 * li]
        assert np.all(ck[1:] >= ck[:-1])
        n_ref = 0
        for k, succ in wsum.items():
            ref = sorted(((x, w) for w, x in succ.items() if x >= min_w), reverse=True)[:top]
            got = lv[li].get(k, [])
            n_ref += len(ref)
            assert len(got) == len(ref), (c, len(got), len(ref))
            gw = np.exp(np.array([l for _, l in got])) * occ[k]
            assert np.all(np.diff(gw) <= 1e-4)                               # decreasing weight inside a context
            rd = dict((w, x) for x, w in ref)
            if len(ref) < top or min_w > 0:                                  # no tie ambiguity at the cut
                assert set(w for w, _ in got) == set(rd)
            for (w, l), g in zip(got, gw):
                if w in rd:
                    assert abs(g - rd[w]) < 2e-3 * max(1.0, rd[w]), (c, w, g, rd[w])
        assert len(ck) == n_ref


def test_soft_matches_dictionary_reference():
    tok, ids, p = _data()
    n_index = 5000
    IDX, nb = si.build_weighted_index(tok, n_index, V, si.rows_soft(tok, ids, p, k_use=4), top=10 ** 9, chunk=700)
    _check(IDX, tok, n_index, lambda t: [(int(ids[t, j]), float(p[t, j])) for j in range(4) if p[t, j] > 0])
    assert nb == [len(IDX[0]), len(IDX[3]), len(IDX[6])]
    # shares are average teacher probabilities: at most the kept mass, positive
    for li in range(3):
        assert np.all(np.exp(IDX[3 * li + 2]) <= 1.0 + 1e-5)


def test_mixed_and_source_threshold():
    tok, ids, p = _data(1)
    n_index = 4000
    lam = 0.25
    IDX, _ = si.build_weighted_index(tok, n_index, V, si.rows_soft(tok, ids, p, k_use=6, p_src=0.05, lam=lam), top=10 ** 9, chunk=999)
    _check(IDX, tok, n_index, lambda t: [(int(ids[t, j]), (1 - lam) * float(p[t, j])) for j in range(6) if float(p[t, j]) >= 0.05]
           + [(int(tok[t + 1]), lam)])


def test_pruning_and_partitions():
    tok, ids, p = _data(2)
    n_index = 5000
    rows = si.rows_soft(tok, ids, p, k_use=6)
    ref = lambda t: [(int(ids[t, j]), float(p[t, j])) for j in range(6) if p[t, j] > 0]
    A, _ = si.build_weighted_index(tok, n_index, V, rows, top=5, min_w=0.0, chunk=800)
    _check(A, tok, n_index, ref, top=5)
    B, _ = si.build_weighted_index(tok, n_index, V, rows, top=10 ** 9, min_w=0.2, chunk=800)
    _check(B, tok, n_index, ref, min_w=0.2)
    C, _ = si.build_weighted_index(tok, n_index, V, rows, top=10 ** 9, min_w=0.2, parts=(2, 3, 4), chunk=800)
    for a, b in zip(B, C):
        assert np.array_equal(a, b) if a.dtype != np.float32 else np.allclose(a, b, atol=1e-6)
    T = si.trim_index(si.build_weighted_index(tok, n_index, V, rows, top=10 ** 9, chunk=800)[0], 5)
    for li in range(3):
        assert np.array_equal(T[3 * li], A[3 * li]) and np.allclose(T[3 * li + 2], A[3 * li + 2], atol=1e-6)


def test_raw_hard_equals_standard_index_at_top_level():
    tok, _, _ = _data(3)
    n_index = 5000
    IDX, _ = si.build_weighted_index(tok, n_index, V, si.rows_hard(tok), top=10 ** 9, chunk=900)
    _check(IDX, tok, n_index, lambda t: [(int(tok[t + 1]), 1.0)])
    S = build_index(np.ascontiguousarray(tok[:n_index]), V)
    a, b = _levels(IDX)[2], _levels(S)[2]                     # 3-token contexts: both raw counts
    assert set(a) == set(b)
    for k in a:
        assert dict((w, round(l, 4)) for w, l in a[k]) == dict((w, round(l, 4)) for w, l in b[k])
    # unigram fill: every token that occurs, by decreasing count
    cnt = np.bincount(tok[:n_index], minlength=V)
    assert np.all(np.diff(cnt[IDX[9]]) <= 0) and set(IDX[9].tolist()) == set(np.flatnonzero(cnt).tolist())
    assert np.allclose(np.exp(IDX[10]).sum(), 1.0, atol=1e-5)


def test_shortlists_read_the_soft_index_and_are_causal():
    tok, ids, p = _data(4)
    n_index = 5000
    IDX, _ = si.build_weighted_index(tok, n_index, V, si.rows_soft(tok, ids, p, k_use=6), top=8, chunk=800)
    x = tok[5000:5960].astype(np.int64).reshape(8, 120)
    m = 8
    cand, feat, lev = batch_shortlists(x, m, V, *IDX)
    for b in range(8):
        for t in range(120):
            assert len(set(cand[b, t].tolist())) == m          # distinct candidates
    # the first candidates of a position with a seen 3-token context are that context's list, in order
    lv = _levels(IDX)[2]
    hits = 0
    for b in range(8):
        for t in range(2, 120):
            k = int(keys_at(x[b], np.array([t]), 3)[0])
            if k in lv:
                lst = lv[k][:m]
                assert cand[b, t, :len(lst)].tolist() == [w for w, _ in lst]
                assert np.allclose(feat[b, t, :len(lst)], [l for _, l in lst], atol=1e-6)
                assert np.all(lev[b, t, :len(lst)] == 3)
                hits += 1
    assert hits > 20
    x2 = x.copy(); x2[:, 60:] = (x2[:, 60:] + 7) % V
    c2, f2, l2 = batch_shortlists(x2, m, V, *IDX)
    assert np.array_equal(cand[:, :60], c2[:, :60]) and np.array_equal(feat[:, :60], f2[:, :60])


# ---- the soft continuation-count index (the exact generalisation of the standard index) --------------------------
def _dict_levels_close(A, B, tol=1e-4):
    for li in range(3):
        a, b = _levels(A)[li], _levels(B)[li]
        assert set(a) == set(b), li
        for k in a:
            da, db = dict(a[k]), dict(b[k])
            assert set(da) == set(db), (li, k)
            for w in da:
                assert abs(da[w] - db[w]) < tol, (li, w, da[w], db[w])


def test_soft_cont_with_one_hot_rows_equals_standard_index():
    tok, _, _ = _data(5)
    n_index = 5000
    S = build_index(np.ascontiguousarray(tok[:n_index]), V)
    IDX, nb = si.build_soft_cont_index(tok, n_index, V, si.rows_hard(tok), (S[9], S[10]), top=10 ** 9, chunk=900)
    _dict_levels_close(IDX, S)
    assert [len(IDX[0]), len(IDX[3]), len(IDX[6])] == [len(S[0]), len(S[3]), len(S[6])] == nb
    for li in range(3):                                       # same layout: keys ascending, shares decreasing inside a context
        ck, ls = IDX[3 * li], IDX[3 * li + 2]
        assert np.all(ck[1:] >= ck[:-1]) and np.all((ls[1:] <= ls[:-1] + 1e-6) | (ck[1:] != ck[:-1]))
    assert np.array_equal(IDX[9], S[9]) and np.array_equal(IDX[10], S[10])
    P, _ = si.build_soft_cont_index(tok, n_index, V, si.rows_hard(tok), (S[9], S[10]), top=10 ** 9, parts=(2, 3), chunk=900)
    _dict_levels_close(P, S)


def test_soft_cont_matches_dictionary_reference():
    tok, ids, p = _data(6)
    n_index = 4000
    kk = 4
    rows = lambda t: [(int(ids[t, j]), float(p[t, j])) for j in range(kk) if p[t, j] > 0]
    uni = si.unigram_fill(tok, n_index, V)
    IDX, _ = si.build_soft_cont_index(tok, n_index, V, si.rows_soft(tok, ids, p, k_use=kk), uni, top=10 ** 9, parts=(2, 2), chunk=700)
    E3, occ3 = _reference(tok, n_index, 3, rows)
    # 2-token contexts ending at t >= 2 (so that the level below sees exactly the suffixes of the level above)
    E2, _ = defaultdict(lambda: defaultdict(float)), None
    keys2 = keys_at(tok, np.arange(2, n_index - 1), 2).tolist()
    for t, k in zip(range(2, n_index - 1), keys2):
        for w, x in rows(t):
            E2[k][w] += x
    ref3 = {k: {w: x / occ3[k] for w, x in d.items()} for k, d in E3.items()}

    def derive(E, c):
        """W(suffix context, w) = sum over the longer contexts of min(1, E), normalised over the suffix context's list."""
        W = defaultdict(lambda: defaultdict(float))
        suffix = {}
        for t in range(2, n_index - 1):
            suffix[int(keys_at(tok, np.array([t]), c)[0])] = int(keys_at(tok, np.array([t]), c - 1)[0])
        for k, d in E.items():
            for w, x in d.items():
                W[suffix[k]][w] += min(1.0, x)
        return {k: {w: x / sum(d.values()) for w, x in d.items()} for k, d in W.items()}
    refs = [derive(E2, 2), derive(E3, 3), ref3]
    lv = _levels(IDX)
    for li in range(3):
        assert set(lv[li]) == set(refs[li]), li
        for k, lst in lv[li].items():
            got = dict(lst)
            assert set(got) == set(refs[li][k])
            for w, l in got.items():
                assert abs(np.exp(l) - refs[li][k][w]) < 2e-4 * max(1.0, refs[li][k][w]) + 1e-6, (li, w)
            sh = [l for _, l in lst]
            assert all(sh[i] >= sh[i + 1] - 1e-6 for i in range(len(sh) - 1))


def test_soft_cont_pruned_variants_from_one_aggregation():
    tok, ids, p = _data(7)
    n_index = 4000
    rows = si.rows_soft(tok, ids, p, k_use=5, lam=0.2)
    uni = si.unigram_fill(tok, n_index, V)
    MW = [(0.0, 0.0, 0.0), (0.5, 0.3, 0.2), (2.0, 1.0, 0.6)]
    many, nb = si.build_soft_cont_index(tok, n_index, V, rows, uni, top=6, min_w=MW, parts=(1, 2), chunk=900)
    full, _ = si.build_soft_cont_index(tok, n_index, V, rows, uni, top=10 ** 9, chunk=900)
    sizes = []
    for mw, I in zip(MW, many):
        one, nb1 = si.build_soft_cont_index(tok, n_index, V, rows, uni, top=6, min_w=mw, chunk=900)
        assert nb1 == nb
        for a, b in zip(one, I):
            assert np.array_equal(a, b) if a.dtype != np.float32 else np.allclose(a, b, atol=1e-6)
        sizes.append(sum(len(I[3 * li]) for li in range(3)))
        # every pruned list is a prefix of the unpruned list of the same context, with the same shares
        for li in range(3):
            f, g = _levels(full)[li], _levels(I)[li]
            for k, lst in g.items():
                assert len(lst) <= 6 and [w for w, _ in lst] == [w for w, _ in f[k][:len(lst)]] or \
                    np.allclose([l for _, l in lst], [l for _, l in f[k][:len(lst)]], atol=1e-6)
    assert sizes[0] > sizes[1] > sizes[2] > 0
