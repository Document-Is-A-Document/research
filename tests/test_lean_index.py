"""lean_index against the existing builders: identical arrays on small random streams; escape_lm5 shortlists."""
import os, sys
from collections import Counter, defaultdict
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from ngram import KneserNey, keys_all  # noqa: E402
from escape_lm import build_index, build_index_kn, batch_shortlists  # noqa: E402
from escape_lm5 import batch_shortlists5  # noqa: E402
from lean_index import KneserNeyLean, build_index_kn_lean, build_index_lean, unique_first_count  # noqa: E402


def stream(seed, n, V, dtype=np.uint16):
    r = np.random.default_rng(seed)
    p = r.dirichlet(np.full(V, 0.3))
    t = r.choice(V, size=n, p=p)
    for _ in range(n // 50):                                # repeated phrases so that higher orders have counts > 1
        a, b = r.integers(0, n - 12, 2)
        t[b:b + 10] = t[a:a + 10]
    return t.astype(dtype)


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


@pytest.mark.parametrize("order,seed,n,V,chunk,threads", [(4, 0, 5000, 30, 700, 1), (5, 1, 8000, 12, 1000, 3),
                                                          (1, 2, 300, 9, 64, 2), (3, 3, 4001, 200, 4001, 1), (4, 4, 3000, 50, 10 ** 6, 1)])
def test_unique_first_count(order, seed, n, V, chunk, threads):
    tok = stream(seed, n, V)
    u, f, c = np.unique(keys_all(tok, order), return_index=True, return_counts=True)
    u2, f2, c2 = unique_first_count(tok, order, chunk, threads)
    assert same(u, u2) and np.array_equal(f, f2) and np.array_equal(c, c2)


@pytest.mark.parametrize("order,seed,chunk", [(4, 0, 900), (5, 1, 2500), (2, 2, 333), (1, 3, 500)])
def test_kneser_ney_lean_identical(order, seed, chunk):
    V = 40
    tok = stream(seed, 6000, V)
    a = KneserNey(tok, order, V, keep_successors=True, keep_positions=True)
    b = KneserNeyLean(tok, order, V, keep_successors=True, keep_positions=True, chunk=chunk, threads=2)
    assert a.D == b.D
    for name in ("G", "Cnt", "C", "T", "U", "succ_pos"):
        da, db = getattr(a, name), getattr(b, name)
        assert da.keys() == db.keys()
        for k in da:
            assert same(np.asarray(da[k]), np.asarray(db[k])), (name, k)
    assert a.succ.keys() == b.succ.keys()
    for k in a.succ:
        assert all(same(x, y) for x, y in zip(a.succ[k], b.succ[k]))
    assert same(a.top_unigrams, b.top_unigrams) and same(a.top_unigram_pos, b.top_unigram_pos)
    ev = stream(seed + 10, 500, V).astype(np.int64)
    pos = np.arange(order, len(ev))
    assert np.array_equal(a.logprob(ev, pos)[0], b.logprob(ev, pos)[0])


@pytest.mark.parametrize("seed,n,V,chunk", [(0, 5000, 30, 700), (1, 20000, 300, 4096), (2, 3000, 8, 10 ** 6)])
def test_build_index_lean_identical(seed, n, V, chunk):
    tok = stream(seed, n, V)
    A, B = build_index(tok, V), build_index_lean(tok, V, 4, chunk, 2)
    assert len(A) == len(B) == 11 and all(same(x, y) for x, y in zip(A, B))


@pytest.mark.parametrize("seed,n,V,chunk", [(0, 5000, 30, 700), (1, 12000, 100, 5000)])
def test_build_index_kn_lean_identical(seed, n, V, chunk):
    tok = stream(seed, n, V)
    A, B = build_index_kn(tok, V), build_index_kn_lean(tok, V, 4, chunk, 2)
    assert len(A) == len(B) == 11 and all(same(x, y) for x, y in zip(A, B))


def ref_lists(tok, order):
    """dictionary reference of the successor lists: top level raw counts, lower levels continuation counts."""
    tok = [int(x) for x in tok]
    cnt = {order: Counter(tuple(tok[i - order + 1:i + 1]) for i in range(order - 1, len(tok)))}
    for n in range(order - 1, 0, -1):
        c = Counter()
        for g in cnt[n + 1]:
            c[g[1:]] += 1
        cnt[n] = c
    lists = {}
    for n in range(2, order + 1):
        d = defaultdict(dict)
        for g, v in cnt[n].items():
            d[g[:-1]][g[-1]] = v
        lists[n] = d
    return lists, cnt[1]


@pytest.mark.parametrize("seed,V,m", [(0, 25, 8), (1, 60, 16)])
def test_order5_index_and_shortlists(seed, V, m):
    tok = stream(seed, 6000, V)
    I5 = build_index_lean(tok, V, 5, 1000, 1)
    assert len(I5) == 14
    lists, uni = ref_lists(tok, 5)
    # every level: same multiset of (context key, token, log share) as the reference, counts non-increasing in a context
    from ngram import keys_at
    for n in range(2, 6):
        ck, nt, ls = I5[3 * (n - 2): 3 * (n - 2) + 3]
        assert len(ck) == sum(len(v) for v in lists[n].values())
        assert np.all(ck[1:] >= ck[:-1])
        same_ctx = ck[1:] == ck[:-1]
        assert np.all(ls[1:][same_ctx] <= ls[:-1][same_ctx])
        for c, succ in list(lists[n].items())[:200]:
            q = keys_at(np.array(c, dtype=np.int64), np.array([n - 2]), n - 1)[0]
            lo, hi = np.searchsorted(ck, q, "left"), np.searchsorted(ck, q, "right")
            tot = sum(succ.values())
            got = {int(t): float(l) for t, l in zip(nt[lo:hi], ls[lo:hi])}
            assert got.keys() == succ.keys()
            for t, v in succ.items():
                assert abs(got[t] - np.log(v / tot)) < 1e-5
    # shortlists: longest context first; compare with a direct walk through the arrays' reference order
    x = stream(seed + 5, 4 * 40, V).astype(np.int64).reshape(4, 40)
    cand, feat, lev = batch_shortlists5(x, m, V, *I5)
    unig = I5[12]
    for b in range(4):
        for t in range(40):
            exp, seen = [], set()
            for n in (4, 3, 2, 1):
                if t - n + 1 < 0:
                    continue
                ck, nt = I5[3 * (n - 1)], I5[3 * (n - 1) + 1]
                q = keys_at(x[b], np.array([t]), n)[0]
                lo, hi = np.searchsorted(ck, q, "left"), np.searchsorted(ck, q, "right")
                for w in nt[lo:min(hi, lo + m)]:
                    if int(w) not in seen and len(exp) < m:
                        seen.add(int(w)); exp.append((int(w), n))
            for w in unig:
                if int(w) not in seen and len(exp) < m:
                    seen.add(int(w)); exp.append((int(w), 0))
            k = len(exp)
            assert [int(c) for c in cand[b, t, :k]] == [e[0] for e in exp]
            assert [int(c) for c in lev[b, t, :k]] == [e[1] for e in exp]


def test_order5_shortlist_contains_order4_levels():
    """With the 4-token level emptied, the order-5 routine reproduces escape_lm.batch_shortlists on the same arrays."""
    V, m = 30, 12
    tok = stream(3, 5000, V)
    I4 = build_index(tok, V)
    empty = [np.zeros(0, np.uint64), np.zeros(0, np.int32), np.zeros(0, np.float32)]
    x = stream(9, 3 * 50, V).astype(np.int64).reshape(3, 50)
    a = batch_shortlists(x, m, V, *I4)
    b = batch_shortlists5(x, m, V, *I4[:9], *empty, *I4[9:])
    assert all(np.array_equal(p, q) for p, q in zip(a, b))
