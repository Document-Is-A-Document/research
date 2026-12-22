"""Write-to-memory (task q6): main index + delta overlay == index rebuilt on old + new text; add/remove is exact;
the model with a swapped memory is causal and a proper distribution."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from escape_lm import Head, build_index, batch_shortlists  # noqa: E402
import memwrite as mw  # noqa: E402


def _zipf(rng, V, n, a=1.1, hi=None):
    p = 1.0 / np.arange(1, V + 1) ** a
    t = rng.choice(V, size=n, p=p / p.sum())
    return (np.minimum(t, hi) if hi is not None else t).astype(np.uint16)


def _lists(IDX):
    """{context length: {context key: [(token, log share), ...]}} of an index or overlay (first 9 arrays)."""
    out = {}
    for lev in range(3):
        ck, nt, ls = IDX[3 * lev:3 * lev + 3]
        d = {}
        for k, t, l in zip(ck.tolist(), nt.tolist(), ls.tolist()):
            d.setdefault(k, []).append((t, l))
        out[lev + 1] = d
    return out


def test_build_index_counts_is_build_index():
    rng = np.random.default_rng(0)
    V = 80
    tok = _zipf(rng, V, 6000, hi=70)
    ref = build_index(tok, V)
    IDX, CNT = mw.build_index_counts(tok, V)
    assert len(ref) == len(IDX) == 11
    for a, b in zip(ref, IDX):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    assert len(CNT["cn2"]) == len(IDX[0]) and len(CNT["cn4"]) == len(IDX[6])
    assert CNT["c1"].shape == (V,) and (CNT["c1"][71:] == 0).all() and (CNT["c1"][IDX[9]] > 0).all()


@pytest.mark.parametrize("seed,V,n_old,n_new,m_max", [(0, 60, 5000, 700, 16), (1, 200, 20000, 3000, 8), (2, 40, 300, 4000, 64),
                                                      (3, 120, 8000, 5, 16), (4, 50, 4000, 1500, 4)])
def test_overlay_equals_rebuild(seed, V, n_old, n_new, m_max):
    """every changed context's list == the rebuilt list cut to m_max; unchanged contexts are identical in the main
    index; lookups through main + overlay == lookups in the rebuilt index, for several m <= m_max."""
    rng = np.random.default_rng(seed)
    old = _zipf(rng, V, n_old, hi=V - 8)                       # the top tokens never occur in the old text
    new = _zipf(rng, V, n_new, a=0.7)                          # different distribution, brings unseen tokens
    IDX, CNT = mw.build_index_counts(old, V)
    D = mw.DeltaIndex(IDX, CNT, V, m_max)
    D.add(new, left_context=old)
    uni, uls, OV = D.overlay()
    REF = build_index(np.concatenate([old, new]), V)
    assert np.array_equal(uni, REF[9]) and np.array_equal(uls, REF[10])
    ref, ov, main = _lists(REF), _lists(OV), _lists(IDX)
    for lev in (1, 2, 3):
        assert len(ov[lev]) == D.stats["overlay_contexts_by_context_length_1_2_3"][lev - 1]
        for k, lst in ref[lev].items():
            if k in ov[lev]:
                assert ov[lev][k] == lst[:m_max]
            else:
                assert main[lev][k] == lst                     # untouched context: main index already right
        assert set(ov[lev]) <= set(ref[lev])
    x = np.concatenate([old[-200:], new[:300], rng.integers(0, V, 600).astype(np.uint16)])[:800].astype(np.int64).reshape(4, -1)
    for m in sorted({1, min(3, m_max), m_max}):
        if m > len(uni):
            continue
        a = batch_shortlists(x, m, V, *REF)
        b = mw.batch_shortlists_ov(x, m, V, *IDX[:9], uni, uls, *OV)
        for p, q in zip(a, b):
            assert np.array_equal(p, q)


def test_add_remove_is_exact_and_order_free():
    rng = np.random.default_rng(5)
    V = 70
    old = _zipf(rng, V, 5000)
    A, B = _zipf(rng, V, 900, a=0.8), _zipf(rng, V, 1100, a=0.9)
    IDX, CNT = mw.build_index_counts(old, V)
    D = mw.DeltaIndex(IDX, CNT, V, 16)
    uni0, uls0, OV0 = D.overlay()                              # nothing written: empty overlay, main unigram fill
    assert all(len(a) == 0 for a in OV0) and np.array_equal(uni0, IDX[9]) and np.array_equal(uls0, IDX[10])
    D.add(A, left_context=old)
    D.add(B, left_context=A)
    REF = build_index(np.concatenate([old, A, B]), V)          # two writes == one rebuild on old + A + B
    uni, uls, OV = D.overlay()
    x = np.concatenate([A[:256], B[:256]]).astype(np.int64).reshape(4, -1)
    for p, q in zip(batch_shortlists(x, 16, V, *REF), mw.batch_shortlists_ov(x, 16, V, *IDX[:9], uni, uls, *OV)):
        assert np.array_equal(p, q)
    D.remove(A, left_context=old)                              # forget A: same state as having written only B
    E = mw.DeltaIndex(IDX, CNT, V, 16)
    E.add(B, left_context=A)
    assert np.array_equal(D.g, E.g) and np.array_equal(D.c, E.c) and D.tokens == E.tokens == len(B)
    for a, b in zip(D.overlay()[2], E.overlay()[2]):
        assert np.array_equal(a, b)
    D.remove(B, left_context=A)                                # forget everything: the main index, exactly
    assert len(D.g) == 0 and D.tokens == 0
    uni1, uls1, OV1 = D.overlay()
    assert all(len(a) == 0 for a in OV1) and np.array_equal(uni1, IDX[9]) and np.array_equal(uls1, IDX[10])
    with pytest.raises(AssertionError):
        D.remove(A)


def _model(V, m, IDX, seed=0):
    torch.manual_seed(seed)
    mod = mw.HeadMW(V, 32, 1, 48, m, IDX, 0, True)
    with torch.no_grad():
        mod.a.fill_(0.7); mod.off.copy_(torch.tensor([-1.0, 0.2, 0.5, 0.9]))
    return mod.eval()


def test_headmw_equals_head_and_swaps_memory():
    rng = np.random.default_rng(6)
    V, m = 90, 12
    old, new = _zipf(rng, V, 6000), _zipf(rng, V, 2000, a=0.6)
    IDX, CNT = mw.build_index_counts(old, V)
    mod = _model(V, m, IDX)
    torch.manual_seed(0)
    ref = Head(V, 32, 1, 48, m, IDX, 0, True).eval()
    ref.load_state_dict(mod.state_dict())
    x = torch.from_numpy(np.concatenate([old[:96], new[:96]]).astype(np.int64).reshape(4, 48))
    y = torch.roll(x, -1, 1)
    with torch.no_grad():
        for p, q in zip(ref.logp(x, y), mod.logp(x, y)):       # no overlay: the unchanged Head
            assert torch.equal(p, q)
        D = mw.DeltaIndex(IDX, CNT, V, m)
        D.add(new, left_context=old)
        mod.set_memory(IDX, D.overlay())
        ref2 = Head(V, 32, 1, 48, m, build_index(np.concatenate([old, new]), V), 0, True).eval()
        ref2.load_state_dict(mod.state_dict())
        a, b = ref2.logp(x, y), mod.logp(x, y)                 # overlay: the Head on the rebuilt index
        for p, q in zip(a, b):
            assert torch.equal(p, q)
        assert not torch.equal(a[0], ref.logp(x, y)[0])        # and the written text did change the predictions
        mod.set_memory(IDX)                                    # forgetting: back to the original outputs, bit for bit
        for p, q in zip(ref.logp(x, y), mod.logp(x, y)):
            assert torch.equal(p, q)


@pytest.mark.parametrize("mode", ["main", "overlay", "replaced"])
def test_distribution_and_causality(mode):
    rng = np.random.default_rng(7)
    V, m, T = 90, 12, 48
    old, new = _zipf(rng, V, 6000), _zipf(rng, V, 2500, a=0.6)
    IDX, CNT = mw.build_index_counts(old, V)
    mod = _model(V, m, IDX, seed=1)
    if mode == "overlay":
        D = mw.DeltaIndex(IDX, CNT, V, m)
        D.add(new, left_context=old)
        mod.set_memory(IDX, D.overlay())
    elif mode == "replaced":
        mod.set_memory(build_index(new, V))
    x = torch.from_numpy(rng.integers(0, V, (3, T)).astype(np.int64))
    x[0, :40] = torch.from_numpy(new[100:140].astype(np.int64))
    lp = mod.full_logprobs(x)
    assert lp.shape == (3, T, V)
    assert torch.allclose(lp.exp().sum(-1), torch.ones(3, T), atol=1e-4)           # sums to 1 over the vocabulary
    y = torch.from_numpy(rng.integers(0, V, (3, T)).astype(np.int64))
    with torch.no_grad():
        got = mod.logp(x, y)[0]
    assert torch.allclose(got, lp.gather(2, y[..., None])[..., 0], atol=1e-5)      # logp() is that distribution
    t = 20
    x2 = x.clone()
    x2[:, t + 1:] = torch.from_numpy(rng.integers(0, V, (3, T - t - 1)).astype(np.int64))
    lp2 = mod.full_logprobs(x2)
    assert torch.allclose(lp[:, :t + 1], lp2[:, :t + 1], atol=1e-5)                # the future does not leak back
    assert not torch.allclose(lp[:, t + 1:], lp2[:, t + 1:], atol=1e-5)


# ------------------------------------------------------------------------------------- count tail that is written too
from escape_tail_lm import TailHead, build_tail_table  # noqa: E402


def test_tail_table_from_pairs_is_build_tail_table_and_is_additive():
    rng = np.random.default_rng(8)
    V, K = 70, 13
    old, new = _zipf(rng, V, 5000, hi=60), _zipf(rng, V, 1500, a=0.6)
    ref = build_tail_table(old, V, "bigram", K)
    P_old = mw.bigram_pairs(old, V)
    for a, b in zip(ref, mw.tail_table_from_pairs(P_old, K)):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    ref2 = build_tail_table(np.concatenate([old, new]), V, "bigram", K)        # writing = adding count matrices
    P_new = mw.bigram_pairs(new, V, left_context=old)
    for a, b in zip(ref2, mw.tail_table_from_pairs(P_old + P_new, K)):
        assert np.array_equal(a, b)
    for a, b in zip(ref, mw.tail_table_from_pairs(P_old + P_new - P_new, K)):  # and forgetting = subtracting them
        assert np.array_equal(a, b)


def _tail_model(V, m, IDX, TAB, seed=0):
    torch.manual_seed(seed)
    mod = mw.TailHeadMW(V, 32, 1, 48, m, IDX, TAB, 0, True)
    with torch.no_grad():
        mod.a.fill_(0.7); mod.off.copy_(torch.tensor([-1.0, 0.2, 0.5, 0.9]))
    return mod.eval()


def test_tailheadmw_equals_tailhead_and_written_memory_equals_rebuild():
    rng = np.random.default_rng(9)
    V, m = 80, 10
    old, new = _zipf(rng, V, 6000), _zipf(rng, V, 2000, a=0.6)
    IDX, CNT = mw.build_index_counts(old, V)
    P_old = mw.bigram_pairs(old, V)
    TAB = mw.tail_table_from_pairs(P_old, m + 1)
    mod = _tail_model(V, m, IDX, TAB)
    torch.manual_seed(0)
    ref = TailHead(V, 32, 1, 48, m, IDX, TAB, 0, True).eval()
    ref.load_state_dict(mod.state_dict())
    x = torch.from_numpy(np.concatenate([old[:96], new[:96]]).astype(np.int64).reshape(4, 48))
    y = torch.roll(x, -1, 1)
    with torch.no_grad():
        a, b = ref.logp(x, y), mod.logp(x, y)
        for k in ("lp", "in_sl", "pesc", "exact_tok", "head_tok"):
            assert torch.equal(a[k], b[k])
        D = mw.DeltaIndex(IDX, CNT, V, m)
        D.add(new, left_context=old)
        mod.set_memory(IDX, D.overlay(), mw.tail_table_from_pairs(P_old + mw.bigram_pairs(new, V, left_context=old), m + 1))
        cat = np.concatenate([old, new])
        ref2 = TailHead(V, 32, 1, 48, m, build_index(cat, V), build_tail_table(cat, V, "bigram", m + 1), 0, True).eval()
        ref2.load_state_dict(mod.state_dict())
        a2, b2 = ref2.logp(x, y), mod.logp(x, y)
        for k in ("lp", "in_sl", "pesc", "exact_tok", "head_tok"):
            assert torch.equal(a2[k], b2[k])
        assert not torch.equal(a2["lp"], a["lp"])
        mod.set_memory(IDX, None, TAB)                           # forget: the original outputs, bit for bit
        assert torch.equal(mod.logp(x, y)["lp"], a["lp"])


@pytest.mark.parametrize("mode", ["main", "written"])
def test_tail_model_distribution_and_causality(mode):
    rng = np.random.default_rng(10)
    V, m, T = 40, 8, 48
    old, new = _zipf(rng, V, 4000), _zipf(rng, V, 1500, a=0.6)
    IDX, CNT = mw.build_index_counts(old, V)
    P = mw.bigram_pairs(old, V)
    mod = _tail_model(V, m, IDX, mw.tail_table_from_pairs(P, m + 1), seed=2)
    if mode == "written":
        D = mw.DeltaIndex(IDX, CNT, V, m)
        D.add(new, left_context=old)
        mod.set_memory(IDX, D.overlay(), mw.tail_table_from_pairs(P + mw.bigram_pairs(new, V, left_context=old), m + 1))
    x = torch.from_numpy(rng.integers(0, V, (2, T)).astype(np.int64))
    lp = mod.full_distribution(x)                                # [B, T, V], one logp() call per token
    assert torch.allclose(lp.exp().sum(-1), torch.ones(2, T, dtype=torch.float64), atol=1e-4)
    t = 20
    x2 = x.clone()
    x2[:, t + 1:] = torch.from_numpy(rng.integers(0, V, (2, T - t - 1)).astype(np.int64))
    lp2 = mod.full_distribution(x2)
    assert torch.allclose(lp[:, :t + 1], lp2[:, :t + 1], atol=1e-5)
    assert not torch.allclose(lp[:, t + 1:], lp2[:, t + 1:], atol=1e-5)


def test_materialize_and_write_weight():
    rng = np.random.default_rng(11)
    V, m = 90, 12
    old, new = _zipf(rng, V, 8000, hi=80), _zipf(rng, V, 1200, a=0.6)
    IDX, CNT = mw.build_index_counts(old, V)
    D = mw.DeltaIndex(IDX, CNT, V, m)
    D.add(new, left_context=old)
    x = np.concatenate([old[:300], new[:300], rng.integers(0, V, 200).astype(np.uint16)]).astype(np.int64).reshape(4, -1)
    for w in (1, 7, 100):
        uni, uls, OV = D.overlay(weight=w)
        a = mw.batch_shortlists_ov(x, m, V, *IDX[:9], uni, uls, *OV)
        b = batch_shortlists(x, m, V, *mw.materialize(IDX, (uni, uls, OV)))       # one plain index, same answers
        for p, q in zip(a, b):
            assert np.array_equal(p, q)
        if w == 1:
            base, ov1 = a, _lists(OV)
            for p, q in zip(a, batch_shortlists(x, m, V, *build_index(np.concatenate([old, new]), V))):
                assert np.array_equal(p, q)
        else:
            ovw = _lists(OV)
            assert not np.array_equal(a[0], base[0]) or not np.array_equal(a[1], base[1])
            for lev in (1, 2, 3):
                assert set(ovw[lev]) == set(ov1[lev])                                 # same contexts are touched
                for k, lst in ovw[lev].items():
                    tot = np.exp([l for _, l in lst]).sum()
                    assert tot <= 1 + 1e-5 and (len(lst) == m or abs(tot - 1) < 1e-5)  # shares of a full list sum to 1
        mod = _model(V, m, IDX, seed=3)
        mod.set_memory(IDX, (uni, uls, OV))
        lp = mod.full_logprobs(torch.from_numpy(x[:, :48]))
        assert torch.allclose(lp.exp().sum(-1), torch.ones(4, 48), atol=1e-4)
    # a context that only the new text has: its shares do not depend on the weight; a shared context moves to the new text
    l1, l100 = _lists(D.overlay(1)[2]), _lists(D.overlay(100)[2])
    main = _lists(IDX)
    only_new = [k for k in l1[3] if k not in main[3]]
    assert only_new and all(np.allclose([l for _, l in l1[3][k]], [l for _, l in l100[3][k]], atol=1e-6) for k in only_new)
    shared = [k for k in l1[3] if k in main[3]]
    assert shared and any(l1[3][k] != l100[3][k] for k in shared)


@pytest.mark.parametrize("hard", [False, True])
def test_mix_memories_is_causal_proper_and_adapts(hard):
    rng = np.random.default_rng(12)
    A = 6
    P = [rng.dirichlet(np.ones(A)), rng.dirichlet(np.ones(A) * 0.3)]            # two fixed "memories"
    x = np.r_[rng.choice(A, 1500, p=P[0]), rng.choice(A, 1500, p=P[1])]         # the source changes half-way
    lps = [np.log(P[k][x]) for k in range(2)]
    m = mw.mix_memories(lps, 32, hard)
    l2 = [l.copy() for l in lps]
    l2[0][2000:] -= 3.0; l2[1][2000:] += 0.5                                    # change the future ...
    m2 = mw.mix_memories(l2, 32, hard)
    assert np.array_equal(m[:2000], m2[:2000])                                  # ... the past is unchanged
    assert not np.array_equal(m[2000:], m2[2000:])
    for t in (0, 700, 1510, 2900):                                              # sums to 1 over the alphabet at any step
        tot = 0.0
        for a in range(A):
            lq = [l.copy() for l in lps]
            for k in range(2):
                lq[k][t] = np.log(P[k][a])
            tot += np.exp(mw.mix_memories(lq, 32, hard)[t])
        assert abs(tot - 1.0) < 1e-9
    oracle = -np.r_[lps[0][:1500], lps[1][1500:]].mean()
    best_single = min(-lps[0].mean(), -lps[1].mean())
    assert -m.mean() < best_single and -m.mean() < oracle + 0.1                 # follows the change of source
