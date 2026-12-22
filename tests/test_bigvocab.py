"""Large-vocabulary copies (implementations/bigvocab.py, phrase_tok.py) against the reference implementations,
against brute force, and the model/engine contracts (causality, sums to one, engine == PyTorch exact greedy)."""
import os, sys
from collections import Counter, defaultdict
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import bigvocab as bv  # noqa: E402
import tiny_infer as ti  # noqa: E402
import tiny_infer_tail as tt  # noqa: E402
import escape_lm  # noqa: E402
from escape_tail_lm import TailHead, build_tail_table, batch_tail, tail_q  # noqa: E402
from ngram import KneserNey  # noqa: E402
from test_ngram import ref_kn  # noqa: E402


def _zipf(rng, V, n, dtype=np.uint16):
    p = 1.0 / np.arange(1, V + 1) ** 1.2
    return rng.choice(V, size=n, p=p / p.sum()).astype(dtype)


# ------------------------------------------------------------------------------------------------ index
def test_flat_index_equals_reference_index_order4():
    rng = np.random.default_rng(0)
    V = 60
    train = np.minimum(_zipf(rng, V, 8000), 54).astype(np.uint16)
    ref = escape_lm.build_index(train, V)
    for dt in (np.uint16, np.uint32, np.int64):                     # the token dtype must not matter
        got = bv.as_ref_layout(bv.build_index_n(train.astype(dt), V, 4))
        assert len(got) == len(ref) == 11
        for a, b in zip(got, ref):
            assert a.dtype == b.dtype and a.shape == b.shape and (a == b).all()


@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_lean_index_builder_equals_the_builder_through_kneser_ney(order):
    rng = np.random.default_rng(20 + order)
    V = 90
    train = np.minimum(_zipf(rng, V, 12000), 80).astype(np.uint16)       # many ties in the counts
    for dt in (np.uint16, np.uint32):
        a, b = bv.build_index_n(train.astype(dt), V, order), bv.build_index_lean(train.astype(dt), V, order)
        assert len(a) == len(b) == 6
        for x, y in zip(a, b):
            assert x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y)


@pytest.mark.parametrize("order,m", [(4, 6), (4, 40), (5, 6), (3, 9)])
def test_batch_shortlists_equal_reference_and_are_order_generic(order, m):
    rng = np.random.default_rng(1)
    V = 70
    train = np.minimum(_zipf(rng, V, 9000), 64).astype(np.uint16)
    IDX = bv.build_index_n(train, V, order)
    x = np.minimum(_zipf(rng, V, 6 * 40), 64).astype(np.int64).reshape(6, 40)
    cand, feat, lev = bv.batch_shortlists_n(x, m, *IDX)
    assert lev.max() == order - 1
    for b in range(6):                                              # candidates are distinct at every position
        for t in range(40):
            assert len(set(cand[b, t].tolist())) == m
    if order == 4:
        rc, rf, rl = escape_lm.batch_shortlists(x, m, V, *bv.as_ref_layout(IDX))
        assert (cand == rc).all() and (feat == rf).all() and (lev == rl).all()


def _level_counts(tok, N):
    """cnt[n][gram]: raw count for n = N, number of distinct left extensions for n < N (as ngram.KneserNey)."""
    tok = [int(v) for v in tok]
    cnt = {N: Counter(tuple(tok[i - N + 1:i + 1]) for i in range(N - 1, len(tok)))}
    for n in range(N - 1, 0, -1):
        c = Counter()
        for g in cnt[n + 1]:
            c[g[1:]] += 1
        cnt[n] = c
    succ = {n: defaultdict(dict) for n in range(2, N + 1)}
    for n in range(2, N + 1):
        for g, v in cnt[n].items():
            succ[n][g[:-1]][g[-1]] = v
    return cnt, succ


@pytest.mark.parametrize("order", [4, 5])
def test_shortlists_with_token_ids_above_65535_against_brute_force(order):
    """uint32 tokens far above the uint16 range (a uint16 array would wrap them): every candidate, its context
    length and its log-share feature are checked against dictionary counts."""
    rng = np.random.default_rng(2)
    small = np.minimum(_zipf(rng, 50, 7000), 44)
    ids = np.sort(rng.choice(np.arange(66000, 500000), size=50, replace=False))       # 50 distinct ids, all > 65,535
    V = 524288
    train = ids[small].astype(np.uint32)
    IDX = bv.build_index_n(train, V, order)
    assert IDX[1].dtype == np.int32 and IDX[1].max() > 65535
    cnt, succ = _level_counts(train, order)
    m = 7
    x = ids[np.minimum(_zipf(rng, 50, 3 * 30), 44)].astype(np.int64).reshape(3, 30)
    cand, feat, lev = bv.batch_shortlists_n(x, m, *IDX)
    n_checked = 0
    for b in range(3):
        for t in range(30):
            row = [int(v) for v in x[b, :t + 1]]
            seen, k = set(), 0
            for n in range(min(order - 1, t + 1), 0, -1):          # context length n, longest first
                d = succ[n + 1].get(tuple(row[-n:]), {})
                if not d:
                    continue
                tot = sum(d.values())
                mine = [(int(cand[b, t, i]), float(feat[b, t, i])) for i in range(m) if lev[b, t, i] == n]
                # they come in one block, in non-increasing count order, each a true successor with the right share
                assert [w for w, _ in mine] == [int(v) for v in cand[b, t, k:k + len(mine)]]
                cs = [d[w] for w, _ in mine]
                assert cs == sorted(cs, reverse=True)
                for w, f in mine:
                    assert w not in seen and abs(f - np.log(d[w] / tot)) < 1e-5
                    n_checked += 1
                # nothing better was left out: the block is the top of the list (at most m entries are read per level)
                top_m = sorted(d.values(), reverse=True)[:m]
                new = [c for w, c in sorted(d.items(), key=lambda kv: -kv[1])[:m] if w not in seen]
                if k + len(mine) < m:
                    assert len(mine) == len([w for w in d if w not in seen and d[w] >= top_m[-1]]) or len(mine) == len(new)
                seen.update(w for w, _ in mine); k += len(mine)
            assert all(lev[b, t, i] == 0 for i in range(k, m))
    assert n_checked > 200


@pytest.mark.parametrize("N", [2, 4, 5])
def test_kneser_ney_with_uint32_tokens_above_65535(N):
    rng = np.random.default_rng(3)
    ids = 70000 + 65536 * np.arange(7) + np.array([0, 0, 1, 0, 2, 0, 0])   # several ids are equal modulo 65,536
    V = 1 << 20
    train = ids[rng.integers(0, 6, size=3000)].astype(np.uint32)        # ids[6] never occurs in training
    test = ids[rng.integers(0, 7, size=300)].astype(np.uint32)
    kn = KneserNey(train, N, V)
    p = ref_kn(train, N, V)
    pos = np.arange(N - 1, len(test))
    lp, _ = kn.logprob(test, pos)
    ref = np.array([np.log(p(int(test[i]), [int(v) for v in test[:i]], N)) for i in pos])
    assert np.allclose(lp, ref, rtol=1e-9, atol=1e-12)
    wrapped = KneserNey(train.astype(np.uint16), N, V)                  # what a uint16 array would have computed
    assert not np.allclose(wrapped.logprob(test.astype(np.uint16), pos)[0], ref, rtol=1e-3)


# ------------------------------------------------------------------------------------------- tail table
def _dense(TAB, V):
    return np.array([[tail_q(c, w, *TAB[:5]) for w in range(V)] for c in range(V)])


@pytest.mark.parametrize("seed,V,K", [(0, 60, 9), (1, 50, 8), (2, 40, 40)])
def test_sparse_tail_table_equals_dense_tail_table(seed, V, K):
    rng = np.random.default_rng(seed)
    tok = np.minimum(_zipf(rng, V, 5000), V - 5).astype(np.uint16)       # the last tokens never occur
    ref = build_tail_table(tok, V, "bigram", K)
    for dt in (np.uint16, np.uint32):
        got = bv.build_tail_table_sparse(tok.astype(dt), V, K)
        for a, b in zip(got[:5], ref[:5]):
            assert a.shape == b.shape and np.array_equal(a, b)
        Q = _dense(ref, V)
        assert got[5].shape == ref[5].shape
        for c in range(V):
            assert len(set(got[5][c].tolist())) == K
            assert np.allclose(Q[c, got[5][c]], np.sort(Q[c])[::-1][:K], rtol=0, atol=1e-15)


def test_sparse_tail_table_is_kneser_ney_order2_for_a_large_vocabulary():
    rng = np.random.default_rng(4)
    V = 300000                                                           # a dense table would need 8 * V^2 = 720 GB
    ids = np.sort(rng.choice(np.arange(66000, V), size=80, replace=False))
    tok = ids[np.minimum(_zipf(rng, 80, 6000), 74)].astype(np.uint32)
    for degenerate in (True, False):
        if not degenerate:                                               # a few tokens seen after one context only
            tok = np.r_[tok, np.arange(1000, 1012, dtype=np.uint32)]
        TAB = bv.build_tail_table_sparse(tok, V, 9)
        kn = KneserNey(tok, 2, V)
        ev = np.r_[ids[rng.integers(0, 80, size=1500)], rng.integers(0, V, size=500)].astype(np.uint32)
        ev = ev[rng.permutation(len(ev))]                                # seen / unseen contexts, tokens and bigrams
        pos = np.arange(1, len(ev))
        with np.errstate(divide="ignore"):
            ref = np.exp(kn.logprob(ev, pos)[0])
        got = np.array([tail_q(int(ev[p - 1]), int(ev[p]), *TAB[:5]) for p in pos])
        assert np.allclose(ref, got, rtol=1e-10, atol=0)
        # NOTE (found while writing this test): if no token has exactly one distinct left neighbour, the
        # Kneser-Ney discount estimate n1 / (n1 + 2 n2) is 0 at the unigram level and tokens that never occur get
        # probability exactly 0, in ngram.KneserNey and in both tail tables alike. Real data has such tokens.
        assert (got.min() == 0) == degenerate
    # rows sum to one over the whole vocabulary (seen context, unseen context)
    for c in (int(ids[0]), 5):
        tot = sum(tail_q(c, w, *TAB[:5]) for w in range(V))
        assert abs(tot - 1) < 1e-9
    # the top list is the true top of q(. | c)
    for c in [int(v) for v in ids[:5]] + [5]:
        q = np.array([tail_q(c, w, *TAB[:5]) for w in range(V)])
        assert np.allclose(q[TAB[5][c]], np.sort(q)[::-1][:9], rtol=0, atol=1e-15)


def test_batch_tail_n_equals_reference_batch_tail():
    rng = np.random.default_rng(5)
    V, K = 50, 8
    tok = np.minimum(_zipf(rng, V, 4000), 46).astype(np.uint16)
    TAB = bv.build_tail_table_sparse(tok, V, K)
    Q = _dense(TAB, V)
    m = K - 1
    x = rng.integers(0, V, size=(3, 20)).astype(np.int64); y = rng.integers(0, V, size=(3, 20)).astype(np.int64)
    cand = np.stack([[rng.permutation(V)[:m] for _ in range(20)] for _ in range(3)]).astype(np.int64)
    cand[0, :, :] = TAB[5][x[0], :m]                                     # worst case: the shortlist is the top of the count list
    lqy, mass, ttok, lqt = bv.batch_tail_n(x, y, cand, *TAB)
    r = batch_tail(x, y, cand, *TAB)
    assert np.array_equal(lqy, r[0]) and np.array_equal(mass, r[1]) and np.array_equal(lqt, r[3])
    for b in range(3):
        for t in range(20):
            q = Q[x[b, t]].copy()
            q[cand[b, t]] = -1
            assert q[ttok[b, t]] == q.max()


# ------------------------------------------------------------------------------------------------- model
def _pair(seed, order=4, V=40, d=64, L=2, T=32, m=6, gather=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = np.minimum(_zipf(rng, V, 6000), V - 3).astype(np.uint16)
    IDX = bv.build_index_n(train, V, order)
    TAB = bv.build_tail_table_sparse(train, V, m + 1)
    model = bv.TailHeadN(V, d, L, T, m, IDX, TAB, prior=True, gather=gather).eval()
    for n, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.4)
    return model, IDX, TAB, rng, train


def test_canddot_matches_gather_formula_and_its_gradients():
    torch.manual_seed(0)
    V, d, N, m = 500, 32, 64, 9
    emb = torch.randn(V, d, requires_grad=True); h = torch.randn(N, d, requires_grad=True)
    cand = torch.randint(0, V, (N, m)); cand[:, 3] = cand[:, 0]          # a repeated row index within a position
    w = torch.randn(N, m)
    z = bv.CandDot.apply(emb, h, cand)
    ref = (emb[cand] * h[:, None, :]).sum(-1)
    assert torch.allclose(z, ref, atol=1e-5)
    ge, gh = torch.autograd.grad((z * w).sum(), (emb, h))
    re, rh = torch.autograd.grad((ref * w).sum(), (emb, h))
    assert torch.allclose(ge, re, atol=1e-5) and torch.allclose(gh, rh, atol=1e-5)


def test_tailheadn_equals_reference_tailhead_for_order4():
    """same seed -> same initial parameters (state_dict compatible), same log-probabilities and greedy tokens."""
    rng = np.random.default_rng(6)
    V, d, L, T, m = 40, 64, 2, 32, 6
    train = np.minimum(_zipf(rng, V, 6000), V - 3).astype(np.uint16)
    IDX = bv.build_index_n(train, V, 4)
    TAB = bv.build_tail_table_sparse(train, V, m + 1)
    TABd = build_tail_table(train, V, "bigram", m + 1)
    x = torch.from_numpy(rng.integers(0, V, size=(3, T)).astype(np.int64)); y = torch.from_numpy(rng.integers(0, V, size=(3, T)).astype(np.int64))
    for gather in (True, False):
        torch.manual_seed(7); ref = TailHead(V, d, L, T, m, bv.as_ref_layout(IDX), TABd).eval()
        torch.manual_seed(7); mine = bv.TailHeadN(V, d, L, T, m, IDX, TAB, gather=gather).eval()
        sa, sb = ref.state_dict(), mine.state_dict()
        assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
        for scale in (0.02, 0.4):
            for p in list(ref.parameters()):
                torch.nn.init.normal_(p, std=scale)
            mine.load_state_dict(ref.state_dict())
            with torch.no_grad():
                a, b = ref.logp(x, y), mine.logp(x, y)
            assert torch.allclose(a["lp"], b["lp"], atol=2e-5) and torch.equal(a["cand"], b["cand"])
            assert torch.equal(a["exact_tok"], b["exact_tok"]) and torch.equal(a["head_tok"], b["head_tok"])
            # the training loss is log P(y) up to the parameter-free tail constant
            lp_head, in_sl = mine.loss_parts(x, y)
            assert torch.equal(in_sl, b["in_sl"])
            assert torch.allclose(torch.where(in_sl, lp_head, lp_head + b["tail_const"]), b["lp"], atol=2e-5)


def test_training_gradients_do_not_depend_on_the_tail_and_match_the_gather_formula():
    model, IDX, TAB, rng, _ = _pair(8, order=5)
    x = torch.from_numpy(rng.integers(0, model.V, size=(2, 20)).astype(np.int64)); y = torch.from_numpy(rng.integers(0, model.V, size=(2, 20)).astype(np.int64))
    grads = []
    for gather, full in ((False, False), (True, False), (False, True)):
        model.gather = gather
        model.zero_grad()
        loss = -(model.logp(x, y)["lp"].mean() if full else model.loss_parts(x, y)[0].mean())
        loss.backward()
        grads.append([p.grad.clone() for p in model.parameters()])
    for g in grads[1:]:
        for a, b in zip(grads[0], g):
            assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("order", [4, 5])
def test_model_is_a_proper_distribution_and_exact_token_is_the_argmax(order):
    model, IDX, TAB, rng, _ = _pair(2, order=order)
    x = torch.from_numpy(rng.integers(0, model.V, size=(2, 12)).astype(np.int64))
    for bias in (-3.0, 3.0):
        with torch.no_grad():
            model.esc.bias.fill_(bias)
        P = model.full_distribution(x).exp()                             # [2, 12, V]
        assert (P > 0).all()
        assert (P.sum(-1) - 1).abs().max() < 1e-6
        r = model.logp(x, torch.zeros_like(x))
        assert (r["exact_tok"] == P.argmax(-1)).all()


@pytest.mark.parametrize("order", [4, 5])
def test_causality(order):
    """changing tokens after position t must not change any output for positions <= t."""
    model, IDX, TAB, rng, _ = _pair(9, order=order)
    x = torch.from_numpy(rng.integers(0, model.V, size=(2, 24)).astype(np.int64)); y = torch.roll(x, -1, 1)
    t = 13
    x2 = x.clone(); x2[:, t + 1:] = torch.from_numpy(rng.integers(0, model.V, size=(2, 24 - t - 1)).astype(np.int64))
    y2 = torch.roll(x2, -1, 1); y2[:, :t] = y[:, :t]; y2[:, t] = y[:, t]
    with torch.no_grad():
        a, b = model.logp(x, y), model.logp(x2, y2)
        ha, hb = model.head(x)[0], model.head(x2)[0]
    assert not torch.equal(a["lp"][:, t + 1:], b["lp"][:, t + 1:])
    for k in ("lp", "cand", "lc", "lesc", "exact_tok", "head_tok", "tail_wins"):
        assert torch.equal(a[k][:, :t + 1], b[k][:, :t + 1]), k
    assert torch.equal(ha[:, :t + 1], hb[:, :t + 1])


@pytest.mark.parametrize("order", [4, 5])
def test_engine_matches_pytorch_exact_greedy(order):
    model, IDX, TAB, rng, train = _pair(3, order=order)
    V, T, m = model.V, 32, model.m
    n_tail = 0
    for trial in range(6):
        with torch.no_grad():
            model.esc.bias.fill_(12.0 if trial % 2 else -12.0)           # tail wins on many / none of the positions
        W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        out, ncmp, ntail = bv.generate_tail_n(prompt, T - 5, m, 0, *W, heads, ew, eb, a, off, *IDX, *TAB)
        n_tail += ntail
        ref = list(prompt); ref_tail = 0
        with torch.no_grad():
            for _ in range(T - 5):
                x = torch.tensor([ref]); r = model.logp(x, torch.zeros_like(x))
                ref.append(int(r["exact_tok"][0, -1])); ref_tail += int(r["tail_wins"][0, -1])
        assert list(out) == ref and ntail == ref_tail
        out2, _, nt2 = bv.generate_tail_n(prompt, T - 5, m, 2, *W, heads, ew, eb, a, off, *IDX, *TAB)   # head-only
        ref2 = list(prompt)
        with torch.no_grad():
            for _ in range(T - 5):
                x = torch.tensor([ref2]); ref2.append(int(model.logp(x, torch.zeros_like(x))["head_tok"][0, -1]))
        assert list(out2) == ref2 and nt2 == 0
        import tiny_infer_fast as tf                                     # the same loop on the faster core of w8
        out4, nc4, nt4 = bv.generate_tail_fast_n(prompt, T - 5, m, 0, *tf.prepare(W), heads, ew, eb, a, off, *IDX, *TAB)
        assert list(out4) == ref and nt4 == ntail and nc4 == ncmp
        if order == 4:                                                   # and the reference engine on the reference layout
            TABd = build_tail_table(train, V, "bigram", m + 1)
            out3, _, nt3 = tt.generate_tail(prompt, T - 5, m, 0, *W, heads, ew, eb, a, off, *bv.as_ref_layout(IDX), *TABd)
            assert list(out3) == ref and nt3 == ntail
    assert 0 < n_tail < 6 * (T - 5)                                      # both branches exercised


def test_index_and_tail_round_trip_through_files(tmp_path):
    rng = np.random.default_rng(10)
    V = 60
    train = np.minimum(_zipf(rng, V, 5000), 54).astype(np.uint16)
    IDX = bv.build_index_n(train, V, 5); TAB = bv.build_tail_table_sparse(train, V, 9)
    bv.save_index(str(tmp_path / "i"), IDX); bv.save_tail(str(tmp_path / "t"), TAB)
    for mm in (True, False):
        I2, T2 = bv.load_index(str(tmp_path / "i"), mm), bv.load_tail(str(tmp_path / "t"), mm)
        assert all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(IDX, I2))
        assert all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(TAB, T2))
        x = rng.integers(0, V, size=(2, 16)).astype(np.int64)
        assert all(np.array_equal(a, b) for a, b in zip(bv.batch_shortlists_n(x, 8, *IDX), bv.batch_shortlists_n(x, 8, *I2)))


def test_kneser_ney_table_round_trips_through_files(tmp_path):
    rng = np.random.default_rng(12)
    V = 500000
    ids = np.sort(rng.choice(np.arange(66000, V), size=40, replace=False))
    train = ids[np.minimum(_zipf(rng, 40, 5000), 36)].astype(np.uint32)
    test = ids[rng.integers(0, 40, size=600)].astype(np.uint32)
    for N in (2, 4):
        kn = KneserNey(train, N, V)
        bv.save_kn(str(tmp_path / f"kn{N}"), kn)
        pos = np.arange(N - 1, len(test))
        for mm in (True, False):
            k2 = bv.load_kn(str(tmp_path / f"kn{N}"), mm)
            for o in range(1, N + 1):
                a, ha = kn.logprob(test, pos, order=o); b, hb = k2.logprob(test, pos, order=o)
                assert np.array_equal(a, b) and np.array_equal(ha, hb)


# ------------------------------------------------------------------------------------------ phrase BPE
def test_phrase_bpe_is_a_lossless_coarsening_and_truncation_equals_training(tmp_path):
    import phrase_tok as pt
    rng = np.random.default_rng(11)
    V0, sep, end_ids = 30, 0, [1, 2]
    # stories of "sentences": runs of tokens 3..29 from a few fixed phrases, each ended by token 1 or 2
    phrases = [rng.integers(3, V0, size=rng.integers(2, 6)).tolist() for _ in range(25)]
    def story():
        out = []
        for _ in range(rng.integers(2, 7)):
            for _ in range(rng.integers(1, 4)):
                out += phrases[rng.integers(0, 25)]
            out.append(int(rng.integers(1, 3)))
        return out
    sts = [story() for _ in range(400)]
    strs = [pt.ids_to_str(s) for s in sts]
    assert all((pt.str_to_ids(a) == np.array(s)).all() for a, s in zip(strs, sts))
    big = pt.train(strs, V0, 120, end_ids)
    assert big.get_vocab_size() == 120
    big.save(str(tmp_path / "big.json"))
    small = pt.train(strs, V0, 70, end_ids)
    trunc = pt.truncate(str(tmp_path / "big.json"), 70, str(tmp_path / "trunc.json"))
    assert trunc.get_vocab() == small.get_vocab()
    stream = np.array([t for s in sts[:50] for t in s + [sep]] + sts[50][:7], dtype=np.uint16)   # ends inside a story
    stream = stream[3:]                                                   # and starts inside one
    for tk in (big, trunc):
        enc = pt.encode_stream(tk, stream, sep, np.uint32, batch=7)
        exp = pt.expansions(tk, V0)
        back = np.concatenate([exp[int(i)] for i in enc])
        assert np.array_equal(back, stream)                              # same base tokens, hence same bytes
        assert (enc == sep).sum() == (stream == sep).sum() and len(enc) < len(stream)
        for i in range(V0, tk.get_vocab_size()):                         # no merged token crosses a sentence end
            assert not any(int(v) in end_ids for v in exp[i][:-1]) and sep not in exp[i]
    a = pt.encode_stream(trunc, stream, sep, np.uint32); b = pt.encode_stream(small, stream, sep, np.uint32)
    assert np.array_equal(a, b)
    lens = pt.token_byte_lengths(big, np.arange(V0))                     # "byte length" i for base token i
    assert int(lens[pt.encode_stream(big, stream, sep, np.uint32)].sum()) == int(stream.sum())


# ------------------------------------------------------------------------- class-factored neural tail
def _class_model(seed, order=4, V=60, d=64, L=2, T=32, m=6, C=8):
    import class_tail as ct
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = np.minimum(_zipf(rng, V, 100 * V), V - 3).astype(np.uint16)
    IDX = bv.build_index_n(train, V, order)
    classes = ct.make_classes(np.bincount(train, minlength=V), C)
    model = ct.ClassTailHead(V, d, L, T, m, IDX, classes).eval()
    for n, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.4)
    return model, IDX, classes, rng


def test_frequency_classes_partition_the_vocabulary():
    import class_tail as ct
    rng = np.random.default_rng(0)
    for V, C in ((60, 8), (64, 8), (1000, 31), (7, 3)):
        cnt = rng.integers(0, 50, size=V)
        class_of, pos_of, members = ct.make_classes(cnt, C)
        assert members.shape[0] <= C and members.shape[0] * members.shape[1] >= V
        assert sorted(members[members >= 0].tolist()) == list(range(V))
        assert (members[class_of, pos_of] == np.arange(V)).all()
        flat = members[members >= 0]                                     # class order = decreasing count
        assert (np.diff(cnt[flat]) <= 0).all()


@pytest.mark.parametrize("V,C", [(60, 8), (64, 8)])
def test_class_tail_model_is_a_proper_distribution(V, C):
    model, IDX, classes, rng = _class_model(21, V=V, C=C)
    x = torch.from_numpy(rng.integers(0, V, size=(2, 12)).astype(np.int64))
    for bias in (-3.0, 3.0):
        with torch.no_grad():
            model.esc.bias.fill_(bias)
        lp = model.full_distribution(x)
        assert torch.isfinite(lp).all() and (lp.exp().sum(-1) - 1).abs().max() < 1e-6
        for w in (0, 5, V - 1):                                          # logp (no V-sized tensor) agrees with it
            with torch.no_grad():
                got = model.logp(x, torch.full_like(x, w))["lp"].double()
            assert torch.allclose(got, lp[..., w], atol=1e-4, rtol=1e-5)
        g = model.greedy(x)
        assert (g["exact_tok"] == lp.argmax(-1)).all()


def test_class_tail_causality_and_gradients_reach_every_part():
    model, IDX, classes, rng = _class_model(22, order=5)
    V = model.V
    x = torch.from_numpy(rng.integers(0, V, size=(2, 24)).astype(np.int64)); y = torch.roll(x, -1, 1)
    t = 13
    x2 = x.clone(); x2[:, t + 1:] = torch.from_numpy(rng.integers(0, V, size=(2, 24 - t - 1)).astype(np.int64))
    y2 = torch.roll(x2, -1, 1); y2[:, :t + 1] = y[:, :t + 1]
    with torch.no_grad():
        a, b = model.logp(x, y), model.logp(x2, y2)
        fa, fb = model.full_distribution(x), model.full_distribution(x2)
    assert not torch.equal(a["lp"][:, t + 1:], b["lp"][:, t + 1:])
    for k in ("lp", "cand", "lc", "lesc", "lp_cf"):
        assert torch.equal(a[k][:, :t + 1], b[k][:, :t + 1]), k
    assert torch.equal(fa[:, :t + 1], fb[:, :t + 1])
    model.zero_grad()
    (-model.logp(x, y)["lp"].mean()).backward()
    for n, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, n


@pytest.mark.parametrize("order", [4, 5])
def test_class_tail_engine_matches_brute_force_greedy(order):
    import class_tail as ct
    model, IDX, classes, rng = _class_model(23, order=order)
    V, T, m = model.V, 32, model.m
    tot = np.zeros(3, dtype=np.int64)
    for trial in range(8):
        with torch.no_grad():
            model.esc.bias.fill_([-12.0, 0.0, 4.0, 12.0][trial % 4])     # head always wins ... tail usually wins
        W, heads, ew, eb, a, off, cw, cb = ct.load_class_tail(model.state_dict())
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        out, stats = ct.generate_class_tail(prompt, T - 5, m, 0, *W, heads, ew, eb, a, off, *IDX, cw, cb, classes[0], classes[2])
        tot += stats
        ref = list(prompt); n_out = 0
        with torch.no_grad():
            for _ in range(T - 5):
                g = model.greedy(torch.tensor([ref]))
                ref.append(int(g["exact_tok"][0, -1])); n_out += int(g["tail_wins"][0, -1])
        assert list(out) == ref and stats[2] == n_out
        out2, st2 = ct.generate_class_tail(prompt, T - 5, m, 2, *W, heads, ew, eb, a, off, *IDX, cw, cb, classes[0], classes[2])
        ref2 = list(prompt)
        with torch.no_grad():
            for _ in range(T - 5):
                ref2.append(int(model.greedy(torch.tensor([ref2]))["head_tok"][0, -1]))
        assert list(out2) == ref2 and st2.sum() == 0
    n = 8 * (T - 5)
    assert 0 < tot[0] < n and 0 < tot[2] < n                             # both branches exercised
    assert tot[1] < tot[0] * model.members.shape[0]                      # the bound prunes: not every class is opened


def test_class_tail_engine_when_the_first_leader_loses_and_regains_the_lead():
    """Regression test for a bug found on the trained 8k model (0.35% of generated tokens): a list token of an
    opened class overtook the LOWER BOUND of the best head candidate, whose own class was then never opened although
    its exact probability was the larger one. Many near-balanced positions are needed to hit that case."""
    import class_tail as ct
    model, IDX, classes, rng = _class_model(31, V=200, m=16, C=16, T=48)     # the first version of the engine fails here
    V, T, m = model.V, 48, model.m
    with torch.no_grad():
        model.lm.emb.weight.mul_(0.2); model.cls.weight.mul_(1.5); model.a.fill_(0.1); model.off.mul_(0.2)
    regained = 0
    for trial in range(30):
        with torch.no_grad():
            model.esc.bias.fill_([1.0, 2.0, 3.0][trial % 3])
        W, heads, ew, eb, a, off, cw, cb = ct.load_class_tail(model.state_dict())
        prompt = rng.integers(0, V, size=4).astype(np.int64)
        out, stats = ct.generate_class_tail(prompt, T - 4, m, 0, *W, heads, ew, eb, a, off, *IDX, cw, cb, classes[0], classes[2])
        x = torch.from_numpy(out[None, :])
        lp = model.full_distribution(x)[0]
        am = lp.argmax(-1).numpy()
        assert (am[3:-1] == out[4:]).all()
        h, head, cand = model._head(x)
        bh = cand[0].gather(1, head[0, :, :m].argmax(-1, keepdim=True))[:, 0].numpy()        # best head candidate
        for t in range(3, T - 1):                                        # the case of the bug: the argmax is the best head
            if am[t] == bh[t]:                                           # candidate although another token beats its head-only bound
                p = lp[t].exp(); p[bh[t]] = 0
                regained += int(p.max() > head[0, t, :m].max().exp())
    assert regained > 0
