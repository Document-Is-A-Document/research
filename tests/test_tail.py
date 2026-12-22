"""Count-tail two-level model (EXP-04j): tail table == Kneser-Ney order 2, proper distribution, engine == PyTorch."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_tail as tt  # noqa: E402
from escape_tail_lm import TailHead, build_index, build_tail_table, batch_tail, tail_q  # noqa: E402
from ngram import KneserNey  # noqa: E402


def _dense(TAB, V):
    return np.array([[tail_q(c, w, *TAB[:5]) for w in range(V)] for c in range(V)])


def _zipf_tokens(rng, V, n):
    p = 1.0 / np.arange(1, V + 1) ** 1.2
    return rng.choice(V, size=n, p=p / p.sum()).astype(np.uint16)


def test_bigram_table_equals_kneser_ney_order2():
    rng = np.random.default_rng(0)
    V = 60                                                    # tokens 55..59 never occur; some contexts unseen
    tok = np.minimum(_zipf_tokens(rng, V, 5000), 54).astype(np.uint16)
    kn = KneserNey(tok, 2, V)
    TAB = build_tail_table(tok, V, "bigram", 9)
    ev = rng.integers(0, V, size=3000).astype(np.uint16)      # random positions, incl. unseen bigrams / contexts / tokens
    pos = np.arange(1, len(ev))
    ref, _ = kn.logprob(ev, pos)
    got = np.log(np.array([tail_q(int(ev[p - 1]), int(ev[p]), *TAB[:5]) for p in pos]))
    assert np.abs(ref - got).max() < 1e-10
    # the numba batch function gives the same numbers
    x = ev[:-1].astype(np.int64).reshape(1, -1); y = ev[1:].astype(np.int64).reshape(1, -1)
    cand = rng.integers(0, V, size=(1, x.shape[1], 1)).astype(np.int64)
    lqy = batch_tail(x, y, cand, *TAB)[0]
    assert np.abs(lqy[0] - ref).max() < 1e-10


@pytest.mark.parametrize("kind", ["unigram", "bigram"])
def test_tail_table_is_a_distribution_and_top_list_is_sorted(kind):
    rng = np.random.default_rng(1)
    V, K = 50, 8
    tok = np.minimum(_zipf_tokens(rng, V, 4000), 46).astype(np.uint16)
    TAB = build_tail_table(tok, V, kind, K)
    Q = _dense(TAB, V)
    assert (Q > 0).all() and np.abs(Q.sum(1) - 1).max() < 1e-12
    for c in range(V):
        assert np.allclose(Q[c, TAB[5][c]], np.sort(Q[c])[::-1][:K], rtol=0, atol=1e-15)
    # batch_tail: mass and best tail token against brute force
    m = K - 1
    x = rng.integers(0, V, size=(3, 20)).astype(np.int64); y = rng.integers(0, V, size=(3, 20)).astype(np.int64)
    cand = np.stack([[rng.permutation(V)[:m] for _ in range(20)] for _ in range(3)]).astype(np.int64)
    cand[0, :, :] = TAB[5][x[0], :m]                           # worst case: the shortlist is the top of the count list
    lqy, mass, ttok, lqt = batch_tail(x, y, cand, *TAB)
    for b in range(3):
        for t in range(20):
            q = Q[x[b, t]].copy()
            assert abs(mass[b, t] - q[cand[b, t]].sum()) < 1e-12 and abs(lqy[b, t] - np.log(q[y[b, t]])) < 1e-12
            q[cand[b, t]] = -1
            assert q[ttok[b, t]] == q.max() and abs(lqt[b, t] - np.log(q.max())) < 1e-12


def _random_model(seed, kind, fixed, V=40, d=64, L=2, T=32, m=6):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = np.minimum(_zipf_tokens(rng, V, 6000), V - 3).astype(np.uint16)
    IDX = build_index(train, V)
    TAB = build_tail_table(train, V, kind, m + 1)
    model = TailHead(V, d, L, T, m, IDX, TAB, mem_in=8, prior=True, fixed_mass=fixed).eval()
    for n, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.4)
    return model, IDX, TAB, rng


@pytest.mark.parametrize("kind,fixed", [("unigram", False), ("bigram", False), ("unigram", True), ("bigram", True)])
def test_model_is_a_proper_distribution(kind, fixed):
    model, IDX, TAB, rng = _random_model(2, kind, fixed)
    x = torch.from_numpy(rng.integers(0, model.V, size=(2, 12)).astype(np.int64))
    for bias in (-3.0, 3.0):
        with torch.no_grad():
            model.esc.bias.fill_(bias)
        P = model.full_distribution(x).exp()                  # [2, 12, V]
        assert (P > 0).all()
        assert (P.sum(-1) - 1).abs().max() < 1e-6
        # the exact greedy token reported by logp is the argmax of the full distribution
        r = model.logp(x, torch.zeros_like(x))
        assert (r["exact_tok"] == P.argmax(-1)).all()


@pytest.mark.parametrize("kind,fixed", [("unigram", False), ("bigram", False), ("unigram", True), ("bigram", True)])
def test_tail_engine_matches_pytorch_exact_greedy(kind, fixed):
    model, IDX, TAB, rng = _random_model(3, kind, fixed)
    V, T, m = model.V, 32, model.m
    n_tail = 0
    for trial in range(6):
        with torch.no_grad():
            model.esc.bias.fill_(12.0 if trial % 2 else -12.0)   # tail wins on many / none of the positions (learned escape)
            if fixed:
                model.a.fill_(0.3 if trial % 2 else 3.0)
        W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        out, ncmp, ntail = tt.generate_tail(prompt, T - 5, m, 1 if fixed else 0, *W, heads, ew, eb, a, off, *IDX, *TAB)
        n_tail += ntail
        ref = list(prompt); ref_tail = 0
        with torch.no_grad():
            for _ in range(T - 5):
                x = torch.tensor([ref]); r = model.logp(x, torch.zeros_like(x))
                ref.append(int(r["exact_tok"][0, -1])); ref_tail += int(r["tail_wins"][0, -1])
        assert list(out) == ref and ntail == ref_tail
        if not fixed:                                          # head-only mode = PyTorch head token along its own path
            out2, _, nt2 = tt.generate_tail(prompt, T - 5, m, 2, *W, heads, ew, eb, a, off, *IDX, *TAB)
            ref2 = list(prompt)
            with torch.no_grad():
                for _ in range(T - 5):
                    x = torch.tensor([ref2]); ref2.append(int(model.logp(x, torch.zeros_like(x))["head_tok"][0, -1]))
            assert list(out2) == ref2 and nt2 == 0
    assert 0 < n_tail < 6 * (T - 5)                            # both branches exercised


# ---- worker p8 (EXP-08): the faster count-tail decoder -----------------------------------------------------
@pytest.mark.parametrize("kind,fixed", [("unigram", False), ("bigram", False), ("unigram", True), ("bigram", True)])
def test_fast_tail_engine_matches_pytorch_exact_greedy_and_reference_engine(kind, fixed):
    import tiny_infer_fast as tf
    model, IDX, TAB, rng = _random_model(4, kind, fixed)
    V, T, m = model.V, 32, model.m
    E = tf.prepare_index_escape(*IDX)
    n_tail = 0
    for trial in range(6):
        with torch.no_grad():
            model.esc.bias.fill_(12.0 if trial % 2 else -12.0)
            if fixed:
                model.a.fill_(0.3 if trial % 2 else 3.0)
        W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
        FW = tf.prepare(W, packed=bool(trial % 3))
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        mode = 1 if fixed else 0
        out, ncmp, ntail = tt.generate_tail_fast(prompt, T - 5, m, mode, *FW, heads, ew, eb, a, off, *E, *TAB)
        n_tail += ntail
        ref = list(prompt); ref_tail = 0
        with torch.no_grad():
            for _ in range(T - 5):
                x = torch.tensor([ref]); r = model.logp(x, torch.zeros_like(x))
                ref.append(int(r["exact_tok"][0, -1])); ref_tail += int(r["tail_wins"][0, -1])
        assert list(out) == ref and ntail == ref_tail                      # PyTorch exact greedy
        o_ref, c_ref, t_ref = tt.generate_tail(prompt, T - 5, m, mode, *W, heads, ew, eb, a, off, *IDX, *TAB)
        assert (out == o_ref).all() and ncmp == c_ref and ntail == t_ref   # reference engine, incl. the counters
        if not fixed:
            out2, _, nt2 = tt.generate_tail_fast(prompt, T - 5, m, 2, *FW, heads, ew, eb, a, off, *E, *TAB)
            ref2 = list(prompt)
            with torch.no_grad():
                for _ in range(T - 5):
                    x = torch.tensor([ref2]); ref2.append(int(model.logp(x, torch.zeros_like(x))["head_tok"][0, -1]))
            assert list(out2) == ref2 and nt2 == 0
    assert 0 < n_tail < 6 * (T - 5)


def test_fast_tail_engine_real_sized_vocabulary_bigram():
    """vocabulary 8,192, m = 64, d = 128, one layer: fast decoder == PyTorch exact greedy, tail tokens emitted."""
    import tiny_infer_fast as tf
    torch.manual_seed(5)
    rng = np.random.default_rng(5)
    V, d, L, T, m = 8192, 128, 1, 64, 64
    train = _zipf_tokens(rng, V, 300000)
    IDX = build_index(train, V)
    TAB = build_tail_table(train, V, "bigram", m + 1)
    model = TailHead(V, d, L, T, m, IDX, TAB, mem_in=0, prior=True).eval()
    for n, p in model.named_parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.08)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W); E = tf.prepare_index_escape(*IDX)
    n_tail = 0
    for trial in range(3):
        with torch.no_grad():
            model.esc.bias.fill_((0.0, 6.0, 12.0)[trial])
        eb = np.float32(model.esc.bias.item())
        prompt = train[1000 * trial:1000 * trial + 8].astype(np.int64)
        out, ncmp, ntail = tt.generate_tail_fast(prompt, T - 8, m, 0, *FW, heads, ew, eb, a, off, *E, *TAB)
        x = torch.from_numpy(out[None, :-1])
        with torch.no_grad():
            r = model.logp(x, torch.zeros_like(x))
        assert (r["exact_tok"][0, 7:].numpy() == out[8:]).all()
        assert int(r["tail_wins"][0, 7:].sum()) == ntail
        n_tail += ntail
    assert n_tail > 0
