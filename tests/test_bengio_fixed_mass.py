"""implementations/bengio_fixed_mass.py: count quantities against brute force, every (mass, tail) form is a proper
distribution over the vocabulary, the forms that already exist in escape_tail_lm.TailHead are reproduced, causality.

Run: .venv/bin/python -m pytest tests/test_bengio_fixed_mass.py -q
"""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from bengio_fixed_mass import (index_from_kn, kn_cond_prob, list_mass_and_true, window_contexts, head_outputs,  # noqa: E402
                               score_forms)
from escape_lm import build_index  # noqa: E402
from escape_tail_lm import TailHead, build_tail_table  # noqa: E402
from ngram import KneserNey  # noqa: E402

V, M, T = 40, 6, 12


def _corpus(seed=0, n=6000):
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, V + 1) ** 1.1
    tok = rng.choice(V, size=n, p=p / p.sum())
    tok = np.minimum(tok, V - 4)                      # tokens V-3.. never occur in the index data
    for i in range(3, n):                             # some structure so that 4-gram contexts repeat
        if rng.random() < 0.5:
            tok[i] = (tok[i - 1] * 7 + tok[i - 2] * 3 + tok[i - 3]) % (V - 4)
    return tok.astype(np.uint16)


@pytest.fixture(scope="module")
def setup():
    tok = _corpus()
    kn = KneserNey(tok, 4, V, keep_successors=True)
    IDX = index_from_kn(kn, V)
    TAB = build_tail_table(tok, V, "bigram", M + 1)
    return tok, kn, IDX, TAB


def _model(IDX, TAB, fixed, seed=0):
    torch.manual_seed(seed)
    mdl = TailHead(V, 16, 1, T, M, IDX, TAB, 0, True, fixed)
    with torch.no_grad():                             # non-trivial escape and prior parameters
        mdl.esc.weight.normal_(0, 0.5); mdl.esc.bias.fill_(0.3); mdl.a.fill_(0.7); mdl.off.copy_(torch.tensor([0.1, -0.2, 0.3, 0.05]))
        mdl.lm.emb.weight.normal_(0, 0.5)
    return mdl.eval()


def test_index_from_kn_equals_build_index(setup):
    tok, kn, IDX, _ = setup
    ref = build_index(tok, V)
    assert len(ref) == len(IDX)
    for a, b in zip(ref, IDX):
        assert a.dtype == b.dtype and np.array_equal(a, b)


def test_kn_cond_prob_matches_logprob_on_a_stream_and_sums_to_one(setup):
    tok, kn, _, _ = setup
    rng = np.random.default_rng(1)
    ev = rng.integers(0, V, 500)                      # includes unseen tokens and contexts
    pos = np.arange(3, len(ev))
    ref = np.exp(kn.logprob(ev, pos)[0])
    ctx = np.stack([ev[pos - 3], ev[pos - 2], ev[pos - 1]], 1)
    got = kn_cond_prob(kn, ctx, np.full(len(pos), 3), ev[pos])
    assert np.abs(got - ref).max() < 1e-14
    # shorter contexts = the model's lower-order level
    for k in (0, 1, 2):
        ref_k = np.exp(kn.logprob(ev, pos, order=k + 1)[0])
        assert np.abs(kn_cond_prob(kn, ctx, np.full(len(pos), k), ev[pos]) - ref_k).max() < 1e-14
    # a distribution over the vocabulary for every context length
    for k in (0, 1, 2, 3):
        c = np.repeat(ctx[:25], V, axis=0); w = np.tile(np.arange(V), 25)
        p = kn_cond_prob(kn, c, np.full(len(w), k), w).reshape(25, V)
        assert (p > 0).all() and np.abs(p.sum(1) - 1).max() < 1e-12


def test_list_mass_and_true_against_brute_force(setup):
    tok, kn, _, _ = setup
    rng = np.random.default_rng(2)
    N = 300
    ctx = rng.integers(0, V, (N, 3)); clen = rng.integers(0, 4, N)
    cand = np.stack([rng.permutation(V)[:M] for _ in range(N)]); y = rng.integers(0, V, N)
    Mass, py = list_mass_and_true(kn, ctx, clen, cand, y, chunk=37)
    for i in range(N):
        pv = kn_cond_prob(kn, np.repeat(ctx[i:i + 1], V, 0), np.full(V, clen[i]), np.arange(V))
        assert abs(Mass[i] - pv[cand[i]].sum()) < 1e-13 and abs(py[i] - pv[y[i]]) < 1e-14
    assert (Mass > 0).all() and (Mass < 1).all()


def test_window_contexts():
    x = np.arange(1, 11).reshape(2, 5)
    ctx, clen = window_contexts(x)
    assert clen.tolist() == [[1, 2, 3, 3, 3]] * 2
    assert ctx[0].tolist() == [[0, 0, 1], [0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]]
    assert ctx[1, 4].tolist() == [8, 9, 10]


def _all_forms(mdl_fixed, mdl_esc, kn, x):
    """log P(w | context) for every w, every position, every form: dict name -> [B, T, V]."""
    B, T_ = x.shape
    ctx, clen = window_contexts(x.numpy())
    out = {}
    for w in range(V):
        y = torch.full_like(x, w)
        of, oe = head_outputs(mdl_fixed, x, y), head_outputs(mdl_esc, x, y)
        Mass, py = list_mass_and_true(kn, ctx.reshape(-1, 3), clen.reshape(-1), of["cand"].reshape(-1, M), y.numpy().reshape(-1))
        F = score_forms(of["in_list"], of["r_in"], oe["lc_in"], oe["lesc"], of["lq2y"], of["mass2"],
                        Mass.reshape(B, T_), py.reshape(B, T_))
        for k, v in F.items():
            out.setdefault(k, np.empty((B, T_, V)))[..., w] = v
    return out


def test_every_form_is_a_distribution_over_the_vocabulary(setup):
    tok, kn, IDX, TAB = setup
    mf, me = _model(IDX, TAB, True, 0), _model(IDX, TAB, False, 1)
    rng = np.random.default_rng(3)
    x = torch.from_numpy(np.stack([tok[100:100 + T].astype(np.int64), rng.integers(0, V, T)]))   # in-domain and random contexts
    forms = _all_forms(mf, me, kn, x)
    assert set(forms) == {"fixed_mass_bigram__tail_bigram", "fixed_mass_order4__tail_bigram", "fixed_mass_order4__tail_order4",
                          "learned_escape__tail_bigram", "learned_escape__tail_order4"}
    for name, lp in forms.items():
        assert np.isfinite(lp).all(), name
        assert np.abs(np.exp(lp).sum(-1) - 1).max() < 1e-9, name


def test_existing_forms_reproduce_tailhead(setup):
    """the two forms that escape_tail_lm.TailHead implements itself must come out equal (float32 vs float64 softmax)."""
    tok, kn, IDX, TAB = setup
    rng = np.random.default_rng(4)
    x = torch.from_numpy(np.stack([tok[s:s + T].astype(np.int64) for s in (10, 500, 2000)]))
    y = torch.from_numpy(np.stack([tok[s + 1:s + T + 1].astype(np.int64) for s in (10, 500, 2000)]))
    y[2] = torch.from_numpy(rng.integers(0, V, T))                     # some targets outside the list
    ctx, clen = window_contexts(x.numpy())
    for fixed, name in ((True, "fixed_mass_bigram__tail_bigram"), (False, "learned_escape__tail_bigram")):
        mdl = _model(IDX, TAB, fixed, 5)
        o = head_outputs(mdl, x, y)
        Mass, py = list_mass_and_true(kn, ctx.reshape(-1, 3), clen.reshape(-1), o["cand"].reshape(-1, M), y.numpy().reshape(-1))
        F = score_forms(o["in_list"], o["r_in"], o["lc_in"], o["lesc"], o["lq2y"], o["mass2"], Mass.reshape(x.shape), py.reshape(x.shape))
        with torch.no_grad():
            lr = mdl.logp(x, y)
        ref = lr["lp"].double().numpy()
        assert np.abs(F[name] - ref).max() < 2e-5
        assert (o["in_list"] == lr["in_sl"].numpy()).all() and (~o["in_list"]).any() and o["in_list"].any()


def test_causality(setup):
    """changing tokens after position t changes nothing at positions <= t (network outputs and count quantities)."""
    tok, kn, IDX, TAB = setup
    mf = _model(IDX, TAB, True, 0)
    x = torch.from_numpy(tok[300:300 + T].astype(np.int64)[None]); y = torch.from_numpy(tok[301:301 + T].astype(np.int64)[None])
    cut = 7
    x2 = x.clone(); x2[0, cut + 1:] = (x2[0, cut + 1:] + 5) % V

    def run(xx):
        o = head_outputs(mf, xx, y)
        ctx, clen = window_contexts(xx.numpy())
        Mass, py = list_mass_and_true(kn, ctx.reshape(-1, 3), clen.reshape(-1), o["cand"].reshape(-1, M), y.numpy().reshape(-1))
        return o, Mass.reshape(xx.shape), py.reshape(xx.shape)
    (o1, m1, p1), (o2, m2, p2) = run(x), run(x2)
    for k in ("cand", "in_list", "r_in", "lc_in", "lesc", "lq2y", "mass2"):
        assert np.allclose(o1[k][:, :cut + 1], o2[k][:, :cut + 1], atol=1e-6), k
    assert np.array_equal(m1[:, :cut + 1], m2[:, :cut + 1]) and np.array_equal(p1[:, :cut + 1], p2[:, :cut + 1])
    assert not np.array_equal(m1[:, cut + 1:], m2[:, cut + 1:])        # and later positions do change
