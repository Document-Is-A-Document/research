"""Two-exit (gated) short-list model (implementations/gated_lm.py) and its compiled engine
(implementations/tiny_infer_gated.py), worker q1:
  * the fast loss is escape_lm.Head.logp (values and gradients); plain mode has the same initialisation
  * every exit, and the gated mixture, is a proper distribution over the vocabulary
  * causality: changing tokens after position t changes no output (distributions, gate decisions) at positions <= t
  * the compiled decoding path reproduces the PyTorch model's exact greedy tokens and gate decisions
"""
import math
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tiny_infer_gated as tg  # noqa: E402
import gated_tools as gt  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402
from gated_lm import GatedHead, cand_logits  # noqa: E402

V, T, M = 300, 40, 12
# kv, L, exit_layer, cctx, summ, cema (two digits: trigger tables in the core's input, in the cheap exit)
CONFIGS = [("std", 1, 0, 0, 0, 0), ("std", 2, 1, 0, 0, 0), ("static", 1, 0, 1, 0, 0), ("static", 2, 0, 2, 0, 0), ("mix", 2, 0, 0, 0, 0),
           ("std", 0, 0, 0, 0, 0), ("std", 1, 0, 0, 1, 0), ("static", 2, 0, 1, 1, 0), ("static", 1, 0, 0, 0, 3), ("std", 1, 0, 0, 1, 2),
           ("std", 1, 0, 0, 0, 20), ("static", 2, 0, 0, 1, 32), ("std", 2, 1, 0, 0, 11), ("static", 1, 0, 10, 0, 2), ("std", 1, 0, 11, 1, 0)]
_IDX = {}


def _index():
    if "i" not in _IDX:
        rng = np.random.default_rng(7)
        train = np.minimum((rng.pareto(1.1, size=60000)).astype(np.int64), V - 1).astype(np.uint16)
        _IDX["i"] = (train, build_index(train, V))
    return _IDX["i"]


def _pm(m, g):
    """the gate pattern, for the models whose exits depend on it."""
    return g if (m.kv == "mix" or m.summ) else None


def _model(kv, L, e, cctx, summ=0, cema=0, d=64, seed=0, std=0.3, esc=None):
    train, IDX = _index()
    torch.manual_seed(seed)
    fema, cema = cema // 10, cema % 10                 # cema = 10 * (trigger tables in the core's input) + (in the cheap exit)
    cmlp, cctx = 24 * (cctx // 10), cctx % 10          # cctx = 10 * (cheap exit has an MLP) + (previous-token tables)
    m = GatedHead(V, d, L, T, M, IDX, True, exits=2, exit_layer=e, kv=kv, cctx=cctx, summ=summ, cema=cema, fema=fema, cmlp=cmlp).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=std)
    if esc is not None:
        with torch.no_grad():
            m.esc.bias.fill_(esc[1]); m.c_esc.bias.fill_(esc[0])
    return m


def _xy(B, seed=0, off=1000):
    train, _ = _index()
    x = torch.from_numpy(train[off + seed * 97:off + seed * 97 + B * T].astype(np.int64)).view(B, T)
    y = torch.from_numpy(train[off + seed * 97 + 1:off + seed * 97 + B * T + 1].astype(np.int64)).view(B, T)
    return x, y


def test_cand_logits_kernel_values_and_gradients():
    torch.manual_seed(0)
    E = torch.randn(50, 16, requires_grad=True); h = torch.randn(37, 2, 16, requires_grad=True)
    cand = torch.randint(0, 50, (37, 7))
    w = torch.randn(37, 2, 7)
    out = cand_logits(E, h, cand)
    ref = (h @ E.t()).gather(2, cand[:, None, :].expand(-1, 2, -1))
    assert torch.allclose(out, ref, atol=1e-5)
    gE, gh = torch.autograd.grad((out * w).sum(), (E, h))
    rE, rh = torch.autograd.grad((ref * w).sum(), (E, h))
    assert torch.allclose(gE, rE, atol=1e-5) and torch.allclose(gh, rh, atol=1e-5)


@pytest.mark.parametrize("L", [0, 1, 2])
def test_plain_mode_is_escape_head(L):
    """exits=1: same parameters and initialisation as escape_lm.Head for the same seed, same log-probabilities,
    same gradients, same diagnostics (so 06d's runs and the engines carry over)."""
    train, IDX = _index()
    torch.manual_seed(5); ref = Head(V, 64, L, T, M, IDX, 0, True)
    torch.manual_seed(5); g1 = GatedHead(V, 64, L, T, M, IDX, True, exits=1)
    s1, s2 = ref.state_dict(), g1.state_dict()
    assert list(s1.keys()) == list(s2.keys()) and all(torch.equal(s1[k], s2[k]) for k in s1)
    for p in ref.parameters():
        torch.nn.init.normal_(p, std=0.3)
    x, y = _xy(4)
    for bias in (-9.0, 9.0, 1.0):                      # escape fires nowhere / everywhere / sometimes
        with torch.no_grad():
            ref.esc.bias.fill_(bias)
        g1.load_state_dict(ref.state_dict())
        ref.zero_grad(); g1.zero_grad()
        lp_ref, in_sl, pesc, ht, et, need = ref.logp(x, y)
        lp = g1(x, y)[..., 0]
        assert torch.allclose(lp, lp_ref, atol=2e-5, rtol=1e-5)
        (-lp_ref.mean()).backward(); (-lp.mean()).backward()
        for (n, p), (_, q) in zip(ref.named_parameters(), g1.named_parameters()):
            if p.grad is not None:
                assert torch.allclose(p.grad, q.grad, atol=1e-6 + 1e-4 * float(p.grad.abs().max())), n
        with torch.no_grad():
            lp2, D = g1(x, y, diag=True)
        assert torch.allclose(lp2[..., 0], lp_ref, atol=2e-5, rtol=1e-5)
        assert (D["head_tok"][..., 0] == ht).all() and (D["exact_tok"][..., 0] == et).all()
        assert (D["need_tail"][..., 0] == need).all() and (D["in_sl"] == in_sl).all()
        assert torch.allclose(D["lpesc"][..., 0].exp(), pesc, atol=1e-5)


def _gate_and_mask(m, x):
    """threshold gate on the cheap head's top probability, threshold at the median so that both exits are used."""
    _, sc = gt.Gate("top", 0.0).pattern(m, x, None, True)
    gate = gt.Gate("top", -float(np.median(sc)))
    return gate, gate.pattern(m, x)


@pytest.mark.parametrize("kv,L,e,cctx,summ,cema", CONFIGS)
def test_exits_and_gated_mixture_are_distributions(kv, L, e, cctx, summ, cema):
    m = _model(kv, L, e, cctx, summ, cema, esc=(3.0, 3.0))
    x, y = _xy(3)
    gate, g = _gate_and_mask(m, x)
    assert 0 < int(g.sum()) < g.numel()                                  # both exits used
    fd = m.full_distribution(x, _pm(m, g))              # [B,T,2,V] log-probabilities
    s = fd.exp().sum(-1)
    assert torch.allclose(s, torch.ones_like(s), atol=2e-5)              # each exit sums to 1 over the vocabulary
    mix = torch.where(g[..., None], fd[:, :, 1], fd[:, :, 0])            # P(w) = P_exit(g)(w), g from the context only
    assert torch.allclose(mix.exp().sum(-1), torch.ones(x.shape), atol=2e-5)
    # the fast loss and the diagnostics path give the log-probability of that distribution
    lp = m(x, y, _pm(m, g))
    ref = fd.gather(3, y[..., None, None].expand(-1, -1, 2, 1))[..., 0]
    assert torch.allclose(lp, ref, atol=2e-5, rtol=1e-5)
    with torch.no_grad():
        lpd, D = m(x, y, _pm(m, g), diag=True)
    assert torch.allclose(lpd, ref, atol=2e-5, rtol=1e-5)
    assert (D["exact_tok"] == fd.argmax(-1)).float().mean() > 0.999      # exact greedy = argmax of the distribution


@pytest.mark.parametrize("kv,L,e,cctx,summ,cema", CONFIGS)
def test_causality(kv, L, e, cctx, summ, cema):
    """tokens after position t change nothing at positions <= t: distributions of both exits, gate scores and
    decisions (and with kv="mix" the full exit under the gate's own pattern)."""
    m = _model(kv, L, e, cctx, summ, cema, esc=(1.0, 1.0))
    x, _ = _xy(2)
    rng = np.random.default_rng(3)
    for t in (0, 5, 17, T - 2):
        x2 = x.clone()
        x2[:, t + 1:] = torch.from_numpy(rng.integers(0, V, size=(2, T - t - 1)))
        gate, _ = _gate_and_mask(m, x)
        g1, sc1 = gate.pattern(m, x, None, True)
        g2, sc2 = gate.pattern(m, x2, None, True)
        assert np.allclose(sc1[:, :t + 1], sc2[:, :t + 1], atol=1e-5)
        assert (g1[:, :t + 1] == g2[:, :t + 1]).all()
        f1 = m.full_distribution(x, _pm(m, g1))
        f2 = m.full_distribution(x2, _pm(m, g2))
        assert torch.allclose(f1[:, :t + 1], f2[:, :t + 1], atol=1e-4)
        assert not torch.allclose(f1[:, t + 1:], f2[:, t + 1:], atol=1e-4)


def test_mix_full_exit_depends_only_on_earlier_gates():
    """kv="mix": the full exit at position t reads its own standard key/value, so it does not depend on the gate at
    t or later; it does depend on the gates of earlier positions."""
    m = _model("mix", 2, 0, 0, 0, 0)
    x, _ = _xy(2)
    g = torch.rand(x.shape) < 0.5
    f = m.full_distribution(x, g)[:, :, 1]
    for t in (3, 20):
        g2 = g.clone(); g2[:, t:] = ~g2[:, t:]
        f2 = m.full_distribution(x, g2)[:, :, 1]
        assert torch.allclose(f[:, :t + 1], f2[:, :t + 1], atol=1e-4)
        assert not torch.allclose(f[:, t + 1:], f2[:, t + 1:], atol=1e-4)
    # all positions full with mixed keys/values == every position standard in layer 2
    allf = m.full_distribution(x, torch.ones(x.shape, dtype=torch.bool))[:, :, 1]
    assert torch.isfinite(allf).all()


# ------------------------------------------------------------------------------------------------ engine
ENGINE_CONFIGS = [c + (64,) for c in CONFIGS if c[1] > 0] + [("static", 2, 0, 0, 0, 0, 64), ("std", 1, 0, 2, 0, 0, 64), ("std", 0, 0, 0, 0, 3, 64),
                                                             ("std", 1, 0, 0, 0, 0, 128), ("static", 2, 0, 1, 1, 2, 128), ("mix", 2, 0, 0, 0, 0, 128)]


@pytest.mark.parametrize("kv,L,e,cctx,summ,cema,d", ENGINE_CONFIGS)
def test_engine_matches_pytorch(kv, L, e, cctx, summ, cema, d):
    """teacher-forced predictions, gate decisions and free-running exact greedy tokens of the compiled engine equal
    the PyTorch model's, for threshold gates at two operating points, with and without the int8 screen."""
    train, IDX = _index()
    E = tf.prepare_index_escape(*IDX)
    P, NEW = 6, T - 6
    n_cmp = 0
    n_tail = 0
    n_gates = np.zeros(2, dtype=np.int64)
    for trial, esc in enumerate([(-9.0, -9.0), (9.0, 9.0), (1.5, 1.5)]):   # tail never / always / sometimes needed
        m = _model(kv, L, e, cctx, summ, cema, d=d, seed=10 * trial + L, esc=esc)
        G = tg.prepare_gated(m)
        cf = tg.cfg(m)
        seq = train[3000 + 211 * trial:3000 + 211 * trial + T + 1].astype(np.int64)
        sc0 = gt.reference_teacher(m, seq, gt.Gate("top", 0.0))[2]       # scores (-log p1) with every position full
        for SC in ((tf.NO_SCREEN,) if trial == 0 else (tf.NO_SCREEN, tf.prepare_screen(G[0]))):
            for thr in (-float(np.quantile(sc0, 0.35)), -float(np.quantile(sc0, 0.75))):   # ~65% / ~25% of positions full
                gate = gt.Gate("top", thr)
                gm, gthr, GN = gate.engine_args(V)
                # teacher-forced on corpus text
                pred, gref, sc = gt.reference_teacher(m, seq, gate)
                out, n_full, tails, stats, gates = tg.generate_gated(seq, 0, M, 0, gm, gthr, True, *cf, *G, *GN, *E, *SC)
                safe = np.abs(sc + thr) > 1e-4                           # positions whose gate is not a numerical tie
                assert safe.mean() > 0.9
                if (kv == "mix" or summ) and not safe.all():
                    continue                                             # a flipped gate would change later positions
                assert (gates[:-1][safe] == gref[safe]).all()
                assert (out[1:][safe] == pred[safe]).all()
                n_tail += tails
                # free-running
                prompt = train[500 * trial + 40:500 * trial + 40 + P].astype(np.int64)
                ref, gr, margin = gt.reference_generate(m, prompt, NEW, gate)
                if margin < 1e-4:
                    continue
                out, n_full, tails, stats, gates = tg.generate_gated(prompt, NEW, M, 0, gm, gthr, False, *cf, *G, *GN, *E, *SC)
                assert list(out) == list(ref)
                assert list(gates[P - 1:-1]) == list(gr) and n_full == int(gr.sum())
                n_cmp += 1
                n_gates += np.bincount(gr, minlength=2)
                if SC is tf.NO_SCREEN and trial == 2:                    # head-only decoding (tail never evaluated)
                    ref2, _, margin = gt.reference_generate(m, prompt, NEW, gate, tail=False)
                    out2 = tg.generate_gated(prompt, NEW, M, 2, gm, gthr, False, *cf, *G, *GN, *E, *SC)[0]
                    if margin >= 1e-4:
                        assert list(out2) == list(ref2)
    assert n_cmp >= 6 and n_tail > 0
    assert n_gates.min() > 10                                           # both exits were decoded from


@pytest.mark.parametrize("L", [1, 2])
def test_engine_always_full_equals_plain_engine(L):
    """with the gate forced to 'always' the gated engine decodes the full exit alone: same tokens as
    tiny_infer_fast.generate_escape_fast on the plain model with the same weights."""
    train, IDX = _index()
    E = tf.prepare_index_escape(*IDX)
    for trial, esc in enumerate([-9.0, 9.0, 1.5]):
        m = _model("std", L, L - 1, 0, 0, 0, d=64, seed=trial, esc=(0.0, esc))
        plain = {k: v for k, v in m.state_dict().items() if not k.startswith("c_")}
        W, heads, ew, eb, a, off = ti.load_escape(plain)
        FW = tf.prepare(W)
        prompt = train[700 * trial:700 * trial + 6].astype(np.int64)
        ref, tails_ref, _ = tf.generate_escape_fast(prompt, T - 6, M, 0, *FW, heads, ew, eb, a, off, *E, *tf.NO_SCREEN)
        out, n_full, tails, stats, gates = tg.generate_gated(prompt, T - 6, M, 0, 1, 0.0, False, *tg.cfg(m), *tg.prepare_gated(m),
                                                             *tg.NO_GATE_NET, *E, *tf.NO_SCREEN)
        assert list(out) == list(ref) and tails == tails_ref and n_full == T - 6
        # and with the gate forced to 'never' it is the cheap exit alone (PyTorch reference)
        ref0, g0, _ = gt.reference_generate(m, prompt, T - 6, gt.Gate("never"))
        out0 = tg.generate_gated(prompt, T - 6, M, 0, 2, 0.0, False, *tg.cfg(m), *tg.prepare_gated(m), *tg.NO_GATE_NET, *E, *tf.NO_SCREEN)
        assert list(out0[0]) == list(ref0) and out0[1] == 0


@pytest.mark.parametrize("hidden", [1, 8])
def test_engine_learned_gate_matches_pytorch(hidden):
    """the learned gate (linear, or one hidden layer, plus a per-token bias) computed in the engine from its own
    feature code makes the decisions the PyTorch-side Gate makes."""
    train, IDX = _index()
    E = tf.prepare_index_escape(*IDX)
    rng = np.random.default_rng(hidden)
    m = _model("static", 1, 0, 1, 0, 2, d=64, seed=3, esc=(1.0, 1.0))
    x, y = _xy(4)
    with torch.no_grad():
        _, D = m(x, y, diag=True)
    F_ = gt.features_from_diag(D, 0)
    net = {"W1": rng.normal(size=(hidden, tg.NF)) * 0.5, "b1": rng.normal(size=hidden) * 0.1, "w2": rng.normal(size=hidden),
           "b2": 0.1, "mu": F_.mean(0), "sd": F_.std(0) + 1e-3, "tokbias": rng.normal(size=V) * 0.3}
    sc = gt.Gate("net", 0.0, net).score_arrays(F_, x.reshape(-1).numpy())
    gate = gt.Gate("net", float(np.median(sc)), net)
    gm, gthr, GN = gate.engine_args(V)
    G, cf = tg.prepare_gated(m), tg.cfg(m)
    n_ok = 0
    for i in range(4):
        seq = train[5000 + 300 * i:5000 + 300 * i + T + 1].astype(np.int64)
        pred, gref, s = gt.reference_teacher(m, seq, gate)
        out, n_full, tails, stats, gates = tg.generate_gated(seq, 0, M, 0, gm, gthr, True, *cf, *G, *GN, *E, *tf.NO_SCREEN)
        safe = np.abs(s - gate.thr) > 1e-3
        assert (gates[:-1][safe] == gref[safe]).all() and (out[1:][safe] == pred[safe]).all()
        n_ok += int(safe.sum())
        assert 0 < gref.sum() < len(gref)
    assert n_ok > 100


@pytest.mark.parametrize("kv,L", [("std", 1), ("static", 2)])
def test_summary_scan_kernel_equals_pytorch_scan(kv, L):
    """summ=1: the compiled left-to-right gate (used in training and scoring) makes the decisions of the PyTorch
    position-by-position reference, for the threshold gate and for a learned gate; and the summary a position reads
    comes from earlier positions only (the cheap exit before the first full position equals the no-summary exit)."""
    rng = np.random.default_rng(L)
    m = _model(kv, L, 0, 1, 1, 1, esc=(1.0, 1.0), seed=4)
    x, y = _xy(4)
    sl = m.shortlists(x)
    _, sc0 = gt.scan_ref(m, x, sl, gt.Gate("top", 0.0))
    n_full = 0
    for q in (0.2, 0.5, 0.8):
        gate = gt.Gate("top", -float(np.quantile(sc0, q)))
        g_ref, sc_ref = gt.scan_ref(m, x, sl, gate)
        gm, thr, net = gate.engine_args(V)
        g, sc = m.scan_gate(x, sl, gm, thr, net)
        safe = np.abs(sc_ref + gate.thr) > 1e-4
        ok_rows = safe.all(1)                                               # a flipped gate changes the rest of its row
        assert ok_rows.sum() >= 3
        assert (g.numpy() == g_ref.numpy())[ok_rows].all() and np.allclose(sc[ok_rows], sc_ref[ok_rows], atol=1e-4)
        n_full += int(g_ref.sum())
    assert 0 < n_full < 3 * g_ref.numel()                                    # both outcomes occurred
    F_ = gt.features_from_diag(m(x, y, g_ref, diag=True)[1], 0)
    net = {"W1": rng.normal(size=(8, tg.NF)) * 0.5, "b1": rng.normal(size=8) * 0.1, "w2": rng.normal(size=8), "b2": 0.1,
           "mu": F_.mean(0), "sd": F_.std(0) + 1e-3, "tokbias": rng.normal(size=V) * 0.3}
    _, s0 = gt.scan_ref(m, x, sl, gt.Gate("net", 0.0, net))
    gate = gt.Gate("net", float(np.median(s0)), net)
    g_ref, sc_ref = gt.scan_ref(m, x, sl, gate)
    g, sc = m.scan_gate(x, sl, *gate.engine_args(V))
    ok_rows = (np.abs(sc_ref - gate.thr) > 1e-3).all(1)
    assert ok_rows.sum() >= 2 and (g.numpy() == g_ref.numpy())[ok_rows].all()
    # before the first full position the cheap exit carries no summary; with summ the pattern matters afterwards
    none = torch.zeros(x.shape, dtype=torch.bool)
    one = none.clone(); one[:, 10] = True
    f0, f1 = m.full_distribution(x, none)[:, :, 0], m.full_distribution(x, one)[:, :, 0]
    assert torch.allclose(f0[:, :11], f1[:, :11], atol=1e-5) and not torch.allclose(f0[:, 11:], f1[:, 11:], atol=1e-4)


def test_read_only_summary_does_not_train_the_core():
    """summ=2: same outputs as summ=1 with the same weights, but the cheap exit's loss sends no gradient into the
    transformer layers (it does with summ=1)."""
    train, IDX = _index()
    x, y = _xy(3)
    g = torch.rand(x.shape) < 0.5
    grads = {}
    for summ in (1, 2):
        torch.manual_seed(0)
        m = GatedHead(V, 64, 1, T, M, IDX, True, exits=2, kv="static", summ=summ)
        for p in m.parameters():
            torch.nn.init.normal_(p, std=0.3)
        lp = m(x, y, g)
        if summ == 1:
            ref = lp.detach()
        else:
            assert torch.allclose(lp, ref, atol=1e-5)
        (-lp[..., 0].mean()).backward()                                   # the cheap exit's loss only
        grads[summ] = float(m.lm.blocks[0].f1.weight.grad.abs().max()) if m.lm.blocks[0].f1.weight.grad is not None else 0.0
    assert grads[1] > 0 and grads[2] == 0.0


@pytest.mark.parametrize("kv,L,e,cema,cmlp", [("static", 1, 0, 2, 24), ("std", 2, 1, 0, 0), ("std", 1, 0, 0, 0)])
def test_combined_head(kv, L, e, cema, cmlp):
    """comb_alpha < 1 (head scores of the full exit averaged with the cheap head's, tail of the full exit): still a
    proper, causal distribution; the fast loss equals it; the engine decodes it exactly, gated and always-full."""
    train, IDX = _index()
    E = tf.prepare_index_escape(*IDX)
    torch.manual_seed(7)
    m = GatedHead(V, 64, L, T, M, IDX, True, exits=2, exit_layer=e, kv=kv, cema=cema, cmlp=cmlp).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.3)
    with torch.no_grad():
        m.esc.bias.fill_(1.5); m.c_esc.bias.fill_(1.5)
    x, y = _xy(2)
    plain = m.full_distribution(x)
    m.comb_alpha = 0.6
    fd = m.full_distribution(x)
    assert torch.allclose(fd.exp().sum(-1), torch.ones(x.shape + (2,)), atol=2e-5)
    assert torch.allclose(fd[:, :, 0], plain[:, :, 0], atol=1e-6) and not torch.allclose(fd[:, :, 1], plain[:, :, 1], atol=1e-3)
    assert torch.allclose(m(x, y), fd.gather(3, y[..., None, None].expand(-1, -1, 2, 1))[..., 0], atol=2e-5, rtol=1e-5)
    x2 = x.clone(); x2[:, 21:] = 3
    assert torch.allclose(fd[:, :21], m.full_distribution(x2)[:, :21], atol=1e-4)
    G, cf = tg.prepare_gated(m), tg.cfg(m)
    seq = train[3000:3000 + T + 1].astype(np.int64)
    sc0 = gt.reference_teacher(m, seq, gt.Gate("top", 0.0))[2]
    n_ok = 0
    for gate in (gt.Gate("always"), gt.Gate("top", -float(np.quantile(sc0, 0.5)))):
        gm, gthr, GN = gate.engine_args(V)
        pred, gref, sc = gt.reference_teacher(m, seq, gate)
        out, n_full, tails, stats, gates = tg.generate_gated(seq, 0, M, 0, gm, gthr, True, *cf, *G, *GN, *E, *tf.NO_SCREEN)
        safe = np.ones(len(gref), dtype=bool) if gate.kind == "always" else np.abs(sc + gate.thr) > 1e-4
        assert (gates[:-1][safe] == gref[safe]).all() and (out[1:][safe] == pred[safe]).all()
        prompt = train[540:546].astype(np.int64)
        ref, gr, margin = gt.reference_generate(m, prompt, T - 6, gate)
        if margin >= 1e-4:
            out = tg.generate_gated(prompt, T - 6, M, 0, gm, gthr, False, *cf, *G, *GN, *E, *tf.prepare_screen(G[0]))
            assert list(out[0]) == list(ref) and out[1] == int(gr.sum())
            n_ok += 1
    assert n_ok >= 1
