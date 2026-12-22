"""Lookup-table core of worker b1 (implementations/lookup_lm.py, lookup_infer.py).

  * the two-level model with a lookup core is a probability distribution (sums to 1 over the vocabulary);
  * causality: changing tokens after position t changes no output at positions <= t;
  * the training forward, the evaluation forward and the deployed forward (sum of exported table rows) compute the
    same hard-assignment function; the int8 tables of a quantisation-aware model are the trained ones;
  * the compiled engine uses the same table rows as the PyTorch deployed forward, reproduces its hidden states and
    its exact greedy tokens (free-running and teacher-forced), for integer and float tables;
  * with no product in lookup form the engine is tiny_infer_fast (same tokens), so timings against it are fair.
"""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import b1_common as bc  # noqa: E402
import lookup_lm as ll  # noqa: E402
import lookup_infer as li  # noqa: E402
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tiny_infer_forced as tfo  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402

V, T, M = 300, 40, 12
_IDX = {}


def _index():
    if "i" not in _IDX:
        rng = np.random.default_rng(7)
        train = np.minimum((rng.pareto(1.1, size=60000)).astype(np.int64), V - 1).astype(np.uint16)
        _IDX["i"] = (train, build_index(train, V))
    return _IDX["i"]


def _batches(train, n, bs, seed):
    g = torch.Generator().manual_seed(seed)
    tt = torch.from_numpy(train.astype(np.int64))
    return [torch.stack([tt[i:i + T] for i in torch.randint(0, len(tt) - T - 1, (bs,), generator=g).tolist()]) for _ in range(n)]


def _model(spec, d=64, L=2, C=8, seed=0, std=0.3, **kw):
    """random two-level model with lookup products `spec`; prototypes = k-means centres of its own layer inputs."""
    train, IDX = _index()
    torch.manual_seed(seed)
    model = Head(V, d, L, T, M, IDX, 0, True)
    if spec:
        ll.convert(model.lm, ll.parse_spec(spec, C=C, **kw))
    for n, p in model.named_parameters():
        if not (n.endswith("log_beta") or n.endswith(".qs")):
            torch.nn.init.normal_(p, std=std)
    if spec:
        model.train()
        with torch.no_grad():                                 # the first training forward sets the prototypes (k-means
            model.lm.hidden(torch.cat(_batches(train, 4, 16, seed)))      # of each quantiser's own inputs)
    return model.eval(), train, IDX


SPECS = [("ff", {}), ("ff+att", {}), ("ffadd", {}), ("ffpair", {}), ("ffadd+att", {"qbits": 8}), ("qkv+f2", {}),
         ("ff+att", {"est": "ste"})]


@pytest.mark.parametrize("spec,kw", SPECS)
def test_sums_to_one_and_causal(spec, kw):
    model, train, _ = _model(spec, **kw)
    x = torch.from_numpy(train[100:100 + T].astype(np.int64))[None]
    for bits in (None, 8):
        if bits is not None:
            ll.deploy(model, bits)
        with torch.no_grad():
            ys = torch.arange(V)[:, None].expand(V, T)
            lp = model.logp(x.expand(V, T), ys)[0]                        # [V, T]: log P(w | context) for every w
            tot = torch.logsumexp(lp.double(), 0)
            assert tot.abs().max() < 1e-4, float(tot.abs().max())
            H = model.lm.hidden(x)
            x2 = x.clone(); x2[0, 23:] = (x2[0, 23:] + 11) % V
            H2 = model.lm.hidden(x2)
            assert torch.equal(H[0, :23], H2[0, :23])
            assert not torch.equal(H[0, 23:], H2[0, 23:])
            lp1 = model.logp(x, x2)[0]; lp2 = model.logp(x2, x2)[0]
            assert torch.equal(lp1[0, :22], lp2[0, :22])                  # targets equal up to position 22, inputs up to 22
    ll.undeploy(model)


@pytest.mark.parametrize("spec,kw", SPECS)
def test_train_eval_deployed_forward_agree(spec, kw):
    model, train, _ = _model(spec, **kw)
    x = torch.from_numpy(train[300:300 + T].astype(np.int64))[None]
    with torch.no_grad():
        He = model.lm.hidden(x)
        model.train()
        Ht = model.lm.hidden(x)                                           # hard assignment in the forward value
        model.eval()
        assert torch.allclose(Ht, He, rtol=1e-5, atol=1e-5)
        ll.deploy(model, 0)                                               # float tables = prototype x weight
        H0 = model.lm.hidden(x)
        assert torch.allclose(H0, He, rtol=1e-4, atol=1e-4 * float(He.abs().max()))
        ll.deploy(model, 16)
        H16 = model.lm.hidden(x)
        # int16 tables: 1e-5 relative error per row; a code of a later lookup can flip at a near-tie, which moves
        # single positions by more, so the bound is on the typical position, not on the worst
        rel = (H16 - He).norm(dim=-1) / He.norm(dim=-1)
        assert rel.median() < 1e-3 and (H16 - He).norm() / He.norm() < 0.05
        ll.deploy(model, 8)
        H8 = model.lm.hidden(x)
        assert (H8 - He).norm() / He.norm() < (1e-5 if kw.get("qbits") == 8 and spec == "ffadd" else 0.2)
        ll.undeploy(model)
        assert torch.equal(model.lm.hidden(x), He)


def test_quantisation_aware_table_is_the_deployed_table():
    model, train, _ = _model("ffadd", qbits=8)
    x = torch.from_numpy(train[300:300 + T].astype(np.int64))[None]
    with torch.no_grad():
        He = model.lm.hidden(x)
        ll.deploy(model, 8)
        H8 = model.lm.hidden(x)
    assert torch.allclose(H8, He, rtol=1e-5, atol=1e-5 * float(He.abs().max()))
    for b in ll.lookup_blocks(model):
        assert float((b.ff.dep.Tq - b.ff.dep.Tq.round()).abs().max()) == 0 and float(b.ff.dep.Tq.abs().max()) <= 127


def test_dense_checkpoint_loads_and_bypass_is_dense():
    train, IDX = _index()
    torch.manual_seed(3)
    dense = Head(V, 64, 2, T, M, IDX, 0, True).eval()
    for p in dense.parameters():
        torch.nn.init.normal_(p, std=0.3)
    torch.manual_seed(4)
    lut = Head(V, 64, 2, T, M, IDX, 0, True)
    ll.convert(lut.lm, ll.parse_spec("ff+att", C=8))
    res = lut.load_state_dict(dense.state_dict(), strict=False)
    assert not res.unexpected_keys and all(".pq_" in k for k in res.missing_keys)
    x = torch.from_numpy(train[500:500 + T].astype(np.int64))[None]
    for _, q in ll.quantisers(lut):
        q.bypass = True
    lut.eval()
    with torch.no_grad():
        assert torch.allclose(lut.lm.hidden(x), dense.lm.hidden(x), rtol=1e-5, atol=1e-5)
    err = ll.fit_prototypes(lut, lut.lm.hidden, _batches(train, 4, 16, 0), n_keep=4000, iters=6)
    assert len(err) == 8 and all(0 <= v < 1 for v in err.values())
    err2 = ll.fit_prototypes(lut, lut.lm.hidden, _batches(train, 4, 16, 0), n_keep=4000, iters=6, sequential=True)
    assert len(err2) == 8
    with torch.no_grad():
        assert not torch.allclose(lut.lm.hidden(x), dense.lm.hidden(x), rtol=1e-5, atol=1e-5)   # quantisers active again


def _pt_rows(model, x):
    """hidden states and table rows of the PyTorch forward (lookup_lm.forward_rows)."""
    H, R, _ = ll.forward_rows(model, x)
    return H, R


@pytest.mark.parametrize("spec,kw", SPECS)
@pytest.mark.parametrize("bits", [8, 16, 0])
def test_engine_equals_deployed_pytorch(spec, kw, bits):
    model, train, IDX = _model(spec, seed=1 + bits, **kw)
    E = tf.prepare_index_escape(*IDX)
    ll.deploy(model, bits)
    LW, heads, ew, eb, a, off, info = li.export(model, bits)
    P = 5
    n_tail = 0
    for trial in range(4):
        with torch.no_grad():
            model.esc.bias.fill_([-9.0, 9.0, 2.0, 1.0][trial])           # escape fires on none / all / some positions
        ew, eb = li.export(model, bits)[2:4]
        seq = train[trial * 700:trial * 700 + T].astype(np.int64)
        # hidden states and table rows, teacher-forced
        Hpt, Rpt = _pt_rows(model, torch.from_numpy(seq)[None])
        Hen, Ren = li.hidden_states_lut(seq, *LW, heads)
        assert (Ren[..., :Rpt.shape[-1]] == Rpt).all(), "the engine must use the table rows the PyTorch forward uses"
        scale = max(1.0, float(np.abs(Hpt).max()))
        assert np.allclose(Hen, Hpt, rtol=2e-3, atol=2e-3 * scale)
        # exact greedy, free-running: engine (tail on demand, tail always, screened or not) vs PyTorch
        ref = list(seq[:P])
        with torch.no_grad():
            for _ in range(T - P):
                xx = torch.tensor([ref]); yy = torch.zeros_like(xx)
                ref.append(int(model.logp(xx, yy)[4][0, -1]))
        for SC in (tf.NO_SCREEN, tf.prepare_screen(LW[0])):
            out0, tails0, _ = li.decode_lut(seq, P, T - P, 0, M, 0, *LW, heads, ew, eb, a, off, *E, *SC)
            out1, tails1, _ = li.decode_lut(seq, P, T - P, 0, M, 1, *LW, heads, ew, eb, a, off, *E, *SC)
            assert list(out0) == ref and list(out1) == ref and tails1 == T - P
        n_tail += tails0
        # teacher-forced decisions vs PyTorch
        with torch.no_grad():
            x = torch.from_numpy(seq)[None]
            et = model.logp(x, torch.zeros_like(x))[4][0].numpy()         # exact greedy token after each position
        pred, _, _ = li.decode_lut(seq, P, 0, 1, M, 0, *LW, heads, ew, eb, a, off, *E, *tf.NO_SCREEN)
        assert list(pred[:P]) == list(seq[:P]) and list(pred[P:]) == list(et[P - 1:T - 1])
    assert 0 < n_tail < 4 * (T - P)
    assert info["table_bytes"] > 0 and info["rows_bytes_touched_per_token"] > 0
    ll.undeploy(model)


@pytest.mark.parametrize("d,L", [(64, 2), (128, 1)])
def test_engine_with_dense_core_is_the_fast_engine(d, L):
    model, train, IDX = _model("", d=d, L=L, seed=5)
    E = tf.prepare_index_escape(*IDX)
    P = 5
    with torch.no_grad():
        model.esc.bias.fill_(2.0)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W)
    LW, heads2, ew2, eb2, a2, off2, info = li.export(model, 8)
    assert heads == heads2 and info["table_bytes"] == 0
    for trial in range(3):
        seq = train[trial * 900:trial * 900 + T].astype(np.int64)
        for mode in (0, 1, 2):
            ref, tails, _ = tf.generate_escape_fast(seq[:P], T - P, M, mode, *FW, heads, ew, eb, a, off, *E, *tf.NO_SCREEN)
            out, tails2, _ = li.decode_lut(seq, P, T - P, 0, M, mode, *LW, heads2, ew2, eb2, a2, off2, *E, *tf.NO_SCREEN)
            assert list(out) == list(ref) and tails == tails2
            pref, ptails = tfo.forced_escape_fast(seq, P, M, mode, *FW, heads, ew, eb, a, off, *E, *tf.NO_SCREEN)
            pout, ptails2, _ = li.decode_lut(seq, P, 0, 1, M, mode, *LW, heads2, ew2, eb2, a2, off2, *E, *tf.NO_SCREEN)
            assert list(pout) == list(pref) and ptails == ptails2


@pytest.mark.parametrize("spec", ["", "ff+att", "ffadd"])
def test_fast_training_loss_is_the_same_function(spec):
    """b1_common.fast_logp (used for training) = escape_lm.Head.logp: same values, same gradients."""
    model, train, _ = _model(spec, seed=9)
    model.train()
    with torch.no_grad():
        model.esc.bias.fill_(1.0)
    x = torch.cat(_batches(train, 2, 8, 3)); y = torch.cat(_batches(train, 2, 8, 4))       # targets partly outside the list
    torch.manual_seed(0); lp1 = model.logp(x, y)[0]
    model.zero_grad(); (-lp1.mean()).backward()
    g1 = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    torch.manual_seed(0); lp2 = bc.fast_logp(model, x, y)
    model.zero_grad(); (-lp2.mean()).backward()
    g2 = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert torch.allclose(lp1, lp2, rtol=1e-4, atol=1e-4)
    assert g1.keys() == g2.keys()
    gmax = max(float(g.abs().max()) for g in g1.values())
    for n in g1:
        assert float((g1[n] - g2[n]).abs().max()) <= 1e-4 * gmax + 1e-6, n


def test_straight_through_estimator_gradients():
    """est="ste": forward = the chosen prototypes; d/dx = identity + commitment; d/dP = the output gradients of the
    positions that chose the prototype - the k-means pull (what lookup_lm._StraightThrough implements in one pass)."""
    torch.manual_seed(0)
    N, d_in, C, K = 60, 16, 4, 16
    pq = ll.PQ(d_in, C, K, "ste").train()
    x = torch.randn(N, d_in, requires_grad=True)
    pq.kmeans(x.detach(), iters=3)
    w = torch.randn(N, d_in)
    q = pq(x)
    k = pq.codes(x)                                                    # [N, C]
    hard = pq.lookup(k).reshape(N, d_in)
    assert torch.equal(q, hard)                                        # exactly the table entries
    (q * w).sum().backward()
    n = float(N * d_in)
    assert torch.allclose(x.grad, w + 0.0625 * 2.0 / n * (x.detach() - hard.detach()), atol=1e-6)
    gh = (w - 0.25 * 2.0 / n * (x.detach() - hard.detach())).reshape(N, C, d_in // C)      # gradient w.r.t. each chosen prototype
    ref = torch.zeros(C, K, d_in // C)
    for i in range(N):
        for c in range(C):
            ref[c, k[i, c]] += gh[i, c]
    assert torch.allclose(pq.P.grad, ref, atol=1e-5)
    pq2 = ll.PQ(d_in, C, K, "soft").train()                           # soft estimator: same forward value
    pq2.load_state_dict(pq.state_dict())
    assert torch.equal(pq2(x.detach()), hard.detach())
