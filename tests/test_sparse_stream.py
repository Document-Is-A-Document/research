"""Sparse-stream core (worker n2): batch kernels against a dense PyTorch reference (forward and gradients), causality,
normalisation of the two-level distribution, and the compiled decoding engine against the PyTorch model."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import sparse_stream_lm as S  # noqa: E402
import sparse_stream_infer as SI  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
from escape_lm import build_index  # noqa: E402


def _randomise(model, seed):
    """trained-like scales: the small-initialised writes are scaled up so that every sublayer matters."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            parts = n.split(".")
            if "Wo" in parts or "W2" in parts:
                p.mul_(30.0)
            elif any(q in parts for q in ("relB", "b1", "b2", "ln1b", "ln2b", "lnfb", "pos", "bout")):
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
            elif "gm" in parts:
                p.copy_(1.0 + torch.randn(p.shape, generator=g) * 0.5)
            elif "cm" in parts:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    return model


def _head(V=40, d=64, L=2, T=32, m=6, k=4, H=2, da=16, strict=False, seed=0, n_train=6000, extras=False, kf=None, head="direct"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = rng.integers(0, V, size=n_train).astype(np.uint16)
    IDX = build_index(train, V)
    model = S.SparseHead(V, d, L, T, m, IDX, k, True, head=head, de=24, H=H, da=da, strict=strict, pos_std=0.02,
                         out_bias=extras, mix_affine=extras, kf=kf, relb_scale=16.0 if extras else 1.0)
    if head in ("lowrank", "hybrid"):
        with torch.no_grad():
            model.Eout.mul_(20.0)
            if head == "lowrank":
                model.esc.weight.mul_(3.0)
    return _randomise(model, seed).eval(), IDX, rng


@pytest.mark.parametrize("D,k", [(64, 4), (96, 5), (128, 16), (512, 32), (1024, 16), (1024, 64), (4096, 60), (2048, 112),
                                 (4096, 240), (1024, 128), (512, 128), (37, 3), (72, 9)])
def test_topk_is_exact_with_lowest_index_ties(D, k):
    """exact whatever the threshold hint is: carried over from the previous call, missing, far too high or too low"""
    rng = np.random.default_rng(D + k)
    hint = np.full(1, np.nan, np.float32)
    wk = np.empty(D, np.float32); ci = np.empty(D, np.int32); cv = np.empty(D, np.float32); fl = np.empty(D, np.uint8)
    n_fast = 0
    for trial in range(120):
        x = (rng.standard_normal(D) * (1.0 + trial % 5)).astype(np.float32)
        if trial % 3 == 0:
            x = (np.round(x * 2) / 2).astype(np.float32)                 # many ties
        if trial % 7 == 0:
            x[:] = 0; x[rng.integers(0, D, 3)] = 1                       # almost everything tied
        if trial % 11 == 0:
            x = np.maximum(x, 0) * (rng.random(D) < 0.3)                 # a non-negative mixture, mostly zeros
            x = x.astype(np.float32)
        if trial % 13 == 0:
            hint[0] = [np.nan, 1e30, -1e30, 0.0, np.inf][(trial // 13) % 5]
        oi = np.empty(k, np.int32); ov = np.empty(k, np.float32)
        S._topk(x, D, k, oi, ov, wk, ci, cv, fl, hint)
        n_fast += hint[0] == hint[0]                                     # a hint is left only by the fast path
        ref = np.sort(np.lexsort((np.arange(D), -x))[:k])                # by value descending, then lowest index
        assert (oi == ref).all() and (ov == x[ref]).all(), trial
    if D % 8 == 0 and D >= 64 and 8 * k <= D:
        assert n_fast >= 60                                              # the fast path is the usual one


def test_default_configurations_cost_what_a_dense_d128_block_costs():
    for d, k in ((1024, 16), (512, 32), (2048, 8)):
        c = S.SparseStreamCore(16, d, 2, 8, k)
        assert c.madds_per_token() == 2 * 12 * 128 * 128 == 393216, (d, k, c.madds_per_token())


@pytest.mark.parametrize("aff", [False, True])
@pytest.mark.parametrize("st", [(1.0, 1.0, 1.0), (3.0, 2.0, 2.0), (4.0, 1.0, 1.0)])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("cfg", [(50, 64, 2, 12, 4, 2, 16), (60, 128, 2, 16, 8, 4, 32), (40, 256, 1, 10, 8, 4, 32)])
def test_kernels_match_dense_reference_forward_and_gradients(strict, cfg, st, aff):
    """st = (st_read, st_out, st_final): with straight-through bands the reference passes the gradient of the band
    units through an identity (forward value unchanged), and the kernels must give the same gradients."""
    V, d, L, T, k, H, da = cfg
    torch.manual_seed(1)
    core = _randomise(S.SparseStreamCore(V, d, L, T, k, H=H, da=da, strict=strict, pos_std=0.02, mix_affine=aff,
                                         kf=3 * k if aff else None, relb_scale=4.0 if aff else 1.0), 1)
    x = torch.randint(0, V, (3, T))
    Wr = torch.randn(d, 7)
    core.st_read, core.st_out, core.st_final = st
    i_f, v_f = core.hidden(x)
    kf = core.kfinal()
    y = S.SparseLinearFn.apply(i_f, v_f, Wr, S._NOBIAS, kf)
    lk = (y ** 2).sum() + y.sum()
    xs = core.hidden_reference(x).reshape(-1, d)
    yr = xs @ Wr
    lr = (yr ** 2).sum() + yr.sum()
    dense = torch.zeros(3 * T, d).scatter(1, i_f[:, :kf].long(), v_f[:, :kf])
    assert ((dense != 0) == (xs != 0)).all()                             # the same units are selected
    assert torch.allclose(dense, xs, rtol=1e-4, atol=1e-5)
    assert abs(lk.item() - lr.item()) <= 1e-4 * abs(lr.item())
    gk = torch.autograd.grad(lk, list(core.parameters()))
    gr = torch.autograd.grad(lr, list(core.parameters()))
    for (n, p), a, b in zip(core.named_parameters(), gk, gr):
        assert (a - b).abs().max().item() <= 3e-3 * max(b.abs().max().item(), 1e-3), n


def test_k_scale_changes_every_sparsity_level():
    core = S.SparseStreamCore(30, 128, 1, 8, 8, H=2, da=16)
    assert core.ks() == (8, 8, core.kh)
    core.set_k_scale(2.0)
    assert core.ks() == (16, 16, 2 * core.kh)
    i_f, v_f = core.hidden(torch.randint(0, 30, (2, 8)))
    assert i_f.shape == (16, 16)
    idx = i_f.numpy()
    assert (np.diff(idx, axis=1) > 0).all()                              # distinct units, ascending


def test_straight_through_band_does_not_change_the_forward_pass():
    torch.manual_seed(2)
    core = _randomise(S.SparseStreamCore(40, 128, 2, 12, 8, H=2, da=16, pos_std=0.02), 2)
    x = torch.randint(0, 40, (2, 12))
    with torch.no_grad():
        i0, v0 = core.hidden(x)                                          # training mode, no bands
        core.st_read, core.st_out, core.st_final = 4.0, 2.0, 3.0
        i1, v1 = core.hidden(x)                                          # training mode, with bands
        core.eval()
        i2, v2 = core.hidden(x)                                          # eval mode: bands are off
    assert i1.shape == (24, 24) and i2.shape == (24, 8)
    assert torch.equal(i1[:, :8], i0) and torch.equal(v1[:, :8], v0)     # bit-identical read
    assert torch.equal(i2, i0) and torch.equal(v2, v0)
    # the band holds the next-ranked units: every band value is <= every selected value of its row
    assert (v1[:, 8:].max(1).values <= v1[:, :8].min(1).values).all()


@pytest.mark.parametrize("head", ["direct", "lowrank", "hybrid"])
@pytest.mark.parametrize("strict", [False, True])
def test_causality_later_tokens_do_not_change_earlier_outputs(strict, head):
    model, IDX, rng = _head(strict=strict, seed=3, head=head)
    T = 32
    x = torch.from_numpy(rng.integers(0, 40, size=(2, T)))
    y = torch.from_numpy(rng.integers(0, 40, size=(2, T)))
    with torch.no_grad():
        lp0 = model.logp(x, y)[0]
        full0 = model.full_logprobs(x)
        for t in (0, 5, 17, 30):
            x2 = x.clone()
            x2[:, t + 1:] = torch.from_numpy(rng.integers(0, 40, size=(2, T - t - 1)))
            lp1 = model.logp(x2, y)[0]
            assert torch.equal(lp0[:, :t + 1], lp1[:, :t + 1]), t          # bit-identical up to position t
            assert torch.equal(full0[:, :t + 1], model.full_logprobs(x2)[:, :t + 1])
            assert not torch.equal(lp0[:, t + 1:], lp1[:, t + 1:])          # and the change is visible afterwards


@pytest.mark.parametrize("head", ["direct", "lowrank", "hybrid"])
@pytest.mark.parametrize("extras", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_two_level_probabilities_sum_to_one(strict, extras, head):
    model, IDX, rng = _head(strict=strict, seed=4, extras=extras, head=head)
    x = torch.from_numpy(rng.integers(0, 40, size=(3, 32)))
    y = torch.from_numpy(rng.integers(0, 40, size=(3, 32)))
    with torch.no_grad():
        full = model.full_logprobs(x)                                    # [B, T, V]
        assert torch.allclose(torch.logsumexp(full.double(), -1), torch.zeros(3, 32, dtype=torch.float64), atol=1e-5)
        lp = model.logp(x, y)[0]
        assert torch.allclose(full.gather(2, y[..., None])[..., 0], lp, atol=1e-5)


@pytest.mark.parametrize("extras", [False, True])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("cfg", [dict(d=64, k=4, H=2, da=16), dict(d=256, k=8, H=4, da=32), dict(d=512, k=32, H=4, da=128, L=1),
                                 dict(d=256, k=8, H=4, da=32, kf=24)])
def test_engine_reads_are_bit_identical_to_the_pytorch_model(strict, cfg, extras):
    model, IDX, rng = _head(strict=strict, seed=5, extras=extras, **cfg)
    T = 32
    x = rng.integers(0, 40, size=T).astype(np.int64)
    with torch.no_grad():
        i_f, v_f = model.core.hidden(torch.from_numpy(x)[None])
    FI, FV = SI.reads_sparse(x, *SI.load_sparse(model)[:SI.N_CORE])
    assert (FI == i_f.numpy()).all()
    assert (FV == v_f.numpy()).all()                                     # exact equality, not allclose


@pytest.mark.parametrize("extras", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_engine_exact_greedy_tokens_match_pytorch(strict, extras):
    model, IDX, rng = _head(strict=strict, seed=6, extras=extras, kf=12 if extras else None)
    E = tf.prepare_index_escape(*IDX)
    V, T, m = 40, 32, 6
    n_tail = 0
    for trial in range(6):
        with torch.no_grad():
            model.esc_b.fill_(6.0 if trial % 2 else -6.0)                # escape fires on (almost) all / none
        W = SI.load_sparse(model)
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        out, tails = SI.generate_sparse(prompt, T - 5, m, 0, *W, *E)
        n_tail += tails
        ref = list(prompt)
        with torch.no_grad():
            for _ in range(T - 5):
                xx = torch.tensor([ref]); yy = torch.zeros_like(xx)
                ref.append(int(model.logp(xx, yy)[4][0, -1]))             # exact greedy token of the PyTorch model
        assert list(out) == ref
        out2, tails2 = SI.generate_sparse(prompt, T - 5, m, 1, *W, *E)   # tail at every token: same tokens
        assert list(out2) == ref and tails2 == T - 5
        out3, tails3 = SI.generate_sparse(prompt, T - 5, m, 2, *W, *E)   # head only: no tail evaluations
        assert tails3 == 0
    assert 0 < n_tail < 6 * (T - 5)                                      # both branches exercised


@pytest.mark.parametrize("head", ["lowrank", "hybrid"])
@pytest.mark.parametrize("screen", [False, True])
def test_dense_tail_heads_engine_exact_greedy_tokens_match_pytorch(screen, head):
    model, IDX, rng = _head(seed=8, head=head, kf=8, extras=(head == "hybrid"))
    E = tf.prepare_index_escape(*IDX)
    V, T, m = 40, 32, 6
    n_tail = 0
    gen = SI.generator_of(model)
    for trial in range(6):
        with torch.no_grad():
            (model.esc.bias if head == "lowrank" else model.esc_b).fill_(6.0 if trial % 2 else -6.0)
        W = SI.load_sparse(model)
        SC = SI.screen_of(model, screen)
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        out, tails = gen(prompt, T - 5, m, 0, *W, *E, *SC)
        n_tail += tails
        ref = list(prompt)
        with torch.no_grad():
            for _ in range(T - 5):
                xx = torch.tensor([ref]); yy = torch.zeros_like(xx)
                ref.append(int(model.logp(xx, yy)[4][0, -1]))
        assert list(out) == ref
        out2, tails2 = gen(prompt, T - 5, m, 1, *W, *E, *SC)
        assert list(out2) == ref and tails2 == T - 5
    assert 0 < n_tail < 6 * (T - 5)
    Wq = SI.load_sparse(model, quant="int8")
    out, _ = gen(prompt, 10, m, 0, *Wq, *E, *tf.NO_SCREEN)
    assert len(out) == 15


@pytest.mark.parametrize("st", [(1.0, 1.0, 1.0), (3.0, 2.0, 2.0)])
def test_training_loss_of_the_hybrid_head_equals_the_full_computation(st):
    """train_logp computes the tail only where the target is outside the short list: same values, same gradients"""
    model, IDX, rng = _head(seed=9, head="hybrid", kf=8, extras=True, d=128, k=8)
    model.train()
    model.core.st_read, model.core.st_out, model.core.st_final = st
    x = torch.from_numpy(rng.integers(0, 40, size=(3, 32)))
    y = torch.from_numpy(rng.integers(0, 40, size=(3, 32)))
    params = [p for p in model.parameters() if p.requires_grad]
    lp_full = model.logp(x, y)[0]
    lp_fast = model.train_logp(x, y)
    in_list = model.logp(x, y)[1]
    assert 0.02 < (~in_list).float().mean().item() < 0.98                 # both kinds of position are present
    assert torch.allclose(lp_full, lp_fast, rtol=1e-5, atol=1e-5)
    g_full = torch.autograd.grad(-lp_full.mean(), params, allow_unused=True)
    g_fast = torch.autograd.grad(-lp_fast.mean(), params, allow_unused=True)
    for (n, p), a, b in zip(model.named_parameters(), g_full, g_fast):
        assert (a is None) == (b is None), n
        if a is not None:
            assert (a - b).abs().max().item() <= 1e-4 * max(a.abs().max().item(), 1e-3), n


def test_candidate_scores_match_dense_product_forward_and_gradients():
    torch.manual_seed(0)
    N, d, V, K, Kall, m = 50, 96, 300, 6, 9, 11
    idx = torch.stack([torch.randperm(d)[:Kall] for _ in range(N)]).int()
    val = torch.rand(N, Kall, requires_grad=True)
    EC = torch.randn(V, d, requires_grad=True)
    ET = EC.t()
    cand = torch.stack([torch.randperm(V)[:m] for _ in range(N)])
    w = torch.randn(N, m)
    zc = S.CandFn.apply(idx, val, EC, cand, K)
    g1 = torch.autograd.grad((zc * w).sum() + (zc ** 2).sum(), [val, EC])
    # reference: dense product, forward value from the first K columns, gradient to all Kall (straight-through)
    xf = torch.zeros(N, d).scatter(1, idx[:, :K].long(), val[:, :K])
    xa = torch.zeros(N, d).scatter(1, idx.long(), val)
    x = xf.detach() + xa - xa.detach()
    zr = (x @ ET).gather(1, cand)
    assert torch.allclose(zc, zr, rtol=1e-4, atol=1e-5)
    g2 = torch.autograd.grad((zr * w).sum() + (zr ** 2).sum(), [val, ET])
    # the reference lets band units contribute to dZ/dET; the kernel (like SparseLinearFn) does not: compare where defined
    assert torch.allclose(g1[0], g2[0], rtol=1e-3, atol=1e-4)
    xfd = xf.detach()
    gz = w + 2 * zr.detach()
    ref_gET = torch.zeros(d, V)
    for n in range(N):
        ref_gET[:, cand[n]] += xfd[n][:, None] * gz[n][None, :]
    assert torch.allclose(g1[1], ref_gET.t(), rtol=1e-3, atol=1e-4)


def test_int8_engine_computes_the_dequantised_model():
    model, IDX, rng = _head(d=256, k=8, H=4, da=32, seed=7)
    T = 32
    x = rng.integers(0, 40, size=T).astype(np.int64)
    Wq = SI.load_sparse(model, quant="int8")
    assert [i for i, a in enumerate(Wq) if isinstance(a, np.ndarray) and a.dtype == np.int8] == [10, 15, 19, 22, 27]
    FI, FV = SI.reads_sparse(x, *Wq[:SI.N_CORE])
    model.load_state_dict(SI.dequantised_state(model))
    with torch.no_grad():
        i_f, v_f = model.core.hidden(torch.from_numpy(x)[None])
    same = (FI == i_f.numpy()).all(1)
    assert same.mean() >= 0.9                                            # rounding can flip a selection at a near-tie
    assert np.allclose(FV[same], v_f.numpy()[same], rtol=2e-3, atol=2e-3)
    E = tf.prepare_index_escape(*IDX)
    out, _ = SI.generate_sparse(x[:5], 20, 6, 0, *Wq, *E)
    assert len(out) == 25 and (out[:5] == x[:5]).all()


@pytest.mark.parametrize("mem_in", [0, 8])
def test_dense_fast_training_loss_equals_head_logp(mem_in):
    """dense two-level model: the fast training loss (V-wide product only where the target is outside the list)"""
    from escape_lm import Head
    from dense_fast_loss import head_train_logp
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    V, d, L, T, m = 40, 64, 2, 32, 6
    train = rng.integers(0, V, size=6000).astype(np.uint16)
    IDX = build_index(train, V)
    model = Head(V, d, L, T, m, IDX, mem_in=mem_in, prior=True)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dim() > 1 and not n.startswith("lm.min"):
                p.mul_(3.0)
    x = torch.from_numpy(rng.integers(0, V, size=(3, T)))
    y = torch.from_numpy(rng.integers(0, V, size=(3, T)))
    params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("lm.min")]
    full = model.logp(x, y)
    fast = head_train_logp(model, x, y)
    assert 0.02 < (~full[1]).float().mean().item() < 0.98
    assert torch.allclose(full[0], fast, rtol=1e-5, atol=1e-5)
    g1 = torch.autograd.grad(-full[0].mean(), params)
    g2 = torch.autograd.grad(-fast.mean(), params)
    for (n, p), a, b in zip([(n, p) for n, p in model.named_parameters() if p.requires_grad and not n.startswith("lm.min")], g1, g2):
        assert (a - b).abs().max().item() <= 1e-4 * max(a.abs().max().item(), 1e-3), n
