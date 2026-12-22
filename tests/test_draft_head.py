"""Draft head (worker p10): causality, probabilities, and agreement of the batched teacher-forced rollout with
the incremental free-running runner."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from draft_head import DraftHead, HeadRunner, save_head, load_head  # noqa: E402

V, D = 97, 32
CONFIGS = [dict(kind="tf", d_model=32, n_heads=4, mlp_hidden=48),
           dict(kind="tf", d_model=16, n_heads=2, mlp_hidden=24),            # bottleneck
           dict(kind="tf", d_model=32, n_heads=4, mlp_hidden=48, window=3),
           dict(kind="mlp", d_model=32, n_heads=4, mlp_hidden=48),
           dict(kind="tf", d_model=32, n_heads=4, mlp_hidden=48, true_rows=(0, 1)),
           dict(kind="tf", d_model=32, n_heads=4, mlp_hidden=48, true_rows=(1,))]


def make(cfg, seed=0):
    torch.manual_seed(seed)
    emb = torch.randn(V, D)
    nst = 1 + max(cfg.get("true_rows", (0,)))
    head = DraftHead(emb, torch.randn(nst, D) * 0.1, torch.rand(nst, D) + 0.5, **cfg).eval()
    return head, emb


def data(head, B=3, S=12, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, S, head.n_true, D, generator=g), torch.randint(0, V, (B, S), generator=g)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_causality(cfg):
    head, _ = make(cfg)
    feats, tok = data(head)
    B, S = tok.shape
    bases = torch.arange(S)[None].expand(B, S)
    depth = 4
    with torch.no_grad():
        g1, G = head.tf_rollout(feats, tok, bases, depth)
        t = 6
        f2, k2 = feats.clone(), tok.clone()
        f2[:, t + 1:] += 1.0
        k2[:, t + 1:] = (k2[:, t + 1:] + 5) % V
        h1, H = head.tf_rollout(f2, k2, bases, depth)
    # depth-1 prediction at q uses states and next-tokens up to q only
    assert torch.allclose(g1[:, :t + 1], h1[:, :t + 1], atol=1e-5)
    assert not torch.allclose(g1[:, t + 1:], h1[:, t + 1:], atol=1e-5)
    # the depth-j rollout from base i uses true states <= i and tokens <= i + j - 1
    for i in range(S):
        for j in range(1, depth + 1):
            if i + j - 1 <= t:
                assert torch.allclose(G[:, i, j - 1], H[:, i, j - 1], atol=1e-5), (i, j)
    # and never a true state after the base: changing ONLY states after the base leaves the whole rollout unchanged
    with torch.no_grad():
        f3 = feats.clone(); f3[:, t + 1:] -= 2.0
        _, H3 = head.tf_rollout(f3, tok, bases, depth)
    assert torch.allclose(G[:, :t + 1], H3[:, :t + 1], atol=1e-5)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_dense_and_sparse_depth1_agree(cfg):
    head, _ = make(cfg)
    feats, tok = data(head)
    B, S = tok.shape
    bases = torch.tensor([[2, 5, 9]] * B)
    with torch.no_grad():
        g1, G = head.tf_rollout(feats, tok, bases, 3, dense=True)
        _, G2 = head.tf_rollout(feats, tok, bases, 3, dense=False)
    assert torch.allclose(G, G2, atol=1e-5)
    assert torch.allclose(G[:, :, 0], g1[:, [2, 5, 9]], atol=1e-5)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_runner_matches_rollout(cfg):
    """free-running incremental drafts == argmax of the teacher-forced rollout fed the same tokens"""
    head, _ = make(cfg)
    feats, tok = data(head, B=1, S=14)
    k = 5
    for n in (1, 4, 9):                                  # number of true positions available
        run = HeadRunner(head)
        # feed the true positions in two pieces to exercise the incremental cache
        cut = max(1, n // 2)
        run.add_true(feats[0, :cut], tok[0, :cut])
        if n > cut:
            run.add_true(feats[0, cut:n], tok[0, cut:n])
        drafted = run.draft(k)
        tk = tok.clone()
        tk[0, n:n + k - 1] = torch.tensor(drafted[:k - 1])  # token after position n-1+j is the j-th drafted token
        with torch.no_grad():
            _, G = head.tf_rollout(feats, tk, torch.tensor([[n - 1]]), k, dense=False)
            lg = head.logits(G[0, 0])
        assert lg.argmax(-1).tolist() == drafted
        p = torch.softmax(lg, -1)
        assert torch.allclose(p.sum(-1), torch.ones(k), atol=1e-5)
        with torch.no_grad():                                # the batched free-running chain is the same chain
            _, _, ftok, fp = head.tf_rollout(feats, tok, torch.tensor([[n - 1]]), k, dense=False, free=True)
        assert ftok[0, 0].tolist() == drafted
        assert torch.allclose(fp[0, 0], p.max(-1).values, atol=1e-5)


def test_runner_shortlist_and_force():
    head, _ = make(CONFIGS[0])
    feats, tok = data(head, B=1, S=8)
    idx = torch.arange(0, V, 3)
    run = HeadRunner(head, vocab_idx=idx)
    run.add_true(feats[0, :5], tok[0, :5])
    d = run.draft(4)
    assert all(t % 3 == 0 for t in d)
    run2 = HeadRunner(head)
    run2.add_true(feats[0, :5], tok[0, :5])
    free = run2.draft(4)
    forced = run2.draft(4, force=lambda j, out: 7 if j == 2 else None)
    assert forced[0] == free[0] and forced[1] == 7


def test_save_load(tmp_path):
    head, emb = make(CONFIGS[4])
    p = str(tmp_path / "h.pt")
    save_head(head, p, {"x": 1})
    h2, ck = load_head(p, emb)
    feats, tok = data(head)
    bases = torch.arange(tok.shape[1])[None].expand(tok.shape[0], -1)
    with torch.no_grad():
        a = head.tf_rollout(feats, tok, bases, 3)[1]
        b = h2.tf_rollout(feats, tok, bases, 3)[1]
    assert torch.allclose(a, b) and ck["extra"]["x"] == 1
