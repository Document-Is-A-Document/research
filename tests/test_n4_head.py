"""Task n4: the fast two-level head (implementations/n4_head.py) against escape_lm.Head.logp (values, gradients,
diagnostics), properness of the distribution, causality, the distillation loss against a brute-force computation,
and the compiled engine reproducing the PyTorch model's exact greedy tokens when it reads a SOFT index."""
import os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from escape_lm import Head, build_index  # noqa: E402
from n4_head import FastHead  # noqa: E402
import soft_index as si  # noqa: E402
import tiny_infer as ti  # noqa: E402

V, d, L, T, m, K = 60, 32, 2, 24, 8, 6


def _soft_index(rng, n=6000):
    tok = (rng.zipf(1.4, n) % V).astype(np.uint16)
    ids = np.stack([rng.permutation(V)[:K] for _ in range(n)]).astype(np.uint16)
    p = -np.sort(-(rng.dirichlet(np.ones(K) * 0.4, n) * 0.93), axis=1)
    IDX, _ = si.build_weighted_index(tok, n - 500, V, si.rows_soft(tok, ids, p.astype(np.float16), k_use=K), top=m, chunk=1500)
    return tok, IDX


def _models(seed=0, soft=True):
    rng = np.random.default_rng(seed)
    tok, IDX = _soft_index(rng)
    if not soft:
        IDX = build_index(np.ascontiguousarray(tok[:5500]), V)
    torch.manual_seed(seed)
    fast = FastHead(V, d, L, T, m, IDX, 0, True)
    for n_, p in fast.named_parameters():
        torch.nn.init.normal_(p, std=0.3)
    ref = Head(V, d, L, T, m, IDX, 0, True)
    ref.load_state_dict(fast.state_dict())
    x = torch.from_numpy(tok[5500:5500 + 6 * (T + 1)].astype(np.int64)).view(6, T + 1)
    return fast, ref, x[:, :-1].contiguous(), x[:, 1:].contiguous(), rng


def test_logp_fast_equals_reference_value_and_gradient():
    for soft in (True, False):
        fast, ref, x, y, _ = _models(1, soft)
        a, in_a = fast.logp_fast(x, y)
        b = ref.logp(x, y)
        assert torch.allclose(a, b[0], atol=2e-5, rtol=1e-5) and torch.equal(in_a, b[1])
        assert 0.05 < float(in_a.float().mean()) < 0.98                     # both branches exercised
        (-a.mean()).backward(); (-b[0].mean()).backward()
        for (n1, p1), (n2, p2) in zip(fast.named_parameters(), ref.named_parameters()):
            assert n1 == n2 and torch.allclose(p1.grad, p2.grad, atol=2e-6, rtol=2e-4), n1


def test_diagnostics_equal_reference():
    fast, ref, x, y, _ = _models(2)
    need, wins = [], 0
    for bias in (-2.0, 2.0, 8.0):
        with torch.no_grad():
            fast.esc.bias.fill_(bias)
            ref.load_state_dict(fast.state_dict())
            a, b = fast.diagnostics(x, y), ref.logp(x, y)
        assert torch.allclose(a[0], b[0], atol=2e-5, rtol=1e-5)
        assert torch.equal(a[1], b[1]) and torch.allclose(a[2], b[2], atol=1e-6)
        assert torch.equal(a[3], b[3]) and torch.equal(a[4], b[4]) and torch.equal(a[5], b[5])
        need.append(float(a[5].float().mean())); wins += int((a[3] != a[4]).sum())
    assert min(need) < 0.9 and max(need) > 0.5 and wins > 0              # both branches, and a tail token winning


def test_distribution_is_proper_and_causal():
    fast, _, x, y, rng = _models(3)
    ld = fast.full_logdist(x)
    assert torch.allclose(ld.exp().sum(-1), torch.ones(x.shape), atol=1e-5)
    lp, _ = fast.logp_fast(x, y)
    assert torch.allclose(ld.gather(2, y[..., None])[..., 0], lp, atol=2e-5)
    # causality: changing tokens after position t changes no output at positions <= t
    t = 11
    x2 = x.clone(); x2[:, t + 1:] = torch.from_numpy(rng.integers(0, V, (x.shape[0], T - t - 1)))
    ld2 = fast.full_logdist(x2)
    assert torch.allclose(ld[:, :t + 1], ld2[:, :t + 1], atol=1e-6)
    lp2, _ = fast.logp_fast(x2, y)
    assert torch.allclose(lp[:, :t], lp2[:, :t], atol=1e-6)


def _teacher(rng, cand, k=5):
    """k teacher tokens per position: k-1 of the list candidates and one arbitrary token whose probability is small
    at half of the positions (so that a tail threshold separates the positions)."""
    B, T_ = cand.shape[:2]
    ids = np.zeros((B, T_, k), dtype=np.int64)
    p = np.zeros((B, T_, k), dtype=np.float32)
    for b in range(B):
        for t in range(T_):
            c = cand[b, t].numpy()
            ins = rng.permutation(c)[:k - 1]
            out = int(rng.integers(0, V))
            while out in ins:
                out = int(rng.integers(0, V))
            po = 0.05 if rng.random() < 0.5 else 0.4
            pi = rng.dirichlet(np.ones(k - 1) * 0.5) * (0.92 - po)
            ids[b, t] = np.r_[ins, out]; p[b, t] = np.r_[pi, po]
    p[0, 0] = 0.0                                                # a position without teacher (truncated story)
    p[0, 1, 3:] = 0.0                                            # padded entries
    return torch.from_numpy(ids), torch.from_numpy(p)


def _kl_brute(ld, t_ids, t_p):
    q = ld.exp().gather(2, t_ids)
    q = torch.where(t_p > 0, q, torch.zeros_like(q))
    kl = torch.where(t_p > 0, t_p * (torch.log(t_p.clamp_min(1e-30)) - torch.log(q.clamp_min(1e-30))), torch.zeros_like(t_p)).sum(-1)
    pr = (1 - t_p.sum(-1)).clamp_min(0)
    qr = (1 - q.sum(-1)).clamp_min(1e-8)
    return kl + torch.where(pr > 0, pr * (torch.log(pr.clamp_min(1e-30)) - torch.log(qr)), torch.zeros_like(pr))


def test_kd_loss_exact_and_coarse():
    fast, _, x, y, rng = _models(4)
    t_ids, t_p = _teacher(rng, fast.shortlists(x)[0])
    ld = fast.full_logdist(x)
    lp_ref, _ = fast.logp_fast(x, y)
    lp, kl, in_sl, frac = fast.kd_loss(x, y, t_ids, t_p, tail_eps=0.0)
    ref = _kl_brute(ld, t_ids, t_p)
    assert torch.allclose(lp, lp_ref, atol=2e-5) and torch.allclose(kl, ref, atol=3e-5, rtol=1e-4)
    assert float(kl.detach().min()) > -1e-5 and abs(float(kl[0, 0].detach())) < 1e-6
    # coarse partition: never larger than the exact KL, equal where the tail product was made
    lp2, kl2, _, frac2 = fast.kd_loss(x, y, t_ids, t_p, tail_eps=0.2)
    assert torch.allclose(lp2, lp_ref, atol=2e-5) and frac2 < frac
    assert bool((kl2 <= kl + 1e-5).all()) and float(kl2.detach().min()) > -1e-5
    cand = fast.shortlists(x)[0]
    outside = (~(t_ids[..., :, None] == cand[..., None, :]).any(-1)) & (t_p > 0)
    p_out = torch.where(outside, t_p, torch.zeros_like(t_p)).sum(-1)
    made = (~in_sl) | (p_out >= 0.2)
    assert torch.allclose(kl2[made], kl[made], atol=3e-5, rtol=1e-4) and bool((~made).any())
    # the gradient of the exact KD loss matches the gradient of the brute-force expression
    fast.zero_grad(); kl.mean().backward()
    g1 = [p.grad.clone() for p in fast.parameters() if p.grad is not None]
    fast.zero_grad()
    cand, feat, lev = fast.shortlists(x)
    h = fast.lm.hidden(x)
    head = fast.head_logp(h, cand, feat, lev)
    z = (h @ fast.lm.emb.weight.t()).scatter(2, cand, float("-inf"))
    ldg = (head[..., m:] + torch.log_softmax(z, -1)).scatter(2, cand, head[..., :m])
    _kl_brute(ldg, t_ids, t_p).mean().backward()
    g2 = [p.grad for p in fast.parameters() if p.grad is not None]
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b, atol=3e-6, rtol=3e-4)


def test_engine_reproduces_exact_greedy_with_soft_index():
    fast, ref, x, y, rng = _models(5)
    fast.eval()
    n_tail = 0
    for trial in range(4):
        with torch.no_grad():
            fast.esc.bias.fill_(6.0 if trial % 2 else -6.0)
        W, heads, ew, eb, a, off = ti.load_escape(fast.state_dict())
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        out, tails = ti.generate_escape(prompt, T - 5, m, 0, *W, heads, ew, eb, a, off, *fast.IDX)
        n_tail += tails
        seq = list(prompt)
        for _ in range(T - 5):
            xx = torch.tensor([seq])
            seq.append(int(fast.diagnostics(xx, torch.zeros_like(xx))[4][0, -1]))
        assert list(out) == seq
    assert 0 < n_tail < 4 * (T - 5)
