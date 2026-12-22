"""Worker p6: distillation loss for the two-level model (implementations/distill_lm.py), the teacher-scoring
alignment (experiments/p6_teacher.py) and the gpt2c helpers (implementations/tinystories_gpt2c.py)."""
import os, sys
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import distill_lm as dl  # noqa: E402
import tiny_infer as ti  # noqa: E402
import tinystories_gpt2c as tg  # noqa: E402
import p6_teacher as pt  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402

V, D_, L, T, M = 40, 32, 2, 16, 6


def make(seed=0, std=0.4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    IDX = build_index(rng.integers(0, V, size=6000).astype(np.uint16), V)
    model = Head(V, D_, L, T, M, IDX, 0, True)
    for _, p in model.named_parameters():
        torch.nn.init.normal_(p, std=std)
    x = torch.from_numpy(rng.integers(0, V, size=(3, T)).astype(np.int64))
    y = torch.from_numpy(rng.integers(0, V, size=(3, T)).astype(np.int64))
    return model, x, y, rng


def flat(model, x):
    cand, feat, lev = dl.shortlists(model, x)
    N = x.numel()
    return model.lm.hidden(x).reshape(N, -1), cand.view(N, M), feat.view(N, M), lev.view(N, M)


def teacher(rng, n, k):
    P = torch.softmax(torch.from_numpy(rng.normal(size=(n, V)) * 2.0), 1).float()
    p, ids = P.topk(k, dim=1)
    return P, ids, p, (1.0 - p.double().sum(1)).clamp_min(0).float()


@pytest.mark.parametrize("dense", [False, True])
def test_logq_is_the_models_exact_distribution(dense):
    model, x, y, _ = make()
    with torch.no_grad():
        ref = model.logp(x, y)[0].reshape(-1)
        h, cand, feat, lev = flat(model, x)
        lq, head = dl.logq(model, h, cand, feat, lev, y.reshape(-1, 1), dense=dense)
        assert torch.allclose(lq[:, 0], ref, atol=2e-5)
        allv = torch.arange(V)[None].expand(x.numel(), V)
        full, _ = dl.logq(model, h, cand, feat, lev, allv, dense=dense)
        assert torch.allclose(full.exp().sum(1), torch.ones(x.numel()), atol=1e-5)          # sums to 1 over the vocabulary
        assert torch.allclose(full.gather(1, y.reshape(-1, 1))[:, 0], ref, atol=2e-5)


def test_plain_loss_and_gradients_equal_head_logp():
    model, x, y, _ = make(1)
    (-model.logp(x, y)[0].mean()).backward()
    ref = {n: p.grad.clone() for n, p in model.named_parameters()}
    ref_loss = float(-model.logp(x, y)[0].mean().detach())
    model.zero_grad()
    loss, ce, kl = dl.loss_backward(model, x, y, 0.0, chunk=7)
    assert abs(loss - ref_loss) < 1e-5 and abs(ce - ref_loss) < 1e-5 and kl == 0.0
    for n, p in model.named_parameters():
        assert torch.allclose(p.grad, ref[n], atol=2e-5, rtol=1e-4), n


def brute(model, x, y, ids, p, rem, w):
    h, cand, feat, lev = flat(model, x)
    allv = torch.arange(V)[None].expand(x.numel(), V)
    q = dl.logq(model, h, cand, feat, lev, allv, dense=True)[0].double().exp()
    qk = q.gather(1, ids)
    kl = (torch.xlogy(p.double(), p.double()) - p.double() * qk.log()).sum(1) + torch.xlogy(rem.double(), rem.double()) - rem.double() * (1 - qk.sum(1)).clamp_min(1e-6).log()
    ce = -q.gather(1, y.reshape(-1, 1))[:, 0].log()
    return ((1 - w) * ce + w * kl).mean(), ce.mean(), kl.mean(), q


@pytest.mark.parametrize("k,w", [(5, 0.5), (12, 0.9), (V, 1.0)])
def test_distillation_loss_and_gradients_equal_brute_force(k, w):
    model, x, y, rng = make(2)
    P, ids, p, rem = teacher(rng, x.numel(), k)
    ref_loss, ref_ce, ref_kl, q = brute(model, x, y, ids, p, rem, w)
    ref_loss.backward()
    ref = {n: p_.grad.clone() for n, p_ in model.named_parameters()}
    model.zero_grad()
    sh = lambda a: a.view(3, T, -1)
    loss, ce, kl = dl.loss_backward(model, x, y, w, sh(ids), sh(p), rem.view(3, T), chunk=11)
    assert abs(loss - float(ref_loss.detach())) < 2e-4 and abs(ce - float(ref_ce.detach())) < 2e-4 and abs(kl - float(ref_kl.detach())) < 2e-4
    for n, p_ in model.named_parameters():
        assert torch.allclose(p_.grad, ref[n], atol=1e-4, rtol=2e-3), n
    if k == V:                                                   # no remainder: the coarsened KL is the full KL
        full = (P.double() * (P.double().log() - q.detach().log())).sum(1).mean()
        assert abs(kl - float(full)) < 2e-4
    assert kl > 0


def test_head_only_distillation_equals_brute_force():
    model, x, y, rng = make(6)
    P, ids, p, rem = teacher(rng, x.numel(), 9)
    w = 0.7
    h, cand, feat, lev = flat(model, x)
    allv = torch.arange(V)[None].expand(x.numel(), V)
    q = dl.logq(model, h, cand, feat, lev, allv, dense=True)[0].double().exp()
    in_head = (ids[:, :, None] == cand[:, None, :]).any(-1)
    assert 0.05 < float(in_head.float().mean()) < 0.95           # both kinds of teacher token occur
    pk, qk = p.double() * in_head, q.gather(1, ids) * in_head
    kl = (torch.xlogy(pk, pk) - pk * torch.where(in_head, qk, torch.ones_like(qk)).log()).sum(1) \
        + torch.xlogy(1 - pk.sum(1), 1 - pk.sum(1)) - (1 - pk.sum(1)) * (1 - qk.sum(1)).log()
    ce = -q.gather(1, y.reshape(-1, 1))[:, 0].log()
    ref_loss = ((1 - w) * ce + w * kl).mean()
    ref_loss.backward()
    ref = {n: p_.grad.clone() for n, p_ in model.named_parameters()}
    model.zero_grad()
    loss, ce2, kl2 = dl.loss_backward(model, x, y, w, ids.view(3, T, -1), p.view(3, T, -1), rem.view(3, T), chunk=10, mode="head")
    assert abs(loss - float(ref_loss.detach())) < 2e-4 and abs(ce2 - float(ce.mean().detach())) < 2e-4 and abs(kl2 - float(kl.mean().detach())) < 2e-4
    for n, p_ in model.named_parameters():
        assert torch.allclose(p_.grad, ref[n], atol=1e-4, rtol=2e-3), n
    full = dl.loss_backward(model, x, y, w, ids.view(3, T, -1), p.view(3, T, -1), rem.view(3, T), backward=False)[2]
    assert 0 < kl2 <= full + 1e-5                                # a coarser partition can only lower the KL


def test_head_escape_cell_distillation_equals_brute_force():
    model, x, y, rng = make(7)
    P, ids, p, rem = teacher(rng, x.numel(), 9)
    w = 0.6
    h, cand, feat, lev = flat(model, x)
    allv = torch.arange(V)[None].expand(x.numel(), V)
    q = dl.logq(model, h, cand, feat, lev, allv, dense=True)[0].double().exp()
    in_head = (ids[:, :, None] == cand[:, None, :]).any(-1)
    pk, qk = p.double() * in_head, q.gather(1, ids)
    q_tail = 1 - q.gather(1, cand).sum(1)                        # the student's mass outside its candidate list = q(ESC)
    kl = (torch.xlogy(pk, pk) - pk * torch.where(in_head, qk, torch.ones_like(qk)).log()).sum(1) \
        + torch.xlogy(1 - pk.sum(1), 1 - pk.sum(1)) - (1 - pk.sum(1)) * q_tail.log()
    ce = -q.gather(1, y.reshape(-1, 1))[:, 0].log()
    ref_loss = ((1 - w) * ce + w * kl).mean()
    ref_loss.backward()
    ref = {n: p_.grad.clone() for n, p_ in model.named_parameters()}
    model.zero_grad()
    loss, ce2, kl2 = dl.loss_backward(model, x, y, w, ids.view(3, T, -1), p.view(3, T, -1), rem.view(3, T), chunk=10, mode="headesc")
    assert abs(loss - float(ref_loss.detach())) < 2e-4 and abs(kl2 - float(kl.mean().detach())) < 2e-4
    for n, p_ in model.named_parameters():
        assert torch.allclose(p_.grad, ref[n], atol=1e-4, rtol=2e-3), n


def test_kl_is_zero_when_teacher_equals_student():
    model, x, y, _ = make(3)
    with torch.no_grad():
        h, cand, feat, lev = flat(model, x)
        allv = torch.arange(V)[None].expand(x.numel(), V)
        q = dl.logq(model, h, cand, feat, lev, allv, dense=True)[0].exp()
        p, ids = q.topk(7, dim=1)
        rem = (1 - p.double().sum(1)).float()
        lq, _ = dl.logq(model, h, cand, feat, lev, ids, dense=True)
        assert dl.kd_terms(lq, p, rem).abs().max() < 1e-5


def test_causality_of_student_probabilities():
    """changing tokens after position t must not change any output for positions <= t."""
    model, x, y, rng = make(4)
    t = 9
    x2 = x.clone(); x2[:, t + 1:] = torch.from_numpy(rng.integers(0, V, size=(3, T - t - 1)))
    ids = torch.from_numpy(rng.integers(0, V, size=(x.numel(), 8)).astype(np.int64))
    with torch.no_grad():
        a = dl.logq(model, *flat(model, x), ids, dense=True)[0].view(3, T, -1)
        b = dl.logq(model, *flat(model, x2), ids, dense=True)[0].view(3, T, -1)
    assert torch.equal(a[:, :t + 1], b[:, :t + 1]) and not torch.equal(a[:, t + 1:], b[:, t + 1:])


def test_engine_reproduces_pytorch_greedy_after_distillation_steps():
    model, x, y, rng = make(5, std=0.3)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(5):
        P, ids, p, rem = teacher(rng, x.numel(), 8)
        opt.zero_grad()
        dl.loss_backward(model, x, y, 0.5, ids.view(3, T, -1), p.view(3, T, -1), rem.view(3, T), chunk=13)
        opt.step()
    model.eval()
    n_tail = 0
    for trial in range(4):
        with torch.no_grad():
            model.esc.bias.fill_(9.0 if trial % 2 else -9.0)
        W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        out, tails = ti.generate_escape(prompt, T - 5, M, 0, *W, heads, ew, eb, a, off, *model.IDX)
        n_tail += tails
        ref = list(prompt)
        with torch.no_grad():
            for _ in range(T - 5):
                xx = torch.tensor([ref])
                ref.append(int(model.logp(xx, torch.zeros_like(xx))[4][0, -1]))
        assert list(out) == ref
    assert 0 < n_tail < 4 * (T - 5)


# ---- teacher scoring: layout and alignment ------------------------------------------------------------------
EOT, NL = tg.GPT2_EOT, tg.GPT2_NL
TOKS = np.array([NL, EOT] + list(range(300, 312)))               # tokens the fake teacher knows
CM = np.array([EOT, -1, 305, NL, 300, 301, 302, 303, 304, 306, 307, 308, 309, 310], dtype=np.int32)   # 311 is NOT compact
NL_C = 3


def fake_teacher(seed=0):
    """a linear 'teacher': hidden state = one-hot(token) + position, logits = tab[token] + 0.05 * position * u."""
    g = torch.Generator().manual_seed(seed)
    tab = torch.randn(len(TOKS), tg.GPT2_VOCAB, generator=g) * 0.5
    tab[:, TOKS] += 6.0                                          # mass on the known tokens
    u = torch.randn(tg.GPT2_VOCAB, generator=g) * 0.3
    row = torch.full((tg.GPT2_VOCAB,), -1, dtype=torch.long); row[torch.from_numpy(TOKS)] = torch.arange(len(TOKS))
    W = torch.cat([tab.t(), u[:, None]], 1)                      # [50257, len(TOKS) + 1]

    def hidden_fn(x):
        h = torch.zeros(x.shape[0], x.shape[1], len(TOKS) + 1)
        h.scatter_(2, row[x][..., None], 1.0)
        h[..., -1] = 0.05 * torch.arange(x.shape[1]).float()[None]
        return h
    logp_after = lambda tok, pos: torch.log_softmax(tab[row[tok]] + 0.05 * pos * u, 0)
    return hidden_fn, pt.Heads(W, CM), logp_after


def compact(lp):
    lc = torch.full((len(CM),), float("-inf"))
    for c, g_ in enumerate(CM):
        if g_ >= 0:
            lc[c] = lp[g_]
    return lc


@pytest.mark.parametrize("layout", ["story", "raw"])
def test_teacher_rows_are_aligned_with_the_stream(layout):
    hidden_fn, heads, logp_after = fake_teacher()
    assert heads.nl_c == NL_C
    rng = np.random.default_rng(0)
    stories = [rng.integers(300, 312, size=n).astype(np.int64) for n in (5, 1, 9, 3, 17, 2, 8)]
    k = 6
    first = pt.first_token_row(hidden_fn, heads, k)
    res = pt.score_stories(hidden_fn, heads, stories, k, layout, first, pos_budget=30, out_chunk=12)
    one = [pt.score_stories(hidden_fn, heads, [s], k, layout, first)[0] for s in stories]
    for s, r, r1 in zip(stories, res, one):
        n = len(s)
        assert r["ids"].shape == (n + 1, k) and r["lpt"].shape == (n + 1,) and r["p"].shape == (n + 1, k)
        for key in ("ids", "p", "rem", "lpt"):                   # batching and padding do not change a story's rows
            assert np.allclose(r[key].astype(np.float64), r1[key].astype(np.float64), atol=1e-5), key
        for j in range(n + 1):                                   # row j: target s_{j+1} (j < n) or SEP (j = n)
            if layout == "raw":                                  # inputs EOT NL s_1..s_n NL
                prev, pos, e_pos = ([NL] + list(s))[j], j + 1, n + 2
            else:                                                # inputs s_1..s_n NL; s_1 from the fixed EOT NL row
                prev, pos, e_pos = (NL, 1, n) if j == 0 else (s[j - 1], j - 1, n)
            lp = logp_after(prev, pos)
            lc = compact(lp)
            if j < n:
                want = lp[s[j]]
            else:                                                # end of story: "\n" then <|endoftext|> -> one SEP
                e = logp_after(NL, e_pos)[EOT].exp()
                lc[0] = torch.log(lp[EOT].exp() + lp[NL].exp() * e); lc[NL_C] = torch.log(lp[NL].exp() * (1 - e))
                want = lc[0]
            assert abs(float(r["lpt"][j]) - float(want)) < 1e-4, (layout, j)
            v, i = lc.topk(k)
            assert list(r["ids"][j]) == list(i.numpy()) and np.allclose(r["p"][j], v.exp().numpy(), atol=1e-5)
            assert abs(float(r["rem"][j]) - float(1 - v.exp().double().sum())) < 1e-5
            assert 1 not in r["ids"][j]                          # UNK is never a teacher token
            assert abs(float(r["nlmass"][j]) - float(lc[NL_C].exp())) < 1e-5


def test_teacher_bare_layout_and_causality():
    hidden_fn, heads, logp_after = fake_teacher(1)
    rng = np.random.default_rng(1)
    stories = [rng.integers(300, 312, size=n).astype(np.int64) for n in (5, 1, 9, 3, 17)]
    bare = pt.score_stories(hidden_fn, heads, stories, 4, "bare", None, pos_budget=30, out_chunk=12)
    for s, r in zip(stories, bare):                              # the story alone, targets s_2.. only
        assert r["lpt"].shape == (len(s) - 1,)
        for j in range(len(s) - 1):
            assert abs(float(r["lpt"][j]) - float(logp_after(s[j], j)[s[j + 1]])) < 1e-4
    first = pt.first_token_row(hidden_fn, heads, 4)
    full = pt.score_stories(hidden_fn, heads, stories, 4, "story", first)
    for s, r, rb in zip(stories, full, bare):                    # story layout = bare layout on targets s_2..s_n
        assert np.allclose(r["lpt"][1:len(s)], rb["lpt"], atol=1e-5) and (r["ids"][1:len(s)] == rb["ids"]).all()
    s2 = [s.copy() for s in stories]
    s2[2][6:] = 300 + (s2[2][6:] - 299) % 12                     # change story 2 from its 7th token on
    r2 = pt.score_stories(hidden_fn, heads, s2, 4, "story", first)[2]
    assert np.array_equal(r2["ids"][:7], full[2]["ids"][:7]) and np.allclose(r2["p"][:7], full[2]["p"][:7])   # targets s_1..s_7
    assert not np.allclose(r2["p"][7:], full[2]["p"][7:])


def test_grad_slice_is_whole_stories_after_the_index():
    rng = np.random.default_rng(0)
    tr = rng.integers(2, 30, size=5000).astype(np.uint16)
    tr[rng.choice(5000, 200, replace=False)] = 0
    a, b = tg.grad_slice(1000, 3000, tr)
    assert 1000 <= a < b <= 4000 and tr[a - 1] == 0 and tr[b - 1] == 0
    assert a - 1000 <= 200 and 4000 - b <= 200
    starts, lens = tg.story_bounds(tr[a:b])
    seg = tr[a:b]
    assert (seg[starts + lens] == 0).all() and int((lens + 1).sum()) == b - a
    assert all((seg[s:s + l] != 0).all() for s, l in zip(starts, lens))


# ---- duplicate-free slices and evaluation groups (contamination notice) ---------------------------------------
def test_dedup_helpers_and_story_membership():
    import p6_dedup as pd
    assert pd.key("Once   upon\na Time.") == pd.key("once upon a time.") != pd.key("once upon a time")
    assert pd.key("abc def ghi", 5) == pd.key("ABC DExyz", 5)
    keys = [5, 7, 5, 9, 7, 5, 1]
    first = pd.first_occurrence_flags(keys)
    assert list(first) == [True, True, False, True, False, False, True]
    lens = np.array([3, 1, 2, 0, 4, 1, 2])
    stream = np.concatenate([np.r_[np.full(l, j + 2), 0] for j, l in enumerate(lens)])     # story j = tokens j+2, then SEP
    mask = pd.token_mask(lens, first)
    kept = stream[mask]
    assert len(mask) == len(stream) and list(kept) == [2, 2, 2, 0, 3, 0, 0, 8, 8, 0]      # stories 0, 1, 3 (empty), 6
    assert kept[-1] == 0 and (stream[np.flatnonzero(mask)] == kept).all()
    ev = np.r_[0, stream]                                                                   # SEP story SEP ...
    so = tg.eval_story_of(ev)
    assert len(so) == len(stream) and so[0] == 0 and so[-1] == len(lens) - 1
    for j, l in enumerate(lens):                                                            # a story's tokens and its separator
        assert (so == j).sum() == l + 1
