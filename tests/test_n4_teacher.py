"""Task n4: the batched teacher pass (implementations/n4_teacher.py) against the HF GPT-Neo module on a small random
model: hidden states (also for sequences longer than the local-attention window), the cached-key probe against a
brute-force forward pass of the extended prefix, the SEP/NL mapping, and that the mapped distribution sums to 1."""
import os, sys
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
transformers = pytest.importorskip("transformers")
from n4_teacher import NeoTeacher, EOT, NL  # noqa: E402

VG = 50257


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = transformers.GPTNeoConfig(vocab_size=VG, hidden_size=32, num_layers=4, num_heads=4, max_position_embeddings=128,
                                    attention_types=[[["global", "local"], 2]], window_size=8, intermediate_size=None)
    hf = transformers.GPTNeoForCausalLM(cfg).eval()
    with torch.no_grad():                                   # default init is tiny: make attention and outputs non-trivial
        for n, p in hf.named_parameters():
            if p.dim() >= 2:
                p.mul_(8.0)
            else:
                p.add_(0.2 * torch.randn_like(p))
    # compact vocabulary: SEP, UNK, then 300 GPT-2 ids including NL
    rng = np.random.default_rng(0)
    used = rng.choice(np.setdiff1d(np.arange(1000), [NL]), 299, replace=False)
    cmap = np.concatenate([[EOT, -1], [NL], used]).astype(np.int32)
    return hf, NeoTeacher(hf, cmap), cmap


def _stories(cmap, rng, n_st, lo, hi, p_nl=0.05):
    toks = cmap[3:]
    out = []
    for _ in range(n_st):
        s = rng.choice(toks, int(rng.integers(lo, hi)))
        s[1:-1][rng.random(len(s) - 2) < p_nl] = NL          # some newlines inside the story
        out.append(s.astype(np.int64))
    return out


def test_forward_matches_hf_including_local_window(model):
    hf, te, cmap = model
    rng = np.random.default_rng(1)
    ids = torch.from_numpy(rng.choice(cmap[2:], (3, 40))).long()      # 40 > window 8: local layers differ from global
    with torch.no_grad():
        ref = hf.transformer(input_ids=ids).last_hidden_state
        ref_logits = hf(input_ids=ids).logits
    h, _ = te.forward(ids)
    assert torch.allclose(h, ref, atol=2e-4, rtol=1e-4), float((h - ref).abs().max())
    z = te.compact_logits(h.reshape(-1, te.d))
    assert torch.allclose(z[:, 2:], ref_logits.reshape(-1, VG)[:, torch.from_numpy(cmap[2:]).long()], atol=2e-3, rtol=1e-4)
    # causality of the own forward pass: changing later tokens leaves earlier hidden states unchanged
    ids2 = ids.clone(); ids2[:, 25:] = torch.from_numpy(rng.choice(cmap[2:], (3, 15))).long()
    h2, _ = te.forward(ids2)
    assert torch.equal(h[:, :25], h2[:, :25]) or torch.allclose(h[:, :25], h2[:, :25], atol=1e-6)


def test_probe_matches_brute_force(model):
    hf, te, cmap = model
    rng = np.random.default_rng(2)
    ids = torch.from_numpy(rng.choice(cmap[2:], (4, 30))).long()
    h, caches = te.forward(ids, keep_cache=True)
    rows = torch.tensor([0, 1, 2, 3, 3, 0]); pos = torch.tensor([0, 5, 12, 28, 9, 20])
    hp = te.probe(caches, rows, pos)
    for i in range(len(rows)):
        ext = torch.cat([ids[rows[i], :pos[i] + 1], torch.tensor([NL])])[None]
        with torch.no_grad():
            ref = hf.transformer(input_ids=ext).last_hidden_state[0, -1]
        assert torch.allclose(hp[i], ref, atol=3e-4, rtol=1e-4), (i, float((hp[i] - ref).abs().max()))


def _reference_dist(hf, cmap, story, i, c_nl):
    """student-token distribution after s_1..s_{i+1} of `story`, by brute force with the HF module."""
    inv = torch.from_numpy(np.where(cmap < 0, 0, cmap)).long()
    pre = torch.tensor([EOT, NL] + list(story[:i + 1]))[None]
    with torch.no_grad():
        z = hf(input_ids=pre).logits[0, -1][inv]
        z[1] = float("-inf")
        p = torch.softmax(z.double(), -1)
        z2 = hf(input_ids=torch.cat([pre, torch.tensor([[NL]])], 1)).logits[0, -1][inv]
        z2[1] = float("-inf")
        r = torch.softmax(z2.double(), -1)[0]
    q = p.clone()
    if story[i] == NL:                                       # the student saw an inner newline: no direct EOT, renormalise
        q[0] = r * p[c_nl]
        q[c_nl] = (1 - r) * p[c_nl]
        return q / (1 - p[0])
    q[0] = p[0] + r * p[c_nl]
    q[c_nl] = (1 - r) * p[c_nl]
    return q


def test_student_token_mapping(model):
    hf, te, cmap = model
    rng = np.random.default_rng(3)
    st = _stories(cmap, rng, 6, 5, 30, p_nl=0.15)
    out, stats = te.score_stories(st, K=8, probe_min=0.0, return_full=True)       # probe_min=0: every position exact
    assert stats["positions"] == sum(len(s) for s in st)
    n_inner = [0]
    for b, s in enumerate(st):
        full = out[b]["full"].double()
        assert torch.allclose(full.sum(-1), torch.ones(len(s), dtype=torch.float64), atol=1e-5)
        assert float(full[:, 1].abs().max()) == 0.0                              # UNK
        inner = [int(i) for i in np.flatnonzero(s == NL)[:2]]   # positions after an inner newline, if any
        n_inner[0] += len(inner)
        for i in [0, len(s) // 2, len(s) - 1] + inner:
            ref = _reference_dist(hf, cmap, s, i, te.c_nl)
            assert torch.allclose(full[i], ref, atol=2e-5, rtol=2e-3), (b, i, float((full[i] - ref).abs().max()))
        # the true next student token: s_{i+1} in compact ids, SEP after the last token
        nxt = np.r_[te.inv[s[1:]], 0]
        assert np.allclose(out[b]["p_true"], full[np.arange(len(s)), nxt].numpy(), rtol=1e-6)
        # top-K is the K largest of the mapped distribution, in order
        tp, ti = torch.topk(out[b]["full"], 8, dim=-1)
        assert np.allclose(out[b]["p"], tp.numpy(), rtol=1e-4, atol=1e-7)
        clear = np.r_[np.diff(-tp.numpy(), axis=1) > 1e-6, ] if False else (np.abs(np.diff(tp.numpy(), axis=1)) > 1e-6)
        same = out[b]["ids"] == ti.numpy().astype(np.uint16)
        ok = np.ones_like(same); ok[:, :-1] &= clear; ok[:, 1:] &= clear; ok[:, -1] = False     # no near-ties, not the cut
        assert np.all(same[ok]) and same.mean() > 0.9
        # stored probabilities are those of the stored ids in the mapped distribution
        assert np.allclose(np.take_along_axis(out[b]["full"].numpy(), out[b]["ids"].astype(np.int64), 1), out[b]["p"], rtol=1e-4, atol=1e-7)
    assert n_inner[0] >= 3
    # with a threshold, only positions with p(NL) <= threshold may differ, and by at most that much mass
    out2, stats2 = te.score_stories(st, K=8, probe_min=0.02, return_full=True)
    assert stats2["probes"] <= stats["probes"]
    for b in range(len(st)):
        assert float((out2[b]["full"] - out[b]["full"]).abs().max()) <= 0.02 + 1e-6


def test_batching_does_not_change_results(model):
    hf, te, cmap = model
    rng = np.random.default_rng(4)
    st = _stories(cmap, rng, 5, 4, 40)
    a, _ = te.score_stories(st, K=8, return_full=True)
    for b, s in enumerate(st):
        one, _ = te.score_stories([s], K=8, return_full=True)
        assert torch.allclose(one[0]["full"], a[b]["full"], atol=2e-5, rtol=1e-3)


def test_first_token_distribution(model):
    hf, te, cmap = model
    inv = torch.from_numpy(np.where(cmap < 0, 0, cmap)).long()
    with torch.no_grad():
        z = hf(input_ids=torch.tensor([[EOT, NL]])).logits[0, -1][inv]
    z[1] = float("-inf")
    assert torch.allclose(te.first_token_dist(), torch.softmax(z, -1), atol=1e-6, rtol=1e-3)


def test_first_token_distribution_marginalised_over_whitespace(model):
    hf, te, cmap = model
    ws = [int(NL), int(cmap[3])]                              # treat two tokens as "whitespace-only"
    inv = torch.from_numpy(np.where(cmap < 0, 0, cmap)).long()

    def dist(ctx):
        with torch.no_grad():
            z = hf(input_ids=torch.tensor([ctx])).logits[0, -1][inv].double()
        z[1] = float("-inf")
        return torch.softmax(z, -1)
    wc = [int(te.inv[g]) for g in ws]
    ref = torch.zeros(len(cmap), dtype=torch.float64)

    def rec(ctx, w, depth):
        p = dist(ctx)
        if depth < 3:
            for g, c in zip(ws, wc):
                rec(ctx + [g], w * float(p[c]), depth + 1)
        q = p.clone(); q[wc] = 0
        ref.add_(w * q)
    rec([EOT, NL], 1.0, 0)
    ref = ref / ref.sum()
    te._first = None
    got = te.first_token_dist(ws, max_depth=4, min_path=0.0)
    assert abs(float(got.sum()) - 1.0) < 1e-5 and float(got[wc].abs().max()) == 0.0
    assert torch.allclose(got.double(), ref, atol=1e-6, rtol=2e-3)
    te._first = None
    assert not torch.allclose(te.first_token_dist(), got)     # the unmarginalised one is a different distribution
    te._first = None
