"""Sampling engine (implementations/tiny_sample.py, worker q9): the compiled distributions are proper and causal,
match the PyTorch models, the compiled greedy path reproduces PyTorch greedy tokens across window slides, and the
two-stage sampler draws from the flat temperature-scaled distribution."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_sample as ts  # noqa: E402
from tiny_lm import LM  # noqa: E402
from escape_lm import Head, build_index, batch_shortlists  # noqa: E402

V, D, L, T, M = 40, 64, 2, 32, 6


def _head(seed=1, esc_bias=None, std=0.4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = rng.integers(0, V, size=6000).astype(np.uint16)
    IDX = build_index(train, V)
    model = Head(V, D, L, T, M, IDX, mem_in=0, prior=True).eval()
    for _, p in model.named_parameters():
        torch.nn.init.normal_(p, std=std)
    if esc_bias is not None:
        with torch.no_grad():
            model.esc.bias.fill_(esc_bias)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    return model, IDX, (W, heads, ew, eb, a, off), rng


def _full(seed=0, std=0.3):
    torch.manual_seed(seed)
    model = LM(V, D, L, T).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=std)
    W, heads = ti.load(model.state_dict())
    return model, W, heads


def test_two_level_distribution_is_proper_and_matches_pytorch():
    model, IDX, (W, heads, ew, eb, a, off), rng = _head(std=0.2)
    x = torch.from_numpy(rng.integers(0, V, size=(3, T)).astype(np.int64))
    y = torch.from_numpy(rng.integers(0, V, size=(3, T)).astype(np.int64))
    with torch.no_grad():
        ref = ts.head_flat_logprobs(model, x)
        lp = model.logp(x, y)[0]
    # the reference flat distribution is the one Head.logp scores with, and it sums to one
    assert torch.allclose(ref.gather(2, y[..., None])[..., 0], lp, atol=1e-5)
    assert torch.allclose(ref.double().exp().sum(-1), torch.ones(3, T, dtype=torch.float64), atol=1e-4)
    for b in range(3):
        mine = ts.escape_seq_logprobs(x[b].numpy(), M, *W, heads, ew, eb, a, off, *IDX)
        assert mine.shape == (T, V)
        assert np.allclose(np.exp(mine).sum(-1), 1.0, atol=1e-9)          # probabilities sum to 1 over the vocabulary
        assert np.allclose(mine, ref[b].numpy(), atol=2e-2, rtol=2e-3)


def test_full_distribution_is_proper_and_matches_pytorch():
    model, W, heads = _full()
    x = torch.randint(0, V, (1, T))
    with torch.no_grad():
        ref = torch.log_softmax(model(x)[0], -1).numpy()
    mine = ts.full_seq_logprobs(x[0].numpy().astype(np.int64), *W, heads)
    assert np.allclose(np.exp(mine).sum(-1), 1.0, atol=1e-9)
    assert np.allclose(mine, ref, atol=2e-2, rtol=2e-3)


def test_causality_of_compiled_distributions():
    """changing tokens after position t must not change any output for positions <= t."""
    model, IDX, (W, heads, ew, eb, a, off), rng = _head()
    fmodel, FW, fheads = _full()
    seq = rng.integers(0, V, size=T).astype(np.int64)
    base_e = ts.escape_seq_logprobs(seq, M, *W, heads, ew, eb, a, off, *IDX)
    base_f = ts.full_seq_logprobs(seq, *FW, fheads)
    for t in (0, 3, 11, T - 2):
        alt = seq.copy()
        alt[t + 1:] = (alt[t + 1:] + 1 + rng.integers(0, V - 1, size=T - t - 1)) % V      # every later token changed
        assert (alt[t + 1:] != seq[t + 1:]).all()
        e = ts.escape_seq_logprobs(alt, M, *W, heads, ew, eb, a, off, *IDX)
        f = ts.full_seq_logprobs(alt, *FW, fheads)
        assert np.array_equal(e[:t + 1], base_e[:t + 1]) and np.array_equal(f[:t + 1], base_f[:t + 1])
        assert not np.allclose(e[t + 1:], base_e[t + 1:]) and not np.allclose(f[t + 1:], base_f[t + 1:])
    # the same for the PyTorch reference of the two-level distribution
    x = torch.from_numpy(seq)[None]
    alt = seq.copy(); alt[12:] = (alt[12:] + 1) % V
    with torch.no_grad():
        r0 = ts.head_flat_logprobs(model, x)[0]
        r1 = ts.head_flat_logprobs(model, torch.from_numpy(alt)[None])[0]
    assert torch.allclose(r0[:12], r1[:12], atol=1e-5) and not torch.allclose(r0[12:], r1[12:], atol=1e-3)


@pytest.mark.parametrize("hop", [16, 8, 31])
def test_compiled_greedy_reproduces_pytorch_two_level_across_window_slides(hop):
    n_tail = n_all = 0
    for trial in range(4):
        model, IDX, (W, heads, ew, eb, a, off), rng = _head(seed=trial + 1, esc_bias=9.0 if trial % 2 else -9.0)
        prompt = rng.integers(0, V, size=5).astype(np.int64)
        n_new = 3 * T                                             # several window slides
        U = np.zeros((n_new, 2))
        out, src, tails = ts.sample_escape(prompt, n_new, M, 0.0, U, -1, hop, *W, heads, ew, eb, a, off, *IDX)
        ref = ts.ref_greedy_escape(model, prompt, n_new, T, hop)
        assert list(out) == ref
        assert len(src) == n_new and set(np.unique(src)) <= {-1, 0, 1, 2, 3}
        n_tail += tails; n_all += n_new
        if trial == 0:                                            # no slide yet: identical to the existing exact greedy engine
            o2, _ = ti.generate_escape(prompt, T - 5, M, 0, *W, heads, ew, eb, a, off, *IDX)
            assert list(o2) == ref[:T]
    assert 0 < n_tail < n_all                                     # both branches of the escape test exercised


def test_compiled_greedy_reproduces_pytorch_full_softmax_across_window_slides():
    model, W, heads = _full()
    rng = np.random.default_rng(5)
    for hop in (16, 5):
        prompt = rng.integers(0, V, size=7).astype(np.int64)
        n_new = 3 * T
        out = ts.sample_full(prompt, n_new, 0.0, np.zeros((n_new, 2)), -1, hop, *W, heads)
        assert list(out) == ts.ref_greedy_full(model, prompt, n_new, T, hop)


@pytest.mark.parametrize("temp", [1.0, 0.7, 1.5])
def test_two_stage_sampler_draws_from_flat_tempered_distribution(temp):
    """For given uniforms the sampler must return the inverse-CDF token of softmax(log P / temp), P = the exact flat
    distribution of the PyTorch model (candidates in list order, then the tail in id order)."""
    model, IDX, (W, heads, ew, eb, a, off), rng = _head(seed=3, esc_bias=1.0, std=0.2)
    n_head = n_tail = n_skip = 0
    for trial in range(6):
        prompt = rng.integers(0, V, size=4 + trial).astype(np.int64)
        x = torch.from_numpy(prompt)[None]
        with torch.no_grad():
            lp = ts.head_flat_logprobs(model, x)[0, -1].double().numpy()
        pt = np.exp((lp - lp.max()) / temp); pt /= pt.sum()
        cand, _, lev = batch_shortlists(x.numpy(), M, V, *IDX)
        cand, lev = cand[0, -1], lev[0, -1]
        edges = np.cumsum(pt[cand])
        tail = pt.copy(); tail[cand] = 0.0
        assert abs(edges[-1] + tail.sum() - 1.0) < 1e-12
        tail_edges = np.cumsum(tail / tail.sum())
        for _ in range(300):
            u1, u2 = rng.random(2)
            if np.abs(edges - u1).min() < 1e-4 or np.abs(tail_edges - u2).min() < 1e-4:
                n_skip += 1
                continue
            out, src, tails = ts.sample_escape(prompt, 1, M, temp, np.array([[u1, u2]]), -1, T // 2, *W, heads, ew, eb, a, off, *IDX)
            if u1 < edges[-1]:
                i = int(np.searchsorted(edges, u1, side="right"))
                assert out[-1] == cand[i] and src[0] == lev[i]
                assert tails == (0 if temp == 1.0 else 1)         # at temp 1 the tail product is computed only on ESC
                n_head += 1
            else:
                assert out[-1] == ts.inv_cdf(tail, u2 * tail.sum()) and src[0] == -1 and tails == 1
                assert out[-1] not in set(cand.tolist())
                n_tail += 1
    assert n_head > 200 and n_tail > 200 and n_skip < 200


def test_two_stage_sampler_frequencies():
    model, IDX, (W, heads, ew, eb, a, off), rng = _head(seed=4, esc_bias=0.5, std=0.2)
    prompt = rng.integers(0, V, size=6).astype(np.int64)
    with torch.no_grad():
        p = ts.head_flat_logprobs(model, torch.from_numpy(prompt)[None])[0, -1].double().exp().numpy()
    n = 20000
    U = rng.random((n, 2))
    cnt = np.zeros(V)
    for i in range(n):
        out, _, _ = ts.sample_escape(prompt, 1, M, 1.0, U[i:i + 1], -1, T // 2, *W, heads, ew, eb, a, off, *IDX)
        cnt[out[-1]] += 1
    assert 0.5 * np.abs(cnt / n - p).sum() < 0.03                 # total variation; ~0.02 expected from sampling noise at V = 40


@pytest.mark.parametrize("temp", [1.0, 0.7])
def test_full_sampler_draws_from_softmax(temp):
    model, W, heads = _full(std=0.15)
    rng = np.random.default_rng(7)
    seen = set()
    for trial in range(5):
        prompt = rng.integers(0, V, size=5 + trial).astype(np.int64)
        with torch.no_grad():
            lg = model(torch.from_numpy(prompt)[None])[0, -1].double().numpy()
        p = np.exp((lg - lg.max()) / temp); p /= p.sum()
        edges = np.cumsum(p)
        for _ in range(200):
            u = rng.random()
            if np.abs(edges - u).min() < 1e-4:
                continue
            out = ts.sample_full(prompt, 1, temp, np.array([[u, 0.0]]), -1, T // 2, *W, heads)
            assert out[-1] == ts.inv_cdf(p, u)
            seen.add(int(out[-1]))
    assert len(seen) > 5


def test_stop_token_determinism_and_prefix_property():
    model, IDX, (W, heads, ew, eb, a, off), rng = _head(seed=2, esc_bias=0.0, std=0.2)
    prompt = rng.integers(0, V, size=5).astype(np.int64)
    n_new = 2 * T
    U = rng.random((n_new, 2))
    out, src, _ = ts.sample_escape(prompt, n_new, M, 1.0, U, -1, T // 2, *W, heads, ew, eb, a, off, *IDX)
    out_b, _, _ = ts.sample_escape(prompt, n_new, M, 1.0, U, -1, T // 2, *W, heads, ew, eb, a, off, *IDX)
    assert list(out) == list(out_b) and len(out) == 5 + n_new and list(out[:5]) == list(prompt)
    U2 = U.copy(); U2[20:] = rng.random((n_new - 20, 2))           # later random numbers cannot change earlier tokens
    out2, _, _ = ts.sample_escape(prompt, n_new, M, 1.0, U2, -1, T // 2, *W, heads, ew, eb, a, off, *IDX)
    assert list(out2[:25]) == list(out[:25]) and list(out2) != list(out)
    stop = int(out[5 + 9])                                         # stop at the first occurrence of this token
    first = int(np.flatnonzero(out[5:] == stop)[0])
    out3, src3, _ = ts.sample_escape(prompt, n_new, M, 1.0, U, stop, T // 2, *W, heads, ew, eb, a, off, *IDX)
    assert list(out3) == list(out[:5 + first + 1]) and out3[-1] == stop and len(src3) == first + 1
    fmodel, FW, fheads = _full(std=0.15)
    f = ts.sample_full(prompt, n_new, 1.0, U, -1, T // 2, *FW, fheads)
    stopf = int(f[5 + 4]); firstf = int(np.flatnonzero(f[5:] == stopf)[0])
    f2 = ts.sample_full(prompt, n_new, 1.0, U, stopf, T // 2, *FW, fheads)
    assert list(f2) == list(f[:5 + firstf + 1])


def test_inv_cdf():
    p = np.array([0.0, 0.25, 0.0, 0.5, 0.25, 0.0])
    assert [ts.inv_cdf(p, u) for u in (0.0, 0.2499, 0.25, 0.7499, 0.75, 0.9999)] == [1, 1, 3, 3, 4, 4]
    assert ts.inv_cdf(p * (1 - 1e-12), 1 - 1e-15) == 4            # rounding leaves u above the total: last token with p > 0


def test_hf_sampling_loop_matches_full_forward():
    """The KV-cache sampling loop used for the published GPT-Neo models draws, for the same uniforms, the tokens that
    inverse-CDF sampling from a full (no cache) forward pass gives; temp 0 is greedy."""
    from transformers import GPTNeoConfig, GPTNeoForCausalLM
    torch.manual_seed(0)
    cfg = GPTNeoConfig(vocab_size=50, max_position_embeddings=64, hidden_size=32, num_layers=2, num_heads=2,
                       attention_types=[[["global", "local"], 1]], window_size=16, intermediate_size=64)
    model = GPTNeoForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(8.0)                                            # sharper distributions than the default init
    rng = np.random.default_rng(0)
    for temp in (1.0, 0.7, 0.0):
        prompt = rng.integers(0, 49, size=6).tolist()
        u = rng.random(20)
        new = ts.sample_hf_causal(model, prompt, 20, temp, u, eos_id=49)
        seq = list(prompt)
        for i, t in enumerate(new):
            with torch.no_grad():
                lg = model(input_ids=torch.tensor([seq])).logits[0, -1].double().numpy()
            if temp == 0.0:
                assert t == int(lg.argmax())
            else:
                p = np.exp((lg - lg.max()) / temp); p /= p.sum()
                edges = np.cumsum(p)
                if np.abs(edges - u[i]).min() > 1e-5:
                    assert t == ts.inv_cdf(p, u[i])
            seq.append(t)
        assert len(new) == 20 or new[-1] == 49


@pytest.mark.parametrize("temp", [1.0, 0.7, 0.0])
def test_head_only_sampler_draws_from_renormalised_head(temp):
    """head_only=1: never a tail token, no tail product, candidates drawn in proportion to head^(1/temp)."""
    model, IDX, (W, heads, ew, eb, a, off), rng = _head(seed=6, esc_bias=2.0, std=0.2)       # P(ESC) is large here
    for trial in range(5):
        prompt = rng.integers(0, V, size=4 + trial).astype(np.int64)
        x = torch.from_numpy(prompt)[None]
        with torch.no_grad():
            lp = ts.head_flat_logprobs(model, x)[0, -1].double().numpy()
        cand, _, lev = batch_shortlists(x.numpy(), M, V, *IDX)
        cand, lev = cand[0, -1], lev[0, -1]
        if temp == 0.0:
            out, src, tails = ts.sample_escape(prompt, 1, M, 0.0, np.zeros((1, 2)), -1, T // 2, *W, heads, ew, eb, a, off, *IDX, 1)
            assert out[-1] == cand[int(np.argmax(lp[cand]))] and tails == 0
            continue
        ph = np.exp((lp[cand] - lp[cand].max()) / temp); ph /= ph.sum()
        edges = np.cumsum(ph)
        for _ in range(200):
            u = rng.random(2)
            if np.abs(edges - u[0]).min() < 1e-4:
                continue
            out, src, tails = ts.sample_escape(prompt, 1, M, temp, u[None], -1, T // 2, *W, heads, ew, eb, a, off, *IDX, 1)
            i = ts.inv_cdf(ph, u[0])
            assert out[-1] == cand[i] and src[0] == lev[i] and tails == 0


def test_hf_top_k_sampling():
    from transformers import GPTNeoConfig, GPTNeoForCausalLM
    torch.manual_seed(1)
    cfg = GPTNeoConfig(vocab_size=50, max_position_embeddings=64, hidden_size=32, num_layers=2, num_heads=2,
                       attention_types=[[["global", "local"], 1]], window_size=16, intermediate_size=64)
    model = GPTNeoForCausalLM(cfg).eval()
    rng = np.random.default_rng(1)
    prompt = rng.integers(0, 49, size=6).tolist()
    u = rng.random(30)
    new = ts.sample_hf_causal(model, prompt, 30, 1.0, u, eos_id=-1, top_k=5)
    seq = list(prompt)
    for i, t in enumerate(new):
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([seq])).logits[0, -1].double().numpy()
        top = np.argsort(-lg)[:5]
        assert t in top
        p = np.zeros_like(lg); p[top] = np.exp(lg[top] - lg[top].max()); p /= p.sum()
        if np.abs(np.cumsum(p) - u[i]).min() > 1e-5:
            assert t == ts.inv_cdf(p, u[i])
        seq.append(t)
    assert len(new) == 30
