"""The incremental draft engine of task p7 (implementations/p7_tiny.py) must reproduce the PyTorch two-level model's exact
greedy tokens, and its drafts must not depend on how the context was reached (cache reuse after accepted / rejected drafts)."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tiny_infer as ti  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402
from p7_tiny import TinyDrafter  # noqa: E402

V, D, L, T, M = 40, 64, 2, 48, 6


def make(seed, esc_bias):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = rng.integers(0, V, size=6000).astype(np.uint16)
    IDX = build_index(train, V)
    model = Head(V, D, L, T, M, IDX, 0, True).eval()
    for _, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.4)
    with torch.no_grad():
        model.esc.bias.fill_(esc_bias)
    return model, IDX, rng


def torch_greedy(model, ctx, n):
    """exact greedy continuation of ctx by the PyTorch model, stopping after token 0."""
    seq = list(ctx); out = []
    with torch.no_grad():
        for _ in range(n):
            x = torch.tensor([seq]); y = torch.zeros_like(x)
            t = int(model.logp(x, y)[4][0, -1])
            out.append(t); seq.append(t)
            if t == 0:
                break
    return out


@pytest.mark.parametrize("esc_bias", [-9.0, 0.0, 9.0])
def test_draft_reproduces_pytorch_exact_greedy(esc_bias):
    model, IDX, rng = make(0, esc_bias)
    dr = TinyDrafter(model.state_dict(), IDX, M)
    tails = 0
    for trial in range(6):
        prompt = rng.integers(2, V, size=7)
        dr.reset(prompt)
        d, conf, sec = dr.draft(20)
        ref = torch_greedy(model, [0] + prompt.tolist(), 20)
        assert d.tolist() == ref
        assert (conf <= 1e-5).all() and len(sec) == len(d)
        if 0 in ref:
            assert ref.index(0) == len(ref) - 1                 # stops after the separator
    tails += dr.tail_evals
    if esc_bias < 0:
        assert tails == 0
    if esc_bias > 0:
        assert tails > 0


def test_same_tokens_as_reference_engine():
    model, IDX, rng = make(1, 0.0)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    for mode in (0, 2):
        dr = TinyDrafter(model.state_dict(), IDX, M, tail_mode=mode)
        for trial in range(5):
            prompt = rng.integers(2, V, size=5)
            ctx = np.concatenate([[0], prompt]).astype(np.int64)
            ref, _ = ti.generate_escape(ctx, 25, M, mode, *W, heads, ew, eb, a, off, *IDX)
            ref = ref[len(ctx):].tolist()
            if 0 in ref:
                ref = ref[:ref.index(0) + 1]
            dr.reset(prompt)
            assert dr.draft(25)[0].tolist() == ref


def test_draft_is_a_pure_function_of_the_context():
    """simulate speculative decoding against a 'target' that sometimes agrees with the drafter: after every pass the
    incremental drafter must give the draft a fresh drafter gives for the same context (cache crop / reuse is correct)."""
    model, IDX, rng = make(2, 0.0)
    inc = TinyDrafter(model.state_dict(), IDX, M)
    fresh = TinyDrafter(model.state_dict(), IDX, M)
    accepted_some = rejected_some = False
    for trial in range(8):
        prompt = rng.integers(2, V, size=6).tolist()
        inc.reset(prompt)
        ctx = list(prompt)
        while len(ctx) < 36:
            k = int(rng.integers(1, 7))
            d = inc.draft(k)[0].tolist()
            fresh.reset(ctx)
            assert fresh.draft(k)[0].tolist() == d
            # the 'target' accepts a random prefix of the draft and then emits its own token
            Lacc = int(rng.integers(0, len(d) + 1))
            own = int(rng.integers(2, V))
            new = d[:Lacc] + [own]
            if 0 in new:
                break
            accepted_some |= Lacc > 0; rejected_some |= Lacc < len(d)
            inc.accept(new)
            ctx += new
    assert accepted_some and rejected_some


def test_rare_ids_become_unk():
    model, IDX, rng = make(3, 0.0)
    a = TinyDrafter(model.state_dict(), IDX, M); b = TinyDrafter(model.state_dict(), IDX, M)
    a.reset([5, 6, V + 100, 7]); b.reset([5, 6, 1, 7])
    assert a.draft(8)[0].tolist() == b.draft(8)[0].tolist()
    a.accept([V + 3, 9]); b.accept([1, 9])
    assert a.draft(8)[0].tolist() == b.draft(8)[0].tolist()


def test_alternative_draft_and_state_afterwards():
    model, IDX, rng = make(4, 0.0)
    a = TinyDrafter(model.state_dict(), IDX, M); fresh = TinyDrafter(model.state_dict(), IDX, M)
    for trial in range(6):
        prompt = rng.integers(2, V, size=6).tolist()
        a.reset(prompt)
        d, _, sec = a.draft(10)
        alt = a.draft_alt(10).tolist()
        assert alt[0] == int(sec[0]) and alt[0] != int(d[0])
        fresh.reset(prompt + [alt[0]])                       # the continuation after the second-best token is greedy
        if alt[0] != 0:
            assert alt[1:] == fresh.draft(9)[0].tolist()
        assert a.draft(10)[0].tolist() == d.tolist()         # the context is unchanged
        a.draft_alt(10)
        new = d[:2].tolist() + [int(rng.integers(2, V))]
        if 0 in new:
            continue
        a.accept(new)                                        # and the cache bookkeeping still holds
        fresh.reset(prompt + new)
        assert a.draft(8)[0].tolist() == fresh.draft(8)[0].tolist()


def test_fast_engine_drafter_gives_the_same_drafts():
    for bias in (-9.0, 0.0, 9.0):
        model, IDX, rng = make(5, bias)
        ref = TinyDrafter(model.state_dict(), IDX, M); fast = TinyDrafter(model.state_dict(), IDX, M, engine="fast")
        for trial in range(5):
            prompt = rng.integers(2, V, size=6).tolist()
            ref.reset(prompt); fast.reset(prompt)
            ctx = list(prompt)
            while len(ctx) < 34:
                k = int(rng.integers(1, 8))
                d, cf, sec = ref.draft(k); d2, cf2, sec2 = fast.draft(k)
                assert d.tolist() == d2.tolist() and sec.tolist() == sec2.tolist()
                assert np.allclose(cf, cf2, atol=2e-3)
                assert ref.draft_alt(k).tolist() == fast.draft_alt(k).tolist()
                new = d[:int(rng.integers(0, len(d) + 1))].tolist() + [int(rng.integers(2, V))]
                if 0 in new:
                    break
                ref.accept(new); fast.accept(new); ctx += new
        assert ref.tail_evals == fast.tail_evals
