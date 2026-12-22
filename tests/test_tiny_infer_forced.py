"""Teacher-forced decoding loops (implementations/tiny_infer_forced.py): the decision recorded at position i must be
the token the corresponding generate* function emits after the same prefix, in every engine and mode, and must
equal the PyTorch model's greedy token; a later token of the text must not change an earlier decision."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tiny_infer_forced as tfo  # noqa: E402
from tiny_lm import LM  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402

V, T, P = 300, 40, 6
_CACHE = {}


def _index():
    if "idx" not in _CACHE:
        rng = np.random.default_rng(7)
        train = np.minimum((rng.pareto(1.1, size=60000)).astype(np.int64), V - 1).astype(np.uint16)   # Zipf-like: contexts repeat
        _CACHE["idx"] = (train, build_index(train, V))
    return _CACHE["idx"]


def _text(seed, n=T):
    train, _ = _index()
    rng = np.random.default_rng(seed)
    s = int(rng.integers(0, len(train) - n))
    seq = train[s:s + n].astype(np.int64)
    noise = rng.random(n) < 0.3                                   # mix in-domain text with random tokens
    seq[noise] = rng.integers(0, V, int(noise.sum()))
    return seq


@pytest.mark.parametrize("d,L", [(64, 1), (64, 2), (128, 2)])
@pytest.mark.parametrize("m", [0, 8])
def test_forced_full_softmax_and_shortlist(d, L, m):
    torch.manual_seed(d + L + m)
    model = LM(V, d, L, T, 0, 0).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    W, heads = ti.load(model.state_dict())
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
    _, IDX = _index()
    S = (IDX[0], IDX[1], IDX[3], IDX[4], IDX[6], IDX[7], IDX[9]); SF = tf.prepare_index(*S)
    seq = _text(d + 10 * L + m)
    ref = tfo.forced_full(seq, P, m, *W, heads, *S)
    assert np.array_equal(ref[:P], seq[:P])
    assert np.array_equal(tfo.forced_full_fast(seq, P, m, *FW, heads, *SF, *SC), ref)
    assert np.array_equal(tfo.forced_full_fast(seq, P, m, *FW, heads, *SF, *tf.NO_SCREEN), ref)
    for i in range(P, T):                                         # the decision after seq[:i] is what generate emits after seq[:i]
        assert ti.generate(seq[:i], 1, m, *W, heads, *S)[-1] == ref[i], i
        assert tf.generate_fast(seq[:i], 1, m, *FW, heads, *SF, *SC)[-1] == ref[i], i
    if m == 0:                                                    # PyTorch greedy tokens, teacher-forced
        with torch.no_grad():
            pt = model(torch.from_numpy(seq)[None])[0].argmax(-1).numpy()
        assert np.array_equal(ref[P:], pt[P - 1:T - 1])
    assert (ref[P:] != seq[P:]).any()                             # decisions are the model's, not a copy of the text


@pytest.mark.parametrize("d,L", [(64, 1), (64, 2), (128, 2)])
def test_forced_escape_all_modes(d, L):
    torch.manual_seed(3 * d + L)
    m = 6
    _, IDX = _index()
    model = Head(V, d, L, T, m, IDX, mem_in=0, prior=True).eval()
    for n_, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.3)
    E = tf.prepare_index_escape(*IDX)
    n_tail = 0
    for trial, bias in enumerate((-9.0, 0.0, 9.0)):               # escape fires on none / some / (almost) all positions
        with torch.no_grad():
            model.esc.bias.fill_(bias)
        W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
        FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
        seq = _text(100 + trial + d + L)
        with torch.no_grad():
            x = torch.from_numpy(seq)[None]
            out = model.logp(x, torch.zeros_like(x))
        pt_exact, pt_head = out[4][0].numpy(), out[3][0].numpy()
        for mode in (0, 1, 2):
            ref, tails = tfo.forced_escape(seq, P, m, mode, *W, heads, ew, eb, a, off, *IDX)
            for SCx in (SC, tf.NO_SCREEN):
                fast, tails_f = tfo.forced_escape_fast(seq, P, m, mode, *FW, heads, ew, eb, a, off, *E, *SCx)
                assert np.array_equal(fast, ref) and tails_f == tails, (mode, bias)
            assert np.array_equal(ref[:P], seq[:P])
            assert np.array_equal(ref[P:], (pt_head if mode == 2 else pt_exact)[P - 1:T - 1]), (mode, bias)   # PyTorch
            for i in range(P, T, 3):
                assert ti.generate_escape(seq[:i], 1, m, mode, *W, heads, ew, eb, a, off, *IDX)[0][-1] == ref[i]
                assert tf.generate_escape_fast(seq[:i], 1, m, mode, *FW, heads, ew, eb, a, off, *E, *SC)[0][-1] == ref[i]
            if mode == 0:
                n_tail += tails
            if mode == 1:
                assert tails == T - P
            if mode == 2:
                assert tails == 0
    assert 0 < n_tail < 3 * (T - P)                               # both branches of the exact rule exercised


def test_forced_decisions_are_causal():
    torch.manual_seed(5)
    m = 6
    _, IDX = _index()
    model = Head(V, 64, 2, T, m, IDX, mem_in=0, prior=True).eval()
    for n_, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.3)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0]); E = tf.prepare_index_escape(*IDX)
    S = (IDX[0], IDX[1], IDX[3], IDX[4], IDX[6], IDX[7], IDX[9]); SF = tf.prepare_index(*S)
    seq = _text(9)
    cut = 20
    seq2 = seq.copy(); seq2[cut:] = (seq2[cut:] + 17) % V          # change the text from position cut on
    # pred[i] depends on seq[:i] only, so pred[: cut + 1] must not move
    a1 = tfo.forced_escape_fast(seq, P, m, 0, *FW, heads, ew, eb, a, off, *E, *SC)[0]
    a2 = tfo.forced_escape_fast(seq2, P, m, 0, *FW, heads, ew, eb, a, off, *E, *SC)[0]
    assert np.array_equal(a1[P:cut + 1], a2[P:cut + 1]) and not np.array_equal(a1[cut + 1:], a2[cut + 1:])
    b1 = tfo.forced_full_fast(seq, P, 0, *FW, heads, *SF, *SC); b2 = tfo.forced_full_fast(seq2, P, 0, *FW, heads, *SF, *SC)
    assert np.array_equal(b1[P:cut + 1], b2[P:cut + 1])
    c1 = tfo.forced_full_fast(seq, P, 8, *FW, heads, *SF, *SC); c2 = tfo.forced_full_fast(seq2, P, 8, *FW, heads, *SF, *SC)
    assert np.array_equal(c1[P:cut + 1], c2[P:cut + 1]) and not np.array_equal(c1[cut + 1:], c2[cut + 1:])
