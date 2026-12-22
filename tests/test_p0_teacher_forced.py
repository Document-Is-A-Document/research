"""Worker p0: the teacher-forced compiled paths (implementations/tiny_infer_tf.py), the GPT-Neo engine with local
attention (implementations/gptneo_engine.py) and the per-story grouping (implementations/p0_common.py).

Required of new decoding code: it reproduces the PyTorch model's greedy tokens; it is causal (changing tokens after
position t does not change any output for positions <= t); every target is predicted exactly once.
"""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tiny_infer_tf as tt  # noqa: E402
import p0_common as pc  # noqa: E402
import tinystories_common as tc  # noqa: E402
from tiny_lm import LM  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402


def _windows_06d(n, T, half):
    """the window list of experiments/06d_tinystories_escape.py::evaluate, verbatim."""
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    return [(s, lo_of[s], T) for s in starts]


@pytest.mark.parametrize("n,T", [(128, 128), (129, 128), (200, 128), (1000, 128), (1087, 128), (333, 32), (64, 32), (97, 32)])
def test_windows_are_those_of_the_evaluation_and_cover_every_target_once(n, T):
    W = tt.windows(n, T, T // 2)
    assert [tuple(int(v) for v in r) for r in W] == _windows_06d(n, T, T // 2)
    for stride in (T // 2, T, T // 4):
        seen = np.zeros(n, dtype=np.int64)
        for s, lo, wl in tt.windows(n, T, stride):
            assert 0 <= s and s + wl <= n and wl <= T
            seen[s + lo:s + wl] += 1
            if s > 0:
                assert lo >= T - stride                      # every prediction of a later window has >= T - stride tokens of context
        assert (seen == 1).all()
    assert [tuple(int(v) for v in r) for r in tt.windows(T - 5, T, T // 2)] == [(0, 0, T - 5)]


def _torch_tf(fn, arr, T, stride):
    """reference: the PyTorch model over the same windows; fn(x) -> list of [1, wl] token tensors."""
    n = len(arr) - 1
    outs = None
    for s, lo, wl in tt.windows(n, T, stride):
        x = torch.from_numpy(arr[s:s + wl])[None]
        with torch.no_grad():
            res = fn(x)
        if outs is None:
            outs = [np.full(n, -1, dtype=np.int64) for _ in res]
        for o, r in zip(outs, res):
            o[s + lo:s + wl] = r[0, lo:].numpy()
    return outs


@pytest.mark.parametrize("stride_div", [2, 1])
def test_teacher_forced_two_level_matches_pytorch_both_engines(stride_div):
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    V, d, L, T, m = 60, 64, 2, 32, 6
    train = np.minimum(rng.pareto(1.1, size=8000).astype(np.int64), V - 1).astype(np.uint16)
    IDX = build_index(train, V)
    E = tf.prepare_index_escape(*IDX)
    model = Head(V, d, L, T, m, IDX, 0, True).eval()
    for _, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.4)
    arr = np.minimum(rng.pareto(1.1, size=230).astype(np.int64), V - 1)
    stride = T // stride_div
    n_tail_total, n_pos = 0, 0
    for bias in (-9.0, 0.0, 9.0):                           # escape fires on none / some / (almost) all positions
        with torch.no_grad():
            model.esc.bias.fill_(bias)
        W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
        FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
        exact, head = _torch_tf(lambda x: (lambda r: (r[4], r[3]))(model.logp(x, torch.zeros_like(x))), arr, T, stride)
        p0, tails0, steps0 = tt.tf_escape_ref(arr, stride, m, 0, *W, heads, ew, eb, a, off, *IDX)
        assert (p0 >= 0).all() and list(p0) == list(exact)                       # compiled exact greedy == PyTorch
        p1, tails1, _ = tt.tf_escape_ref(arr, stride, m, 1, *W, heads, ew, eb, a, off, *IDX)
        assert list(p1) == list(exact) and tails1 == len(arr) - 1                # always-tail: same tokens
        p2, tails2, _ = tt.tf_escape_ref(arr, stride, m, 2, *W, heads, ew, eb, a, off, *IDX)
        assert list(p2) == list(head) and tails2 == 0                            # head-only == PyTorch head-only
        for sc in (tf.NO_SCREEN, SC):
            for mode, ref, nt in ((0, p0, tails0), (1, p1, tails1), (2, p2, tails2)):
                q, tl, st = tt.tf_escape_fast(arr, stride, m, mode, *FW, heads, ew, eb, a, off, *E, *sc)
                assert list(q) == list(ref) and tl == nt and st == steps0
        expect_steps = sum(int(wl) for _, _, wl in tt.windows(len(arr) - 1, T, stride))
        assert steps0 == expect_steps
        n_tail_total += tails0; n_pos += len(arr) - 1
        # causality: changing the tokens after position t changes no prediction up to t
        t_cut = 117
        arr2 = arr.copy(); arr2[t_cut + 1:] = (arr2[t_cut + 1:] + 7) % V
        for fn in (lambda z: tt.tf_escape_ref(z, stride, m, 0, *W, heads, ew, eb, a, off, *IDX)[0],
                   lambda z: tt.tf_escape_fast(z, stride, m, 0, *FW, heads, ew, eb, a, off, *E, *SC)[0]):
            assert list(fn(arr2)[:t_cut + 1]) == list(p0[:t_cut + 1])
    assert 0 < n_tail_total < n_pos                          # both branches exercised


@pytest.mark.parametrize("stride_div", [2, 1])
def test_teacher_forced_full_softmax_matches_pytorch_both_engines(stride_div):
    torch.manual_seed(5)
    rng = np.random.default_rng(5)
    V, d, L, T = 70, 64, 2, 32
    model = LM(V, d, L, T).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.3)
    arr = rng.integers(0, V, size=200).astype(np.int64)
    stride = T // stride_div
    W, heads = ti.load(model.state_dict())
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
    ref, = _torch_tf(lambda x: (model(x).argmax(-1),), arr, T, stride)
    p, _, steps = tt.tf_full_ref(arr, stride, *W, heads)
    assert list(p) == list(ref)
    for sc in (tf.NO_SCREEN, SC):
        q, _, st = tt.tf_full_fast(arr, stride, *FW, heads, *sc)
        assert list(q) == list(ref) and st == steps
    arr2 = arr.copy(); arr2[101:] = (arr2[101:] + 3) % V
    assert list(tt.tf_full_ref(arr2, stride, *W, heads)[0][:101]) == list(p[:101])
    assert list(tt.tf_full_fast(arr2, stride, *FW, heads, *SC)[0][:101]) == list(p[:101])
    # the first window is the free-running engine's teacher-forced twin: same tokens as generate() fed step by step
    e = np.zeros(1, dtype=np.uint64); z = np.zeros(1, dtype=np.int32)
    for t in (4, 17, 30):
        g = ti.generate(arr[:t + 1], 1, 0, *W, heads, e, z, e, z, e, z, np.zeros(1, dtype=np.int32))
        assert int(g[-1]) == int(p[t])


def test_gptneo_engine_matches_pytorch_including_local_attention():
    transformers = pytest.importorskip("transformers")
    import gptneo_engine as ge
    torch.manual_seed(11)
    cfg = transformers.GPTNeoConfig(vocab_size=120, max_position_embeddings=64, hidden_size=32, num_layers=4, num_heads=2,
                                    attention_types=[[["global", "local"], 2]], window_size=8, intermediate_size=None,
                                    resid_dropout=0.0, embed_dropout=0.0, attention_dropout=0.0)
    model = transformers.GPTNeoForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.25)
        model.lm_head.weight = model.transformer.wte.weight      # tied, as in the published models
    W, heads, local, window = ge.load(model)
    assert list(local) == [0, 1, 0, 1] and window == 8
    rng = np.random.default_rng(11)
    seq = rng.integers(0, 120, size=40).astype(np.int64)        # 40 > window: the local layers really are local
    with torch.no_grad():
        ref = model(input_ids=torch.from_numpy(seq)[None]).logits[0].numpy()
    mine = ge.logits_tf(seq, *W, heads, local, window)
    scale = max(1.0, float(np.abs(ref).max()))
    assert np.abs(mine - ref).max() <= 2e-3 * scale
    assert (mine.argmax(-1) == ref.argmax(-1)).all()
    glob = ge.logits_tf(seq, *W, heads, local, 10 ** 6)          # without the window the engine must NOT match
    assert np.abs(glob[:8] - ref[:8]).max() <= 2e-3 * scale and np.abs(glob[8:] - ref[8:]).max() > 1e-2 * scale
    pred = ge.teacher_forced(seq, *W, heads, local, window)
    assert list(pred) == list(ref.argmax(-1)[:-1])
    seq2 = seq.copy(); seq2[21:] = (seq2[21:] + 5) % 120         # causality
    assert list(ge.teacher_forced(seq2, *W, heads, local, window)[:21]) == list(pred[:21])
    out = ge.generate(seq[:6], 30, *W, heads, local, window)     # greedy continuation vs PyTorch, beyond the window
    r = list(seq[:6])
    with torch.no_grad():
        for _ in range(30):
            r.append(int(model(input_ids=torch.tensor([r])).logits[0, -1].argmax()))
    assert list(out) == r


def test_group_bits_partitions_the_stream_and_agrees_with_split_bits():
    rng = np.random.default_rng(0)
    sep, parts, nbytes = 0, [np.array([0])], []
    for k in range(9):
        n = int(rng.integers(1, 12))
        parts.append(np.r_[rng.integers(1, 50, size=n), 0]); nbytes.append(4 * n + k)
    arr = np.concatenate(parts).astype(np.int64)
    nbytes = np.array(nbytes)
    lp = -rng.random(len(arr) - 1) * 5
    st = pc.story_of_target(arr, sep)
    assert st[0] == 0 and st[-1] == 8 and (np.diff(st) >= 0).all()
    whole = pc.group_bits(arr, sep, lp, nbytes, np.ones(9, bool), {"x": np.ones(len(lp))})
    ref = tc.split_bits(lp, arr[1:], sep, int(nbytes.sum()), arr[:-1])
    for k in ("bits_per_byte_excl_first_token", "bits_per_byte_content", "bits_per_byte_incl_end_of_story"):
        assert abs(whole[k] - ref[k]) < 1e-12
    assert whole["x_tokens_2on"] == 1.0 and whole["tokens_scored"] == len(lp)
    mask = np.array([1, 0, 0, 1, 1, 0, 1, 0, 0], bool)
    a, b = pc.group_bits(arr, sep, lp, nbytes, mask), pc.group_bits(arr, sep, lp, nbytes, ~mask)
    for k in ("bits_per_byte_excl_first_token", "bits_per_byte_content", "bits_per_byte_incl_end_of_story"):
        tot = a[k] * a["utf8_bytes"] + b[k] * b["utf8_bytes"]
        assert abs(tot - whole[k] * whole["utf8_bytes"]) < 1e-9
    assert a["stories"] == 4 and b["stories"] == 5 and a["tokens_scored"] + b["tokens_scored"] == len(lp)
    # a story's numbers depend only on its own tokens' scores
    lp2 = lp.copy(); lp2[st == 1] -= 3.0
    assert pc.group_bits(arr, sep, lp2, nbytes, mask) == a
    assert pc.group_bits(arr, sep, lp, nbytes, np.zeros(9, bool)) == {"stories": 0}
