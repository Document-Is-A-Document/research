"""Tests of implementations/v1_scoring.py (worker v1, anomaly AN5): the two scoring protocols as functions."""
import os, sys
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import v1_scoring as vs  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402

V, D, L, T, M = 50, 16, 1, 16, 8


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    train = rng.integers(0, V, size=6000).astype(np.int32)
    train[::37] = 0                                          # token 0 plays the separator
    IDX = build_index(train, V)
    torch.manual_seed(0)
    model = Head(V, D, L, T, M, IDX, 0, True).eval()
    stream = rng.integers(0, V, size=403).astype(np.int64)
    stream[::29] = 0
    return model, torch.from_numpy(stream)


@pytest.mark.parametrize("n", [16, 17, 23, 24, 31, 32, 40, 100, 401, 402])
def test_eval_plan_charges_every_target_once(n):
    starts, lo = vs.eval_plan(n, T)
    count = np.zeros(n, dtype=int)
    ctx = np.zeros(n, dtype=int)
    for s, l in zip(starts, lo):
        assert 0 <= s and s + T <= n
        count[s + l:s + T] += 1
        ctx[s + l:s + T] = np.arange(l, T) + 1               # tokens of context inside the window
    assert (count == 1).all()
    assert (ctx[T:] >= T // 2 + 1).all()                     # beyond the first window: at least T/2 + 1 tokens of context
    assert (ctx[:T] == np.arange(T) + 1).all()               # the first window is charged in full


def test_eval_plan_is_the_plan_of_06d():
    """the same starts and first charged offsets as the loop in experiments/06d_tinystories_escape.py::evaluate."""
    for n in (16, 39, 40, 41, 402):
        half = T // 2
        starts = list(range(0, n - T + 1, half))
        covered = starts[-1] + T
        lo_of = {s: (0 if s == 0 else half) for s in starts}
        if covered < n:
            starts.append(n - T); lo_of[n - T] = covered - (n - T)
        s2, l2 = vs.eval_plan(n, T)
        assert list(s2) == starts and [lo_of[s] for s in starts] == list(l2)


def test_tokens_since_sep_brute_force():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 5, size=300)
    out = vs.tokens_since_sep(x, 0)
    for j in range(len(x)):
        prev = [i for i in range(j) if x[i] == 0]
        assert out[j] == (j - prev[-1] if prev else -1)
    assert vs.tokens_since_sep(np.array([0, 7, 8, 0, 9]), 0).tolist() == [-1, 1, 2, 3, 1]


def test_ema_matches_the_training_loop():
    xs = [3.0, 2.0, 5.0, 1.0]
    run = 0.0
    for s, x in enumerate(xs):
        run = x if s == 0 else 0.98 * run + 0.02 * x
    assert abs(vs.ema(xs)[-1] - run) < 1e-12 and vs.ema(xs)[0] == 3.0


def test_telescope_sums_to_the_gap():
    steps, total = vs.telescope([("a", 3.3), ("b", 3.1), ("c", 3.25), ("d", 3.0)])
    assert abs(total - 0.3) < 1e-12 and len(steps) == 3
    assert abs(sum(s["difference"] for s in steps) - total) < 1e-12


def test_score_windows_equals_model_logp_and_is_causal(setup):
    model, arr = setup
    starts = np.array([0, 5, 100, 386])
    W = vs.score_windows(model, arr, starts, bs=3)
    for i, s in enumerate(starts):
        x = arr[s:s + T][None]; y = arr[s + 1:s + T + 1][None]
        lp, in_sl, pesc, _, et, need = model.logp(x, y)
        assert np.allclose(W["lp"][i], lp[0].detach().numpy(), atol=1e-6)
        assert (W["in_list"][i] == in_sl[0].numpy()).all() and (W["need_tail"][i] == need[0].numpy()).all()
        assert (W["top1"][i] == (et == y)[0].numpy()).all()
    assert ((W["level_of_true"] >= 0) == W["in_list"]).all()
    assert (W["longest_context"] >= W["level_of_true"]).all()        # the list is filled longest context first
    assert (W["longest_context"][:, 0] <= 1).all() and (W["longest_context"][:, 1] <= 2).all()   # short context at the window start
    # causality: changing tokens after position t of the stream changes nothing charged at or before t
    arr2 = arr.clone(); t = 9
    arr2[t + 2:] = (arr2[t + 2:] + 1) % V                    # inputs 0..t and target t (= token t + 1) unchanged
    W2 = vs.score_windows(model, arr2, np.array([0]))
    assert np.allclose(W["lp"][0, :t + 1], W2["lp"][0, :t + 1], atol=1e-6)
    assert not np.allclose(W["lp"][0, t + 1:], W2["lp"][0, t + 1:], atol=1e-6)


def test_score_stream_charges_like_06d(setup):
    model, arr = setup
    n = len(arr) - 1
    S = vs.score_stream(model, arr)
    assert len(S["lp"]) == n
    # reference: the evaluate() loop of 06d, written out
    half = T // 2
    starts = list(range(0, n - T + 1, half)); covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    ref = np.zeros(n)
    with torch.no_grad():
        for s in starts:
            lp = model.logp(arr[s:s + T][None], arr[s + 1:s + T + 1][None])[0][0].numpy()
            ref[s + lo_of[s]:s + T] = lp[lo_of[s]:]
    assert np.allclose(S["lp"], ref, atol=1e-6)
    assert (S["window_pos"][T:] >= half).all()
    S2 = vs.score_stream(model, arr, skip=half)
    assert len(S2["lp"]) == n - half and np.allclose(S2["lp"], ref[half:], atol=1e-6)
    assert (S2["window_pos"][half:] >= half).all()


def test_probabilities_sum_to_one(setup):
    """the scored quantity is a distribution: sum over the vocabulary of exp(lp) is 1 at every position."""
    model, arr = setup
    x = arr[:T][None]
    tot = torch.zeros(T, dtype=torch.float64)
    with torch.no_grad():
        for w in range(V):
            tot += model.logp(x, torch.full((1, T), w, dtype=torch.long))[0][0].double().exp()
    assert torch.allclose(tot, torch.ones(T, dtype=torch.float64), atol=1e-5)
