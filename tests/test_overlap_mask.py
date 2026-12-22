"""Unit tests for implementations/overlap_mask.py, checked against a brute-force reference.

Run: .venv/bin/python -m pytest tests/test_overlap_mask.py -q
"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import overlap_mask as om  # noqa: E402
from overlap_mask import overlap_mask, TrainWindowIndex, spans, window_hashes  # noqa: E402


def brute(train, test, n):
    """reference: python set of tuples."""
    seen = {tuple(train[i:i + n]) for i in range(len(train) - n + 1)}
    mask = np.zeros(len(test), dtype=bool)
    for s in range(len(test) - n + 1):
        if tuple(test[s:s + n]) in seen:
            mask[s:s + n] = True
    return mask


def make(seed, n_train=4000, n_test=600, vocab=5, copies=((100, 50, 40), (900, 300, 25))):
    """random streams over a small vocabulary plus explicit copies (train_start, test_start, length)."""
    rng = np.random.default_rng(seed)
    train = rng.integers(0, vocab, n_train).astype(np.uint16)
    test = rng.integers(0, vocab, n_test).astype(np.uint16)
    for a, b, ln in copies:
        test[b:b + ln] = train[a:a + ln]
    return train, test


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 16, 32])
def test_matches_brute_force(seed, n):
    train, test = make(seed)
    ref = brute(train.tolist(), test.tolist(), n)
    got, info = overlap_mask(train, test, n, return_info=True)
    assert got.dtype == bool and got.shape == test.shape
    assert np.array_equal(got, ref)
    assert info["hash_collisions"] == 0 and info["covered_tokens"] == int(ref.sum())
    # the recorded train position really holds each matched window
    for s, p in zip(info["match_starts"][:50], info["train_pos"][:50]):
        assert np.array_equal(test[s:s + n], train[p:p + n])
    assert np.array_equal(TrainWindowIndex(train, n).mask(test), ref)


@pytest.mark.parametrize("chunk", [1, 7, 64, 1000, 1 << 20])
def test_chunking_does_not_change_the_answer(chunk):
    train, test = make(11)
    ref = brute(train.tolist(), test.tolist(), 6)
    assert np.array_equal(overlap_mask(train, test, 6, chunk=chunk), ref)
    assert np.array_equal(TrainWindowIndex(train, 6, chunk=chunk).mask(test), ref)


def test_window_hash_depends_only_on_window_content():
    rng = np.random.default_rng(0)
    tok = rng.integers(0, 50, 3000)
    table = om._table(50)
    full = window_hashes(tok, 9, table)
    assert len(full) == len(tok) - 8
    for lo, hi in ((0, 10), (17, 400), (2500, 5000), (2991, 2992)):
        assert np.array_equal(window_hashes(tok, 9, table, lo, hi), full[lo:min(hi, len(full))])
    tok2 = np.r_[rng.integers(0, 50, 123), tok[700:760]]          # same 60 tokens at another offset
    assert np.array_equal(window_hashes(tok2, 9, table)[123:], full[700:752])
    assert len(np.unique(full)) == len({tuple(tok[i:i + 9]) for i in range(len(tok) - 8)})


def test_exact_boundaries():
    # train = 0..99; test holds train[10:50] (40 tokens) between fillers that never occur in train.
    train = np.arange(100, dtype=np.int64)
    test = np.r_[np.full(7, 500), np.arange(10, 50), np.full(9, 501)]
    for n in (8, 32, 40):
        m = overlap_mask(train, test, n)
        assert m.sum() == 40 and m[7] and m[46] and not m[6] and not m[47]
        assert spans(m).tolist() == [[7, 47]]
    assert not overlap_mask(train, test, 41).any()               # the copy is only 40 long
    # a window shorter than n at the very start / end of test still counts when it is a full window
    test2 = np.r_[np.arange(60, 92), [777]]
    assert overlap_mask(train, test2, 32).tolist() == [True] * 32 + [False]


def test_degenerate_inputs():
    train = np.arange(50, dtype=np.uint16)
    assert overlap_mask(train, np.arange(5, dtype=np.uint16), 32).tolist() == [False] * 5     # test shorter than n
    assert not overlap_mask(np.arange(5), np.arange(100), 32).any()                           # train shorter than n
    assert overlap_mask(train, train.copy(), 32).all()                                        # identical streams
    assert overlap_mask(train, np.empty(0, dtype=np.uint16), 4).shape == (0,)
    assert spans(np.zeros(0, dtype=bool)).shape == (0, 2)
    with pytest.raises(ValueError):
        overlap_mask(train, train, 0)
    with pytest.raises(ValueError):
        overlap_mask(np.array([-1, 2, 3]), np.array([1, 2, 3]), 2)


def test_dtypes_and_large_ids_agree():
    train, test = make(3, vocab=7)
    ref = overlap_mask(train, test, 5)
    for dt in (np.uint16, np.int32, np.int64):
        assert np.array_equal(overlap_mask(train.astype(dt), test.astype(dt), 5), ref)
    big_train, big_test = train.astype(np.int64) * 7001, test.astype(np.int64) * 7001         # ids up to ~42k
    assert np.array_equal(overlap_mask(big_train, big_test, 5), ref)


def test_index_handles_ids_unseen_in_train():
    train = np.arange(40) % 10
    test = np.r_[train[3:20], [999], train[5:25]]
    ref = brute(train.tolist(), test.tolist(), 6)
    assert np.array_equal(TrainWindowIndex(train, 6).mask(test), ref)
    assert np.array_equal(overlap_mask(train, test, 6), ref)


def test_verify_removes_false_positives_of_a_broken_hash(monkeypatch):
    # With a constant table every window hashes to the same value: unverified matching marks everything,
    # verification must leave no false positive.
    train, test = make(5, vocab=50, copies=((0, 0, 0),))
    ref = brute(train.tolist(), test.tolist(), 4)
    monkeypatch.setattr(om, "_table", lambda vocab: np.ones(int(vocab), dtype=np.uint64))
    loose = overlap_mask(train, test, 4, verify=False)
    assert loose.all()
    strict, info = overlap_mask(train, test, 4, verify=True, return_info=True)
    assert not (strict & ~ref).any()
    assert info["hash_collisions"] > 0


def test_mask_is_monotone_in_n():
    train, test = make(9, vocab=4)
    prev = None
    for n in (2, 4, 8, 16, 32):
        m = overlap_mask(train, test, n)
        if prev is not None:
            assert not (m & ~prev).any()          # a position covered at n is covered at any smaller n
        prev = m


def test_save_and_load_masks_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    masks = {"a_n32": rng.random(1001) < 0.3, "b": np.zeros(7, dtype=bool), "c": np.ones(64, dtype=bool)}
    p = str(tmp_path / "m.npz")
    om.save_masks(p, masks)
    back = om.load_masks(p)
    assert set(back) == set(masks)
    for k in masks:
        assert back[k].dtype == bool and np.array_equal(back[k], masks[k])
