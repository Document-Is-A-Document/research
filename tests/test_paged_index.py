"""Tests for the paged successor index and the two-level head that reads it (worker n6):
all groups loaded == one table; a subset of groups == a brute-force count; lists have m distinct tokens;
the selection + lookup pipeline is causal; the model's probabilities sum to 1 over the vocabulary."""
import os, sys
from collections import Counter
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from paged_index import build_group_tables, paged_batch_shortlists, unigram_fill  # noqa: E402
from topic_shards import window_vectors, select_blocks, max_shards_in_budget  # noqa: E402
from paged_escape_lm import PagedHead  # noqa: E402

V, M = 40, 8


def _stream(seed, n=5000):
    rng = np.random.default_rng(seed)
    t = np.zeros(n, dtype=np.uint16)
    for i in range(1, n):
        t[i] = (t[i - 1] * 3 + rng.integers(0, 4)) % V if rng.random() < 0.8 else rng.integers(0, V)
    return t


def _groups(n, size):
    return [np.array([[lo, min(lo + size, n)]]) for lo in range(0, n, size)]


def _lists(x, pos0, sel, nsel, fixed, TAB, uni, uls, block=16):
    return paged_batch_shortlists(x.astype(np.int64), np.asarray(pos0, dtype=np.int64), M, V, block,
                                  sel.astype(np.int32), nsel.astype(np.int32), np.asarray(fixed, dtype=np.int64), *TAB, uni, uls)


def brute(train, ranges, ctx, n):
    c = Counter()
    for lo, hi in ranges:
        for p in range(max(lo, n), hi):
            if tuple(train[p - n:p]) == tuple(ctx[-n:]):
                c[int(train[p])] += 1
    return c


def test_all_groups_equal_one_table_and_lists_are_distinct():
    train, q = _stream(0), _stream(1, 400)
    gs = _groups(len(train), 300)
    TAB = build_group_tables(train, V, gs)
    ONE = build_group_tables(train, V, [np.array([[0, len(train)]])])
    uni, uls = unigram_fill(train, V)
    x = q[:384].reshape(3, 128)
    a = _lists(x, [0, 128, 256], np.arange(len(gs))[None], np.array([len(gs)]), [], TAB, uni, uls)
    b = _lists(x, [0, 128, 256], np.zeros((1, 0)), np.array([0]), [0], ONE, uni, uls)
    for u, v in zip(a[:3], b[:3]):
        assert np.array_equal(u, v)
    assert all(len(set(row)) == M for row in a[0].reshape(-1, M))


def test_subset_of_groups_equals_brute_force_counts():
    train, q = _stream(2), _stream(3, 200)
    gs = _groups(len(train), 250)
    TAB = build_group_tables(train, V, gs)
    uni, uls = unigram_fill(train, V)
    loaded = [1, 4, 5, 11, 17]
    x = q[:128][None]
    cand, feat, lev, _ = _lists(x, [0], np.array([loaded[1:]]), np.array([len(loaded) - 1]), [loaded[0]], TAB, uni, uls)
    ranges = [tuple(gs[g][0]) for g in loaded]
    for t in (5, 40, 77, 127):
        want, seen = [], set()
        for n in (3, 2, 1):
            c = brute(train, ranges, [int(v) for v in x[0, :t + 1]], n)
            tot = sum(c.values())
            for w, k in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:M]:
                if w not in seen:
                    seen.add(w); want.append((w, np.log(k / tot), n))
        want = want[:M]
        k = len(want)
        assert [int(w) for w in cand[0, t, :k]] == [w for w, _, _ in want]
        assert np.allclose(feat[0, t, :k], [f for _, f, _ in want], atol=1e-6)
        assert [int(v) for v in lev[0, t, :k]] == [n for _, _, n in want]
        assert (lev[0, t, k:] == 0).all()


def _pipeline(train_groups, TAB, uni, uls, C, P, idf, shard_tokens, stream, budget, keep):
    Q = window_vectors(stream.astype(np.int64), 16, 64, idf, P, np.zeros(0, dtype=np.int64))
    sel, nsel = select_blocks(Q, C, shard_tokens, float(budget), keep, max_shards_in_budget(shard_tokens, budget))
    starts = np.arange(0, len(stream) - 65, 64)
    x = np.stack([stream[s:s + 64] for s in starts])
    return _lists(x, starts, sel, nsel, [], TAB, uni, uls) + (sel, nsel)


def test_selection_and_lookup_are_causal():
    """changing stream tokens after position p changes no candidate list for a predicted position <= p
    (the list for the token at position p may depend on tokens < p only), stateless and sticky selection."""
    train, q = _stream(4), _stream(5, 1000)
    gs = _groups(len(train), 250)
    TAB = build_group_tables(train, V, gs)
    uni, uls = unigram_fill(train, V)
    rng = np.random.default_rng(0)
    r = 6
    P = rng.standard_normal((V, r)).astype(np.float32); idf = (rng.random(V) + 0.5).astype(np.float32)
    C = rng.standard_normal((len(gs), r)).astype(np.float32); C /= np.linalg.norm(C, axis=1, keepdims=True)
    st = np.array([g[0, 1] - g[0, 0] for g in gs], dtype=np.int64)
    for keep in (1.0, 2.0):
        base = _pipeline(gs, TAB, uni, uls, C, P, idf, st, q, 1000, keep)
        assert len({tuple(r_) for r_ in base[4].tolist()}) > 3            # the working set does change along the stream
        for cut in (130, 517, 800):
            q2 = q.copy()
            q2[cut:] = rng.integers(0, V, len(q) - cut)
            other = _pipeline(gs, TAB, uni, uls, C, P, idf, st, q2, 1000, keep)
            # list at window b, index t predicts stream position 64 b + t + 1; unchanged if that is <= cut
            for b in range(base[0].shape[0]):
                tmax = min(64, cut - 64 * b)                              # indices t with 64 b + t + 1 <= cut
                if tmax > 0:
                    for u, v in zip(base[:3], other[:3]):
                        assert np.array_equal(u[b, :tmax], v[b, :tmax]), (keep, cut, b)


def test_probabilities_sum_to_one_and_model_is_causal():
    train, q = _stream(6), _stream(7, 300)
    gs = _groups(len(train), 250)
    TAB = build_group_tables(train, V, gs)
    uni, uls = unigram_fill(train, V)
    torch.manual_seed(0)
    model = PagedHead(V, 16, 1, 32, M, prior=True)
    with torch.no_grad():
        model.a.fill_(0.7); model.off.copy_(torch.tensor([0.1, -0.2, 0.3, 0.05]))
    x = q[:64].reshape(2, 32)
    sel, nsel = np.array([[2, 3, 9]]), np.array([3])
    cand, feat, lev, _ = _lists(x, [0, 32], sel, nsel, [0], TAB, uni, uls)
    xt = torch.from_numpy(x.astype(np.int64))
    c, f, l = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
    tot = torch.zeros(2, 32, dtype=torch.float64)
    with torch.no_grad():
        for w in range(V):
            tot += model.logp_c(xt, torch.full((2, 32), w, dtype=torch.long), c, f, l)[0].double().exp()
    assert torch.allclose(tot, torch.ones_like(tot), atol=1e-5)
    # causality of the network given causal lists: changing inputs after t leaves log P at positions <= t unchanged
    y = torch.from_numpy(np.roll(x, -1, axis=1).astype(np.int64))
    x2 = x.copy(); x2[:, 20:] = (x2[:, 20:] + 7) % V
    cand2, feat2, lev2, _ = _lists(x2, [0, 32], sel, nsel, [0], TAB, uni, uls)
    with torch.no_grad():
        a = model.logp_c(xt, y, c, f, l)[0]
        b = model.logp_c(torch.from_numpy(x2.astype(np.int64)), y, torch.from_numpy(cand2), torch.from_numpy(feat2), torch.from_numpy(lev2))[0]
    assert torch.allclose(a[:, :19], b[:, :19], atol=1e-6)
