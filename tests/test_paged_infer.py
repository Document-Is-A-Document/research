"""The compiled paged decoding path (implementations/paged_infer.py) must emit the greedy tokens of the PyTorch
model (PagedHead) fed by the batch pipeline (window_vectors -> select_blocks -> paged_batch_shortlists), and its
online selection must equal the precomputed one."""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tiny_infer as ti  # noqa: E402
from paged_index import build_group_tables, paged_batch_shortlists, unigram_fill  # noqa: E402
from topic_shards import window_vectors, select_blocks, max_shards_in_budget  # noqa: E402
from paged_escape_lm import PagedHead  # noqa: E402
from paged_infer import generate_escape_paged, window_vector, select_step  # noqa: E402

V, M, BLOCK, W = 40, 8, 16, 64


def _stream(seed, n):
    rng = np.random.default_rng(seed)
    t = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        t[i] = (t[i - 1] * 3 + rng.integers(0, 4)) % V if rng.random() < 0.8 else rng.integers(0, V)
    return t


def _setup():
    train = _stream(0, 6000).astype(np.uint16)
    gs = [np.array([[lo, min(lo + 250, len(train))]]) for lo in range(0, len(train), 250)]
    TAB = build_group_tables(train, V, gs)
    uni, uls = unigram_fill(train, V)
    rng = np.random.default_rng(1)
    r = 6
    P = rng.standard_normal((V, r)).astype(np.float32); idf = (rng.random(V) + 0.5).astype(np.float32)
    C = rng.standard_normal((len(gs), r)).astype(np.float32); C /= np.linalg.norm(C, axis=1, keepdims=True)
    st = np.array([g[0, 1] - g[0, 0] for g in gs], dtype=np.int64)
    return TAB, uni, uls, P, idf, C, st


def test_online_selection_equals_batch_selection():
    TAB, uni, uls, P, idf, C, st = _setup()
    s = _stream(5, 700)
    resets = np.array([0, 300], dtype=np.int64)
    for keep in (1.0, 2.0):
        Q = window_vectors(s, BLOCK, W, idf, P, resets)
        sel, nsel = select_blocks(Q, C, st, 1000.0, keep, max_shards_in_budget(st, 1000))
        cur = np.zeros(len(st), dtype=np.bool_); wide = np.zeros(len(st), dtype=np.bool_)
        cnt = np.zeros(V, dtype=np.int64); q = np.zeros(P.shape[1])
        for j in range(len(nsel)):
            end = j * BLOCK
            start = max(end - W, 300 if end >= 300 else 0)
            window_vector(s, start, end, idf, P, cnt, q)
            assert np.array_equal(q.astype(np.float32), Q[j]) and not cnt.any()
            select_step(q.astype(np.float32), C, st, 1000.0, keep, cur, wide, j == 0)
            assert np.array_equal(np.flatnonzero(cur), sel[j, :nsel[j]]), (keep, j)


def test_compiled_paged_decoding_matches_pytorch():
    TAB, uni, uls, P, idf, C, st = _setup()
    torch.manual_seed(3)
    T = 64
    model = PagedHead(V, 32, 2, T, M, prior=True)
    with torch.no_grad():
        model.a.fill_(0.6); model.off.copy_(torch.tensor([0.2, -0.1, 0.3, 0.1])); model.esc.bias.fill_(1.5)
    Wt, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    budget, keep, reset, NP, NEW = 1000.0, 2.0, 30, 8, 40
    smax = max_shards_in_budget(st, budget)
    for seed, hp in ((7, 150), (8, 97), (9, 64)):
        hist = _stream(seed, hp + NP)
        resets = np.array([reset], dtype=np.int64)

        def sets(tokens):
            arr = np.concatenate([np.asarray(tokens, dtype=np.int64), [0]])       # a dummy so that the next block exists
            Q = window_vectors(arr, BLOCK, W, idf, P, resets)
            return select_blocks(Q, C, st, budget, keep, smax)

        # reference: PyTorch model, batch pipeline recomputed on the growing stream
        toks = [int(v) for v in hist]
        need = 0
        for _ in range(NEW):
            sel, nsel = sets(toks)
            x = np.asarray(toks[hp:], dtype=np.int64)[None]
            cand, feat, lev, _ = paged_batch_shortlists(x, np.array([hp], dtype=np.int64), M, V, BLOCK, sel, nsel,
                                                        np.zeros(0, dtype=np.int64), *TAB, uni, uls)
            xt = torch.from_numpy(x)
            with torch.no_grad():
                out = model.logp_c(xt, torch.zeros_like(xt), torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev))
            toks.append(int(out[4][0, -1])); need += int(out[5][0, -1])
        ref = np.asarray(toks[hp:], dtype=np.int64)
        assert need > 0                                                           # the tail does get used somewhere
        sel, nsel = sets(hist)
        j0 = (hp + NP) // BLOCK
        for mode in (0, 1):
            cur = np.zeros(len(st), dtype=np.bool_); cur[sel[j0, :nsel[j0]]] = True
            buf = np.concatenate([hist, np.zeros(NEW, dtype=np.int64)])
            out, tails, resel, rows = generate_escape_paged(buf, 0, hp, NP, NEW, M, mode, *Wt, heads, ew, eb, a, off,
                                                            BLOCK, W, reset, idf, P, C, st, budget, keep, cur, False,
                                                            np.zeros(0, dtype=np.int64), *TAB, uni, uls)
            assert np.array_equal(out, ref), (seed, mode)
            assert resel >= 2 and rows > 0
            assert tails == (need if mode == 0 else NEW)
