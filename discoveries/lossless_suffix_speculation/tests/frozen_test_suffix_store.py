"""Unit tests for implementations/suffix_store.py, checked against brute-force references.

Run: .venv/bin/python -m pytest tests -q      (Windows: .venv/Scripts/python.exe -m pytest tests -q)
"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from suffix_store import SuffixStore, ContextStore  # noqa: E402

SEP = 999


def brute_matches(tok, ctx, n, sep):
    """end positions i where tok[i-n+1..i] == ctx[-n:] and a non-sep continuation exists."""
    out = []
    q = list(ctx[-n:])
    for i in range(n - 1, len(tok) - 1):
        if list(tok[i - n + 1:i + 1]) == q and tok[i + 1] != sep:
            out.append(i)
    return out


def brute_draft(tok, ctx, k, sep, max_n, min_n, cap=64):
    for n in range(min(max_n, len(ctx)), min_n - 1, -1):
        m = brute_matches(tok, ctx, n, sep)
        if not m:
            continue
        m = m[:cap]
        nxt = [tok[i + 1] for i in m]
        vals = sorted(set(nxt))
        cnt = [nxt.count(v) for v in vals]
        best = vals[int(np.argmax(cnt))]
        p = [i for i in m if tok[i + 1] == best][-1]
        seg = []
        for x in tok[p + 1:p + 1 + k]:
            if x == sep:
                break
            seg.append(int(x))
        return seg, n, len(brute_matches(tok, ctx, n, sep)), max(cnt) / len(nxt)
    return [], 0, 0, 0.0


def test_exact_longest_match_and_continuation():
    tok = np.array([1, 2, 3, 4, 5, SEP, 7, 2, 3, 4, 9, SEP])
    s = SuffixStore(tok, SEP, max_n=4)
    d, n, cnt, agree = s.draft([8, 2, 3, 4], 3)
    # 4-gram [8,2,3,4] absent; 3-gram [2,3,4] occurs twice with successors 5 and 9
    assert n == 3 and cnt == 2 and agree == 0.5
    d, n, cnt, agree = s.draft([1, 2, 3, 4], 5)
    assert n == 4 and cnt == 1 and agree == 1.0
    assert list(d) == [5]                      # stops at the separator
    d, n, cnt, agree = s.draft([7, 2, 3, 4], 5)
    assert n == 4 and list(d) == [9]


def test_no_match_returns_empty():
    s = SuffixStore(np.array([1, 2, 3, SEP]), SEP, max_n=4)
    d, n, cnt, agree = s.draft([50, 60], 4)
    assert len(d) == 0 and n == 0 and cnt == 0


def test_never_matches_across_or_into_separator():
    tok = np.array([1, 2, SEP, 3, 4, SEP])
    s = SuffixStore(tok, SEP, max_n=3)
    # "2" is followed by SEP only -> no continuation may be offered
    d, n, _, _ = s.draft([1, 2], 4)
    assert len(d) == 0
    # a draft never contains the separator
    d, n, _, _ = s.draft([3], 4)
    assert list(d) == [4]


def test_modal_successor_wins():
    tok = np.array([1, 2, 5, SEP, 1, 2, 6, SEP, 1, 2, 6, SEP, 1, 2, 5, SEP, 1, 2, 6, 8, SEP])
    s = SuffixStore(tok, SEP, max_n=2)
    d, n, cnt, agree = s.draft([1, 2], 2)
    assert n == 2 and cnt == 5 and agree == pytest.approx(0.6)
    assert list(d) == [6, 8]                   # most recent occurrence of the modal successor 6


@pytest.mark.parametrize("seed", range(5))
def test_random_against_brute_force(seed):
    rng = np.random.default_rng(seed)
    tok = rng.integers(0, 6, size=600)         # small alphabet -> many repeats at every order
    tok[rng.random(600) < 0.05] = SEP
    max_n, min_n = 6, 1 + seed % 2
    s = SuffixStore(tok, SEP, max_n=max_n, min_n=min_n)
    tl = [int(x) for x in tok]
    for _ in range(300):
        L = int(rng.integers(1, 10))
        ctx = [int(x) for x in rng.integers(0, 6, size=L)]
        k = int(rng.integers(1, 12))
        d, n, cnt, agree = s.draft(ctx, k)
        bd, bn, bcnt, bagree = brute_draft(tl, ctx, k, SEP, max_n, min_n)
        assert n == bn and cnt == bcnt
        assert agree == pytest.approx(bagree)
        assert [int(x) for x in d] == bd


def test_large_token_ids_and_nbytes():
    rng = np.random.default_rng(0)
    tok = rng.integers(0, 49152, size=5000)
    tok[::97] = 49152
    s = SuffixStore(tok, 49152, max_n=8)
    i = 1234
    while 49152 in tok[i - 8:i + 6]:
        i += 1
    d, n, cnt, _ = s.draft(tok[i - 7:i + 1], 4)
    assert n == 8 and cnt >= 1 and list(d) == list(tok[i + 1:i + 5])
    assert s.nbytes() > tok.nbytes


def test_context_store_matches_brute_force():
    rng = np.random.default_rng(1)
    toks = [int(x) for x in rng.integers(0, 5, size=400)]
    c = ContextStore(max_n=5, min_n=2)
    for t, x in enumerate(toks):
        c.extend([x])
        cur = toks[:t + 1]
        d, n = c.draft(6)
        # reference: longest n in [2,5] whose last-n suffix occurred earlier (with a continuation); latest occurrence
        ref_n, ref = 0, []
        for nn in range(min(5, len(cur)), 1, -1):
            q = cur[-nn:]
            ends = [e for e in range(nn - 1, len(cur) - 1) if cur[e - nn + 1:e + 1] == q]
            if ends:
                ref_n, ref = nn, cur[ends[-1] + 1:ends[-1] + 7]
                break
        assert n == ref_n and [int(v) for v in d] == ref
