"""Tests for implementations/sa_store.py (suffix-array draft store, task p7)."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from sa_store import SAStore  # noqa: E402
from suffix_store import SuffixStore  # noqa: E402

CUT = 65535


def corpus(seed, n_docs=300, V=6, lo=5, hi=60):
    rng = np.random.default_rng(seed)
    return [rng.integers(2, 2 + V, rng.integers(lo, hi)).tolist() for _ in range(n_docs)]


def brute(docs, q, max_n):
    """longest n (<= max_n) such that the last n tokens of q occur in a document followed by at least one token."""
    for n in range(min(max_n, len(q)), 0, -1):
        tail = list(q[-n:]); c = 0
        for d in docs:
            for e in range(n - 1, len(d) - 1):
                if d[e - n + 1:e + 1] == tail:
                    c += 1
        if c:
            return n, c
    return 0, 0


def test_same_as_suffix_store_when_documents_are_cut():
    docs = corpus(0)
    sa = SAStore(np.concatenate([np.asarray(d + [CUT]) for d in docs]), sep=0, cut=CUT, max_n=8, threads=2)
    SEP = 999
    ss = SuffixStore(np.concatenate([np.asarray(d + [SEP]) for d in docs]), SEP, max_n=8)
    rng = np.random.default_rng(1)
    seen_n = set()
    for _ in range(400):
        d = docs[rng.integers(len(docs))]
        e = rng.integers(1, len(d))
        q = d[max(0, e - rng.integers(1, 12)):e]
        if rng.random() < 0.5:
            q = q[:-1] + [int(rng.integers(2, 8))]
        a, na, ca, sha = sa.draft(q, 10, cap=10 ** 6)
        b, nb, cb, shb = ss.draft(q, 10, cap=10 ** 6)
        assert (na, ca) == (nb, cb) and abs(sha - shb) < 1e-12
        assert a.tolist() == b.tolist()
        seen_n.add(na)
    assert len(seen_n) >= 5


def test_longest_match_against_brute_force():
    docs = corpus(2, n_docs=60, V=4, lo=3, hi=30)
    sa = SAStore(np.concatenate([np.asarray(d + [CUT]) for d in docs]), cut=CUT, max_n=6, threads=1)
    rng = np.random.default_rng(3)
    for _ in range(300):
        q = rng.integers(2, 6, rng.integers(1, 10)).tolist()
        _, n, c, _ = sa.draft(q, 4)
        assert (n, c) == brute(docs, q, 6)


def test_draft_is_a_real_continuation_and_stops_at_document_end():
    docs = corpus(4, n_docs=200, V=5)
    stream = np.concatenate([np.asarray(d + [0]) for d in docs])          # documents that really ended (sep = 0)
    sa = SAStore(stream, sep=0, cut=CUT, max_n=8, threads=2)
    s = stream.tolist()
    rng = np.random.default_rng(5)
    ends = 0
    for _ in range(300):
        d = docs[rng.integers(len(docs))]
        e = rng.integers(1, len(d) + 1)
        q = d[max(0, e - 8):e]
        dr, n, c, _ = sa.draft(q, 12)
        assert n >= 1 and len(dr) >= 1
        dr = dr.tolist()
        assert 0 not in dr[:-1]                                           # never past the end of a document
        tail = q[-n:]
        ok = any(s[i:i + n] == tail and s[i + n:i + n + len(dr)] == dr for i in range(len(s) - n))
        assert ok
        ends += dr[-1] == 0
    assert ends > 0                                                       # some drafts predict the end of a document


def test_cap_min_n_and_roundtrip(tmp_path):
    docs = corpus(6, n_docs=400, V=3)
    sa = SAStore(np.concatenate([np.asarray(d + [CUT]) for d in docs]), cut=CUT, max_n=5, threads=2)
    q = docs[0][:3]
    full = sa.draft(q, 6, cap=10 ** 6)
    capped = sa.draft(q, 6, cap=8)
    assert full[1] == capped[1] and full[2] == capped[2]                  # same order and count, sampled successors
    assert sa.draft(q, 6, min_n=6)[1] == 0 and len(sa.draft(q, 6, min_n=6)[0]) == 0
    assert len(sa.draft([70], 6)[0]) == 0                                 # unseen token
    p = str(tmp_path / "s.npz")
    sa.save(p)
    sb = SAStore.load(p)
    for d in docs[:50]:
        a, b = sa.draft(d[:4], 5), sb.draft(d[:4], 5)
        assert a[0].tolist() == b[0].tolist() and a[1:] == b[1:]
    assert sb.n_tokens() == sa.n_tokens() and sb.nbytes() == sa.nbytes()


def test_sorted_order_is_lexicographic_on_reversed_contexts():
    docs = corpus(7, n_docs=100, V=4)
    sa = SAStore(np.concatenate([np.asarray(d + [CUT]) for d in docs]), cut=CUT, max_n=7, threads=2)
    key = lambda p: tuple(int(sa.tok[p - j]) for j in range(7))
    ks = [key(int(p)) for p in sa.sa]
    assert ks == sorted(ks)


def test_longest_verbatim_runs_against_brute_force():
    from sa_store import longest_runs
    docs = corpus(8, n_docs=80, V=3, lo=10, hi=60)
    sa = SAStore(np.concatenate([np.asarray(d + [CUT]) for d in docs]), cut=CUT, max_n=4, threads=1)     # runs longer than max_n
    rng = np.random.default_rng(9)
    longest = 0
    for trial in range(40):
        d = docs[rng.integers(len(docs))]
        a = rng.integers(0, len(d) - 5)
        seq = rng.integers(2, 5, 6).tolist() + d[a:a + rng.integers(5, 30)] + rng.integers(2, 5, 6).tolist()
        M = longest_runs(sa.tok, sa.sa, sa.off, np.asarray(seq, dtype=np.int64), sa.max_n, sa.max_n)
        for e in range(len(seq)):
            best = 0
            for L in range(1, e + 2):
                sub = seq[e - L + 1:e + 1]
                # occurs as a context with a continuation inside one document
                if any(dd[i:i + L] == sub for dd in docs for i in range(len(dd) - L)):
                    best = L
                else:
                    break
            assert M[e] == best, (trial, e)
        longest = max(longest, int(M.max()))
    assert longest > 8
