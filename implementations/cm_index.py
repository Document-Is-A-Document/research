"""Nested successor index for the context-mixing head (worker n7, IDEAS_ROUND3 N7 form A).

Built offline from an interpolated Kneser-Ney model of order N <= 5 (implementations/ngram.py) over the INDEX part
of the token stream. For every context of 1..N-1 tokens it stores the successors sorted by their Kneser-Ney
probability at that level (most probable first) and, next to every successor w, what the head needs to know about w
under ALL shorter suffixes of that context. One sequential scan of the lists of the current contexts, longest
first, therefore gives complete multi-order count statistics for every candidate: no second lookup per candidate.

Per order n = 2..N (context length n-1), one "level":
  keys  uint64 [C]        sorted context keys (ngram.keys_at of the n-1 context tokens)
  meta  uint32 [C+1, 3]   [i, 0] = first entry of context i (row C = number of entries; U = number of successors
                          = [i+1, 0] - [i, 0]);  [i, 1] = T, the exact total count of the context at this level;
                          [i, 2] = q(-log backoff weight) | tu << 16     (tu = 8 * bucket(T) + bucket(U), see tu_code)
  ent   uint16 [E, W]     one row per (context, successor), contexts in key order, inside a context by decreasing
                          exact p_n (ties: token id), W = row_width(n, N):
                          col 0        successor token
                          col 1..n-1   q(-log p_k(w | k-1 context tokens)) for k = n, n-1, ..., 2
                          then         the EXACT level-k counts of w for k = n, ..., 2 (cnt_col(n, k, N); one column
                                       each, the raw count of level N takes two: low, high 16 bits). Continuation
                                       counts (levels < N) are at most V. With them the Kneser-Ney probability of every
                                       candidate, and the mass outside any candidate set, are exact.
  dr, shift               bucket directory over the top bits of the keys (tiny_infer_fast.build_dir)
q(x) = min(round(x * 2048), 65535): natural-log values in steps of 1/2048.
p_k is the level-k distribution of the Kneser-Ney model (raw counts at level N, continuation counts below), i.e.
p_N is the model's probability and p_k, k < N, are the distributions it backs off to.

Unigram level and the count tail (level-2 distribution q2(w | c) = p_2(w | c), c = current token):
  p1 float64 [V], lq1 uint16 [V] = q(-log p1), uni uint16 [V] tokens by decreasing p1
  T2, U2 float64 [V] (0 for a token never seen as a context), D2
  C2 uint32 [V, V] dense level-2 counts (evaluation, and candidates that did not come from the lists)
  top uint16 [V, K], topq float64 [V, K]: the K tokens with the largest q2(. | c) and their q2, in decreasing order
  q2(w | c) = (max(C2[c, w] - D2, 0) + D2 * U2[c] * p1[w]) / T2[c]     (= p1[w] when T2[c] = 0)

build_cm_index(train, V, N, K) -> dict;  save_cm_index / load_cm_index;  pack_levels(idx) -> tuples for numba.
"""
import json
import os
import numpy as np
from numba import njit, prange
from ngram import KneserNey, keys_at

LPQ = 2048.0
QMAX = 65535
VERSION = 2


def row_width(n, N):
    return 2 * n if n == N else 2 * n - 1


def cnt_col(n, k, N):
    """column of the exact level-k count (2 <= k <= n) in a level-n row (the level-N count: this column and the next)."""
    if n == N:
        return n if k == n else n + 2 + (n - 1 - k)
    return n + (n - k)
_CB_EDGES = np.array([1, 2, 3, 4, 5, 7, 9, 13, 17, 33, 65, 129, 257, 1025, 4097], dtype=np.int64)
_TB_EDGES = np.array([1, 2, 3, 5, 9, 17, 65, 257, 4097], dtype=np.int64)
_UB_EDGES = np.array([1, 2, 3, 5, 9, 17, 65], dtype=np.int64)
NCB = 16                                   # count buckets 0..15 (0 = absent)
NTU = 80                                   # tu codes 0..79 (0 = context unseen or not available)


def count_bucket(c):
    """0 for 0; 1, 2, 3, 4; 5-6; 7-8; 9-12; 13-16; 17-32; 33-64; 65-128; 129-256; 257-1024; 1025-4096; more -> 1..15."""
    return np.searchsorted(_CB_EDGES, np.asarray(c, dtype=np.int64), side="right").astype(np.uint8)


def tu_code(T, U):
    """8 * bucket(total count of the context) + bucket(number of distinct successors); > 0 for a seen context."""
    tb = np.searchsorted(_TB_EDGES, np.asarray(T, dtype=np.int64), side="right")
    ub = np.searchsorted(_UB_EDGES, np.asarray(U, dtype=np.int64), side="right")
    return (tb * 8 + ub).astype(np.uint32)


def quant(neg_log):
    return np.minimum(np.rint(np.asarray(neg_log, dtype=np.float64) * LPQ), QMAX).astype(np.uint16)


@njit(parallel=True, cache=True)
def _psearch(a, q):
    """np.searchsorted(a, q) on several threads; index clipped to len(a) - 1."""
    out = np.empty(q.shape[0], dtype=np.int64)
    n = a.shape[0]
    for i in prange(q.shape[0]):
        lo = 0; hi = n
        x = q[i]
        while lo < hi:
            mid = (lo + hi) >> 1
            if a[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        out[i] = lo if lo < n else n - 1
    return out


def _lookup(sorted_keys, q):
    i = _psearch(sorted_keys, q)
    return i, sorted_keys[i] == q


def build_dir(ck, bits=None):
    """bucket directory over the top `bits` bits of the sorted uint64 keys (same as tiny_infer_fast.build_dir)."""
    n = len(ck)
    if bits is None:
        bits = 22
    bits = int(max(1, min(bits, max(1, int(np.ceil(np.log2(max(n, 2))))))))
    assert n < 2 ** 32
    edges = np.arange(2 ** bits, dtype=np.uint64) << np.uint64(64 - bits)
    dr = np.empty(2 ** bits + 1, dtype=np.uint32)
    dr[:-1] = np.searchsorted(ck, edges)
    dr[-1] = n
    return dr, np.uint64(64 - bits)


def level_values(kn, tok, pos, n):
    """log p_k and level-k count, k = 1..n, of the token at each position `pos` given the k-1 tokens before it:
    the intermediate values of KneserNey.logprob(tok, pos, order=n). Returns (lp [n, len(pos)], cnt [n, len(pos)])."""
    V = kn.V
    pos = np.asarray(pos, dtype=np.int64)
    p = np.full(len(pos), 1.0 / V)
    lps = np.empty((n, len(pos)), dtype=np.float64)
    cs = np.empty((n, len(pos)), dtype=np.int64)
    for k in range(1, n + 1):
        i, ok = _lookup(kn.G[k], keys_at(tok, pos, k))
        c = np.where(ok, kn.Cnt[k][i], 0).astype(np.float64)
        if k == 1:
            p = (np.maximum(c - kn.D[1], 0) + kn.D[1] * kn.U[1] * p) / kn.T[1]
        else:
            j, okc = _lookup(kn.C[k], keys_at(tok, pos - 1, k - 1))
            T = np.where(okc, kn.T[k][j], 1.0); U = np.where(okc, kn.U[k][j], 0.0)
            p = np.where(okc, (np.maximum(c - kn.D[k], 0) + kn.D[k] * U * p) / T, p)
        lps[k - 1] = np.log(p); cs[k - 1] = c.astype(np.int64)
    return lps, cs


def build_cm_index(train, V, N=5, K=65, chunk=4_000_000, dir_bits=None, verbose=False, on_kn=None, out_dir=None):
    """on_kn(kn): optional callback with the complete Kneser-Ney model before its levels are consumed (baselines).
    out_dir: write every level to disk as soon as it is finished and keep it out of RAM (memory-lean build of a large
    index; the returned dict then holds memory-mapped level arrays); None: everything in RAM (small indexes, tests)."""
    assert 2 <= N <= 5 and V <= 65536
    tok = np.ascontiguousarray(train)
    kn = KneserNey(tok, N, V, keep_successors=True, keep_positions=True)
    if on_kn is not None:
        on_kn(kn)
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
    for n in range(2, N + 1):                                 # shrink what the model keeps (values unchanged)
        kn.T[n] = kn.T[n].astype(np.uint32) if kn.T[n].max() < 2 ** 32 else kn.T[n]
        kn.U[n] = kn.U[n].astype(np.uint32)
        kn.succ_pos[n] = kn.succ_pos[n].astype(np.uint32) if len(tok) < 2 ** 32 else kn.succ_pos[n]
        if 2 < n < N:
            kn.succ[n] = (kn.succ[n][0], kn.succ[n][1], None)
    tokv = np.arange(V).astype(tok.dtype)
    k1 = keys_at(tokv, np.arange(V), 1)
    i, ok = _lookup(kn.G[1], k1)
    c1 = np.where(ok, kn.Cnt[1][i], 0).astype(np.float64)
    p1 = (np.maximum(c1 - kn.D[1], 0) + kn.D[1] * kn.U[1] / V) / kn.T[1]
    idx = {"N": N, "V": V, "K": int(min(K, V)), "D": [0.0] + [float(kn.D[k]) for k in range(1, N + 1)],
           "index_tokens": int(len(tok)), "p1": p1, "lq1": quant(-np.log(p1)),
           "uni": np.argsort(-p1, kind="stable").astype(np.uint16), "levels": {}}
    for n in range(N, 1, -1):
        ck, nt, cn = kn.succ[n]
        pos = kn.succ_pos[n]
        E = len(ck)
        ent = np.zeros((E, row_width(n, N)), dtype=np.uint16)
        ent[:, 0] = nt
        lpn = np.empty(E, dtype=np.float64)
        for a in range(0, E, chunk):
            lps, cs = level_values(kn, tok, pos[a:a + chunk], n)
            lpn[a:a + chunk] = lps[n - 1]
            for k in range(n, 1, -1):
                ent[a:a + chunk, 1 + n - k] = quant(-lps[k - 1])
                c = cs[k - 1]
                col = cnt_col(n, k, N)
                if k == N:
                    ent[a:a + chunk, col] = (c & 0xFFFF).astype(np.uint16)
                    ent[a:a + chunk, col + 1] = (c >> 16).astype(np.uint16)
                else:
                    assert c.max() < 65536, "a continuation count does not fit 16 bits"
                    ent[a:a + chunk, col] = c.astype(np.uint16)
            if n == N:
                assert (cs[n - 1] == cn[a:a + chunk]).all()
            del lps, cs
        del pos
        kn.succ_pos.pop(n)
        if n == 2:                                            # dense level-2 counts and per-token context statistics
            o1 = np.argsort(k1)
            ctok = o1[np.searchsorted(k1[o1], ck)]
            C2 = np.zeros((V, V), dtype=np.uint32)
            C2[ctok, nt] = cn
            jj, okk = _lookup(kn.C[2], k1)
            T2 = np.where(okk, kn.T[2][jj], 0.0).astype(np.float64); U2 = np.where(okk, kn.U[2][jj], 0.0).astype(np.float64)
            idx.update(C2=C2, T2=T2, U2=U2)
        del nt, cn
        o = np.lexsort((ent[:, 0], -lpn, ck)).astype(np.uint32)   # by context, then decreasing exact p_n, then token id
        del lpn
        new = np.r_[True, ck[1:] != ck[:-1]]
        first = np.flatnonzero(new)
        keys = np.ascontiguousarray(ck[first])
        del ck, new
        kn.succ.pop(n)
        if out_dir is None:
            ent = ent[o]
        else:                                                 # sorted copy goes straight to disk
            mm = np.lib.format.open_memmap(os.path.join(out_dir, f"L{n}_ent.npy"), mode="w+", dtype=np.uint16, shape=ent.shape)
            for a in range(0, E, chunk):
                mm[a:a + chunk] = ent[o[a:a + chunk]]
            mm.flush()
            del mm, ent
            ent = np.load(os.path.join(out_dir, f"L{n}_ent.npy"), mmap_mode="r")
        del o
        j, okc = _lookup(kn.C[n], keys)
        assert okc.all()
        T, U = kn.T[n][j].astype(np.float64), kn.U[n][j].astype(np.float64)
        assert (U == np.diff(np.r_[first, E])).all()
        assert T.max() < 2 ** 32
        meta = np.zeros((len(keys) + 1, 3), dtype=np.uint32)
        meta[:-1, 0] = first; meta[-1, 0] = E
        meta[:-1, 1] = T.astype(np.uint32)
        meta[:-1, 2] = quant(-np.log(kn.D[n] * U / T)).astype(np.uint32) | (tu_code(T, U) << np.uint32(16))
        del first, T, U, j, okc
        dr, shift = build_dir(keys, dir_bits)
        if out_dir is not None:
            for name, a in (("keys", keys), ("meta", meta), ("dr", dr)):
                np.save(os.path.join(out_dir, f"L{n}_{name}.npy"), a)
            n_ctx = len(keys)
            del keys, meta
            keys = np.load(os.path.join(out_dir, f"L{n}_keys.npy"), mmap_mode="r")
            meta = np.load(os.path.join(out_dir, f"L{n}_meta.npy"), mmap_mode="r")
        idx["levels"][n] = {"keys": keys, "meta": meta, "ent": ent, "dr": dr, "shift": shift}
        if verbose:
            print("level", n, "contexts", len(keys), "entries", E, flush=True)
        for dct in (kn.G, kn.Cnt, kn.C, kn.T, kn.U):          # level n is not needed by the lower orders
            dct.pop(n, None)
    D2 = idx["D"][2]
    Kk = idx["K"]
    top = np.zeros((V, Kk), dtype=np.uint16); topq = np.zeros((V, Kk), dtype=np.float64)
    for c in range(V):
        q = q2_row(c, idx["C2"], idx["T2"], idx["U2"], D2, p1)
        o = np.argsort(-q, kind="stable")[:Kk]                # ties: lowest token id first (as np.argmax)
        top[c] = o; topq[c] = q[o]
    idx.update(top=top, topq=topq)
    if out_dir is not None:
        save_cm_index(idx, out_dir, levels=False)
    return idx


def q2_row(c, C2, T2, U2, D2, p1):
    """the tail distribution q2(. | c) over the whole vocabulary (float64)."""
    if T2[c] <= 0:
        return p1.copy()
    return (np.maximum(C2[c].astype(np.float64) - D2, 0) + D2 * U2[c] * p1) / T2[c]


def index_bytes(idx, levels_only=False):
    b = 0
    for n, lv in idx["levels"].items():
        b += lv["keys"].nbytes + lv["meta"].nbytes + lv["ent"].nbytes + lv["dr"].nbytes
    if not levels_only:
        b += sum(idx[k].nbytes for k in ("p1", "lq1", "uni", "T2", "U2", "C2", "top", "topq"))
    return int(b)


def save_cm_index(idx, path, levels=True):
    os.makedirs(path, exist_ok=True)
    meta = {"N": idx["N"], "V": idx["V"], "K": idx["K"], "D": idx["D"], "index_tokens": idx["index_tokens"], "version": VERSION,
            "shift": {str(n): int(lv["shift"]) for n, lv in idx["levels"].items()}}
    for k in ("p1", "lq1", "uni", "T2", "U2", "C2", "top", "topq"):
        np.save(os.path.join(path, k + ".npy"), idx[k])
    if levels:
        for n, lv in idx["levels"].items():
            for k in ("keys", "meta", "ent", "dr"):
                np.save(os.path.join(path, f"L{n}_{k}.npy"), lv[k])
    json.dump(meta, open(os.path.join(path, "meta.json"), "w"))


def load_cm_index(path, mmap=False):
    """mmap=True: the level arrays are memory-mapped (shared between processes through the page cache; use for
    training runs side by side). mmap=False: private copies in RAM (use for timing)."""
    meta = json.load(open(os.path.join(path, "meta.json")))
    assert meta.get("version") == VERSION, "index built by an older layout: rebuild with experiments/n7a_cm_index.py"
    idx = {"N": meta["N"], "V": meta["V"], "K": meta["K"], "D": meta["D"], "index_tokens": meta["index_tokens"], "levels": {}}
    for k in ("p1", "lq1", "uni", "T2", "U2", "C2", "top", "topq"):
        idx[k] = np.load(os.path.join(path, k + ".npy"))
    for n in range(2, meta["N"] + 1):
        idx["levels"][n] = {k: np.load(os.path.join(path, f"L{n}_{k}.npy"), mmap_mode="r" if mmap else None)
                            for k in ("keys", "meta", "ent", "dr")}
        idx["levels"][n]["shift"] = np.uint64(meta["shift"][str(n)])
    return idx


def pack_levels(idx):
    """(keys, metas, ents, drs, shifts): tuples over the orders 2..N (homogeneous, for numba)."""
    N = idx["N"]
    L = [idx["levels"][n] for n in range(2, N + 1)]
    return (tuple(np.ascontiguousarray(l["keys"]) for l in L), tuple(np.ascontiguousarray(l["meta"]) for l in L),
            tuple(np.ascontiguousarray(l["ent"]) for l in L), tuple(np.ascontiguousarray(l["dr"]) for l in L),
            np.array([l["shift"] for l in L], dtype=np.uint64))
