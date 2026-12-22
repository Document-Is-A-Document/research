"""Single-stream CPU inference engine (numba) for the tiny core + hashed-memory models of EXP-04e.

One token per call path, KV cache, optional n-gram-successor shortlist instead of the full vocabulary
projection (node E3 / M9). Matches the PyTorch model of experiments/04e_core_memory.py (checked in
tests/test_tiny_infer.py against PyTorch logits).
"""
import math
import numpy as np
from numba import njit

ORDERS = (2, 3, 4, 5)
_P = np.int64(-7046029254386353131)
_M = np.int64(-4658895280553007687)


@njit(cache=True)
def _hash_row(toks, t, n, rows):
    """same value as hash_idx() in 04e: n-gram ending at position t, zeros before the window start."""
    h = np.int64(0)
    for j in range(n - 1, -1, -1):
        s = np.int64(toks[t - j] + 1) if t - j >= 0 else np.int64(0)
        h = h * _P + s
    h = h + np.int64(n)
    h = (h ^ (h >> np.int64(31))) * _M
    h = h ^ (h >> np.int64(29))
    return (h & np.int64(0x7FFFFFFFFFFFFFFF)) % rows


@njit(cache=True)
def _ln(x, w, b):
    m = x.mean()
    v = ((x - m) ** 2).mean()
    return (x - m) / np.sqrt(v + np.float32(1e-5)) * w + b


@njit(cache=True)
def _gelu(x):
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        out[i] = np.float32(0.5) * x[i] * (np.float32(1.0) + np.float32(math.erf(x[i] * np.float32(0.7071067811865476))))
    return out


@njit(cache=True)
def step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads):
    """process token toks[t] at position t; returns the final hidden state (d,). Kc, Vc: [L, heads, T, d/heads] caches."""
    L, d = qkv.shape[0], emb.shape[1]
    h = emb[toks[t]] + pos[t]
    if mem_in.shape[1] > 1:
        for i in range(mem_in.shape[0]):
            h = h + mem_in[i, _hash_row(toks, t, i + 2, mem_in.shape[1])]
    dh = d // heads
    scale = np.float32(1.0 / np.sqrt(dh))
    for l in range(L):
        x = _ln(h, n1w[l], n1b[l])
        y = np.dot(qkv[l], x)
        q = y[:d]
        a = np.zeros(d, dtype=np.float32)
        for hd in range(heads):
            lo = hd * dh
            Kc[l, hd, t] = y[d + lo:d + lo + dh]
            Vc[l, hd, t] = y[2 * d + lo:2 * d + lo + dh]
            sc = np.dot(Kc[l, hd, :t + 1], np.ascontiguousarray(q[lo:lo + dh])) * scale
            sc = np.exp(sc - sc.max())
            sc = sc / sc.sum()
            a[lo:lo + dh] = np.dot(sc, Vc[l, hd, :t + 1])
        h = h + np.dot(ow[l], a)
        x = _ln(h, n2w[l], n2b[l])
        h = h + np.dot(f2w[l], _gelu(np.dot(f1w[l], x) + f1b[l])) + f2b[l]
    h = _ln(h, nfw, nfb)
    if mem_out.shape[1] > 1:
        for i in range(mem_out.shape[0]):
            h = h + mem_out[i, _hash_row(toks, t, i + 2, mem_out.shape[1])]
    return h


_PU = np.uint64(0x9E3779B97F4A7C15)
_MU = np.uint64(0xBF58476D1CE4E5B9)


@njit(cache=True)
def _key(toks, t, n):
    """ngram.keys_at for the n tokens ending at t."""
    h = np.uint64(0)
    for j in range(n - 1, -1, -1):
        h = h * _PU + (np.uint64(toks[t - j]) + np.uint64(1))
    h = h + np.uint64(n)
    h = h ^ (h >> np.uint64(31))
    h = h * _MU
    return h ^ (h >> np.uint64(29))


@njit(cache=True)
def shortlist(toks, t, m, ck2, nt2, ck3, nt3, ck4, nt4, uni, stamp, stamp_id, out):
    """fill out[:m] with candidates for the token after position t (longest context first); returns count."""
    c = 0
    for lev in range(3):
        n = 3 - lev                                   # context length 3, 2, 1
        if t - n + 1 < 0:
            continue
        if n == 3:
            ck, nt = ck4, nt4
        elif n == 2:
            ck, nt = ck3, nt3
        else:
            ck, nt = ck2, nt2
        q = _key(toks, t, n)
        lo = np.searchsorted(ck, q)
        i = lo
        while i < ck.shape[0] and ck[i] == q and i < lo + m:
            w = nt[i]
            if stamp[w] != stamp_id:
                stamp[w] = stamp_id
                out[c] = w
                c += 1
                if c >= m:
                    return c
            i += 1
    for i in range(uni.shape[0]):
        w = uni[i]
        if stamp[w] != stamp_id:
            stamp[w] = stamp_id
            out[c] = w
            c += 1
            if c >= m:
                break
    return c


@njit(cache=True)
def generate(prompt, n_new, m, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, heads,
             ck2, nt2, ck3, nt3, ck4, nt4, uni):
    """greedy generation of n_new tokens; m = 0 -> full vocabulary projection, else shortlist of m candidates.
    Returns (tokens, number of positions where the shortlist was smaller than m)."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    toks = np.zeros(len(prompt) + n_new, dtype=np.int64)
    toks[:len(prompt)] = prompt
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    stamp = np.zeros(emb.shape[0], dtype=np.int64)
    cand = np.zeros(max(m, 1), dtype=np.int64)
    h = np.zeros(d, dtype=np.float32)
    for t in range(len(prompt)):
        h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
    for t in range(len(prompt) - 1, len(prompt) + n_new - 1):
        if t >= len(prompt):
            h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        if m == 0:
            toks[t + 1] = np.argmax(np.dot(emb, h))
        else:
            c = shortlist(toks, t, m, ck2, nt2, ck3, nt3, ck4, nt4, uni, stamp, t + 1, cand)
            best, bv = cand[0], np.float32(-1e30)
            for i in range(c):
                v = np.dot(emb[cand[i]], h)
                if v > bv:
                    bv, best = v, cand[i]
            toks[t + 1] = best
    return toks


def load(state, heads=None):
    """PyTorch state_dict of 04e's LM -> tuple of contiguous float32 arrays in the order used by step()."""
    g = lambda k: np.ascontiguousarray(state[k].detach().cpu().numpy().astype(np.float32))
    L = 1 + max([int(k.split(".")[1]) for k in state if k.startswith("blocks.")] + [-1])
    emb = g("emb.weight")
    d = emb.shape[1]
    shapes = {"n1.weight": (d,), "n1.bias": (d,), "qkv.weight": (3 * d, d), "o.weight": (d, d), "n2.weight": (d,),
              "n2.bias": (d,), "f1.weight": (4 * d, d), "f1.bias": (4 * d,), "f2.weight": (d, 4 * d), "f2.bias": (d,)}
    st = lambda f: (np.ascontiguousarray(np.stack([g(f"blocks.{l}.{f}") for l in range(L)])) if L
                    else np.zeros((0,) + shapes[f], dtype=np.float32))       # L = 0: embeddings-only "core"
    mem = lambda p: (np.ascontiguousarray(np.stack([g(f"{p}.{i}.weight") for i in range(len(ORDERS))]))
                     if f"{p}.0.weight" in state else np.zeros((1, 1, d), dtype=np.float32))
    return (emb, g("pos.weight"), st("n1.weight"), st("n1.bias"), st("qkv.weight"), st("o.weight"), st("n2.weight"),
            st("n2.bias"), st("f1.weight"), st("f1.bias"), st("f2.weight"), st("f2.bias"), g("nf.weight"), g("nf.bias"),
            mem("min"), mem("mout")), (heads or max(1, d // 32))


@njit(cache=True)
def teacher_forced(seq, ms, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, heads,
                   ck2, nt2, ck3, nt3, ck4, nt4, uni):
    """Teacher-forced pass over seq (length <= T+1). For every position t >= 3 returns, per shortlist size in ms,
    whether the shortlist-restricted argmax equals the true next token / the full-softmax argmax, and the
    full-softmax correctness. out[t] = [full_correct, (restricted_correct, restricted_equals_full) per m ...]."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    n = len(seq) - 1
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    stamp = np.zeros(emb.shape[0], dtype=np.int64)
    mmax = ms.max()
    cand = np.zeros(mmax, dtype=np.int64)
    out = np.zeros((n, 1 + 2 * len(ms)), dtype=np.int64)
    for t in range(n):
        h = step(seq, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        logits = np.dot(emb, h)
        full = np.argmax(logits)
        out[t, 0] = 1 if full == seq[t + 1] else 0
        c = shortlist(seq, t, mmax, ck2, nt2, ck3, nt3, ck4, nt4, uni, stamp, t + 1, cand)
        best, bv = cand[0], np.float32(-1e30)
        j = 0
        for i in range(c):
            if logits[cand[i]] > bv:
                bv, best = logits[cand[i]], cand[i]
            while j < len(ms) and i + 1 == ms[j]:
                out[t, 1 + 2 * j] = 1 if best == seq[t + 1] else 0
                out[t, 2 + 2 * j] = 1 if best == full else 0
                j += 1
        while j < len(ms):
            out[t, 1 + 2 * j] = 1 if best == seq[t + 1] else 0
            out[t, 2 + 2 * j] = 1 if best == full else 0
            j += 1
    return out


@njit(cache=True)
def _cands(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, sid, cand, feat, lev):
    """shortlist with per-candidate log share and context order (same as escape_lm._one)."""
    c = 0
    for n in (3, 2, 1):
        if t - n + 1 < 0:
            continue
        if n == 3:
            ck, nt, ls = ck4, nt4, ls4
        elif n == 2:
            ck, nt, ls = ck3, nt3, ls3
        else:
            ck, nt, ls = ck2, nt2, ls2
        q = _key(toks, t, n)
        i = np.searchsorted(ck, q)
        lo = i
        while i < ck.shape[0] and ck[i] == q and i < lo + m:
            w = nt[i]
            if stamp[w] != sid:
                stamp[w] = sid
                cand[c] = w; feat[c] = ls[i]; lev[c] = n
                c += 1
                if c >= m:
                    return
            i += 1
    for i in range(uni.shape[0]):
        w = uni[i]
        if stamp[w] != sid:
            stamp[w] = sid
            cand[c] = w; feat[c] = uls[i]; lev[c] = 0
            c += 1
            if c >= m:
                return


@njit(cache=True)
def generate_escape(prompt, n_new, m, tail_mode, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb,
                    mem_in, mem_out, heads, esc_w, esc_b, a, off, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """Exact greedy decoding of the two-level (shortlist head + escape + tail) model.
    tail_mode 0: exact greedy; the tail (full vocabulary product) is computed only when P(ESC) exceeds the best
                 candidate's probability, i.e. only when a tail token could win.
    tail_mode 1: tail computed at every token (same output as mode 0; the cost without the shortcut).
    tail_mode 2: tail never computed (head-only greedy: an approximation, differs when a tail token would win).
    tail_mode 4 + q (q = 0..4): TEST HOOK for timing with untrained weights: the tail is evaluated at the fixed
                 fraction q/4 of the positions whatever the escape test says, and nowhere else (at those
                 positions the emitted token follows the exact rule; elsewhere it is the best head candidate).
    Returns (tokens, number of tail evaluations)."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    toks = np.zeros(len(prompt) + n_new, dtype=np.int64)
    toks[:len(prompt)] = prompt
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    h = np.zeros(d, dtype=np.float32)
    tails = 0
    for t in range(len(prompt)):
        h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
    for t in range(len(prompt) - 1, len(prompt) + n_new - 1):
        if t >= len(prompt):
            h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        _cands(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand, feat, lev)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = np.dot(emb[cand[i]], h) + a * feat[i] + off[lev[i]]
            if v > bv:
                bv, best = v, cand[i]
        e = np.dot(esc_w, h) + esc_b
        if (e > bv and tail_mode == 0) or tail_mode == 1 or (tail_mode >= 4 and (t * (tail_mode - 4)) % 4 < tail_mode - 4):
            tails += 1
            z = np.dot(emb, h)
            for i in range(m):
                z[cand[i]] = np.float32(-1e30)
            tb = np.argmax(z)
            zmax = z[tb]
            lse = zmax + np.log(np.exp(z - zmax).sum())
            if e > bv and e + zmax - lse > bv:
                best = tb
        toks[t + 1] = best
    return toks, tails


def load_escape(state):
    """state_dict of escape_lm.Head -> (core arrays, heads, esc_w, esc_b, a, off)."""
    core = {k[3:]: v for k, v in state.items() if k.startswith("lm.")}
    W, heads = load(core)
    g = lambda k: state[k].detach().cpu().numpy().astype(np.float32)
    return W, heads, np.ascontiguousarray(g("esc.weight")[0]), np.float32(g("esc.bias")[0]), np.float32(g("a")[0]), g("off")
