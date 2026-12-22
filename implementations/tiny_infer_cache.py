"""Single-stream CPU decoding (numba) of the cache-extended two-level head (escape_cache_lm.CacheHead), worker p2.

Reuses tiny_infer.step (the core, KV cache) unchanged. New here:
  cands_at(...)              candidates, count feature, order, source and the 5 cache features for ONE position t of a
                             sequence that starts at window position 0, reading toks[0..t] only; same values as row t of
                             escape_cache_lm.batch_cache_shortlists (tests/test_tiny_infer_cache.py)
  generate_escape_cache(...) exact greedy decoding (tail on demand / always / never), as tiny_infer.generate_escape
  load_escape_cache(state)   state_dict of CacheHead -> arrays

Extra work per generated token against tiny_infer.generate_escape: three scans of the tokens so far (integer
compares, O(t)), 5*m multiply-adds for the features (320 at m = 64) and up to 3*m logarithms. No extra matrix product.
"""
import numpy as np
from numba import njit
from tiny_infer import step, load
from escape_cache_lm import _index_cands, NCF


@njit(cache=True)
def cands_at(toks, t, m, c, recent, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
             stamp, bpos, seen, s0, c0, last, s1, c1, c2, bc, bf, bl, cand, feat, lev, src, cf):
    """One position of escape_cache_lm._row. Scratch arrays (size V: stamp, seen, s0, s1 initialised to -1; bpos, c0,
    last, c1, c2; size m: bc, bf, bl) are reused across calls with strictly increasing t (t is the stamp id)."""
    nb = _index_cands(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, bpos, bc, bf, bl)
    xt = toks[t]
    xp = toks[t - 1] if t > 0 else -1
    for s in range(t + 1):
        w = toks[s]
        if s0[w] != t:
            s0[w] = t; c0[w] = 0
        c0[w] += 1; last[w] = s
    for s in range(t):
        if toks[s] == xt:
            w = toks[s + 1]
            if s1[w] != t:
                s1[w] = t; c1[w] = 0; c2[w] = 0
            c1[w] += 1
            if s > 0 and toks[s - 1] == xp:
                c2[w] += 1
    k = 0
    if c > 0:
        for s in range(t - 1, 0, -1):
            if k >= c:
                break
            if toks[s] == xt and toks[s - 1] == xp:
                w = toks[s + 1]
                if seen[w] != t:
                    seen[w] = t; cand[k] = w; src[k] = 1; k += 1
        for s in range(t - 1, -1, -1):
            if k >= c:
                break
            if toks[s] == xt:
                w = toks[s + 1]
                if seen[w] != t:
                    seen[w] = t; cand[k] = w; src[k] = 2; k += 1
        if recent:
            for s in range(t, -1, -1):
                if k >= c:
                    break
                w = toks[s]
                if seen[w] != t:
                    seen[w] = t; cand[k] = w; src[k] = 3; k += 1
    for i in range(nb):
        if k >= m:
            break
        w = bc[i]
        if seen[w] != t:
            seen[w] = t; cand[k] = w; src[k] = 0; k += 1
    w = 0
    while k < m:
        if seen[w] != t:
            seen[w] = t; cand[k] = w; src[k] = 0; k += 1
        w += 1
    for j in range(m):
        w = cand[j]
        if stamp[w] == t:
            feat[j] = bf[bpos[w]]; lev[j] = bl[bpos[w]]
        else:
            feat[j] = 0.0; lev[j] = 4
        n0 = c0[w] if s0[w] == t else 0
        n1 = c1[w] if s1[w] == t else 0
        n2 = c2[w] if s1[w] == t else 0
        cf[j, 0] = np.log(1.0 + n2); cf[j, 1] = np.log(1.0 + n1); cf[j, 2] = np.log(1.0 + n0)
        if n0 > 0:
            cf[j, 3] = 1.0; cf[j, 4] = 0.2 * np.log(1.0 + t - last[w])
        else:
            cf[j, 3] = 0.0; cf[j, 4] = 0.0


@njit(cache=True)
def rows_reference(x, m, c, recent, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """cands_at for every position of one sequence (for tests): cand, feat, lev, src, cf like batch_cache_shortlists."""
    T_ = x.shape[0]
    stamp = np.full(V, -1, dtype=np.int64); bpos = np.zeros(V, dtype=np.int64); seen = np.full(V, -1, dtype=np.int64)
    s0 = np.full(V, -1, dtype=np.int64); c0 = np.zeros(V, dtype=np.int64); last = np.zeros(V, dtype=np.int64)
    s1 = np.full(V, -1, dtype=np.int64); c1 = np.zeros(V, dtype=np.int64); c2 = np.zeros(V, dtype=np.int64)
    bc = np.zeros(m, dtype=np.int64); bf = np.zeros(m, dtype=np.float32); bl = np.zeros(m, dtype=np.int64)
    cand = np.zeros((T_, m), dtype=np.int64); feat = np.zeros((T_, m), dtype=np.float32)
    lev = np.zeros((T_, m), dtype=np.int64); src = np.zeros((T_, m), dtype=np.int64)
    cf = np.zeros((T_, m, NCF), dtype=np.float32)
    for t in range(T_):
        cands_at(x, t, m, c, recent, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
                 stamp, bpos, seen, s0, c0, last, s1, c1, c2, bc, bf, bl, cand[t], feat[t], lev[t], src[t], cf[t])
    return cand, feat, lev, src, cf


@njit(cache=True)
def generate_escape_cache(prompt, n_new, m, c, recent, tail_mode, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b,
                          nfw, nfb, mem_in, mem_out, heads, esc_w, esc_b, a, off, wc, soff0,
                          ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """Greedy decoding of CacheHead. tail_mode 0: exact greedy, tail (full vocabulary product) only when P(ESC) exceeds
    the best candidate's probability; 1: tail at every token (same tokens); 2: head only (approximate).
    off has 5 entries (order 0..3, not-an-index-candidate), wc 5 feature weights, soff0 4 source offsets (soff0[0] = 0).
    len(prompt) + n_new must not exceed the trained context length. Returns (tokens, number of tail evaluations)."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    toks = np.zeros(len(prompt) + n_new, dtype=np.int64)
    toks[:len(prompt)] = prompt
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64); bpos = np.zeros(V, dtype=np.int64); seen = np.full(V, -1, dtype=np.int64)
    s0 = np.full(V, -1, dtype=np.int64); c0 = np.zeros(V, dtype=np.int64); last = np.zeros(V, dtype=np.int64)
    s1 = np.full(V, -1, dtype=np.int64); c1 = np.zeros(V, dtype=np.int64); c2 = np.zeros(V, dtype=np.int64)
    bc = np.zeros(m, dtype=np.int64); bf = np.zeros(m, dtype=np.float32); bl = np.zeros(m, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    src = np.zeros(m, dtype=np.int64); cf = np.zeros((m, NCF), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32)
    tails = 0
    for t in range(len(prompt)):
        h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
    for t in range(len(prompt) - 1, len(prompt) + n_new - 1):
        if t >= len(prompt):
            h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        cands_at(toks, t, m, c, recent, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
                 stamp, bpos, seen, s0, c0, last, s1, c1, c2, bc, bf, bl, cand, feat, lev, src, cf)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = np.dot(emb[cand[i]], h) + a * feat[i] + off[lev[i]] + soff0[src[i]]
            for j in range(NCF):
                v += wc[j] * cf[i, j]
            if v > bv:
                bv, best = v, cand[i]
        e = np.dot(esc_w, h) + esc_b
        if (e > bv and tail_mode == 0) or tail_mode == 1:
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


def load_escape_cache(state):
    """state_dict of escape_cache_lm.CacheHead -> (core arrays, heads, esc_w, esc_b, a, off[5], wc[5], soff0[4])."""
    core = {k[3:]: v for k, v in state.items() if k.startswith("lm.")}
    W, heads = load(core)
    g = lambda k: state[k].detach().cpu().numpy().astype(np.float32)
    soff0 = np.concatenate([np.zeros(1, dtype=np.float32), g("soff")])
    return W, heads, np.ascontiguousarray(g("esc.weight")[0]), np.float32(g("esc.bias")[0]), np.float32(g("a")[0]), g("off"), g("wc"), soff0
