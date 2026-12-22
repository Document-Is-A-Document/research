"""Single-stream CPU decoding of the keyed two-level head (escape_keyed_lm.KeyedHead), reference-engine style
(tiny_infer.step for the cores, the per-position candidate routine of keyed_index for the head).

Per token:  [key core step + int8 rounding + product-quantiser assignment]   (neural keys only)
            head core step, literal + keyed lookups, m+1 head logits, escape test, tail product only if needed.
key_mode 0: no neural levels (pattern keys only, or no keyed source: then the output equals tiny_infer.generate_escape)
key_mode 1: neural keys from a SEPARATE frozen key core (two core steps per token)
key_mode 2: neural keys from the head core's own state (one core step per token; the frozen-core variant)
out_emb: the output embedding matrix (the input embeddings when tied; a separate matrix for untied heads)
Keyed levels must be ordered: neural levels first, then pattern levels (as in a source 'NK+PAT').
tail_mode as in tiny_infer.generate_escape: 0 exact greedy, 1 tail always (same output), 2 head only (approximate).
"""
import numpy as np
from numba import njit

from keyed_index import NOKEY, NXF, _pat_key, _pos_keyed
from tiny_infer import load, step

Q8_SCALE = np.float32(24.0)


@njit(cache=True)
def _q8(h, mu, sig):
    q = np.rint((h - mu) * (Q8_SCALE / sig))            # round half to even, like torch.round
    for i in range(q.shape[0]):
        if q[i] > 127.0:
            q[i] = 127.0
        elif q[i] < -127.0:
            q[i] = -127.0
    return q.astype(np.float32)


@njit(cache=True)
def _nearest(x, c, cn):
    best = 0; bv = np.float32(1e30)
    for k in range(c.shape[0]):
        v = cn[k] - np.float32(2.0) * np.dot(c[k], x)
        if v < bv:
            bv = v; best = k
    return best


@njit(cache=True)
def pq_codes(q, tok, tq, groups, cents, cn, tree, tn, codes):
    """q [d] float32 (int8-valued), tq [V, d] per-token mean (residual codes; shape [0, d]: none), groups [n_sub, dsub],
    cents [n_sub, K, dsub], cn [n_sub, K] squared norms, tree [n_sub, K1, K2, dsub] (K2 = 0: flat), tn [n_sub, K1, K2]
    -> codes [n_sub]."""
    for j in range(groups.shape[0]):
        x = np.empty(groups.shape[1], dtype=np.float32)
        for i in range(groups.shape[1]):
            x[i] = q[groups[j, i]]
            if tq.shape[0] > 0:
                x[i] -= tq[tok, groups[j, i]]
        a = _nearest(x, cents[j], cn[j])
        if tree.shape[2] > 0:
            a = a * tree.shape[2] + _nearest(x, tree[j, a], tn[j, a])
        codes[j] = a


@njit(cache=True)
def nk_key(codes, tok, prev, parts, bits, jbits, K):
    """one level key from the sub-codes (same value as neural_key.code_keys).
    parts: -1 end, -2 current token, -3 joint code, -4 previous token (prev < 0: no key), j >= 0 sub-code j."""
    key = np.uint64(0)
    for p in parts:
        if p == -1:
            break
        if p == -3:
            joint = np.uint64(0)
            for j in range(codes.shape[0]):
                joint = joint * np.uint64(K[j]) + np.uint64(codes[j])
            key = (key << np.uint64(jbits)) | joint
        elif p == -2:
            key = (key << np.uint64(14)) | np.uint64(tok)
        elif p == -4:
            if prev < 0:
                return NOKEY
            key = (key << np.uint64(14)) | np.uint64(prev)
        else:
            key = (key << np.uint64(bits[p])) | np.uint64(codes[p])
    return key


@njit(cache=True)
def generate_keyed(prompt, n_new, m, c, R, min_lc, min_ls, tail_mode,
                   emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, heads,
                   out_emb, esc_w, esc_b, a, off, wx, tau,
                   ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
                   xk, xn, xl, xc, xoff,
                   cls, pat_off, pat_kind, pat_start,
                   key_mode, k_emb, k_pos, k_n1w, k_n1b, k_qkv, k_ow, k_n2w, k_n2b, k_f1w, k_f1b, k_f2w, k_f2b, k_nfw, k_nfb,
                   k_mem_in, k_mem_out, k_heads, mu, sig, tq, groups, cents, cn, tree, tn, nk_parts, nk_bits, nk_jbits, nk_K):
    """Greedy decoding of n_new tokens after `prompt`. Returns (tokens, number of tail evaluations)."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    n_lev = xoff.shape[0] - 1
    n_nk = nk_parts.shape[0] if key_mode > 0 else 0
    n_pat = pat_start.shape[0] - 1
    toks = np.zeros(len(prompt) + n_new, dtype=np.int64)
    toks[:len(prompt)] = prompt
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    kL = k_qkv.shape[0]; kd = k_emb.shape[1]
    kKc = np.zeros((kL, k_heads, T, kd // k_heads), dtype=np.float32)
    kVc = np.zeros((kL, k_heads, T, kd // k_heads), dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64); bpos = np.zeros(V, dtype=np.int64); seen = np.full(V, -1, dtype=np.int64)
    xs = np.full((max(n_lev, 1), V), -1, dtype=np.int64)
    xv = np.zeros((max(n_lev, 1), V), dtype=np.float32); xcv = np.zeros((max(n_lev, 1), V), dtype=np.float32)
    bc = np.zeros(m, dtype=np.int64); bf = np.zeros(m, dtype=np.float32); bl = np.zeros(m, dtype=np.int64)
    ex = np.zeros(max(c, 1), dtype=np.int64); exl = np.zeros(max(c, 1), dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    src = np.zeros(m, dtype=np.int64); xf = np.zeros((m, NXF * max(n_lev, 1)), dtype=np.float32)
    qk = np.zeros(max(n_lev, 1), dtype=np.uint64)
    codes = np.zeros(max(groups.shape[0], 1), dtype=np.int64)
    h = np.zeros(d, dtype=np.float32); hk = np.zeros(kd, dtype=np.float32)
    tails = 0
    n_total = len(prompt) + n_new
    for t in range(n_total - 1):
        h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        if key_mode == 1:
            hk = step(toks, t, k_emb, k_pos, k_n1w, k_n1b, k_qkv, k_ow, k_n2w, k_n2b, k_f1w, k_f1b, k_f2w, k_f2b, k_nfw, k_nfb,
                      k_mem_in, k_mem_out, kKc, kVc, k_heads)
        if t < len(prompt) - 1:
            continue
        if key_mode > 0:
            pq_codes(_q8(hk if key_mode == 1 else h, mu, sig), toks[t], tq, groups, cents, cn, tree, tn, codes)
            for l in range(n_nk):
                qk[l] = nk_key(codes, toks[t], toks[t - 1] if t > 0 else -1, nk_parts[l], nk_bits, nk_jbits, nk_K)
        for l in range(n_pat):
            qk[n_nk + l] = _pat_key(toks, t, l, cls, pat_off, pat_kind, pat_start)
        _pos_keyed(toks, t, qk, m, c, R, min_lc, min_ls, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, xk, xn, xl, xc, xoff,
                   stamp, bpos, seen, xs, xv, xcv, bc, bf, bl, ex, exl, cand, feat, lev, src, xf)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = tau * np.dot(out_emb[cand[i]], h) + a * feat[i] + off[lev[i]]
            for k in range(NXF * n_lev):
                v += wx[k] * xf[i, k]
            if v > bv:
                bv, best = v, cand[i]
        e = np.dot(esc_w, h) + esc_b
        if (e > bv and tail_mode == 0) or tail_mode == 1:
            tails += 1
            z = np.dot(out_emb, h)
            for i in range(m):
                z[cand[i]] = np.float32(-1e30)
            tb = np.argmax(z)
            zmax = z[tb]
            lse = zmax + np.log(np.exp(z - zmax).sum())
            if e > bv and e + zmax - lse > bv:
                best = tb
        toks[t + 1] = best
    return toks, tails


def _empty_core(d=4):
    """placeholder key-core arrays for key_mode 0 / 2 (never read)."""
    z = lambda *s: np.zeros(s, dtype=np.float32)
    return (z(1, d), z(1, d), z(0, d), z(0, d), z(0, 3 * d, d), z(0, d, d), z(0, d), z(0, d), z(0, 4 * d, d), z(0, 4 * d),
            z(0, d, 4 * d), z(0, d), z(d), z(d), z(1, 1, d), z(1, 1, d)), 1


def pack_pq(pq):
    """PQ object -> arrays for pq_codes (all sub-quantisers must have equal shapes)."""
    groups = np.ascontiguousarray(np.stack(pq.groups)).astype(np.int64)
    cents = np.ascontiguousarray(np.stack([c.numpy() for c in pq.cents])).astype(np.float32)
    cn = (cents * cents).sum(-1).astype(np.float32)
    if pq.tree is not None:
        tree = np.ascontiguousarray(np.stack([t.numpy() for t in pq.tree])).astype(np.float32)
    else:
        tree = np.zeros((cents.shape[0], 1, 0, cents.shape[2]), dtype=np.float32)
    tn = (tree * tree).sum(-1).astype(np.float32)
    d = int(sum(len(g) for g in pq.groups))
    tq = pq.tq.numpy().astype(np.float32) if pq.tq is not None else np.zeros((0, d), dtype=np.float32)
    return np.ascontiguousarray(tq), groups, cents, cn, tree, tn


def pack_levels(levels, K):
    """neural level templates (list of tuples of 'J' / 't' / 'c<j>') -> (parts [n, maxlen], bits, jbits, K) for nk_key."""
    ml = max(len(p) for p in levels) if levels else 1
    parts = np.full((len(levels), ml), -1, dtype=np.int64)
    for l, ps in enumerate(levels):
        for i, p in enumerate(ps):
            parts[l, i] = {"J": -3, "t": -2, "p": -4}[p] if p in ("J", "t", "p") else int(p[1:])
    bits = np.array([int(np.ceil(np.log2(k))) for k in K], dtype=np.int64)
    jbits = int(np.ceil(np.log2(float(np.prod([float(k) for k in K])))))
    return parts, bits, jbits, np.asarray(K, dtype=np.int64)


def engine_args(model, key_mode=None):
    """KeyedHead (trained, eval) -> the positional arguments of generate_keyed after
    (prompt, n_new, m, c, R, min_lc, min_ls, tail_mode); min_lc, min_ls = np.float32(model.min_lc), np.float32(model.min_ls).
    The key function may be None, a PatternKeyFn, a NeuralKeyFn, or CatKeyFn([NeuralKeyFn, PatternKeyFn]).
    key_mode: None = 1 if the source has neural levels else 0; pass 2 for the one-core variant (keys from the head core)."""
    from escape_keyed_lm import CatKeyFn, NeuralKeyFn, PatternKeyFn
    from keyed_index import make_patterns
    sd = model.state_dict()
    core = {k[3:]: v for k, v in sd.items() if k.startswith("lm.")}
    W, heads = load(core)
    g = lambda k: sd[k].detach().cpu().numpy().astype(np.float32)
    fns = [] if model.keyfn is None else (model.keyfn.fns if isinstance(model.keyfn, CatKeyFn) else [model.keyfn])
    nk = [f for f in fns if isinstance(f, NeuralKeyFn)]
    pt = [f for f in fns if isinstance(f, PatternKeyFn)]
    assert len(nk) <= 1 and len(pt) <= 1 and (not nk or fns[0] is nk[0]), "levels must be: neural first, then pattern"
    if pt:
        cls, pat = pt[0].cls.astype(np.int32), pt[0].pat
    else:
        cls, pat = np.zeros(1, dtype=np.int32), make_patterns([])
    d = W[0].shape[1]
    if nk:
        assert nk[0].lag == 0, "lagged keys have no compiled decoding path"
        km, pq = nk[0].km, nk[0].pq
        kW, kheads = load({k: v for k, v in km.lm.state_dict().items()})
        mu, sig = km.mu.numpy().astype(np.float32), km.sig.numpy().astype(np.float32)
        tq, groups, cents, cn, tree, tn = pack_pq(pq)
        parts, bits, jbits, K = pack_levels(nk[0].levels, pq.K)
        mode = 1 if key_mode is None else key_mode
        if mode == 2:
            kW, kheads = _empty_core(d)
    else:
        kW, kheads = _empty_core(d)
        mu, sig = np.zeros(d, np.float32), np.ones(d, np.float32)
        tq = np.zeros((0, d), np.float32)
        groups = np.zeros((0, 1), np.int64); cents = np.zeros((0, 1, 1), np.float32); cn = np.zeros((0, 1), np.float32)
        tree = np.zeros((0, 1, 0, 1), np.float32); tn = np.zeros((0, 1, 0), np.float32)
        parts, bits, jbits, K = np.zeros((0, 1), np.int64), np.zeros(1, np.int64), 0, np.ones(1, np.int64)
        mode = 0
    out_emb = np.ascontiguousarray(g("out")) if "out" in sd else W[0]
    return (*W, heads, out_emb, np.ascontiguousarray(g("esc.weight")[0]), np.float32(g("esc.bias")[0]), np.float32(g("a")[0]), g("off"), g("wx"), np.float32(g("tau")[0]),
            *model.IDX, *model.XL, cls, *pat, mode, *kW, kheads, mu, sig, tq, groups, cents, cn, tree, tn, parts, bits, jbits, K)
