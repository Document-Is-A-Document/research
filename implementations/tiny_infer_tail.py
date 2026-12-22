"""Single-stream exact greedy decoding (numba) of the count-tail two-level model (escape_tail_lm.TailHead).

No full-vocabulary product is ever computed: the best tail token is the first entry of the precomputed
per-context top list that is not in the shortlist, and its probability needs the count mass of the m candidates
(m sparse-row lookups), which is only computed when P(ESC) exceeds the best candidate's probability.
Reuses tiny_infer.step and tiny_infer._cands. Checked against the PyTorch model in tests/test_tail.py.
"""
import numpy as np
from numba import njit
from tiny_infer import step, _cands, load_escape  # noqa: F401
from escape_tail_lm import tail_q


@njit(cache=True)
def generate_tail(prompt, n_new, m, mode, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb,
                  mem_in, mem_out, heads, esc_w, esc_b, a, off, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
                  rowptr, col, val, bow, p1, top):
    """mode 0: exact greedy, learned ESCAPE unit (tail compared only when P(ESC) > best candidate probability).
    mode 1: exact greedy, fixed list mass (P(list) = count mass of the list; compared at every token).
    mode 2: head-only greedy (never a tail token; an approximation of mode 0).
    Returns (tokens, number of tail comparisons, number of tail tokens emitted)."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    toks = np.zeros(len(prompt) + n_new, dtype=np.int64)
    toks[:len(prompt)] = prompt
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    z = np.zeros(m, dtype=np.float32)
    h = np.zeros(d, dtype=np.float32)
    ncmp = 0; ntail = 0
    for t in range(len(prompt)):
        h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
    for t in range(len(prompt) - 1, len(prompt) + n_new - 1):
        if t >= len(prompt):
            h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        _cands(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand, feat, lev)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = np.dot(emb[cand[i]], h) + a * feat[i] + off[lev[i]]
            z[i] = v
            if v > bv:
                bv, best = v, cand[i]
        if mode != 2:
            if mode == 0:
                e = np.dot(esc_w, h) + esc_b
                go = e > bv
            else:
                go = True
            if go:
                ncmp += 1
                c = toks[t]
                mass = 0.0
                for i in range(m):
                    mass += tail_q(c, cand[i], rowptr, col, val, bow, p1)
                tt = -1
                for i in range(top.shape[1]):
                    if stamp[top[c, i]] != t:
                        tt = top[c, i]
                        break
                lqt = np.log(tail_q(c, tt, rowptr, col, val, bow, p1))
                if mode == 0:
                    win = e + (lqt - np.log(max(1.0 - mass, 1e-300))) > bv
                else:
                    lse = bv + np.log(np.exp(z - bv).sum())
                    win = lqt > np.log(max(mass, 1e-300)) + (bv - lse)
                if win:
                    best = tt
                    ntail += 1
        toks[t + 1] = best
    return toks, ncmp, ntail


# ---------------------------------------------------------------------------------------------------------------
# Faster path (worker p8, EXP-08): the same decoding rule on the allocation-free step of tiny_infer_fast (w8).
# Added below the reference function; generate_tail above is unchanged.
from tiny_infer_fast import step_fast, _cands_fast, _dot  # noqa: E402


@njit(cache=True)
def generate_tail_fast(prompt, n_new, m, mode, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b,
                       nfw, nfb, mem_in, mem_out, heads, esc_w, esc_b, a_, off,
                       ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                       rowptr, col, val, bow, p1, top):
    """Same decoding rule and return values as generate_tail (modes 0 exact / 1 fixed list mass / 2 head-only), with
    the engine of tiny_infer_fast: weights from tiny_infer_fast.prepare, index from prepare_index_escape, no
    allocation per token, bucket-directory shortlist lookup, candidate scores as plain loops. No V*d product.
    The count part (mass of the list in float64, summed in candidate order; top-list scan; the comparison) is the
    reference's arithmetic operation for operation, so the two engines can differ only through the last bits of the
    hidden state and of the candidate scores (as generate_escape_fast against generate_escape)."""
    L, d, T = qkvT.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    dh = d // heads
    P = len(prompt)
    toks = np.zeros(P + n_new, dtype=np.int64)
    toks[:P] = prompt
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    hf = np.zeros(d, dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    z = np.zeros(m, dtype=np.float32)
    ncmp = 0; ntail = 0
    for t in range(P + n_new - 1):
        step_fast(toks, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                  Kt, Vc, heads, h, x, y, a, u, sc, hf)
        if t < P - 1:
            continue
        _cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                    stamp, t, cand, feat, lev)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = _dot(emb[cand[i]], hf) + a_ * feat[i] + off[lev[i]]
            z[i] = v
            if v > bv:
                bv, best = v, cand[i]
        if mode != 2:
            e = np.float32(0.0)
            if mode == 0:
                e = _dot(esc_w, hf) + esc_b
                go = e > bv
            else:
                go = True
            if go:
                ncmp += 1
                c = toks[t]
                mass = 0.0
                for i in range(m):
                    mass += tail_q(c, cand[i], rowptr, col, val, bow, p1)
                tt = -1
                for i in range(top.shape[1]):
                    if stamp[top[c, i]] != t:
                        tt = top[c, i]
                        break
                lqt = np.log(tail_q(c, tt, rowptr, col, val, bow, p1))
                if mode == 0:
                    win = e + (lqt - np.log(max(1.0 - mass, 1e-300))) > bv
                else:
                    s = np.float32(0.0)
                    for i in range(m):
                        s += np.exp(z[i] - bv)
                    lse = bv + np.log(s)
                    win = lqt > np.log(max(mass, 1e-300)) + (bv - lse)
                if win:
                    best = tt
                    ntail += 1
        toks[t + 1] = best
    return toks, ncmp, ntail
