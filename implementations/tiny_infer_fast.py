"""Faster single-stream CPU engine for the tiny models (same outputs as implementations/tiny_infer.py).

Differences from tiny_infer.py (all exact up to float32 rounding; no approximation that can change a token
other than at a numerical tie):
  * no allocation in the per-token path: every buffer is created once per sequence and written in place;
  * weights stored transposed so each matrix-vector product is a sum of columns (a loop LLVM vectorises
    without any floating-point reordering) and accumulates straight into its destination;
  * LayerNorm, GELU and the attention softmax are hand-written loops; erf and exp are evaluated by
    polynomials in float64 inside vectorisable loops (errors < 1e-9, far below float32 rounding);
  * the key cache is stored transposed ([heads, dh, T]) so the attention scores are also a sum of columns;
  * the shortlist lookup uses a bucket directory over the top bits of the (hashed, hence uniform) key
    instead of np.searchsorted over the whole key array: 2 cache misses instead of ~20, same result;
  * candidate scores are plain loops (no np.dot call per candidate);
  * the tail of the two-level model computes log-sum-exp with the vectorised exp in float64 and falls back to
    the reference float32 formula only inside a proven error band (see _tail_wins);
  * optionally (prepare_screen) the full-vocabulary product is screened with an int8 copy of the embedding
    that carries a proven error bound; rows the bound cannot exclude are evaluated exactly, so the argmax is
    the exact one and the tail decision falls back to the float32 product when the bound cannot decide.

Use:  FW = prepare(W)            # W, heads = tiny_infer.load(state)
      S  = prepare_index(ck2, nt2, ck3, nt3, ck4, nt4, uni)          # for generate_fast
      E  = prepare_index_escape(*IDX)                                # for generate_escape_fast
      SC = prepare_screen(FW[0])   # optional int8 screening of the full-vocabulary product; else SC = NO_SCREEN
      generate_fast(prompt, n_new, m, *FW, heads, *S, *SC)
      generate_escape_fast(prompt, n_new, m, tail_mode, *FW, heads, esc_w, esc_b, a, off, *E, *SC)
"""
import math
import numpy as np
from numba import njit
from tiny_infer import _hash_row, _key

_CT = {"contract"}                       # allow fused multiply-add only (no reordering)
_RE = {"reassoc", "contract"}            # allow reordering of sums (used for reductions only)

DIR_BITS = 22                            # default size (log2) of the bucket directory per key array (16 MB each)


# ----------------------------------------------------------------------------------------------- kernels
@njit(cache=True, fastmath=_CT)
def _mv_acc(Wt, x, y):
    """y += W x, with Wt = W.T stored contiguous [n_in, n_out]. 8 columns per pass; no reduction, so the
    result does not depend on vector width."""
    n_in, n_out = Wt.shape
    j = 0
    while j + 8 <= n_in:
        x0, x1, x2, x3 = x[j], x[j + 1], x[j + 2], x[j + 3]
        x4, x5, x6, x7 = x[j + 4], x[j + 5], x[j + 6], x[j + 7]
        for i in range(n_out):
            y[i] += (Wt[j, i] * x0 + Wt[j + 1, i] * x1 + Wt[j + 2, i] * x2 + Wt[j + 3, i] * x3
                     + Wt[j + 4, i] * x4 + Wt[j + 5, i] * x5 + Wt[j + 6, i] * x6 + Wt[j + 7, i] * x7)
        j += 8
    while j < n_in:
        x0 = x[j]
        for i in range(n_out):
            y[i] += Wt[j, i] * x0
        j += 1


@njit(cache=True, fastmath=_RE)
def _dot(a, b):
    s = np.float32(0.0)
    for i in range(a.shape[0]):
        s += a[i] * b[i]
    return s


@njit(cache=True, fastmath=_RE)
def _ln(h, w, b, out):
    """LayerNorm (eps 1e-5), out must not overlap h."""
    d = h.shape[0]
    s = np.float32(0.0)
    for i in range(d):
        s += h[i]
    m = s / np.float32(d)
    v = np.float32(0.0)
    for i in range(d):
        c = h[i] - m
        v += c * c
    r = np.sqrt(v / np.float32(d) + np.float32(1e-5))
    for i in range(d):
        out[i] = (h[i] - m) / r * w[i] + b[i]


@njit(cache=True, fastmath=_CT)
def _erf32(x):
    """float32 erf via a degree-18 polynomial in x^2 evaluated in float64 (|error| < 5e-10 before the final
    rounding to float32; exactly +-1 for |x| >= 4, as the float32 erf)."""
    z = np.float64(x)
    if z > 4.0:
        z = 4.0
    if z < -4.0:
        z = -4.0
    w = z * z * 0.125 - 1.0
    p = 9.735200715707411e-05
    p = p * w - 0.00024670882708866426
    p = p * w + 0.00015834104316908394
    p = p * w - 0.0003243025756343977
    p = p * w + 0.0014380182697562452
    p = p * w - 0.0029118390028961254
    p = p * w + 0.00474682937781628
    p = p * w - 0.00838207414155289
    p = p * w + 0.014397568210972708
    p = p * w - 0.022563597700338604
    p = p * w + 0.03304758579221761
    p = p * w - 0.045744001732124576
    p = p * w + 0.05988893544526396
    p = p * w - 0.07473053609826658
    p = p * w + 0.09020883404914279
    p = p * w - 0.10771028937938183
    p = p * w + 0.13167512178024238
    p = p * w - 0.17657623587308136
    p = p * w + 0.35353099561883206
    return np.float32(p * z)


@njit(cache=True, fastmath=_CT)
def _gelu_inplace(u):
    """exact (erf) GELU, same float32 expression as tiny_infer._gelu apart from the erf evaluation."""
    for i in range(u.shape[0]):
        x = u[i]
        z = np.float64(x) * 0.7071067811865476
        if z > 4.0:
            z = 4.0
        if z < -4.0:
            z = -4.0
        w = z * z * 0.125 - 1.0
        p = 9.735200715707411e-05
        p = p * w - 0.00024670882708866426
        p = p * w + 0.00015834104316908394
        p = p * w - 0.0003243025756343977
        p = p * w + 0.0014380182697562452
        p = p * w - 0.0029118390028961254
        p = p * w + 0.00474682937781628
        p = p * w - 0.00838207414155289
        p = p * w + 0.014397568210972708
        p = p * w - 0.022563597700338604
        p = p * w + 0.03304758579221761
        p = p * w - 0.045744001732124576
        p = p * w + 0.05988893544526396
        p = p * w - 0.07473053609826658
        p = p * w + 0.09020883404914279
        p = p * w - 0.10771028937938183
        p = p * w + 0.13167512178024238
        p = p * w - 0.17657623587308136
        p = p * w + 0.35353099561883206
        u[i] = np.float32(0.5) * x * (np.float32(1.0) + np.float32(p * z))


@njit(cache=True, fastmath=_CT)
def _exp64(x):
    """exp(x) for x <= 0 in float64: Taylor polynomial of degree 13 at x/128 followed by 7 squarings.
    Arguments below -104 are clamped (exp(-104) < 1e-45, below the smallest float32).
    Relative error < 2e-10: the truncation error at |x/128| <= 0.8125 is 0.8125^14/14! = 6.3e-13 absolute on a
    value >= 0.44, i.e. < 1.5e-12 relative, multiplied by 128 by the squarings."""
    if x < -104.0:
        x = -104.0
    r = x * 0.0078125
    p = 1.0 / 6227020800.0
    p = p * r + 1.0 / 479001600.0
    p = p * r + 1.0 / 39916800.0
    p = p * r + 1.0 / 3628800.0
    p = p * r + 1.0 / 362880.0
    p = p * r + 1.0 / 40320.0
    p = p * r + 1.0 / 5040.0
    p = p * r + 1.0 / 720.0
    p = p * r + 1.0 / 120.0
    p = p * r + 1.0 / 24.0
    p = p * r + 1.0 / 6.0
    p = p * r + 0.5
    p = p * r + 1.0
    p = p * r + 1.0
    p = p * p
    p = p * p
    p = p * p
    p = p * p
    p = p * p
    p = p * p
    p = p * p
    return p


@njit(cache=True, fastmath=_CT)
def _exp_shift(sc, n, mx):
    """sc[i] = exp(sc[i] - mx) for i < n (sc[i] <= mx)."""
    for i in range(n):
        x = np.float64(sc[i] - mx)
        if x < -104.0:
            x = -104.0
        r = x * 0.0078125
        p = 1.0 / 6227020800.0
        p = p * r + 1.0 / 479001600.0
        p = p * r + 1.0 / 39916800.0
        p = p * r + 1.0 / 3628800.0
        p = p * r + 1.0 / 362880.0
        p = p * r + 1.0 / 40320.0
        p = p * r + 1.0 / 5040.0
        p = p * r + 1.0 / 720.0
        p = p * r + 1.0 / 120.0
        p = p * r + 1.0 / 24.0
        p = p * r + 1.0 / 6.0
        p = p * r + 0.5
        p = p * r + 1.0
        p = p * r + 1.0
        p = p * p
        p = p * p
        p = p * p
        p = p * p
        p = p * p
        p = p * p
        p = p * p
        sc[i] = np.float32(p)


@njit(cache=True, fastmath=_CT)
def _exp_shift64(z, mx, out):
    """out[i] = exp(z[i] - mx) in float64 (z float32, z[i] <= mx)."""
    for i in range(z.shape[0]):
        x = np.float64(z[i]) - mx
        if x < -104.0:
            x = -104.0
        r = x * 0.0078125
        p = 1.0 / 6227020800.0
        p = p * r + 1.0 / 479001600.0
        p = p * r + 1.0 / 39916800.0
        p = p * r + 1.0 / 3628800.0
        p = p * r + 1.0 / 362880.0
        p = p * r + 1.0 / 40320.0
        p = p * r + 1.0 / 5040.0
        p = p * r + 1.0 / 720.0
        p = p * r + 1.0 / 120.0
        p = p * r + 1.0 / 24.0
        p = p * r + 1.0 / 6.0
        p = p * r + 0.5
        p = p * r + 1.0
        p = p * r + 1.0
        p = p * p
        p = p * p
        p = p * p
        p = p * p
        p = p * p
        p = p * p
        p = p * p
        out[i] = p


@njit(cache=True)
def _max(a, n):
    """max(a[:n]) for finite a (n >= 1). 32 independent running maxima, so that the loop over a block is an
    element-wise operation the compiler vectorises (a plain running maximum is compiled as a scalar chain)."""
    m = a[0]
    i = 0
    if n >= 64:
        lanes = np.empty(32, dtype=np.float32)
        for k in range(32):
            lanes[k] = a[k]
        i = 32
        while i + 32 <= n:
            for k in range(32):
                v = a[i + k]
                l = lanes[k]
                lanes[k] = v if v > l else l
            i += 32
        for k in range(32):
            if lanes[k] > m:
                m = lanes[k]
    while i < n:
        if a[i] > m:
            m = a[i]
        i += 1
    return m


@njit(cache=True)
def _count_ge(a, lo, hi, x):
    c = 0
    for i in range(lo, hi):
        c += 1 if a[i] >= x else 0
    return c


@njit(cache=True, fastmath=_RE)
def _sum32(a, n):
    s = np.float32(0.0)
    for i in range(n):
        s += a[i]
    return s


@njit(cache=True, fastmath=_RE)
def _sum64(a):
    s = 0.0
    for i in range(a.shape[0]):
        s += a[i]
    return s


@njit(cache=True)
def _argmax(z):
    """first index of the maximum (as np.argmax for finite input)."""
    n = z.shape[0]
    m = _max(z, n)
    lo = 0
    while lo < n:                                   # find the first block of 256 that contains the maximum
        hi = min(lo + 256, n)
        if _count_ge(z, lo, hi, m) > 0:
            for i in range(lo, hi):
                if z[i] == m:
                    return i
        lo = hi
    return 0


@njit(cache=True, fastmath=_CT)
def _wsum4(V, p, n, out):
    """out[k] = sum_{tau<n} p[tau] * V[tau, k]; V [T, dh] contiguous; 4 rows per pass."""
    dh = out.shape[0]
    for k in range(dh):
        out[k] = np.float32(0.0)
    j = 0
    while j + 4 <= n:
        p0, p1, p2, p3 = p[j], p[j + 1], p[j + 2], p[j + 3]
        for k in range(dh):
            out[k] += V[j, k] * p0 + V[j + 1, k] * p1 + V[j + 2, k] * p2 + V[j + 3, k] * p3
        j += 4
    while j < n:
        p0 = p[j]
        for k in range(dh):
            out[k] += V[j, k] * p0
        j += 1


@njit(cache=True, fastmath=_CT)
def _scores(Kt, q, n, scale, sc):
    """sc[tau] = scale * sum_k Kt[k, tau] * q[k] for tau < n; Kt [dh, T] contiguous; 4 columns per pass."""
    dh = Kt.shape[0]
    for i in range(n):
        sc[i] = np.float32(0.0)
    j = 0
    while j + 4 <= dh:
        q0, q1, q2, q3 = q[j], q[j + 1], q[j + 2], q[j + 3]
        for i in range(n):
            sc[i] += Kt[j, i] * q0 + Kt[j + 1, i] * q1 + Kt[j + 2, i] * q2 + Kt[j + 3, i] * q3
        j += 4
    while j < dh:
        q0 = q[j]
        for i in range(n):
            sc[i] += Kt[j, i] * q0
        j += 1
    for i in range(n):
        sc[i] *= scale


# ------------------------------------------------------------------------------------------------- core
@njit(cache=True)
def step_fast(toks, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
              Kt, Vc, heads, h, x, y, a, u, sc, hf):
    """process toks[t]; the final hidden state is written to hf (d,).
    Kt [L, heads, dh, T], Vc [L, heads, T, dh]; h, x, a, hf (d,), y (3d,), u (4d,), sc (T,) are work buffers."""
    L, d = qkvT.shape[0], emb.shape[1]
    tok = toks[t]
    for i in range(d):
        h[i] = emb[tok, i] + pos[t, i]
    if mem_in.shape[1] > 1:
        for j in range(mem_in.shape[0]):
            r = _hash_row(toks, t, j + 2, mem_in.shape[1])
            for i in range(d):
                h[i] += mem_in[j, r, i]
    dh = d // heads
    scale = np.float32(1.0 / np.sqrt(dh))
    n = t + 1
    for l in range(L):
        _ln(h, n1w[l], n1b[l], x)
        for i in range(3 * d):
            y[i] = np.float32(0.0)
        _mv_acc(qkvT[l], x, y)
        for hd in range(heads):
            lo = hd * dh
            for k in range(dh):
                Kt[l, hd, k, t] = y[d + lo + k]
                Vc[l, hd, t, k] = y[2 * d + lo + k]
            _scores(Kt[l, hd], y[lo:lo + dh], n, scale, sc)
            _exp_shift(sc, n, _max(sc, n))
            s = _sum32(sc, n)
            ah = a[lo:lo + dh]
            _wsum4(Vc[l, hd], sc, n, ah)
            for k in range(dh):
                ah[k] /= s
        _mv_acc(owT[l], a, h)
        _ln(h, n2w[l], n2b[l], x)
        for i in range(4 * d):
            u[i] = f1b[l, i]
        _mv_acc(f1T[l], x, u)
        _gelu_inplace(u)
        for i in range(d):
            h[i] += f2b[l, i]
        _mv_acc(f2T[l], u, h)
    _ln(h, nfw, nfb, hf)
    if mem_out.shape[1] > 1:
        for j in range(mem_out.shape[0]):
            r = _hash_row(toks, t, j + 2, mem_out.shape[1])
            for i in range(d):
                hf[i] += mem_out[j, r, i]


@njit(cache=True)
def hidden_states_fast(toks, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out, heads):
    """final hidden state of every position of toks: [len(toks), d] (for tests)."""
    L, d, T = qkvT.shape[0], emb.shape[1], pos.shape[0]
    dh = d // heads
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    H = np.zeros((len(toks), d), dtype=np.float32)
    for t in range(len(toks)):
        step_fast(toks, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                  Kt, Vc, heads, h, x, y, a, u, sc, H[t])
    return H


@njit(cache=True)
def _full_logits(embT, h, z):
    for i in range(z.shape[0]):
        z[i] = np.float32(0.0)
    _mv_acc(embT, h, z)


# ------------------------------------------------------------------------- screened full-vocabulary product
# The V x d product E h reads 4 MB at V = 8,192, d = 128: more than the per-token weights of the whole core, and it
# pushes them out of the L2 cache. Screening replaces it by a product with an int8 copy of E (1 MB) that carries a
# PROVEN error bound, followed by exact dot products for the few rows the bound cannot exclude.
#   E_w = s_w Q_w + R_w,  Q_w int8,  s_w = max|E_w| / 127,  r_w = ||R_w||_2          (prepare_screen)
#   zs_w := s_w (Q_w . h)   =>   |E_w . h - zs_w| <= r_w ||h||_2                      (Cauchy-Schwarz)
# and, with float32 rounding of both zs_w and of the exact logit z_w = fl(_dot8(E_w, h)) included (prepare_screen),
#   | z_w - zs_w | <= ep_w := cw_w * ||h||_2 .
# _dot8 evaluates one row with the expression _mv_acc uses, so z_w is the very number _full_logits produces and the
# screened path returns the same tokens as the unscreened one, ties included.
@njit(cache=True, fastmath=_CT)
def _mv_acc_i8(Qt, x, y):
    """y += Q x with Qt = Q.T int8 or int16 [n_in, n_out] (as _mv_acc)."""
    n_in, n_out = Qt.shape
    j = 0
    while j + 8 <= n_in:
        x0, x1, x2, x3 = x[j], x[j + 1], x[j + 2], x[j + 3]
        x4, x5, x6, x7 = x[j + 4], x[j + 5], x[j + 6], x[j + 7]
        for i in range(n_out):
            y[i] += (np.float32(Qt[j, i]) * x0 + np.float32(Qt[j + 1, i]) * x1 + np.float32(Qt[j + 2, i]) * x2
                     + np.float32(Qt[j + 3, i]) * x3 + np.float32(Qt[j + 4, i]) * x4 + np.float32(Qt[j + 5, i]) * x5
                     + np.float32(Qt[j + 6, i]) * x6 + np.float32(Qt[j + 7, i]) * x7)
        j += 8
    while j < n_in:
        x0 = x[j]
        for i in range(n_out):
            y[i] += np.float32(Qt[j, i]) * x0
        j += 1


@njit(cache=True, fastmath=_CT)
def _dot8(r, x):
    """one element of _mv_acc's result (y = 0 on entry): the same expression in the same order, so that a row
    evaluated here is bit-identical to the corresponding entry of _full_logits (checked in the tests)."""
    n = r.shape[0]
    s = np.float32(0.0)
    j = 0
    while j + 8 <= n:
        s += (r[j] * x[j] + r[j + 1] * x[j + 1] + r[j + 2] * x[j + 2] + r[j + 3] * x[j + 3]
              + r[j + 4] * x[j + 4] + r[j + 5] * x[j + 5] + r[j + 6] * x[j + 6] + r[j + 7] * x[j + 7])
        j += 8
    while j < n:
        s += r[j] * x[j]
        j += 1
    return s


@njit(cache=True, fastmath=_RE)
def _norm2(h):
    s = 0.0
    for i in range(h.shape[0]):
        s += np.float64(h[i]) * np.float64(h[i])
    return np.sqrt(s)


@njit(cache=True)
def _screen_raw(Qt, h, zs):
    """zs[w] = Q_w . h (not yet scaled)."""
    for i in range(zs.shape[0]):
        zs[i] = np.float32(0.0)
    _mv_acc_i8(Qt, h, zs)


@njit(cache=True, fastmath=_CT)
def _screen_bounds(zs, sw, cw, hn, hi):
    """in place zs[w] <- s_w zs[w]; hi[w] = zs[w] + ep_w with ep_w = cw_w hn; returns LB = max_w (zs[w] - ep_w).
    Rows masked beforehand with zs = -inf stay -inf in zs, hi and the lower bound. (32 running maxima: see _max.)"""
    n = zs.shape[0]
    lanes = np.empty(32, dtype=np.float32)
    for k in range(32):
        lanes[k] = np.float32(-np.inf)
    i = 0
    while i + 32 <= n:
        for k in range(32):
            v = zs[i + k] * sw[i + k]
            e = cw[i + k] * hn
            zs[i + k] = v
            hi[i + k] = v + e
            lo = v - e
            l = lanes[k]
            lanes[k] = lo if lo > l else l
        i += 32
    LB = np.float32(-np.inf)
    for k in range(32):
        if lanes[k] > LB:
            LB = lanes[k]
    while i < n:
        v = zs[i] * sw[i]
        e = cw[i] * hn
        zs[i] = v
        hi[i] = v + e
        if v - e > LB:
            LB = v - e
        i += 1
    return LB


@njit(cache=True)
def _argmax_screened(emb, h, hi, LB, stats):
    """(argmax_w z_w, its value) for z_w = fl(_dot8(E_w, h)), the logits of _full_logits; ties -> lowest index,
    exactly as _argmax(_full_logits(...)).
    hi, LB from _screen_bounds: hi_w = zs_w + ep_w >= z_w and LB = max_w (zs_w - ep_w) <= max_w z_w.
    Proof: a row with hi_w < LB has z_w <= hi_w < LB <= max z, so it is not a maximiser; every other row is
    evaluated exactly, in increasing w with a strict comparison. Masked rows (hi = -inf) are never evaluated."""
    n = hi.shape[0]
    best, bz = -1, np.float32(-np.inf)
    lo = 0
    while lo < n:
        up = min(lo + 256, n)
        if _count_ge(hi, lo, up, LB) > 0:
            for w in range(lo, up):
                if hi[w] >= LB:
                    z = _dot8(emb[w], h)
                    stats[2] += 1
                    if z > bz:
                        bz, best = z, w
        lo = up
    return best, bz


@njit(cache=True)
def _argmax_rows(emb, h):
    """reference for _argmax_screened: exact dot product of every row."""
    best, bz = -1, np.float32(-np.inf)
    for w in range(emb.shape[0]):
        z = _dot8(emb[w], h)
        if z > bz:
            bz, best = z, w
    return best, bz


@njit(cache=True)
def _full_argmax_screened(emb, Qt, sw, cw, h, zs, hi, stats):
    """argmax of the full-vocabulary logits through the int8 screen (same token as _argmax(_full_logits))."""
    _screen_raw(Qt, h, zs)
    hn = np.float32(_norm2(h) * 1.00001)
    LB = _screen_bounds(zs, sw, cw, hn, hi)
    return _argmax_screened(emb, h, hi, LB, stats)[0]


@njit(cache=True)
def _tail_screened(emb, embT, Qt, sw, cw, cwmax, h, zs, hi, cand, m, e, bv, w64, stats, force):
    """Tail of the two-level model without the full float32 product when the int8 bounds decide.
    Returns (tail wins, best tail token); zs, hi are work arrays (V,).

    tb, zmax: exact (see _argmax_screened; the m shortlist candidates are masked). With
    S = sum_tail exp(z_w - zmax) and S_mid the same sum over the screened values zs_w,
    |z_w - zs_w| <= ep_w <= epmax := cwmax * hn gives  S_mid e^-epmax <= S <= S_mid e^+epmax,  hence for
    g = e - bv - log S:   g_mid - epmax <= g <= g_mid + epmax   with g_mid = e - bv - log S_mid.
    If g_mid - epmax > band the tail wins, if g_mid + epmax < -band it loses (band: the float32 rounding
    allowance of _tail_wins). Otherwise the full float32 product is computed and _tail_wins decides, so the
    result is always the one the unscreened path gives."""
    _screen_raw(Qt, h, zs)
    for i in range(m):
        zs[cand[i]] = np.float32(-np.inf)
    hn = np.float32(_norm2(h) * 1.00001)
    LB = _screen_bounds(zs, sw, cw, hn, hi)
    tb, zmax = _argmax_screened(emb, h, hi, LB, stats)
    if not (e > bv or force):
        return False, tb
    _exp_shift64(zs, np.float64(zmax), w64)
    gm = np.float64(e) - np.float64(bv) - np.log(_sum64(w64))
    if not e > bv:
        return False, tb
    epmax = np.float64(cwmax) * np.float64(hn)
    band = 1e-3 * max(1.0, zs.shape[0] / 8192.0) + 1e-6 * (abs(np.float64(e)) + abs(np.float64(bv)) + 2.0 * abs(np.float64(zmax)) + 10.0)
    if gm - epmax > band:
        return True, tb
    if gm + epmax < -band:
        return False, tb
    stats[1] += 1
    _full_logits(embT, h, zs)
    for i in range(m):
        zs[cand[i]] = np.float32(-1e30)
    return _tail_wins(zs, e, bv, zs[tb], w64, stats, False), tb


# ---------------------------------------------------------------------------------------------- lookups
@njit(cache=True)
def _lower(ck, dr, shift, q):
    """np.searchsorted(ck, q) (first index with ck[i] >= q) through the bucket directory:
    dr[b] = first index whose key has top bits >= b, so the answer lies in [dr[b], dr[b+1]]."""
    b = np.int64(q >> shift)
    lo = np.int64(dr[b]); hi = np.int64(dr[b + 1])
    if lo < hi and ck[lo] == q:
        return lo
    while hi - lo > 8:
        mid = (lo + hi) >> 1
        if ck[mid] < q:
            lo = mid + 1
        else:
            hi = mid
    while lo < hi and ck[lo] < q:
        lo += 1
    return lo


@njit(cache=True)
def shortlist_fast(toks, t, m, ck2, nt2, dr2, sh2, ck3, nt3, dr3, sh3, ck4, nt4, dr4, sh4, uni, stamp, stamp_id, out):
    """same output as tiny_infer.shortlist."""
    c = 0
    l3 = np.int64(-1); l2 = np.int64(-1); l1 = np.int64(-1)
    q3 = np.uint64(0); q2 = np.uint64(0); q1 = np.uint64(0)
    # the three lookups are issued before any result is used, so their cache misses overlap
    if t - 2 >= 0:
        q3 = _key(toks, t, 3); l3 = _lower(ck4, dr4, sh4, q3)
    if t - 1 >= 0:
        q2 = _key(toks, t, 2); l2 = _lower(ck3, dr3, sh3, q2)
    if t >= 0:
        q1 = _key(toks, t, 1); l1 = _lower(ck2, dr2, sh2, q1)
    for lev in range(3):
        if lev == 0:
            ck, nt, lo, q = ck4, nt4, l3, q3
        elif lev == 1:
            ck, nt, lo, q = ck3, nt3, l2, q2
        else:
            ck, nt, lo, q = ck2, nt2, l1, q1
        if lo < 0:
            continue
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
def _cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                stamp, sid, cand, feat, lev):
    """same output as tiny_infer._cands."""
    c = 0
    l3 = np.int64(-1); l2 = np.int64(-1); l1 = np.int64(-1)
    q3 = np.uint64(0); q2 = np.uint64(0); q1 = np.uint64(0)
    if t - 2 >= 0:
        q3 = _key(toks, t, 3); l3 = _lower(ck4, dr4, sh4, q3)
    if t - 1 >= 0:
        q2 = _key(toks, t, 2); l2 = _lower(ck3, dr3, sh3, q2)
    if t >= 0:
        q1 = _key(toks, t, 1); l1 = _lower(ck2, dr2, sh2, q1)
    for n in (3, 2, 1):
        if n == 3:
            ck, nt, ls, lo, q = ck4, nt4, ls4, l3, q3
        elif n == 2:
            ck, nt, ls, lo, q = ck3, nt3, ls3, l2, q2
        else:
            ck, nt, ls, lo, q = ck2, nt2, ls2, l1, q1
        if lo < 0:
            continue
        i = lo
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


# ------------------------------------------------------------------------------------------- generation
@njit(cache=True)
def generate_fast(prompt, n_new, m, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb,
                  mem_in, mem_out, heads, ck2, nt2, dr2, sh2, ck3, nt3, dr3, sh3, ck4, nt4, dr4, sh4, uni, Qt, sw, cw):
    """same output as tiny_infer.generate (greedy; m = 0 -> full vocabulary, else shortlist of m candidates).
    Qt, sw, cw: prepare_screen(emb) to screen the full-vocabulary product with the int8 copy, or *NO_SCREEN."""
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
    stamp = np.zeros(V, dtype=np.int64)
    cand = np.zeros(max(m, 1), dtype=np.int64)
    z = np.zeros(V if m == 0 else 1, dtype=np.float32); ep = np.zeros(V if m == 0 else 1, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int64)
    screen = Qt.shape[1] == V
    for t in range(P + n_new - 1):
        step_fast(toks, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                  Kt, Vc, heads, h, x, y, a, u, sc, hf)
        if t < P - 1:
            continue
        if m == 0:
            if screen:
                toks[t + 1] = _full_argmax_screened(emb, Qt, sw, cw, hf, z, ep, stats)
            else:
                _full_logits(embT, hf, z)
                toks[t + 1] = _argmax(z)
        else:
            c = shortlist_fast(toks, t, m, ck2, nt2, dr2, sh2, ck3, nt3, dr3, sh3, ck4, nt4, dr4, sh4, uni, stamp, t + 1, cand)
            best, bv = cand[0], np.float32(-1e30)
            for i in range(c):
                v = _dot(emb[cand[i]], hf)
                if v > bv:
                    bv, best = v, cand[i]
            toks[t + 1] = best
    return toks


@njit(cache=True)
def _tail_ref(z, e, bv, zmax):
    """the decision of tiny_infer.generate_escape, operation for operation (float32, sequential sum)."""
    s = np.float32(0.0)
    for i in range(z.shape[0]):
        s += np.exp(z[i] - zmax)
    lse = zmax + np.log(s)
    return e > bv and e + zmax - lse > bv


@njit(cache=True)
def _tail_wins(z, e, bv, zmax, w64, stats, force):
    """Does the best tail token beat the best head candidate?  Same answer as _tail_ref.

    Reference (tiny_infer): S = sum_i exp(z_i - zmax) in float32, lse = zmax + log S, win iff e > bv and
    e + zmax - lse > bv, i.e. iff  e > bv  and  g := e - bv - log S > 0  in real arithmetic.
    Since S >= 1 (the maximum contributes exp(0)), g <= e - bv: when e <= bv nothing is computed.
    Otherwise g is evaluated in float64 with the vectorised exp (relative error of each term < 2e-10, so
    |error of log S| < 1e-9). The float32 reference differs from the real-number value of g by at most
        n*2^-24 (sequential float32 sum of n = 8,192 positive terms, relative)      = 4.9e-4
      + 2^-23 + 88*2^-24 (float32 exp of a float32 difference, relative, per term)   < 6e-6
      + 3*2^-24*(|e| + |zmax| + |lse|)   (the three float32 additions)
    which is below  band = 1e-3 + 1e-6*(|e| + |bv| + 2|zmax| + 10)  (lse <= zmax + log 8192 < zmax + 10; for a
    vocabulary of n tokens the first term is n*2^-24, so the band is scaled with n).
    So when |g| > band the float64 sign is the reference's decision; inside the band (rare) the reference
    formula itself is evaluated. Either way the returned value equals _tail_ref(z, e, bv, zmax).
    force (test hook): compute log S even when e <= bv (the result is still the reference's)."""
    if not (e > bv or force):
        return False
    _exp_shift64(z, np.float64(zmax), w64)
    g = np.float64(e) - np.float64(bv) - np.log(_sum64(w64))
    if not e > bv:
        return False
    band = 1e-3 * max(1.0, z.shape[0] / 8192.0) + 1e-6 * (abs(np.float64(e)) + abs(np.float64(bv)) + 2.0 * abs(np.float64(zmax)) + 10.0)
    if g > band:
        return True
    if g < -band:
        return False
    stats[0] += 1
    return _tail_ref(z, e, bv, zmax)


@njit(cache=True)
def generate_escape_fast(prompt, n_new, m, tail_mode, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b,
                         nfw, nfb, mem_in, mem_out, heads, esc_w, esc_b, a_, off,
                         ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls, Qt, sw, cw):
    """same output as tiny_infer.generate_escape. Qt, sw, cw: prepare_screen(emb) or *NO_SCREEN. tail_mode 0 exact greedy (tail on demand), 1 tail at every
    token, 2 never, 4 + q (q = 0..4): TEST HOOK, the tail is evaluated at a fixed fraction q/4 of the positions
    regardless of the escape test (same hook as tiny_infer.generate_escape; for timing with untrained weights).
    Returns (tokens, number of tail evaluations, stats) with stats = [reference-formula fallbacks in _tail_wins,
    screened tails that needed the full float32 product, rows evaluated exactly after screening]."""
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
    z = np.zeros(V, dtype=np.float32); w64 = np.zeros(V, dtype=np.float64)
    ep = np.zeros(V, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int64)
    screen = Qt.shape[1] == V
    cwmax = np.float32(0.0)
    for i in range(cw.shape[0]):
        if cw[i] > cwmax:
            cwmax = cw[i]
    tails = 0
    q = tail_mode - 4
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
            if v > bv:
                bv, best = v, cand[i]
        e = _dot(esc_w, hf) + esc_b
        forced = tail_mode >= 4 and (t * q) % 4 < q
        if (e > bv and tail_mode == 0) or tail_mode == 1 or forced:
            tails += 1
            if screen:
                win, tb = _tail_screened(emb, embT, Qt, sw, cw, cwmax, hf, z, ep, cand, m, e, bv, w64, stats, forced)
                if win:
                    best = tb
            else:
                _full_logits(embT, hf, z)
                for i in range(m):
                    z[cand[i]] = np.float32(-1e30)
                tb = _argmax(z)
                if _tail_wins(z, e, bv, z[tb], w64, stats, forced):
                    best = tb
        toks[t + 1] = best
    return toks, tails, stats


@njit(cache=True)
def teacher_forced_fast(seq, ms, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb,
                        mem_in, mem_out, heads, ck2, nt2, dr2, sh2, ck3, nt3, dr3, sh3, ck4, nt4, dr4, sh4, uni):
    """same output as tiny_infer.teacher_forced."""
    L, d, T = qkvT.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    dh = d // heads
    n = len(seq) - 1
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    hf = np.zeros(d, dtype=np.float32)
    logits = np.zeros(V, dtype=np.float32)
    stamp = np.zeros(V, dtype=np.int64)
    mmax = ms.max()
    cand = np.zeros(mmax, dtype=np.int64)
    out = np.zeros((n, 1 + 2 * len(ms)), dtype=np.int64)
    for t in range(n):
        step_fast(seq, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                  Kt, Vc, heads, h, x, y, a, u, sc, hf)
        _full_logits(embT, hf, logits)
        full = _argmax(logits)
        out[t, 0] = 1 if full == seq[t + 1] else 0
        c = shortlist_fast(seq, t, mmax, ck2, nt2, dr2, sh2, ck3, nt3, dr3, sh3, ck4, nt4, dr4, sh4, uni, stamp, t + 1, cand)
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


# ------------------------------------------------------------------------------------------ preparation
_HUGE = 2 << 20


def pack(arrays, huge=True, max_bytes=64 << 20):
    """Copy the numpy arrays of a tuple into ONE contiguous block (64-byte aligned each), 2 MiB-aligned so that
    it can be backed by transparent huge pages where the kernel grants them; other items, and arrays above
    max_bytes (the hashed memory tables), are passed through.
    Values unchanged.
    Why: with 4 KiB pages scattered over physical memory the ~1.5 MB of weights can collide in the L2 cache by
    chance and need hundreds of TLB entries. Measured (d=128, 2 layers, 5 processes, both layouts alternated in
    each): best step time 28.5 us packed against 32.8 us unpacked on average, packed faster in all 5."""
    idx = [i for i, a in enumerate(arrays) if isinstance(a, np.ndarray) and a.ndim > 0 and a.nbytes <= max_bytes]
    offs, n = [], 0
    for i in idx:
        offs.append(n)
        n += (arrays[i].nbytes + 63) & ~63
    size = max(2 * _HUGE, (n + _HUGE - 1) & ~(_HUGE - 1))
    # numpy asks the kernel for transparent huge pages (madvise) for allocations of 4 MiB and more on Linux
    raw = np.zeros(size + (_HUGE if huge else 64), dtype=np.uint8)
    off = (-raw.ctypes.data) % (_HUGE if huge else 64)
    buf = raw[off:off + size]
    out = list(arrays)
    for i, o in zip(idx, offs):
        a = arrays[i]
        v = buf[o:o + a.nbytes].view(a.dtype).reshape(a.shape)
        v[...] = a
        out[i] = v
    return tuple(out)


def prepare(W, packed=True, huge=True):
    """weights tuple from tiny_infer.load -> tuple for the *_fast functions (transposed matrices, packed into one
    2 MiB-aligned block unless packed=False: see pack)."""
    emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out = W
    tr = lambda a: np.ascontiguousarray(np.transpose(a, (0, 2, 1)))
    FW = (emb, np.ascontiguousarray(emb.T), pos, n1w, n1b, tr(qkv), tr(ow), n2w, n2b, tr(f1w), f1b, tr(f2w), f2b,
          nfw, nfb, mem_in, mem_out)
    return pack(FW, huge) if packed else FW


NO_SCREEN = (np.zeros((1, 1), dtype=np.int8), np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32))


def prepare_screen(emb, bits=8):
    """int8 (or, with bits=16, int16) copy of the output embedding with a proven per-row error constant:
    (Qt int8 [d, V], sw [V], cw [V]). bits=16 doubles the bytes read per product and makes the bound ~256 times
    tighter: for models whose tail decisions fall inside the int8 bound too often (see _tail_screened).

    For every row w and every h (float32 vectors, d entries):
        | fl(_dot8(E_w, h)) - fl(s_w * fl(Q_w . h)) |  <=  cw_w * ||h||_2
    because, with u = 2^-24 and ||.|| the Euclidean norm,
      |E_w.h - s_w Q_w.h|            <= r_w ||h||                      r_w = ||E_w - s_w Q_w||   (Cauchy-Schwarz)
      |fl(_dot8(E_w, h)) - E_w.h|    <= d u sum_k|E_wk h_k| / (1 - d u) <= 1.01 d u ||E_w|| ||h||
      |fl(Q_w . h) - Q_w.h|          <= 1.01 d u sum_k|Q_wk h_k|       <= 1.01 d u ||Q_w|| ||h||
      |fl(s_w x) - s_w x|            <= u s_w |x|,  |x| <= 1.01 ||Q_w|| ||h||
    (any summation order: the standard bound n u / (1 - n u) for a sum of n terms covers every association,
    with or without fused multiply-add; d u < 1e-4 for d <= 1024). cw_w is the sum of the four constants
    evaluated in float64, inflated by 1e-4 and rounded up to float32; the caller multiplies by ||h|| * 1.00001."""
    E = emb.astype(np.float64)
    V, d = E.shape
    assert d <= 1024
    assert bits in (8, 16)
    qmax = 127.0 if bits == 8 else 32767.0
    amax = np.abs(E).max(1)
    s = np.where(amax > 0, amax / qmax, 1.0).astype(np.float32)           # the float32 scale actually used
    s64 = s.astype(np.float64)
    Q = np.clip(np.rint(E / s64[:, None]), -qmax, qmax)
    r = np.sqrt(((E - s64[:, None] * Q) ** 2).sum(1))
    u = 2.0 ** -24
    nE = np.sqrt((E ** 2).sum(1)); nQ = np.sqrt((Q ** 2).sum(1))
    c = r + 1.01 * d * u * nE + 1.01 * d * u * s64 * nQ + 1.01 * u * s64 * nQ
    c += 4.0 * u * (s64 * nQ + c)        # float32 rounding of zs_w - ep_w and zs_w + ep_w in the comparisons
    cw = np.nextafter((c * 1.0001 + 1e-30).astype(np.float32), np.float32(np.inf))
    return pack((np.ascontiguousarray(Q.T.astype(np.int8 if bits == 8 else np.int16)), s, cw))


def build_dir(ck, bits=None):
    """bucket directory over the top `bits` bits of the sorted uint64 keys ck: (dr uint32 [2^bits + 1], shift)."""
    n = len(ck)
    if bits is None:
        bits = DIR_BITS
    bits = int(max(1, min(bits, max(1, int(math.ceil(math.log2(max(n, 2))))))))
    assert n < 2 ** 32
    edges = np.arange(2 ** bits, dtype=np.uint64) << np.uint64(64 - bits)
    dr = np.empty(2 ** bits + 1, dtype=np.uint32)
    dr[:-1] = np.searchsorted(ck, edges)
    dr[-1] = n
    return dr, np.uint64(64 - bits)


def prepare_index(ck2, nt2, ck3, nt3, ck4, nt4, uni, bits=None):
    """arguments of tiny_infer.generate's index -> arguments of generate_fast's index."""
    out = []
    for ck, nt in ((ck2, nt2), (ck3, nt3), (ck4, nt4)):
        dr, sh = build_dir(ck, bits)
        out += [ck, nt, dr, sh]
    return tuple(out) + (uni,)


def prepare_index_escape(ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, bits=None):
    """escape_lm.build_index output -> index arguments of generate_escape_fast."""
    out = []
    for ck, nt, ls in ((ck2, nt2, ls2), (ck3, nt3, ls3), (ck4, nt4, ls4)):
        dr, sh = build_dir(ck, bits)
        out += [ck, nt, ls, dr, sh]
    return tuple(out) + (uni, uls)
