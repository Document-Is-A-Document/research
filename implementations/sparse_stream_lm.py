"""Sparse-stream core (worker n2, IDEAS_ROUND3 N2): a wide residual stream that every sublayer reads only through an
exactly k-sparse code, so that EVERY matrix product is a sum of k weight rows addressed by the active units.

Model (one layer; r is the stream of width d, kept as a dense accumulator; "read" = LayerNorm -> top-k by value ->
ReLU, the k active units and their values):

    x  = read(r; ln1, k)                                   k (index, value) pairs
    qk = sum_j x_j Wqk[i_j]                                k rows of 2*da floats   (queries and keys, da = H*dh)
    p_h = softmax_tau( q_h . key_h(tau) / sqrt(dh) + relB[h, t-tau] )         causal, over the cached positions
    a_h = top-ka( sum_tau p_h(tau) x(tau) )                the values ARE the cached sparse reads; ka units per head
    r  += sum_h sum_i a_h,i Wo[h*d + i]                    H*ka rows of d floats
    x2 = read(r; ln2, k)
    u  = top-kh( relu( b1 + sum_j x2_j W1[i_j] ) )         k rows of dff floats, then kh hidden units survive
    r  += b2 + sum_i u_i W2[i]                             kh rows of d floats
  final:  xf = read(r; lnf, k);  logits = sum_j xf_j ET[i_j]  (k rows of V floats; the escape unit is one more column), or
          through a low-rank output  h = LN(sum_j xf_j Wout[i_j])  (k rows of de floats), logits = E_out h.

Multiply-adds per token and layer: 2*da*k + H*ka*d + k*dff + kh*d  (= 12*k*d with the defaults ka = k, dff = 4d,
kh = 4k - ceil(2*da*k/d)), against 12*d0^2 for a dense block of width d0: d = 1024, k = 16 and d = 512, k = 32 both
cost exactly what a dense d0 = 128 block costs (196,608). Not counted, as elsewhere in the repository: attention
over the cache (here dh*n per head for the scores plus k*n scattered adds per head for the mixture; dense: 2*d0*n)
and the selections (top-k over d five times, over d per head, over dff once per layer).

"strict" variant (the literal reading of the idea: the stream itself is exactly k-sparse): after every write the
accumulator is truncated to its k largest entries (r <- r * topk_mask(r)); everything else is unchanged, except
that the read values are multiplied by the constant 2.6*sqrt(k/d) (LayerNorm of a k-sparse vector is sqrt(d/k)
times larger than of a dense one).

Training: the batch kernels below (numba, parallel over positions or sequences) are wrapped in autograd Functions.
By default gradients are the exact gradients of the forward function wherever it is differentiable (the selections
are piecewise constant): only the selected units receive gradient, as for ReLU. Two training aids, both leaving
the forward function of the trained model unchanged: k can be annealed (set_k_scale), and a selection can be made
"straight-through" over a band (st_read, st_out, st_final > 1): the units ranked just below the selected ones are
not used in the forward pass but receive the gradient they would receive if they were passed, which is the only
signal that tells an inactive unit that it should have been active.
The per-position primitives (_ln_stats, _topk, _axpy_rows, _scores, _softmax, _mix) are shared with the compiled
decoding engine (implementations/sparse_stream_infer.py), so the engine reproduces this model's numbers exactly.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from numba import njit, prange, get_num_threads
from tiny_infer_fast import _exp_shift

_CT = {"contract"}                      # fused multiply-add allowed, no reordering
_RE = {"reassoc", "contract"}           # reordering allowed (training-only reductions)
_F0 = np.float32(0.0)
_EPS = np.float32(1e-5)


# ------------------------------------------------------------------------------------------- primitives
@njit(cache=True)
def _kth_largest(a, n, k):
    """k-th largest value of a[:n], 1 <= k <= n (quickselect, median of three; a is permuted)."""
    lo = 0
    hi = n - 1
    tgt = k - 1
    while hi > lo:
        mid = (lo + hi) >> 1
        x0 = a[lo]; x1 = a[mid]; x2 = a[hi]
        if x0 < x1:
            if x1 < x2:
                p = x1
            elif x0 < x2:
                p = x2
            else:
                p = x0
        else:
            if x0 < x2:
                p = x0
            elif x1 < x2:
                p = x2
            else:
                p = x1
        i = lo
        j = hi
        while i <= j:
            while a[i] > p:
                i += 1
            while a[j] < p:
                j -= 1
            if i <= j:
                t = a[i]; a[i] = a[j]; a[j] = t
                i += 1
                j -= 1
        if tgt <= j:
            hi = j
        elif tgt >= i:
            lo = i
        else:
            return a[tgt]
    return a[tgt]


_FM = {"nnan", "nsz", "reassoc", "contract"}     # for count reductions and float64 statistics (see _ln_stats)
_NAN = np.float32(np.nan)


@njit(cache=True)
def _flag_gt(x, D, t, fl):
    """fl[i] = 1 if x[i] > t else 0 (element-wise, vectorised); returns the number of ones."""
    for i in range(D):
        fl[i] = 1 if x[i] > t else 0
    c = 0
    for i in range(D):
        c += fl[i]
    return c


@njit(cache=True, fastmath=_FM)
def _count_gt(x, n, t):
    c = 0
    for i in range(n):
        c += 1 if x[i] > t else 0
    return c


@njit(cache=True, fastmath=_FM)
def _kth_by_rank(a, n, k):
    """k-th largest of a[:n] by counting (O(n^2) comparisons in vectorised loops; for small n): the element v with
    #(a > v) < k <= #(a >= v)."""
    for i in range(n):
        v = a[i]
        gt = 0
        ge = 0
        for j in range(n):
            gt += 1 if a[j] > v else 0
            ge += 1 if a[j] >= v else 0
        if gt < k and k <= ge:
            return v
    return a[0]


@njit(cache=True)
def _select_among(ci, cv, nc, k, oi, ov, wk):
    """exact top-k among the nc candidates (ci ascending indices, cv their values): ascending indices to oi[:k]."""
    if nc <= 48:
        thr = _kth_by_rank(cv, nc, k)
    else:
        for i in range(nc):
            wk[i] = cv[i]
        thr = _kth_largest(wk, nc, k)
    rem = k - _count_gt(cv, nc, thr)
    j = 0
    for i in range(nc):
        v = cv[i]
        if v > thr:
            oi[j] = ci[i]; ov[j] = v
            j += 1
        elif v == thr and rem > 0:
            oi[j] = ci[i]; ov[j] = v
            j += 1
            rem -= 1
    return thr


@njit(cache=True)
def _topk_plain(x, D, k, oi, ov, wk):
    """exact top-k by quickselect over all D values (reference path; O(D) scalar work)."""
    for i in range(D):
        wk[i] = x[i]
    thr = _kth_largest(wk, D, k)
    rem = k - _count_gt(x, D, thr)
    j = 0
    for i in range(D):
        v = x[i]
        if v > thr:
            oi[j] = i; ov[j] = v
            j += 1
        elif v == thr and rem > 0:
            oi[j] = i; ov[j] = v
            j += 1
            rem -= 1
    return thr


@njit(cache=True)
def _topk(x, D, k, oi, ov, wk, ci, cv, fl, hint):
    """Exact top-k by value of x[:D]: indices in ASCENDING order in oi[:k], their values in ov[:k]; among equal
    values the lowest indices win. Work arrays: wk, cv float32 [>= D], ci int32 [>= D], fl uint8 [>= D].
    hint: float32[1], read and updated. It only makes the call faster and never changes the result: a threshold t
    is tried first (the hint; without one, a quantile of 64 samples), one vectorised pass flags and counts the
    elements above t, and when between k and 4k elements are above it they are the only candidates (found by
    scanning the flags eight at a time); otherwise t is moved (at most 6 times) and, failing that, the selection
    falls back to a quickselect over all D values. The hint left behind is the threshold that worked, raised
    half-way to the k-th value if it let through 2k elements or more."""
    if k >= D:
        for i in range(D):
            oi[i] = i; ov[i] = x[i]
        return
    if D % 8 != 0 or D < 64 or 8 * k > D:
        _topk_plain(x, D, k, oi, ov, wk)
        return
    t = hint[0]
    if not (t == t):                                  # no hint: the j-th largest of 64 evenly spaced samples
        st = D // 64
        for i in range(64):
            wk[i] = x[i * st]
        j = int(64.0 * 1.75 * k / D) + 2
        t = _kth_by_rank(wk, 64, j if j < 64 else 64)
    cmax = 4 * k
    tl = _NAN                                         # a threshold known to be too high (fewer than k above it)
    th = _NAN                                         # a threshold known to be too low (more than 4k above it)
    step = np.float32(0.125) * (abs(t) + np.float32(1e-3))
    c = 0
    ok = False
    for it in range(6):
        c = _flag_gt(x, D, t, fl)
        if c >= k and c <= cmax:
            ok = True
            break
        if c < k:
            tl = t
        else:
            th = t
        if tl == tl and th == th:
            t = np.float32(0.5) * (tl + th)
            if not (t > th and t < tl):
                break                                 # the bracket cannot be split: many equal values
        elif c < k:
            t = t - step
            step = step * np.float32(2.0)
        else:
            t = t + step
            step = step * np.float32(2.0)
    if not ok:
        thr = _topk_plain(x, D, k, oi, ov, wk)
        hint[0] = _NAN
        return
    fw = fl[:D].view(np.uint64)
    nc = 0
    for w in range(D // 8):
        if fw[w] != 0:
            base = w * 8
            for i in range(base, base + 8):
                if fl[i] != 0:
                    ci[nc] = i; cv[nc] = x[i]
                    nc += 1
    thr = _select_among(ci, cv, nc, k, oi, ov, wk)
    # next hint: the threshold that just worked, moved half-way to the k-th value when it let through 2k or more
    # (never below a threshold that worked: on real attention mixtures an extrapolating rule overshot below zero)
    if c >= 2 * k:
        hint[0] = t + np.float32(0.5) * (thr - t)
    else:
        hint[0] = t


@njit(cache=True, fastmath=_FM)
def _ln_stats(r, D):
    """(mean, sqrt(biased variance + 1e-5)) of r[:D], accumulated in float64 and returned as float32. The loops are
    vectorised reductions; their summation order can only change the float64 result in its last bits, far below
    the rounding to float32, so the batch kernels and the decoding engine get the same float32 values."""
    s = 0.0
    for i in range(D):
        s += np.float64(r[i])
    mu = s / D
    v = 0.0
    for i in range(D):
        t = np.float64(r[i]) - mu
        v += t * t
    return np.float32(mu), np.float32(np.sqrt(v / D + 1e-5))


@njit(cache=True)
def _read_scores(r, w, b, sc):
    """sc = LayerNorm(r) * w + b; returns (mean, sd)."""
    D = r.shape[0]
    mu, sd = _ln_stats(r, D)
    inv = np.float32(1.0) / sd
    for i in range(D):
        sc[i] = (r[i] - mu) * inv * w[i] + b[i]
    return mu, sd


@njit(cache=True)
def _read_one(r, w, b, k, sc, wk, ci, cv, fl, hint, oi, ov):
    """LayerNorm(r) * w + b -> top-k by value -> ReLU. Returns (mean, sd); oi ascending."""
    mu, sd = _read_scores(r, w, b, sc)
    _topk(sc, r.shape[0], k, oi, ov, wk, ci, cv, fl, hint)
    for j in range(k):
        if ov[j] < _F0:
            ov[j] = _F0
    return mu, sd


@njit(cache=True)
def _topk_band(x, D, k, kb, oi, ov, wk, ci, cv, fl, hint, ti, tv):
    """top-kb of x[:D] laid out as: oi[:k] the exact top-k (ascending index: what _topk(x, D, k) returns), then
    oi[k:kb] the rest of the top-kb (the "band": ranks k+1..kb, ascending index). ti, tv: work arrays >= kb.
    Used for straight-through training: the forward pass uses the first k entries, the band only gets gradient."""
    if kb <= k:
        _topk(x, D, k, oi, ov, wk, ci, cv, fl, hint)
        return
    _topk(x, D, kb, ti, tv, wk, ci, cv, fl, hint)
    for i in range(kb):
        wk[i] = tv[i]
    thr = _kth_largest(wk, kb, k)
    g = 0
    for i in range(kb):
        g += 1 if tv[i] > thr else 0
    rem = k - g
    jf = 0
    jb = k
    for i in range(kb):
        v = tv[i]
        if v > thr:
            oi[jf] = ti[i]; ov[jf] = v
            jf += 1
        elif v == thr and rem > 0:
            oi[jf] = ti[i]; ov[jf] = v
            jf += 1
            rem -= 1
        else:
            oi[jb] = ti[i]; ov[jb] = v
            jb += 1


@njit(cache=True, fastmath=_CT)
def _axpy_rows(Wt, idx, val, K, y):
    """y += sum_{j<K} val[j] * Wt[idx[j], :]   (rows in the given order, 4 per pass; fixed arithmetic order).
    Wt may be float32 or int8 (the decoding engine's quantised rows; the caller folds the row scale into val)."""
    D = y.shape[0]
    j = 0
    while j + 4 <= K:
        w0 = Wt[idx[j]]; w1 = Wt[idx[j + 1]]; w2 = Wt[idx[j + 2]]; w3 = Wt[idx[j + 3]]
        v0 = val[j]; v1 = val[j + 1]; v2 = val[j + 2]; v3 = val[j + 3]
        for i in range(D):
            y[i] += np.float32(w0[i]) * v0 + np.float32(w1[i]) * v1 + np.float32(w2[i]) * v2 + np.float32(w3[i]) * v3
        j += 4
    while j < K:
        w0 = Wt[idx[j]]
        v0 = val[j]
        for i in range(D):
            y[i] += np.float32(w0[i]) * v0
        j += 1


@njit(cache=True, fastmath=_RE)
def _dot(a, b):
    s = _F0
    for i in range(a.shape[0]):
        s += a[i] * b[i]
    return s


@njit(cache=True, fastmath=_CT)
def _scores(Kt, q, n, scale, sc):
    """sc[tau] = scale * sum_c Kt[c, tau] * q[c] for tau < n; Kt [dh, T]; 4 columns per pass (as tiny_infer_fast)."""
    dh = Kt.shape[0]
    for i in range(n):
        sc[i] = _F0
    j = 0
    while j + 4 <= dh:
        q0 = q[j]; q1 = q[j + 1]; q2 = q[j + 2]; q3 = q[j + 3]
        k0 = Kt[j]; k1 = Kt[j + 1]; k2 = Kt[j + 2]; k3 = Kt[j + 3]
        for i in range(n):
            sc[i] += k0[i] * q0 + k1[i] * q1 + k2[i] * q2 + k3[i] * q3
        j += 4
    while j < dh:
        q0 = q[j]
        k0 = Kt[j]
        for i in range(n):
            sc[i] += k0[i] * q0
        j += 1
    for i in range(n):
        sc[i] *= scale


@njit(cache=True)
def _softmax(sc, n):
    """in place softmax of sc[:n] (float32). The exponentials are tiny_infer_fast's element-wise polynomial (relative
    error < 2e-10 before rounding to float32; vectorised); the sum is sequential, so the result does not depend on
    the vector width and is the same bits in the batch kernels and in the decoding engine."""
    m = sc[0]
    for i in range(1, n):
        if sc[i] > m:
            m = sc[i]
    _exp_shift(sc, n, m)
    s = _F0
    for i in range(n):
        s += sc[i]
    for i in range(n):
        sc[i] /= s


@njit(cache=True)
def _mix(abuf, idx, val, base, n, p, K):
    """abuf[:] = sum_{tau<n} p[tau] * x(tau), x(tau) the sparse read (idx[base+tau], val[base+tau]) of position tau."""
    for i in range(abuf.shape[0]):
        abuf[i] = _F0
    for tau in range(n):
        pw = p[tau]
        row = base + tau
        for j in range(K):
            abuf[idx[row, j]] += pw * val[row, j]


@njit(cache=True)
def _affine(a, g, c, out):
    """out = a * g + c, element-wise (mixture gain and bias of one head)."""
    for i in range(a.shape[0]):
        out[i] = a[i] * g[i] + c[i]


@njit(cache=True)
def _cand_scores(ET, idx, val, K, cand, m, zc):
    """zc[c] = sum_{j<K} val[j] * ET[idx[j], cand[c]] for c < m: the output rows of the active units read only at
    the m candidate columns (m*K scalar reads). ET [d, V] float32 or int8 rows (row scales folded into val by the
    caller). Used by the 'direct' head, whose tail needs whole rows of ET."""
    for c in range(m):
        zc[c] = _F0
    for j in range(K):
        row = ET[idx[j]]
        v = val[j]
        for c in range(m):
            zc[c] += np.float32(row[cand[c]]) * v


@njit(cache=True)
def _cand_scores_v(EC, idx, val, K, cand, m, zc):
    """zc[c] = sum_{j<K} val[j] * EC[cand[c], idx[j]]: the same m*K scalar reads from a matrix stored with one row
    per vocabulary entry (EC [V, d]), so that the K reads of a candidate fall into one 4 kB row instead of K
    different rows. Used by the 'hybrid' head, which never needs a whole row of a unit. EC float32 or int8."""
    for c in range(m):
        row = EC[cand[c]]
        z0 = _F0; z1 = _F0; z2 = _F0; z3 = _F0           # four accumulators in a fixed order: the additions of one
        j = 0                                            # chain would each wait for the previous one
        while j + 4 <= K:
            z0 += np.float32(row[idx[j]]) * val[j]
            z1 += np.float32(row[idx[j + 1]]) * val[j + 1]
            z2 += np.float32(row[idx[j + 2]]) * val[j + 2]
            z3 += np.float32(row[idx[j + 3]]) * val[j + 3]
            j += 4
        while j < K:
            z0 += np.float32(row[idx[j]]) * val[j]
            j += 1
        zc[c] = (z0 + z1) + (z2 + z3)


# ------------------------------------------------------------------------------------------ batch kernels
@njit(parallel=True, cache=True)
def k_read_fwd(R, w, b, k, idx, val, musd, nt):
    """idx/val [N, kb], kb >= k: the first k columns are the read, columns k.. the straight-through band."""
    N, D = R.shape
    kb = idx.shape[1]
    for p in prange(nt):
        sc = np.empty(D, dtype=np.float32); wk = np.empty(D, dtype=np.float32); cv = np.empty(D, dtype=np.float32)
        ci = np.empty(D, dtype=np.int32); ti = np.empty(kb, dtype=np.int32); tv = np.empty(kb, dtype=np.float32)
        fl = np.empty(D, dtype=np.uint8); hint = np.full(1, _NAN, dtype=np.float32)
        for n in range(p * N // nt, (p + 1) * N // nt):
            mu, sd = _read_scores(R[n], w, b, sc)
            _topk_band(sc, D, k, kb, idx[n], val[n], wk, ci, cv, fl, hint, ti, tv)
            for j in range(kb):
                if val[n, j] < _F0:
                    val[n, j] = _F0
            musd[n, 0] = mu; musd[n, 1] = sd


@njit(parallel=True, cache=True)
def k_read_bwd(R, w, idx, val, musd, gval, GR, gw_t, gb_t, nt):
    """backward of k_read_fwd: GR [N,D] (dense: LayerNorm statistics), gw_t, gb_t [nt, D] per-thread sums."""
    N, D = R.shape
    K = idx.shape[1]
    invD = np.float32(1.0) / np.float32(D)
    for p in prange(nt):
        for n in range(p * N // nt, (p + 1) * N // nt):
            mu = musd[n, 0]; sd = musd[n, 1]
            a = _F0
            c = _F0
            for j in range(K):
                if val[n, j] > _F0:
                    i = idx[n, j]
                    g = gval[n, j]
                    z = (R[n, i] - mu) / sd
                    gw_t[p, i] += g * z
                    gb_t[p, i] += g
                    gz = g * w[i]
                    a += gz
                    c += gz * z
            a *= invD
            c *= invD
            for i in range(D):
                GR[n, i] = -(a + (R[n, i] - mu) / sd * c) / sd
            for j in range(K):
                if val[n, j] > _F0:
                    i = idx[n, j]
                    GR[n, i] += gval[n, j] * w[i] / sd


@njit(parallel=True, cache=True)
def k_spl_fwd(idx, val, Wt, bias, Y, K, nt):
    """Y[n] = bias + sum_{j<K} val[n,j] Wt[idx[n,j]]   (bias: array of length Dout, or length 0 for none)."""
    N = idx.shape[0]
    Dout = Y.shape[1]
    hb = bias.shape[0] == Dout
    for p in prange(nt):
        for n in range(p * N // nt, (p + 1) * N // nt):
            y = Y[n]
            if hb:
                for i in range(Dout):
                    y[i] = bias[i]
            else:
                for i in range(Dout):
                    y[i] = _F0
            _axpy_rows(Wt, idx[n], val[n], K, y)


@njit(cache=True)
def k_sort_pairs(idx, val, Din, K, nt):
    """counting sort of the (position, slot < K) pairs by input row: row_start [Din+1], order_n, order_v, and nt+1
    row boundaries that split the pairs evenly."""
    N = idx.shape[0]
    row_start = np.zeros(Din + 1, dtype=np.int64)
    for n in range(N):
        for j in range(K):
            row_start[idx[n, j] + 1] += 1
    for r in range(Din):
        row_start[r + 1] += row_start[r]
    fill = row_start[:Din].copy()
    order_n = np.empty(N * K, dtype=np.int32)
    order_v = np.empty(N * K, dtype=np.float32)
    for n in range(N):
        for j in range(K):
            r = idx[n, j]
            q = fill[r]
            order_n[q] = n
            order_v[q] = val[n, j]
            fill[r] = q + 1
    bounds = np.zeros(nt + 1, dtype=np.int64)
    r = 0
    for p in range(1, nt):
        target = p * N * K // nt
        while r < Din and row_start[r] < target:
            r += 1
        bounds[p] = r
    bounds[nt] = Din
    return row_start, order_n, order_v, bounds


@njit(parallel=True, cache=True)
def k_spl_bwd(idx, Wt, G, gval, gWt, row_start, order_n, order_v, bounds, nt):
    """backward of k_spl_fwd for a dense G [N, Dout]: gval[n,j] = Wt[idx[n,j]] . G[n];  gWt[r] += sum val * G[n]
    over the pairs of row r (rows are split between the threads, so there are no write conflicts)."""
    N, K = idx.shape
    for p in prange(nt):
        for n in range(p * N // nt, (p + 1) * N // nt):
            g = G[n]
            for j in range(K):
                gval[n, j] = _dot(Wt[idx[n, j]], g)
    for p in prange(nt):
        for r in range(bounds[p], bounds[p + 1]):
            lo = row_start[r]; hi = row_start[r + 1]
            if hi > lo:
                _axpy_rows(G, order_n[lo:hi], order_v[lo:hi], hi - lo, gWt[r])


@njit(parallel=True, cache=True)
def k_hid_fwd(idx, val, W1t, b1, kh, oidx, oval, K, nt):
    """fused first half of the feed-forward sublayer: u = b1 + sum_{j<K} val_j W1t[idx_j]; top-kh by value; ReLU.
    oidx/oval [N, khb], khb >= kh: the first kh columns are the selected units, the rest the straight-through band."""
    N = idx.shape[0]
    DH = W1t.shape[1]
    khb = oidx.shape[1]
    for p in prange(nt):
        u = np.empty(DH, dtype=np.float32); wk = np.empty(DH, dtype=np.float32); cv = np.empty(DH, dtype=np.float32)
        ci = np.empty(DH, dtype=np.int32); ti = np.empty(khb, dtype=np.int32); tv = np.empty(khb, dtype=np.float32)
        fl = np.empty(DH, dtype=np.uint8); hint = np.full(1, _NAN, dtype=np.float32)
        for n in range(p * N // nt, (p + 1) * N // nt):
            for i in range(DH):
                u[i] = b1[i]
            _axpy_rows(W1t, idx[n], val[n], K, u)
            _topk_band(u, DH, kh, khb, oidx[n], oval[n], wk, ci, cv, fl, hint, ti, tv)
            for j in range(khb):
                if oval[n, j] < _F0:
                    oval[n, j] = _F0


@njit(parallel=True, cache=True)
def k_hid_bwd(idx, val, W1t, oidx, oval, goval, gval, gW1t, row_start, order_n, order_v, bounds, nt):
    """backward of k_hid_fwd (sparse on both sides): the hidden units in oidx (selected + band) carry gradient;
    gval for every input column (read + band); the weight gradient only from the pairs given (the read)."""
    N, K = idx.shape
    KH = oidx.shape[1]
    for p in prange(nt):
        gm_ = np.empty(KH, dtype=np.float32)
        for n in range(p * N // nt, (p + 1) * N // nt):
            for i in range(KH):                              # gradient of the hidden units, zero where ReLU clipped
                gm_[i] = goval[n, i] if oval[n, i] > _F0 else _F0
            oi_ = oidx[n]
            for j in range(K):
                row = W1t[idx[n, j]]
                s0 = _F0; s1 = _F0; s2 = _F0; s3 = _F0       # four accumulators: one chain of additions would
                i = 0                                        # make every addition wait for the previous one
                while i + 4 <= KH:
                    s0 += gm_[i] * row[oi_[i]]
                    s1 += gm_[i + 1] * row[oi_[i + 1]]
                    s2 += gm_[i + 2] * row[oi_[i + 2]]
                    s3 += gm_[i + 3] * row[oi_[i + 3]]
                    i += 4
                while i < KH:
                    s0 += gm_[i] * row[oi_[i]]
                    i += 1
                gval[n, j] = (s0 + s1) + (s2 + s3)
    for p in prange(nt):
        for r in range(bounds[p], bounds[p + 1]):
            grow = gW1t[r]
            for q in range(row_start[r], row_start[r + 1]):
                n = order_n[q]
                v = order_v[q]
                if v != _F0:
                    for i in range(KH):
                        if oval[n, i] > _F0:
                            grow[oidx[n, i]] += v * goval[n, i]


@njit(parallel=True, cache=True)
def k_attn_fwd(QK, idx, val, relB, gm, cm, B_, T_, H, ka, kab, D, K, oidx, oval, araw, P):
    """Attention of the sparse-stream block for B_ sequences of T_ positions.
    QK [B_*T_, 2*da] (queries then keys), idx/val [B_*T_, >=K] the sparse reads (first K columns), relB [H, T_]
    relative-position bias. gm, cm [H, D]: per-head gain and bias applied to the mixture before the selection
    (shape [0, D]: none). Out: oidx [B_*T_, H*kab] row numbers h*D + unit: columns [h*ka, (h+1)*ka) the ka units
    selected for head h (ascending), then, from column H*ka on, kab-ka straight-through band units per head;
    oval; araw (the mixture values before gain and bias, only with gm); P [B_, H, T_, T_]."""
    aff = gm.shape[0] > 0
    da = QK.shape[1] // 2
    dh = da // H
    nb = kab - ka
    scale = np.float32(1.0 / math.sqrt(dh))
    for b in prange(B_):
        Kt = np.empty((dh, T_), dtype=np.float32); sc = np.empty(T_, dtype=np.float32)
        q = np.empty(dh, dtype=np.float32)
        abuf = np.empty(D, dtype=np.float32); wk = np.empty(D, dtype=np.float32); cv = np.empty(D, dtype=np.float32)
        ci = np.empty(D, dtype=np.int32); oi = np.empty(kab, dtype=np.int32); ov = np.empty(kab, dtype=np.float32)
        ti = np.empty(kab, dtype=np.int32); tv = np.empty(kab, dtype=np.float32)
        ab2 = np.empty(D, dtype=np.float32)
        fl = np.empty(D, dtype=np.uint8); hints = np.full((H, 1), _NAN, dtype=np.float32)
        base = b * T_
        for h in range(H):
            for t in range(T_):
                for c in range(dh):
                    Kt[c, t] = QK[base + t, da + h * dh + c]
            for t in range(T_):
                n = base + t
                for c in range(dh):
                    q[c] = QK[n, h * dh + c]
                _scores(Kt, q, t + 1, scale, sc)
                for tau in range(t + 1):
                    sc[tau] += relB[h, t - tau]
                _softmax(sc, t + 1)
                for tau in range(t + 1):
                    P[b, h, t, tau] = sc[tau]
                _mix(abuf, idx, val, base, t + 1, sc, K)
                if aff:
                    _affine(abuf, gm[h], cm[h], ab2)
                    _topk_band(ab2, D, ka, kab, oi, ov, wk, ci, cv, fl, hints[h], ti, tv)
                else:
                    _topk_band(abuf, D, ka, kab, oi, ov, wk, ci, cv, fl, hints[h], ti, tv)
                for i in range(ka):
                    oidx[n, h * ka + i] = h * D + oi[i]
                    oval[n, h * ka + i] = ov[i] if ov[i] > _F0 else _F0
                for i in range(nb):
                    oidx[n, H * ka + h * nb + i] = h * D + oi[ka + i]
                    oval[n, H * ka + h * nb + i] = ov[ka + i] if ov[ka + i] > _F0 else _F0
                if aff:
                    for i in range(ka):
                        araw[n, h * ka + i] = abuf[oi[i]]
                    for i in range(nb):
                        araw[n, H * ka + h * nb + i] = abuf[oi[ka + i]]


@njit(parallel=True, cache=True)
def k_attn_bwd(QK, idx, val, oidx, oval, araw, gm, P, goval, B_, T_, H, ka, kab, D, K, gQK, gval, grelB_b, ggm_b, gcm_b):
    """backward of k_attn_fwd: gQK [N, 2da], gval [N, Kall] (ADDED to; every input column, read and band),
    grelB_b [B_, H, T_] per-sequence sums. Output units: selected and band alike carry gradient (straight-through);
    the attention weights get gradient through the forward mixture only (the first K input columns).
    The gradient of a mixture is non-zero on at most kab of its D units, so instead of visiting every cached entry
    of every earlier position (T^2 * Kall work per head), each sequence gets an inverted index unit -> (position,
    column) entries in order of position, and only the entries of those kab units are visited."""
    da = QK.shape[1] // 2
    dh = da // H
    Kall = idx.shape[1]
    nb = kab - ka
    aff = gm.shape[0] > 0
    scale = np.float32(1.0 / math.sqrt(dh))
    for b in prange(B_):
        gp = np.empty(T_, dtype=np.float32)
        base = b * T_
        # inverted index of this sequence's reads
        ustart = np.zeros(D + 1, dtype=np.int32)
        for t in range(T_):
            for j in range(Kall):
                ustart[idx[base + t, j] + 1] += 1
        for u in range(D):
            ustart[u + 1] += ustart[u]
        fill = ustart[:D].copy()
        e_tau = np.empty(T_ * Kall, dtype=np.int32)
        e_j = np.empty(T_ * Kall, dtype=np.int32)
        for t in range(T_):
            for j in range(Kall):
                u = idx[base + t, j]
                q = fill[u]
                e_tau[q] = t
                e_j[q] = j
                fill[u] = q + 1
        for h in range(H):
            for t in range(T_):
                n = base + t
                for tau in range(t + 1):
                    gp[tau] = _F0
                for i in range(ka + nb):
                    c = h * ka + i if i < ka else H * ka + h * nb + (i - ka)
                    if oval[n, c] > _F0:
                        u = oidx[n, c] - h * D
                        g = goval[n, c]
                        if aff:                                     # ggm_b, gcm_b [B_, H, D] per-sequence sums
                            ggm_b[b, h, u] += g * araw[n, c]
                            gcm_b[b, h, u] += g
                            g = g * gm[h, u]
                        for q in range(ustart[u], ustart[u + 1]):
                            tau = e_tau[q]
                            if tau > t:
                                break
                            j = e_j[q]
                            m = base + tau
                            gval[m, j] += P[b, h, t, tau] * g
                            if j < K:
                                gp[tau] += val[m, j] * g
                ds = _F0
                for tau in range(t + 1):
                    ds += P[b, h, t, tau] * gp[tau]
                for tau in range(t + 1):
                    m = base + tau
                    gs = P[b, h, t, tau] * (gp[tau] - ds)
                    grelB_b[b, h, t - tau] += gs
                    gs *= scale
                    for c in range(dh):
                        gQK[n, h * dh + c] += gs * QK[m, da + h * dh + c]
                        gQK[m, da + h * dh + c] += gs * QK[n, h * dh + c]


@njit(parallel=True, cache=True)
def k_cand_fwd(idx, val, EC, cand, K, ZC, nt):
    """ZC[n, c] = sum_{j<K} val[n,j] EC[cand[n,c], idx[n,j]]   (EC [V, d])."""
    N = idx.shape[0]
    m = cand.shape[1]
    for p in prange(nt):
        for n in range(p * N // nt, (p + 1) * N // nt):
            _cand_scores_v(EC, idx[n], val[n], K, cand[n], m, ZC[n])


@njit(cache=True)
def k_sort_cands(cand, V, nt):
    """counting sort of the (position, slot) pairs by candidate token: row_start [V+1], order_n, order_c, bounds."""
    N, m = cand.shape
    row_start = np.zeros(V + 1, dtype=np.int64)
    for n in range(N):
        for c in range(m):
            row_start[cand[n, c] + 1] += 1
    for r in range(V):
        row_start[r + 1] += row_start[r]
    fill = row_start[:V].copy()
    order_n = np.empty(N * m, dtype=np.int32)
    order_c = np.empty(N * m, dtype=np.int32)
    for n in range(N):
        for c in range(m):
            r = cand[n, c]
            q = fill[r]
            order_n[q] = n
            order_c[q] = c
            fill[r] = q + 1
    bounds = np.zeros(nt + 1, dtype=np.int64)
    r = 0
    for p in range(1, nt):
        target = p * N * m // nt
        while r < V and row_start[r] < target:
            r += 1
        bounds[p] = r
    bounds[nt] = V
    return row_start, order_n, order_c, bounds


@njit(parallel=True, cache=True)
def k_cand_bwd(idx, val, EC, cand, G, K, gval, gEC, row_start, order_n, order_c, bounds, nt):
    """backward of k_cand_fwd: gval for every input column (band included); gEC only at the (candidate, unit)
    entries that were read (rows of gEC are split between the threads by candidate token: no write conflicts)."""
    N, Kall = idx.shape
    m = cand.shape[1]
    for p in prange(nt):
        for n in range(p * N // nt, (p + 1) * N // nt):
            for j in range(Kall):
                gval[n, j] = _F0
            for c in range(m):
                row = EC[cand[n, c]]
                g = G[n, c]
                for j in range(Kall):
                    gval[n, j] += g * row[idx[n, j]]
    for p in prange(nt):
        for r in range(bounds[p], bounds[p + 1]):
            grow = gEC[r]
            for q in range(row_start[r], row_start[r + 1]):
                n = order_n[q]
                g = G[n, order_c[q]]
                for j in range(K):
                    grow[idx[n, j]] += val[n, j] * g


@njit(parallel=True, cache=True)
def k_topk_mask(R, k, M, nt):
    """M[n, i] = 1 where R[n, i] is among the k largest entries of R[n] and positive, else 0 (strict variant)."""
    N, D = R.shape
    for p in prange(nt):
        wk = np.empty(D, dtype=np.float32); cv = np.empty(D, dtype=np.float32); ci = np.empty(D, dtype=np.int32)
        oi = np.empty(k, dtype=np.int32); ov = np.empty(k, dtype=np.float32)
        fl = np.empty(D, dtype=np.uint8); hint = np.full(1, _NAN, dtype=np.float32)
        for n in range(p * N // nt, (p + 1) * N // nt):
            for i in range(D):
                M[n, i] = _F0
            _topk(R[n], D, k, oi, ov, wk, ci, cv, fl, hint)
            for j in range(k):
                if ov[j] > _F0:
                    M[n, oi[j]] = np.float32(1.0)


# --------------------------------------------------------------------------------------- autograd wrappers
def _np(t):
    return t.detach().numpy()


class ReadFn(torch.autograd.Function):
    """(r [N,D], w [D], b [D], k, kb >= k) -> idx [N,kb] int32 (no gradient), val [N,kb]: columns < k are the read
    (the exact top-k, ascending index), columns k.. the straight-through band (ranks k+1..kb), which consumers
    ignore in the forward pass and which receives gradient as if it had been passed."""

    @staticmethod
    def forward(ctx, r, w, b, k, kb):
        N, D = r.shape
        idx = np.empty((N, kb), dtype=np.int32); val = np.empty((N, kb), dtype=np.float32)
        musd = np.empty((N, 2), dtype=np.float32)
        k_read_fwd(np.ascontiguousarray(_np(r)), _np(w), _np(b), k, idx, val, musd, get_num_threads())
        ctx.save_for_backward(r, w)
        ctx.aux = (idx, val, musd)
        ti = torch.from_numpy(idx)
        ctx.mark_non_differentiable(ti)
        return ti, torch.from_numpy(val)

    @staticmethod
    def backward(ctx, _gi, gval):
        r, w = ctx.saved_tensors
        idx, val, musd = ctx.aux
        N, D = r.shape
        nt = get_num_threads()
        GR = np.empty((N, D), dtype=np.float32)
        gw = np.zeros((nt, D), dtype=np.float32); gb = np.zeros((nt, D), dtype=np.float32)
        k_read_bwd(np.ascontiguousarray(_np(r)), _np(w), idx, val, musd, np.ascontiguousarray(_np(gval)), GR, gw, gb, nt)
        return torch.from_numpy(GR), torch.from_numpy(gw.sum(0)), torch.from_numpy(gb.sum(0)), None, None


class SparseLinearFn(torch.autograd.Function):
    """(idx [N,Kall], val [N,Kall], Wt [Din, Dout], bias [Dout] or empty, K=0) -> Y [N, Dout] = bias + sum_{j<K} val_j Wt[idx_j].
    K = 0 means all columns. Columns >= K (a straight-through band) are not used in the forward pass and do not
    contribute to the weight gradient; they receive the gradient Wt[idx_j] . dL/dY, as if they had been passed."""

    @staticmethod
    def forward(ctx, idx, val, Wt, bias, K=0):
        N = idx.shape[0]
        K = K or idx.shape[1]
        Y = np.empty((N, Wt.shape[1]), dtype=np.float32)
        k_spl_fwd(_np(idx), np.ascontiguousarray(_np(val)), _np(Wt), _np(bias), Y, K, get_num_threads())
        ctx.save_for_backward(idx, val, Wt, bias)
        ctx.K = K
        return torch.from_numpy(Y)

    @staticmethod
    def backward(ctx, G):
        idx, val, Wt, bias = ctx.saved_tensors
        nt = get_num_threads()
        ix = _np(idx); vl = np.ascontiguousarray(_np(val)); Gn = np.ascontiguousarray(_np(G))
        row_start, order_n, order_v, bounds = k_sort_pairs(ix, vl, Wt.shape[0], ctx.K, nt)
        gval = np.empty(ix.shape, dtype=np.float32)
        gWt = np.zeros(tuple(Wt.shape), dtype=np.float32)
        k_spl_bwd(ix, _np(Wt), Gn, gval, gWt, row_start, order_n, order_v, bounds, nt)
        gb = G.sum(0) if bias.numel() else None
        return None, torch.from_numpy(gval), torch.from_numpy(gWt), gb, None


class HiddenFn(torch.autograd.Function):
    """(idx [N,Kall], val [N,Kall], W1t [d, dff], b1 [dff], kh, khb >= kh, K) -> oidx [N,khb] int32, oval [N,khb]:
    hidden pre-activations from the first K input columns; columns < kh of the output are the selected hidden
    units, columns kh.. the straight-through band."""

    @staticmethod
    def forward(ctx, idx, val, W1t, b1, kh, khb, K):
        N = idx.shape[0]
        oidx = np.empty((N, khb), dtype=np.int32); oval = np.empty((N, khb), dtype=np.float32)
        k_hid_fwd(_np(idx), np.ascontiguousarray(_np(val)), _np(W1t), _np(b1), kh, oidx, oval, K, get_num_threads())
        ctx.save_for_backward(idx, val, W1t)
        ctx.aux = (oidx, oval, K)
        to = torch.from_numpy(oidx)
        ctx.mark_non_differentiable(to)
        return to, torch.from_numpy(oval)

    @staticmethod
    def backward(ctx, _go, goval):
        idx, val, W1t = ctx.saved_tensors
        oidx, oval, K = ctx.aux
        nt = get_num_threads()
        ix = _np(idx); vl = np.ascontiguousarray(_np(val)); g = np.ascontiguousarray(_np(goval))
        row_start, order_n, order_v, bounds = k_sort_pairs(ix, vl, W1t.shape[0], K, nt)
        gval = np.empty(ix.shape, dtype=np.float32)
        gW = np.zeros(tuple(W1t.shape), dtype=np.float32)
        k_hid_bwd(ix, vl, _np(W1t), oidx, oval, g, gval, gW, row_start, order_n, order_v, bounds, nt)
        mask = oval > 0
        gb = np.bincount(oidx[mask], weights=g[mask], minlength=W1t.shape[1]).astype(np.float32)
        return None, torch.from_numpy(gval), torch.from_numpy(gW), torch.from_numpy(gb), None, None, None


class AttnFn(torch.autograd.Function):
    """(QK [N, 2da], idx [N,Kall], val [N,Kall], relB [H,T], gm [H,D], cm [H,D] (or both [0,D]); B, T, H, ka,
    kab >= ka, D, K) -> oidx [N, H*kab] int32 (rows h*D + unit; the first H*ka columns are the selected units of
    the H heads, the rest the band), oval."""

    @staticmethod
    def forward(ctx, QK, idx, val, relB, gm, cm, B_, T_, H, ka, kab, D, K):
        N = QK.shape[0]
        oidx = np.empty((N, H * kab), dtype=np.int32); oval = np.empty((N, H * kab), dtype=np.float32)
        araw = np.empty((N, H * kab) if gm.shape[0] else (1, 1), dtype=np.float32)
        P = np.zeros((B_, H, T_, T_), dtype=np.float32)
        k_attn_fwd(np.ascontiguousarray(_np(QK)), _np(idx), np.ascontiguousarray(_np(val)), _np(relB), _np(gm), _np(cm),
                   B_, T_, H, ka, kab, D, K, oidx, oval, araw, P)
        ctx.save_for_backward(QK, idx, val, gm)
        ctx.aux = (oidx, oval, araw, P, B_, T_, H, ka, kab, D, K)
        to = torch.from_numpy(oidx)
        ctx.mark_non_differentiable(to)
        return to, torch.from_numpy(oval)

    @staticmethod
    def backward(ctx, _go, goval):
        QK, idx, val, gm = ctx.saved_tensors
        oidx, oval, araw, P, B_, T_, H, ka, kab, D, K = ctx.aux
        aff = gm.shape[0] > 0
        gQK = np.zeros(tuple(QK.shape), dtype=np.float32)
        gval = np.zeros(tuple(val.shape), dtype=np.float32)
        grb = np.zeros((B_, H, T_), dtype=np.float32)
        ggm = np.zeros((B_, H, D) if aff else (1, 1, 1), dtype=np.float32); gcm = np.zeros_like(ggm)
        k_attn_bwd(np.ascontiguousarray(_np(QK)), _np(idx), np.ascontiguousarray(_np(val)), oidx, oval, araw, _np(gm), P,
                   np.ascontiguousarray(_np(goval)), B_, T_, H, ka, kab, D, K, gQK, gval, grb, ggm, gcm)
        return (torch.from_numpy(gQK), None, torch.from_numpy(gval), torch.from_numpy(grb.sum(0)),
                torch.from_numpy(ggm.sum(0)) if aff else None, torch.from_numpy(gcm.sum(0)) if aff else None,
                None, None, None, None, None, None, None)


class CandFn(torch.autograd.Function):
    """(idx [N,Kall], val [N,Kall], EC [V, d], cand [N, m] int64, K) -> ZC [N, m] = sum_{j<K} val_j EC[cand, idx_j]."""

    @staticmethod
    def forward(ctx, idx, val, EC, cand, K):
        N, m = cand.shape
        ZC = np.empty((N, m), dtype=np.float32)
        k_cand_fwd(_np(idx), np.ascontiguousarray(_np(val)), _np(EC), _np(cand), K, ZC, get_num_threads())
        ctx.save_for_backward(idx, val, EC, cand)
        ctx.K = K
        return torch.from_numpy(ZC)

    @staticmethod
    def backward(ctx, G):
        idx, val, EC, cand = ctx.saved_tensors
        nt = get_num_threads()
        ix = _np(idx); vl = np.ascontiguousarray(_np(val)); cd = _np(cand)
        row_start, order_n, order_c, bounds = k_sort_cands(cd, EC.shape[0], nt)
        gval = np.empty(ix.shape, dtype=np.float32)
        gEC = np.zeros(tuple(EC.shape), dtype=np.float32)
        k_cand_bwd(ix, vl, _np(EC), cd, np.ascontiguousarray(_np(G)), ctx.K, gval, gEC, row_start, order_n, order_c, bounds, nt)
        return None, torch.from_numpy(gval), torch.from_numpy(gEC), None, None


def topk_mask(r, k):
    """0/1 mask [N, D] of the k largest positive entries of each row (no gradient)."""
    M = np.empty(tuple(r.shape), dtype=np.float32)
    k_topk_mask(np.ascontiguousarray(_np(r)), k, M, get_num_threads())
    return torch.from_numpy(M)


_NOBIAS = torch.zeros(0)
_NOAFF = torch.zeros(0, 1)


# ------------------------------------------------------------------------------------------------- model
def default_kh(d, k, da=128):
    """hidden units kept so that a block costs exactly 12*k*d multiply-adds: 2*da*k + 4*k*d + 4*k*d + kh*d."""
    return 4 * k - int(math.ceil(2 * da * k / d))


class SparseStreamCore(nn.Module):
    """see the module docstring. hidden(x [B,T]) -> (idx_f [B*T, k], val_f [B*T, k]): the final sparse read."""

    def __init__(self, V, d, L, T, k, H=4, da=128, dff=None, kh=None, ka=None, strict=False, pos_std=0.0,
                 st_read=1.0, st_out=1.0, st_final=1.0, mix_affine=False, kf=None, relb_scale=1.0):
        super().__init__()
        self.V, self.d, self.L, self.T, self.k, self.H, self.da = V, d, L, T, k, H, da
        self.dff = dff or 4 * d
        self.kh = kh or default_kh(d, k, da)
        self.ka = ka or k
        # number of units of the FINAL read, which feeds only the output layer (kf rows read at the m candidates:
        # m*kf scalar reads; kf rows of V floats when the tail is needed). Not part of the core's multiply-adds.
        self.kf = kf or k
        self.strict = bool(strict)
        # straight-through bands (training only): a selection of k units also returns the next (st - 1) * k units,
        # which are not used in the forward pass but receive the gradient they would get if they were passed.
        # st_read: the reads of the stream inside the blocks; st_out: the attention mixture and the hidden layer
        # (their band costs (st_out - 1) times the exact backward of the stream writes); st_final: the last read.
        self.st_read, self.st_out, self.st_final = float(st_read), float(st_out), float(st_final)
        self.k_scale = 1.0
        self.track = False
        self.usage = {}
        zbar = 2.6                                           # typical size of a selected LayerNorm value (init only)
        s_in = 0.6 / (math.sqrt(k) * zbar)
        self.emb = nn.Parameter(torch.randn(V, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(T, d) * pos_std)
        # one leaf parameter per layer and matrix (rows = units): no slice copies in the backward pass
        PL = lambda *s, std=1.0: nn.ParameterList([nn.Parameter(torch.randn(*s) * std) for _ in range(L)])
        ZL = lambda *s: nn.ParameterList([nn.Parameter(torch.zeros(*s)) for _ in range(L)])
        OL = lambda *s: nn.ParameterList([nn.Parameter(torch.ones(*s)) for _ in range(L)])
        self.ln1w = OL(d); self.ln1b = ZL(d)
        self.ln2w = OL(d); self.ln2b = ZL(d)
        self.lnfw = nn.Parameter(torch.ones(d)); self.lnfb = nn.Parameter(torch.zeros(d))
        self.Wqk = PL(d, 2 * da, std=s_in)
        self.relB = ZL(H, T)
        # the relative-position bias used is relB * relb_scale. Adam moves a scalar by about the learning rate per
        # step, so a bias that must reach several units to make a head attend to a fixed offset needs thousands of
        # steps at scale 1; a power of two keeps the product exact (the engine stores the product).
        self.relb_scale = float(relb_scale)
        # optional per-head gain and bias on the attention mixture before its top-ka selection (d multiply-adds per
        # head, an element-wise operation like the LayerNorm gain of a read): lets a head ignore units that are
        # active at most positions and would otherwise fill the mixture's top-ka
        self.mix_affine = bool(mix_affine)
        self.gm = OL(H, d) if mix_affine else None
        self.cm = ZL(H, d) if mix_affine else None
        self.Wo = PL(H * d, d, std=0.01 / (zbar * math.sqrt(H * self.ka)))
        self.W1 = PL(d, self.dff, std=s_in)
        self.b1 = ZL(self.dff)
        self.W2 = PL(self.dff, d, std=0.01 / (1.6 * math.sqrt(self.kh)))
        self.b2 = ZL(d)

    # -- sparsity levels (annealing multiplies every k by k_scale >= 1)
    def set_k_scale(self, c):
        self.k_scale = float(c)

    def ks(self):
        c = self.k_scale
        k = min(self.d // 2, int(round(self.k * c)))
        ka = min(self.d // 2, int(round(self.ka * c)))
        kh = min(self.dff // 2, int(round(self.kh * c)))
        return k, ka, kh

    def kfinal(self):
        return min(self.d // 2, int(round(self.kf * self.k_scale)))

    def bands(self):
        """(kb, kab, khb, kbf): selection widths including the straight-through bands (equal to ks() when the model
        is in eval mode or the multipliers are 1)."""
        k, ka, kh = self.ks()
        if not self.training:
            return k, ka, kh, self.kfinal()
        w = lambda n, m, D: max(n, min(D // 2, int(round(n * m))))
        return (w(k, self.st_read, self.d), w(ka, self.st_out, self.d), w(kh, self.st_out, self.dff),
                w(self.kfinal(), self.st_final, self.d))

    def madds_per_token(self):
        """multiply-adds of the matrix products of the core for one token (at k_scale = 1)."""
        return self.L * (2 * self.da * self.k + self.H * self.ka * self.d + self.k * self.dff + self.kh * self.d)

    def _use(self, name, idx, D):
        if self.track:
            c = np.bincount(_np(idx).ravel(), minlength=D)
            self.usage[name] = self.usage.get(name, 0) + c

    def _write(self, r, delta, k):
        r = r + delta
        if self.strict:
            r = r * topk_mask(r, k)
        return r

    def read_scale(self, k):
        """strict variant only: LayerNorm of a vector with k non-zeros out of d gives values about sqrt(d/k) times
        the RMS-normalised active entries; this constant brings them back to the scale of the accumulator variant's
        reads (about 2.6), which the initialisation assumes. Exactly representable in float32 (shared with the engine)."""
        return float(np.float32(2.6 * math.sqrt(k / self.d)))

    def hidden(self, x):
        """the final sparse read (idx_f, val_f) [B*T, kbf]: the first kfinal() columns are the read, the rest (only in
        training with st_final > 1) its straight-through band."""
        B, T = x.shape
        d, H = self.d, self.H
        k, ka, kh = self.ks()
        kf = self.kfinal()
        kb, kab, khb, kbf = self.bands()
        r = (self.emb[x] + self.pos[:T][None]).reshape(B * T, d)
        if self.strict:
            r = r * topk_mask(r, k)
        for l in range(self.L):
            i1, v1 = ReadFn.apply(r, self.ln1w[l], self.ln1b[l], k, kb)
            if self.strict:
                v1 = v1 * self.read_scale(k)
            self._use(f"read1.{l}", i1[:, :k], d)
            qk = SparseLinearFn.apply(i1, v1, self.Wqk[l], _NOBIAS, k)
            gm, cm = (self.gm[l], self.cm[l]) if self.mix_affine else (_NOAFF, _NOAFF)
            ia, va = AttnFn.apply(qk, i1, v1, self.relB[l] * self.relb_scale, gm, cm, B, T, H, ka, kab, d, k)
            self._use(f"attn.{l}", ia[:, :H * ka], H * d)
            r = self._write(r, SparseLinearFn.apply(ia, va, self.Wo[l], _NOBIAS, H * ka), k)
            i2, v2 = ReadFn.apply(r, self.ln2w[l], self.ln2b[l], k, kb)
            if self.strict:
                v2 = v2 * self.read_scale(k)
            self._use(f"read2.{l}", i2[:, :k], d)
            ih, vh = HiddenFn.apply(i2, v2, self.W1[l], self.b1[l], kh, khb, k)
            self._use(f"hidden.{l}", ih[:, :kh], self.dff)
            r = self._write(r, SparseLinearFn.apply(ih, vh, self.W2[l], self.b2[l], kh), k)
        i_f, v_f = ReadFn.apply(r, self.lnfw, self.lnfb, kf, kbf)
        if self.strict:
            v_f = v_f * self.read_scale(k)
        self._use("readf", i_f[:, :kf], d)
        return i_f, v_f

    # -- plain PyTorch reference of hidden() with dense products (slow; for tests): returns the dense final read
    def hidden_reference(self, x):
        import torch.nn.functional as F
        B, T = x.shape
        d, H, da = self.d, self.H, self.da
        dh = da // H
        k, ka, kh = self.ks()
        kb, kab, khb, kbf = self.bands()
        kfin = self.kfinal()

        def sel(n, kf, kband):
            """relu(n) on the top-kf entries; gradient also to the next kband - kf entries (straight-through)."""
            nr = torch.relu(n)
            mf = torch.zeros_like(n).scatter(-1, n.topk(kf, dim=-1)[1], 1.0)
            if kband <= kf:
                return nr * mf
            mb = torch.zeros_like(n).scatter(-1, n.topk(kband, dim=-1)[1], 1.0)
            return (nr * mf).detach() + nr * mb - (nr * mb).detach()

        def read(r, w, b, kband=None, kread=None):
            n = F.layer_norm(r, (d,), w, b, 1e-5)
            return sel(n, kread or k, kb if kband is None else kband) * (self.read_scale(k) if self.strict else 1.0)

        def trunc(r):
            if not self.strict:
                return r
            v, i = r.topk(k, dim=-1)
            return torch.zeros_like(r).scatter(-1, i, torch.relu(v))

        r = trunc(self.emb[x] + self.pos[:T][None])
        causal = torch.ones(T, T, dtype=torch.bool).tril()
        rel = (torch.arange(T)[:, None] - torch.arange(T)[None, :]).clamp(min=0)
        for l in range(self.L):
            xs = read(r, self.ln1w[l], self.ln1b[l])
            qk = xs @ self.Wqk[l]
            q = qk[..., :da].view(B, T, H, dh).transpose(1, 2); ky = qk[..., da:].view(B, T, H, dh).transpose(1, 2)
            sc = q @ ky.transpose(-1, -2) / math.sqrt(dh) + (self.relB[l] * self.relb_scale)[:, rel]
            p = torch.softmax(sc.masked_fill(~causal, float("-inf")), -1)
            a = p @ xs[:, None]                                             # [B,H,T,d]
            if self.mix_affine:
                a = a * self.gm[l][None, :, None, :] + self.cm[l][None, :, None, :]
            asp = sel(a, ka, kab)
            delta = sum(asp[:, h] @ self.Wo[l][h * d:(h + 1) * d] for h in range(H))
            r = trunc(r + delta)
            xs = read(r, self.ln2w[l], self.ln2b[l])
            us = sel(xs @ self.W1[l] + self.b1[l], kh, khb)
            r = trunc(r + us @ self.W2[l] + self.b2[l])
        return read(r, self.lnfw, self.lnfb, kbf, kfin)


class SparseHead(nn.Module):
    """Two-level short-list output layer (as escape_lm.Head: candidates from the count index, an escape unit, the
    rest of the vocabulary as the tail) on top of the sparse-stream core.
    head='direct':  logits = sum_j xf_j ET[i_j], escape = sum_j xf_j esc_w[i_j] + esc_b   (ET [d, V], rows = units;
                    untied from the input embedding)
    head='lowrank': h = LayerNorm(sum_j xf_j Wout[i_j]) in R^de, logits = E_out h, escape = esc(h).
    head='hybrid':  candidates scored as in 'direct' but from a matrix EC [V, d] stored with one row per vocabulary
                    entry and read only at (candidate, active unit) entries, in training too; escape as 'direct';
                    the rest of the vocabulary as 'lowrank' (computed only when the escape can win). Training
                    cost no longer grows with V times the number of units read, so the final read can be wide (kf)."""

    def __init__(self, V, d, L, T, m, IDX, k, prior=True, head="direct", de=128, out_bias=False, **core_kw):
        super().__init__()
        self.V, self.m, self.IDX, self.head = V, m, IDX, head
        # optional bias per vocabulary entry on the logits (V additions when the tail is computed, m otherwise):
        # without it a constant logit profile can only come from a unit that is active at every position
        self.bout = nn.Parameter(torch.zeros(V)) if out_bias else None
        self.core = SparseStreamCore(V, d, L, T, k, **core_kw)
        kf = self.core.kf
        zbar = 2.6 if kf * 32 <= d else 2.0                  # typical selected value (smaller when more units are read)
        assert head in ("direct", "lowrank", "hybrid")
        if head == "direct":
            self.ET = nn.Parameter(torch.randn(d, V) * (0.23 / (math.sqrt(kf) * zbar)))
        if head == "hybrid":                                 # one row per vocabulary entry: read only at candidates
            self.EC = nn.Parameter(torch.randn(V, d) * (0.23 / (math.sqrt(kf) * zbar)))
        if head in ("direct", "hybrid"):
            self.esc_w = nn.Parameter(torch.randn(d, 1) * (0.23 / (math.sqrt(kf) * zbar)))
            self.esc_b = nn.Parameter(torch.zeros(1))
        if head in ("lowrank", "hybrid"):
            self.Wout = nn.Parameter(torch.randn(d, de) * (0.6 / (math.sqrt(kf) * zbar)))
            self.lno = nn.LayerNorm(de)
            self.Eout = nn.Parameter(torch.randn(V, de) * 0.02)
        if head == "lowrank":
            self.esc = nn.Linear(de, 1)
        self.a = nn.Parameter(torch.ones(1) if prior else torch.zeros(1), requires_grad=bool(prior))
        self.off = nn.Parameter(torch.zeros(4), requires_grad=bool(prior))

    def _two_level(self, x):
        """(cand [B,T,m], head [B,T,m+1] log-probabilities of the candidates and of the escape, lt [B,T,V]
        log-probabilities of the tail tokens given an escape)"""
        from escape_lm import batch_shortlists
        B, T = x.shape
        cand, feat, lev = batch_shortlists(x.numpy(), self.m, self.V, *self.IDX)
        cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
        i_f, v_f = self.core.hidden(x)
        k = self.core.kfinal()
        if self.head in ("lowrank", "hybrid"):
            h = self.lno(SparseLinearFn.apply(i_f, v_f, self.Wout, _NOBIAS, k)).view(B, T, -1)
            z = h @ self.Eout.t()                                           # [B,T,V] dense, rank de
        if self.head == "lowrank":
            zc, e = z.gather(2, cand), self.esc(h)
        else:
            e = SparseLinearFn.apply(i_f, v_f, self.esc_w, _NOBIAS, k).view(B, T, 1) + self.esc_b
            if self.head == "direct":
                z = SparseLinearFn.apply(i_f, v_f, self.ET, _NOBIAS, k).view(B, T, self.V)
                if self.bout is not None:
                    z = z + self.bout
                zc = z.gather(2, cand)
            else:
                zc = CandFn.apply(i_f, v_f, self.EC, cand.view(B * T, self.m), k).view(B, T, self.m)
                if self.bout is not None:
                    zc = zc + self.bout[cand]
        head = torch.log_softmax(torch.cat([zc + self.a * feat + self.off[lev], e], -1), -1)
        lt = torch.log_softmax(z.scatter(2, cand, float("-inf")), -1)
        return cand, head, lt

    def logp(self, x, y):
        """same return values as escape_lm.Head.logp."""
        cand, head, lt = self._two_level(x)
        m = self.m
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        lp_in = (head[..., :m] * hit).sum(-1)
        lp_tail = head[..., m] + lt.gather(2, y[..., None])[..., 0]
        lp = torch.where(in_sl, lp_in, lp_tail)
        with torch.no_grad():
            bh, bi = head[..., :m].max(-1)
            head_tok = cand.gather(2, bi[..., None])[..., 0]
            need_tail = head[..., m] > bh
            tail_best_lp, tail_tok = lt.max(-1)
            exact_tok = torch.where(need_tail & (head[..., m] + tail_best_lp > bh), tail_tok, head_tok)
        return lp, in_sl, head[..., m].exp(), head_tok, exact_tok, need_tail

    def train_logp(self, x, y):
        """log P(y | context) [B,T] for training: the same values and gradients as logp(x, y)[0]. With the hybrid
        head the V-wide tail scores are computed only at the positions whose target is outside the short list:
        at every other position the loss does not depend on them (their gradient is exactly zero), and they are
        about 7% of the positions, so the largest dense product of a training step shrinks by an order of magnitude."""
        if self.head != "hybrid":
            return self.logp(x, y)[0]
        from escape_lm import batch_shortlists
        B, T = x.shape
        N, m = B * T, self.m
        cand, feat, lev = batch_shortlists(x.numpy(), m, self.V, *self.IDX)
        cand, feat, lev = torch.from_numpy(cand).view(N, m), torch.from_numpy(feat).view(N, m), torch.from_numpy(lev).view(N, m)
        yv = y.reshape(N)
        i_f, v_f = self.core.hidden(x)
        k = self.core.kfinal()
        e = SparseLinearFn.apply(i_f, v_f, self.esc_w, _NOBIAS, k) + self.esc_b                  # [N, 1]
        zc = CandFn.apply(i_f, v_f, self.EC, cand, k)
        if self.bout is not None:
            zc = zc + self.bout[cand]
        head = torch.log_softmax(torch.cat([zc + self.a * feat + self.off[lev], e], -1), -1)     # [N, m+1]
        hit = cand == yv[:, None]
        lp = (head[:, :m] * hit).sum(-1)
        t_idx = (~hit.any(-1)).nonzero()[:, 0]                                                    # targets in the tail
        if len(t_idx):
            h = self.lno(SparseLinearFn.apply(i_f[t_idx], v_f[t_idx], self.Wout, _NOBIAS, k))    # [Nt, de]
            z = h @ self.Eout.t()                                                                # [Nt, V]
            lt = torch.log_softmax(z.scatter(1, cand[t_idx], float("-inf")), -1)
            lp_tail = head[t_idx, m] + lt.gather(1, yv[t_idx, None])[:, 0]
            lp = lp.index_put((t_idx,), lp_tail)
        return lp.view(B, T)

    @torch.no_grad()
    def full_logprobs(self, x):
        """log P(w | context) for every w in the vocabulary, [B,T,V] (for tests: sums to 1)."""
        cand, head, lt = self._two_level(x)
        return (head[..., self.m:] + lt).scatter(2, cand, head[..., :self.m])
