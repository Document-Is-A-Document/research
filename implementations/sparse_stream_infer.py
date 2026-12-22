"""Single-stream compiled decoding for the sparse-stream model (implementations/sparse_stream_lm.py::SparseHead,
head='direct'): one token per call path, key cache and sparse-read cache, exact greedy decoding of the two-level
head. EVERY matrix product is a sum of weight rows addressed by the active units:

    per layer   k rows of 2*da (queries, keys) + H*ka rows of d (attention output) + k rows of dff (feed-forward
                input) + kh rows of d (feed-forward output);
    head        k weight rows read at the m candidate columns (m*k scalar reads); the escape unit; and, only when
                the escape could win, k rows of V floats for the rest of the vocabulary.

The per-position primitives are the ones the PyTorch model's batch kernels use, called in the same order on the
same numbers, so with float32 rows the stream, every selection and every sparse read are bit-identical to the
PyTorch model's (tests/test_sparse_stream.py). With quant='int8' the rows of every weight matrix are stored as
int8 with one float32 scale per row (4x less memory traffic per gathered row); that is a different (quantised)
model, whose quality must be measured separately: dequantised_state() gives the PyTorch weights it corresponds to.

Use:  W = load_sparse(model)                      # or load_sparse(model, quant='int8')
      E = tiny_infer_fast.prepare_index_escape(*IDX)
      toks, tails = generate_sparse(prompt, n_new, m, tail_mode, *W, *E)
"""
import math
import numpy as np
from numba import njit
from sparse_stream_lm import (_topk, _read_one, _read_scores, _axpy_rows, _scores, _softmax, _mix, _affine, _cand_scores,
                              _cand_scores_v)
from tiny_infer_fast import _cands_fast, _argmax, _tail_wins, _dot, _full_logits, _tail_screened, NO_SCREEN, prepare_screen

N_CORE = 27          # number of leading entries of a load_sparse tuple that describe the core (the rest is the head)

_F0 = np.float32(0.0)
_NEG = np.float32(-1e30)
# No numba cache in this file, on purpose: the functions below inline primitives defined in sparse_stream_lm.py, and
# numba's cache is only invalidated by changes to the file a function is defined in. A cached engine would keep
# running OLD primitives after sparse_stream_lm.py changes and silently stop matching the PyTorch model.


@njit
def _rows(W, s, idx, val, K, y, vq):
    """y += sum_j val[j] * row idx[j] of W. s: per-row scales of int8 rows (length 0: W holds float32 rows)."""
    if s.shape[0] == 0:
        _axpy_rows(W, idx, val, K, y)
    else:
        for j in range(K):
            vq[j] = val[j] * s[idx[j]]
        _axpy_rows(W, idx, vq, K, y)


@njit
def _truncate(r, k, oi, ov, wk, ci, cv, fl, hint):
    """strict variant: keep the k largest positive entries of r, zero the rest."""
    D = r.shape[0]
    _topk(r, D, k, oi, ov, wk, ci, cv, fl, hint)
    for i in range(D):
        r[i] = _F0
    for j in range(k):
        if ov[j] > _F0:
            r[oi[j]] = ov[j]


@njit
def step_sparse(toks, t, k, ka, kh, kf, H, strict, emb, pos, ln1w, ln1b, Wqk, sqk, relB, gm, cm, Wo, so, ln2w, ln2b, W1, s1, b1,
                W2, s2, b2, lnfw, lnfb, Kt, Xi, Xv, r, delta, scb, wk, ci, cv, fl, hints, qk, sc, abuf, u, ia, va, oi, ov, i2, v2,
                ih, vh, vq, fi, fv):
    """process toks[t]: updates the caches Kt [L, H, dh, T], Xi/Xv [L, T, k] and writes the final sparse read to
    fi/fv [kf]. Work buffers: r, delta, scb, abuf [d]; wk, cv (float32), ci (int32), fl (uint8) [max(d, dff)];
    qk [2*da]; sc [T]; u [dff]; ia/va [H*ka]; oi/ov [max(k, ka)]; i2/v2 [k]; ih/vh [kh]; vq [max(H*ka, kh, k)];
    hints [L + 1, H + 6, 1]: the selection thresholds of the previous token, one per selection site (speed only)."""
    L = Wqk.shape[0]
    d = emb.shape[1]
    da = Wqk.shape[2] // 2
    dh = da // H
    dff = W1.shape[2]
    scale = np.float32(1.0 / math.sqrt(dh))
    cs = np.float32(2.6 * math.sqrt(k / d))              # SparseStreamCore.read_scale (strict variant only)
    tok = toks[t]
    for i in range(d):
        r[i] = emb[tok, i] + pos[t, i]
    if strict:
        _truncate(r, k, oi, ov, wk, ci, cv, fl, hints[L, 1])
    for l in range(L):
        xi = Xi[l, t]
        xv = Xv[l, t]
        _read_one(r, ln1w[l], ln1b[l], k, scb, wk, ci, cv, fl, hints[l, 0], xi, xv)
        if strict:
            for j in range(k):
                xv[j] *= cs
        for i in range(2 * da):
            qk[i] = _F0
        _rows(Wqk[l], sqk[l], xi, xv, k, qk, vq)
        for h in range(H):
            Kh = Kt[l, h]
            for c in range(dh):
                Kh[c, t] = qk[da + h * dh + c]
            _scores(Kh, qk[h * dh:(h + 1) * dh], t + 1, scale, sc)
            for tau in range(t + 1):
                sc[tau] += relB[l, h, t - tau]
            _softmax(sc, t + 1)
            _mix(abuf, Xi[l], Xv[l], 0, t + 1, sc, k)
            if gm.shape[2] > 0:                               # per-head gain and bias on the mixture (gm [L, H, d])
                _affine(abuf, gm[l, h], cm[l, h], scb)
                _topk(scb, d, ka, oi, ov, wk, ci, cv, fl, hints[l, 6 + h])
            else:
                _topk(abuf, d, ka, oi, ov, wk, ci, cv, fl, hints[l, 6 + h])
            for i in range(ka):
                ia[h * ka + i] = h * d + oi[i]
                va[h * ka + i] = ov[i] if ov[i] > _F0 else _F0
        for i in range(d):
            delta[i] = _F0
        _rows(Wo[l], so[l], ia, va, H * ka, delta, vq)
        for i in range(d):
            r[i] += delta[i]
        if strict:
            _truncate(r, k, oi, ov, wk, ci, cv, fl, hints[l, 3])
        _read_one(r, ln2w[l], ln2b[l], k, scb, wk, ci, cv, fl, hints[l, 1], i2, v2)
        if strict:
            for j in range(k):
                v2[j] *= cs
        for i in range(dff):
            u[i] = b1[l, i]
        _rows(W1[l], s1[l], i2, v2, k, u, vq)
        _topk(u, dff, kh, ih, vh, wk, ci, cv, fl, hints[l, 2])
        for j in range(kh):
            if vh[j] < _F0:
                vh[j] = _F0
        for i in range(d):
            delta[i] = b2[l, i]
        _rows(W2[l], s2[l], ih, vh, kh, delta, vq)
        for i in range(d):
            r[i] += delta[i]
        if strict:
            _truncate(r, k, oi, ov, wk, ci, cv, fl, hints[l, 4])
    _read_one(r, lnfw, lnfb, kf, scb, wk, ci, cv, fl, hints[L, 0], fi, fv)
    if strict:
        for j in range(kf):
            fv[j] *= cs


@njit
def _alloc(L, H, T, d, da, dff, k, ka, kh, kf):
    dh = da // H
    n = max(d, dff)
    return (np.zeros((L, H, dh, T), dtype=np.float32), np.zeros((L, T, k), dtype=np.int32), np.zeros((L, T, k), dtype=np.float32),
            np.zeros(d, dtype=np.float32), np.zeros(d, dtype=np.float32), np.zeros(d, dtype=np.float32),
            np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.float32),
            np.zeros(n, dtype=np.uint8), np.full((L + 1, H + 6, 1), np.nan, dtype=np.float32),
            np.zeros(2 * da, dtype=np.float32), np.zeros(T, dtype=np.float32), np.zeros(d, dtype=np.float32),
            np.zeros(dff, dtype=np.float32), np.zeros(H * ka, dtype=np.int32), np.zeros(H * ka, dtype=np.float32),
            np.zeros(max(k, ka), dtype=np.int32), np.zeros(max(k, ka), dtype=np.float32),
            np.zeros(k, dtype=np.int32), np.zeros(k, dtype=np.float32), np.zeros(kh, dtype=np.int32), np.zeros(kh, dtype=np.float32),
            np.zeros(max(H * ka, kh, k, kf), dtype=np.float32))


@njit
def reads_sparse(toks, k, ka, kh, kf, H, strict, emb, pos, ln1w, ln1b, Wqk, sqk, relB, gm, cm, Wo, so, ln2w, ln2b, W1, s1, b1,
                 W2, s2, b2, lnfw, lnfb):
    """final sparse read of every position of toks: (FI [n, kf] int32, FV [n, kf]) (for tests and for scoring).
    Arguments: the core part of a load_sparse tuple, W[:N_CORE]."""
    L, d, T = Wqk.shape[0], emb.shape[1], pos.shape[0]
    Kt, Xi, Xv, r, delta, scb, wk, ci, cv, fl, hints, qk, sc, abuf, u, ia, va, oi, ov, i2, v2, ih, vh, vq = _alloc(
        L, H, T, d, Wqk.shape[2] // 2, W1.shape[2], k, ka, kh, kf)
    n = len(toks)
    FI = np.zeros((n, kf), dtype=np.int32); FV = np.zeros((n, kf), dtype=np.float32)
    for t in range(n):
        step_sparse(toks, t, k, ka, kh, kf, H, strict, emb, pos, ln1w, ln1b, Wqk, sqk, relB, gm, cm, Wo, so, ln2w, ln2b, W1, s1, b1,
                    W2, s2, b2, lnfw, lnfb, Kt, Xi, Xv, r, delta, scb, wk, ci, cv, fl, hints, qk, sc, abuf, u, ia, va, oi, ov, i2, v2,
                    ih, vh, vq, FI[t], FV[t])
    return FI, FV


@njit
def _head_scores(ET, sE, esc_w, fi, fv, k, cand, m, zc, vq):
    """zc[c] = sum_j fv[j] * ET[fi[j], cand[c]] for the m candidates (m*k scalar reads), and the escape logit
    sum_j fv[j] * esc_w[fi[j]] as return value; vq[:k] is left holding the values with the row scales folded in."""
    e = _F0
    for j in range(k):
        e += esc_w[fi[j]] * fv[j]
    if sE.shape[0] == 0:
        for j in range(k):
            vq[j] = fv[j]
    else:
        for j in range(k):
            vq[j] = fv[j] * sE[fi[j]]
    _cand_scores(ET, fi, vq, k, cand, m, zc)
    return e


@njit
def generate_sparse(prompt, n_new, m, tail_mode, k, ka, kh, kf, H, strict, emb, pos, ln1w, ln1b, Wqk, sqk, relB, gm, cm, Wo, so,
                    ln2w, ln2b, W1, s1, b1, W2, s2, b2, lnfw, lnfb, ET, sE, bout, esc_w, esc_b, a_, off,
                    ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls):
    """Greedy decoding of the two-level sparse-stream model (same conventions as tiny_infer_fast.generate_escape_fast).
    tail_mode 0: exact greedy, the kf vocabulary-length rows are summed only when the escape logit exceeds the best
    candidate's score; 1: at every token (same tokens); 2: never (head-only, approximate);
    3: TIMING HOOK, core only: no candidates, no head; pass the whole sequence as the prompt with n_new = 0 (the
       core then processes its first len(prompt) - 1 tokens).
    Returns (tokens, number of tail evaluations)."""
    L, d, T = Wqk.shape[0], emb.shape[1], pos.shape[0]
    V = ET.shape[1]
    P = len(prompt)
    toks = np.zeros(P + n_new, dtype=np.int64)
    toks[:P] = prompt
    Kt, Xi, Xv, r, delta, scb, wk, ci, cv, fl, hints, qk, sc, abuf, u, ia, va, oi, ov, i2, v2, ih, vh, vq = _alloc(
        L, H, T, d, Wqk.shape[2] // 2, W1.shape[2], k, ka, kh, kf)
    fi = np.zeros(kf, dtype=np.int32); fv = np.zeros(kf, dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    zc = np.zeros(m, dtype=np.float32)
    z = np.zeros(V, dtype=np.float32); w64 = np.zeros(V, dtype=np.float64)
    stats = np.zeros(3, dtype=np.int64)
    tails = 0
    for t in range(P + n_new - 1):
        step_sparse(toks, t, k, ka, kh, kf, H, strict, emb, pos, ln1w, ln1b, Wqk, sqk, relB, gm, cm, Wo, so, ln2w, ln2b, W1, s1, b1,
                    W2, s2, b2, lnfw, lnfb, Kt, Xi, Xv, r, delta, scb, wk, ci, cv, fl, hints, qk, sc, abuf, u, ia, va, oi, ov, i2, v2,
                    ih, vh, vq, fi, fv)
        if t < P - 1 or tail_mode == 3:
            continue
        _cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                    stamp, t, cand, feat, lev)
        e = _head_scores(ET, sE, esc_w, fi, fv, kf, cand, m, zc, vq) + esc_b
        best, bv = cand[0], _NEG
        for c in range(m):
            v = (zc[c] + bout[cand[c]]) + a_ * feat[c] + off[lev[c]]
            if v > bv:
                bv, best = v, cand[c]
        if (e > bv and tail_mode == 0) or tail_mode == 1:
            tails += 1
            for i in range(V):
                z[i] = _F0
            _axpy_rows(ET, fi, vq, kf, z)
            for i in range(V):
                z[i] += bout[i]
            for c in range(m):
                z[cand[c]] = _NEG
            tb = _argmax(z)
            if _tail_wins(z, e, bv, z[tb], w64, stats, False):
                best = tb
        toks[t + 1] = best
    return toks, tails


@njit
def generate_sparse_lowrank(prompt, n_new, m, tail_mode, k, ka, kh, kf, H, strict, emb, pos, ln1w, ln1b, Wqk, sqk, relB, gm, cm,
                            Wo, so, ln2w, ln2b, W1, s1, b1, W2, s2, b2, lnfw, lnfb,
                            Wout, sWout, lnow, lnob, Eout, EoutT, esc_w, esc_b, a_, off,
                            ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls, Qt, sw, cw):
    """As generate_sparse, for head='lowrank': the final read's kf rows of Wout (de floats each) are summed and
    normalised into a dense de-vector h, and the two-level head is the dense one of tiny_infer_fast: (m + 1) * de
    multiply-adds for the candidates and the escape, the V x de product only when the escape can win (Qt, sw, cw:
    tiny_infer_fast.prepare_screen(Eout) for the int8-screened product, or *NO_SCREEN)."""
    L, d, T = Wqk.shape[0], emb.shape[1], pos.shape[0]
    V, de = Eout.shape
    P = len(prompt)
    toks = np.zeros(P + n_new, dtype=np.int64)
    toks[:P] = prompt
    Kt, Xi, Xv, r, delta, scb, wk, ci, cv, fl, hints, qk, sc, abuf, u, ia, va, oi, ov, i2, v2, ih, vh, vq = _alloc(
        L, H, T, d, Wqk.shape[2] // 2, W1.shape[2], k, ka, kh, kf)
    fi = np.zeros(kf, dtype=np.int32); fv = np.zeros(kf, dtype=np.float32)
    hraw = np.zeros(de, dtype=np.float32); hf = np.zeros(de, dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    z = np.zeros(V, dtype=np.float32); w64 = np.zeros(V, dtype=np.float64); ep = np.zeros(V, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int64)
    screen = Qt.shape[1] == V
    cwmax = _F0
    for i in range(cw.shape[0]):
        if cw[i] > cwmax:
            cwmax = cw[i]
    tails = 0
    for t in range(P + n_new - 1):
        step_sparse(toks, t, k, ka, kh, kf, H, strict, emb, pos, ln1w, ln1b, Wqk, sqk, relB, gm, cm, Wo, so, ln2w, ln2b, W1, s1, b1,
                    W2, s2, b2, lnfw, lnfb, Kt, Xi, Xv, r, delta, scb, wk, ci, cv, fl, hints, qk, sc, abuf, u, ia, va, oi, ov, i2, v2,
                    ih, vh, vq, fi, fv)
        if t < P - 1 or tail_mode == 3:
            continue
        for i in range(de):
            hraw[i] = _F0
        _rows(Wout, sWout, fi, fv, kf, hraw, vq)
        _read_scores(hraw, lnow, lnob, hf)                    # LayerNorm with gain and bias
        _cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                    stamp, t, cand, feat, lev)
        best, bv = cand[0], _NEG
        for c in range(m):
            v = _dot(Eout[cand[c]], hf) + a_ * feat[c] + off[lev[c]]
            if v > bv:
                bv, best = v, cand[c]
        e = _dot(esc_w, hf) + esc_b
        if (e > bv and tail_mode == 0) or tail_mode == 1:
            tails += 1
            if screen:
                win, tb = _tail_screened(Eout, EoutT, Qt, sw, cw, cwmax, hf, z, ep, cand, m, e, bv, w64, stats, False)
                if win:
                    best = tb
            else:
                _full_logits(EoutT, hf, z)
                for c in range(m):
                    z[cand[c]] = _NEG
                tb = _argmax(z)
                if _tail_wins(z, e, bv, z[tb], w64, stats, False):
                    best = tb
        toks[t + 1] = best
    return toks, tails


@njit
def generate_sparse_hybrid(prompt, n_new, m, tail_mode, k, ka, kh, kf, H, strict, emb, pos, ln1w, ln1b, Wqk, sqk, relB, gm, cm,
                           Wo, so, ln2w, ln2b, W1, s1, b1, W2, s2, b2, lnfw, lnfb,
                           EC, sEC, bout, esc_w, esc_b, a_, off, Wout, sWout, lnow, lnob, Eout, EoutT,
                           ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls, Qt, sw, cw):
    """As generate_sparse, for head='hybrid': candidates from EC [V, d] read at the (candidate, active unit) entries
    (m*kf scalar reads; sEC: one scale per vocabulary row for int8 rows, or empty), escape from esc_w (kf reads);
    only when the escape can win, the kf rows of Wout are summed and normalised into a dense de-vector and the
    rest of the vocabulary is scored by the V x de product (int8-screened with Qt, sw, cw = prepare_screen(Eout))."""
    L, d, T = Wqk.shape[0], emb.shape[1], pos.shape[0]
    V, de = Eout.shape
    P = len(prompt)
    toks = np.zeros(P + n_new, dtype=np.int64)
    toks[:P] = prompt
    Kt, Xi, Xv, r, delta, scb, wk, ci, cv, fl, hints, qk, sc, abuf, u, ia, va, oi, ov, i2, v2, ih, vh, vq = _alloc(
        L, H, T, d, Wqk.shape[2] // 2, W1.shape[2], k, ka, kh, kf)
    fi = np.zeros(kf, dtype=np.int32); fv = np.zeros(kf, dtype=np.float32)
    hraw = np.zeros(de, dtype=np.float32); hf = np.zeros(de, dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    zc = np.zeros(m, dtype=np.float32)
    z = np.zeros(V, dtype=np.float32); w64 = np.zeros(V, dtype=np.float64); ep = np.zeros(V, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int64)
    screen = Qt.shape[1] == V
    cwmax = _F0
    for i in range(cw.shape[0]):
        if cw[i] > cwmax:
            cwmax = cw[i]
    tails = 0
    for t in range(P + n_new - 1):
        step_sparse(toks, t, k, ka, kh, kf, H, strict, emb, pos, ln1w, ln1b, Wqk, sqk, relB, gm, cm, Wo, so, ln2w, ln2b, W1, s1, b1,
                    W2, s2, b2, lnfw, lnfb, Kt, Xi, Xv, r, delta, scb, wk, ci, cv, fl, hints, qk, sc, abuf, u, ia, va, oi, ov, i2, v2,
                    ih, vh, vq, fi, fv)
        if t < P - 1 or tail_mode == 3:
            continue
        _cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                    stamp, t, cand, feat, lev)
        e = esc_b
        for j in range(kf):
            e += esc_w[fi[j]] * fv[j]
        _cand_scores_v(EC, fi, fv, kf, cand, m, zc)
        best, bv = cand[0], _NEG
        for c in range(m):
            zz = zc[c] if sEC.shape[0] == 0 else zc[c] * sEC[cand[c]]
            v = (zz + bout[cand[c]]) + a_ * feat[c] + off[lev[c]]
            if v > bv:
                bv, best = v, cand[c]
        if (e > bv and tail_mode == 0) or tail_mode == 1:
            tails += 1
            for i in range(de):
                hraw[i] = _F0
            _rows(Wout, sWout, fi, fv, kf, hraw, vq)
            _read_scores(hraw, lnow, lnob, hf)
            if screen:
                win, tb = _tail_screened(Eout, EoutT, Qt, sw, cw, cwmax, hf, z, ep, cand, m, e, bv, w64, stats, False)
                if win:
                    best = tb
            else:
                _full_logits(EoutT, hf, z)
                for c in range(m):
                    z[cand[c]] = _NEG
                tb = _argmax(z)
                if _tail_wins(z, e, bv, z[tb], w64, stats, False):
                    best = tb
        toks[t + 1] = best
    return toks, tails


# ------------------------------------------------------------------------------------------ preparation
def _quant_rows(W):
    """per-row int8 quantisation: (Q int8, s float32) with W ~ s[:, None] * Q, s = max|row| / 127."""
    W = np.asarray(W, dtype=np.float32)
    amax = np.abs(W).max(-1)
    s = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    Q = np.clip(np.rint(W / s[..., None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(Q), s


def load_sparse(model, quant=None):
    """SparseHead -> the weight arguments of the engine, in order: W[:N_CORE] the core (reads_sparse takes these),
    then the head: for head='direct' the arguments of generate_sparse, for head='lowrank' those of
    generate_sparse_lowrank, for head='hybrid' those of generate_sparse_hybrid (the last two without the screen:
    append *prepare_screen(Eout) or *NO_SCREEN; screen_of(W, model) does it).
    quant=None: float32 rows. quant='int8': every row-gathered matrix (Wqk, Wo, W1, W2, ET, Wout) as int8
    rows with a float32 scale per row; embeddings, LayerNorm parameters, biases, the escape vector and the dense
    output embedding of the low-rank tail stay float32."""
    c = model.core
    g = lambda p: np.ascontiguousarray(p.detach().cpu().numpy().astype(np.float32))
    st = lambda pl: np.ascontiguousarray(np.stack([g(p) for p in pl]))          # per-layer parameters -> [L, ...]
    L = c.L
    noscale = lambda n: np.zeros((n, 0), dtype=np.float32)
    mats = {"Wqk": st(c.Wqk), "Wo": st(c.Wo), "W1": st(c.W1), "W2": st(c.W2)}
    if model.head == "direct":
        mats["ET"] = g(model.ET)
    if model.head == "hybrid":
        mats["ET"] = g(model.EC)                                       # [V, d]: quantised per vocabulary row
    if model.head in ("lowrank", "hybrid"):
        mats["Wout"] = g(model.Wout)
    if quant == "int8":
        q = {n: _quant_rows(W) for n, W in mats.items()}
    else:
        assert quant is None
        q = {n: (W, noscale(L) if W.ndim == 3 else np.zeros(0, dtype=np.float32)) for n, W in mats.items()}
    Wqk, sqk = q["Wqk"]; Wo, so = q["Wo"]; W1, s1 = q["W1"]; W2, s2 = q["W2"]
    gm = st(c.gm) if c.mix_affine else np.zeros((L, c.H, 0), dtype=np.float32)
    cm = st(c.cm) if c.mix_affine else np.zeros((L, c.H, 0), dtype=np.float32)
    core = (int(c.k), int(c.ka), int(c.kh), int(c.kf), int(c.H), bool(c.strict), g(c.emb), g(c.pos), st(c.ln1w), st(c.ln1b), Wqk, sqk,
            st(c.relB) * np.float32(c.relb_scale), gm, cm, Wo, so, st(c.ln2w), st(c.ln2b), W1, s1, st(c.b1), W2, s2, st(c.b2), g(c.lnfw), g(c.lnfb))
    assert len(core) == N_CORE
    if model.head in ("direct", "hybrid"):
        bout = g(model.bout) if model.bout is not None else np.zeros(model.V, dtype=np.float32)
        direct = q["ET"] + (bout, g(model.esc_w)[:, 0].copy(), np.float32(model.esc_b.item()), np.float32(model.a.item()), g(model.off))
        if model.head == "direct":
            return core + direct
    Eout = g(model.Eout)
    low = q["Wout"] + (g(model.lno.weight), g(model.lno.bias), Eout, np.ascontiguousarray(Eout.T))
    if model.head == "hybrid":
        return core + direct + low
    return core + low + (g(model.esc.weight)[0].copy(), np.float32(model.esc.bias.item()), np.float32(model.a.item()), g(model.off))


def generator_of(model):
    """the generate function for this model's head."""
    return {"direct": generate_sparse, "lowrank": generate_sparse_lowrank, "hybrid": generate_sparse_hybrid}[model.head]


def screen_of(model, on=True):
    """the trailing screen arguments of the generate function: () for the direct head; for the heads with a dense
    tail, the int8 screen of tiny_infer_fast over Eout (on=True) or NO_SCREEN."""
    if model.head == "direct":
        return ()
    if not on:
        return NO_SCREEN
    return prepare_screen(np.ascontiguousarray(model.Eout.detach().cpu().numpy().astype(np.float32)))


def dequantised_state(model):
    """state_dict of the float32 PyTorch model that computes what the int8 engine computes (rows replaced by
    scale * int8), for measuring the quality of the quantised model with the usual evaluation."""
    import torch
    sd = {n: v.clone() for n, v in model.state_dict().items()}
    for n in sd:
        if n in ("ET", "EC", "Wout") or n.split(".")[:2] in (["core", "Wqk"], ["core", "Wo"], ["core", "W1"], ["core", "W2"]):
            Q, s = _quant_rows(sd[n].numpy())
            sd[n] = torch.from_numpy(Q.astype(np.float32) * s[..., None])
    return sd


def weight_bytes(W):
    """bytes of the arrays in a load_sparse tuple (what the engine holds in memory for the model)."""
    return int(sum(a.nbytes for a in W if isinstance(a, np.ndarray)))
