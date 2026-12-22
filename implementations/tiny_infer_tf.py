"""Teacher-forced greedy decoding over a long token stream with the compiled engines (worker p0).

Why: free-running greedy text is easier than held-out text (the two-level model needs its tail on ~5% of generated
tokens and ~9% of held-out ones) and every model continues with its own text, so free-running speeds of different
models are not measured on the same bytes. Here every model predicts the next token at every position of THE SAME
text, exactly as the quality evaluation feeds it.

Windows = experiments/06d_tinystories_escape.py::evaluate: the model has T positions; windows of T tokens start at
0, stride, 2*stride, ...; in the first window every position predicts, in the later ones only the positions
>= T - stride (the earlier ones are re-read context); a last window covers the remainder.
  stride = T/2  the scored configuration (every prediction has >= T/2 tokens of context): 2 core steps per token.
  stride = T    no re-reading (context 0..T-1 tokens): 1 core step per token, NOT the configuration that was scored.
Returned: (predicted next token for every target stream[1:], tail evaluations, core steps).

tf_full_ref / tf_escape_ref     reference engine (tiny_infer.step)
tf_full_fast / tf_escape_fast   faster engine (tiny_infer_fast.step_fast), optional int8 screen
The emitted tokens are those of the free-running functions (tiny_infer.generate / generate_escape and the *_fast
versions) given the same window, and of the PyTorch model (tests/test_p0_teacher_forced.py).
"""
import numpy as np
from numba import njit
from tiny_infer import step, _cands
from tiny_infer_fast import (step_fast, _cands_fast, _dot, _full_logits, _argmax, _tail_wins, _tail_screened,
                             _full_argmax_screened)


@njit(cache=True)
def windows(n, T, stride):
    """(start, first predicting local position, number of tokens in the window) for n targets."""
    if n <= T:
        out = np.zeros((1, 3), dtype=np.int64)
        out[0, 2] = n
        return out
    k = (n - T) // stride + 1
    covered = (k - 1) * stride + T
    extra = 1 if covered < n else 0
    out = np.zeros((k + extra, 3), dtype=np.int64)
    for i in range(k):
        out[i, 0] = i * stride
        out[i, 1] = 0 if i == 0 else T - stride
        out[i, 2] = T
    if extra:
        out[k, 0] = n - T
        out[k, 1] = covered - (n - T)
        out[k, 2] = T
    return out


# ------------------------------------------------------------------------------------------ reference engine
@njit(cache=True)
def tf_full_ref(arr, stride, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, heads):
    """full-softmax model: argmax of the whole vocabulary product at every predicting position."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    n = len(arr) - 1
    pred = np.full(n, -1, dtype=np.int64)
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    W = windows(n, T, stride)
    steps = 0
    for wi in range(W.shape[0]):
        s, lo, wl = W[wi, 0], W[wi, 1], W[wi, 2]
        w = arr[s:s + wl]
        for t in range(wl):
            h = step(w, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
            steps += 1
            if t >= lo:
                pred[s + t] = np.argmax(np.dot(emb, h))
    return pred, 0, steps


@njit(cache=True)
def tf_escape_ref(arr, stride, m, tail_mode, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb,
                  mem_in, mem_out, heads, esc_w, esc_b, a, off, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """two-level model. tail_mode 0: exact greedy (tail only when P(ESC) exceeds the best candidate), 1: tail at
    every position (same tokens), 2: head only (approximate). Same decision code as tiny_infer.generate_escape."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    n = len(arr) - 1
    pred = np.full(n, -1, dtype=np.int64)
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    W = windows(n, T, stride)
    tails = 0; steps = 0; sid = 0
    for wi in range(W.shape[0]):
        s, lo, wl = W[wi, 0], W[wi, 1], W[wi, 2]
        w = arr[s:s + wl]
        for t in range(wl):
            h = step(w, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
            steps += 1
            if t < lo:
                continue
            sid += 1
            _cands(w, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, sid, cand, feat, lev)
            best, bv = cand[0], np.float32(-1e30)
            for i in range(m):
                v = np.dot(emb[cand[i]], h) + a * feat[i] + off[lev[i]]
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
            pred[s + t] = best
    return pred, tails, steps


# ----------------------------------------------------------------------------------------------- fast engine
@njit(cache=True)
def tf_full_fast(arr, stride, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                 heads, Qt, sw, cw):
    """full-softmax model, faster engine; Qt, sw, cw = prepare_screen(emb) or *NO_SCREEN."""
    L, d, T = qkvT.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    dh = d // heads
    n = len(arr) - 1
    pred = np.full(n, -1, dtype=np.int64)
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    hf = np.zeros(d, dtype=np.float32)
    z = np.zeros(V, dtype=np.float32); ep = np.zeros(V, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int64)
    screen = Qt.shape[1] == V
    W = windows(n, T, stride)
    steps = 0
    for wi in range(W.shape[0]):
        s, lo, wl = W[wi, 0], W[wi, 1], W[wi, 2]
        w = arr[s:s + wl]
        for t in range(wl):
            step_fast(w, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                      Kt, Vc, heads, h, x, y, a, u, sc, hf)
            steps += 1
            if t < lo:
                continue
            if screen:
                pred[s + t] = _full_argmax_screened(emb, Qt, sw, cw, hf, z, ep, stats)
            else:
                _full_logits(embT, hf, z)
                pred[s + t] = _argmax(z)
    return pred, 0, steps


@njit(cache=True)
def tf_escape_fast(arr, stride, m, tail_mode, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb,
                   mem_in, mem_out, heads, esc_w, esc_b, a_, off,
                   ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls, Qt, sw, cw):
    """two-level model, faster engine (decision code of tiny_infer_fast.generate_escape_fast)."""
    L, d, T = qkvT.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    dh = d // heads
    n = len(arr) - 1
    pred = np.full(n, -1, dtype=np.int64)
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
    W = windows(n, T, stride)
    tails = 0; steps = 0; sid = 0
    for wi in range(W.shape[0]):
        s, lo, wl = W[wi, 0], W[wi, 1], W[wi, 2]
        w = arr[s:s + wl]
        for t in range(wl):
            step_fast(w, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                      Kt, Vc, heads, h, x, y, a, u, sc, hf)
            steps += 1
            if t < lo:
                continue
            sid += 1
            _cands_fast(w, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                        stamp, sid, cand, feat, lev)
            best, bv = cand[0], np.float32(-1e30)
            for i in range(m):
                v = _dot(emb[cand[i]], hf) + a_ * feat[i] + off[lev[i]]
                if v > bv:
                    bv, best = v, cand[i]
            e = _dot(esc_w, hf) + esc_b
            if (e > bv and tail_mode == 0) or tail_mode == 1:
                tails += 1
                if screen:
                    win, tb = _tail_screened(emb, embT, Qt, sw, cw, cwmax, hf, z, ep, cand, m, e, bv, w64, stats, False)
                    if win:
                        best = tb
                else:
                    _full_logits(embT, hf, z)
                    for i in range(m):
                        z[cand[i]] = np.float32(-1e30)
                    tb = _argmax(z)
                    if _tail_wins(z, e, bv, z[tb], w64, stats, False):
                        best = tb
            pred[s + t] = best
    return pred, tails, steps
