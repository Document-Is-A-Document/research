"""Teacher-forced greedy decoding loops for timing every decoder OVER THE SAME TEXT (worker a1, item 3).

The generate* functions of tiny_infer.py / tiny_infer_fast.py feed each decoder its own output, so two models are
timed on different continuations (and a tiny model's free-running greedy text loops, which changes how often the
two-level model needs its tail). The functions here do the identical per-token work (one KV-cached core step,
then the output-layer decision) but the next input token is the next token OF THE GIVEN TEXT, and the decision
is only recorded. All decoders then process the very same token positions, so tokens/s ratios are bytes/s ratios
on identical bytes, and the tail of the two-level model fires as often as it does on real text.

  seq   : int64 tokens, len(seq) <= T (the model's context length)
  P     : prompt length; decisions are made for positions P .. len(seq)-1 (as generate: n_new = len(seq) - P)
  pred[i] (i >= P) = the token the decoder would emit after seeing seq[:i]; pred[:P] = seq[:P]

  forced_full(seq, P, m, *W, heads, *S)                               reference engine, m = 0 full softmax / m > 0 shortlist
  forced_escape(seq, P, m, tail_mode, *W, heads, ew, eb, a, off, *IDX)  reference engine, two-level model -> (pred, tails)
  forced_full_fast(seq, P, m, *FW, heads, *SF, *SC)                   faster engine
  forced_escape_fast(seq, P, m, tail_mode, *FW, heads, ew, eb, a, off, *E, *SC) -> (pred, tails)
The bodies are the loops of tiny_infer.generate / generate_escape and tiny_infer_fast.generate_fast /
generate_escape_fast with one change: the decision goes to pred instead of toks. tests/test_tiny_infer_forced.py
checks pred[i] against generate*(seq[:i], 1) for every engine and mode, and against the PyTorch models.
"""
import numpy as np
from numba import njit
from tiny_infer import step, shortlist, _cands
from tiny_infer_fast import (step_fast, shortlist_fast, _cands_fast, _dot, _full_logits, _argmax, _full_argmax_screened,
                             _tail_screened, _tail_wins)


@njit(cache=True)
def forced_full(seq, P, m, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, heads,
                ck2, nt2, ck3, nt3, ck4, nt4, uni):
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    n = len(seq)
    pred = seq.copy()
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    stamp = np.zeros(emb.shape[0], dtype=np.int64)
    cand = np.zeros(max(m, 1), dtype=np.int64)
    for t in range(n - 1):
        h = step(seq, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        if t < P - 1:
            continue
        if m == 0:
            pred[t + 1] = np.argmax(np.dot(emb, h))
        else:
            c = shortlist(seq, t, m, ck2, nt2, ck3, nt3, ck4, nt4, uni, stamp, t + 1, cand)
            best, bv = cand[0], np.float32(-1e30)
            for i in range(c):
                v = np.dot(emb[cand[i]], h)
                if v > bv:
                    bv, best = v, cand[i]
            pred[t + 1] = best
    return pred


@njit(cache=True)
def forced_escape(seq, P, m, tail_mode, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb,
                  mem_in, mem_out, heads, esc_w, esc_b, a, off, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """tail_mode 0 exact greedy (tail on demand), 1 tail at every token, 2 never (head-only, approximate)."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    n = len(seq)
    pred = seq.copy()
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    tails = 0
    for t in range(n - 1):
        h = step(seq, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        if t < P - 1:
            continue
        _cands(seq, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand, feat, lev)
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
        pred[t + 1] = best
    return pred, tails


@njit(cache=True)
def forced_full_fast(seq, P, m, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb,
                     mem_in, mem_out, heads, ck2, nt2, dr2, sh2, ck3, nt3, dr3, sh3, ck4, nt4, dr4, sh4, uni, Qt, sw, cw):
    L, d, T = qkvT.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    dh = d // heads
    n = len(seq)
    pred = seq.copy()
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    hf = np.zeros(d, dtype=np.float32)
    stamp = np.zeros(V, dtype=np.int64)
    cand = np.zeros(max(m, 1), dtype=np.int64)
    z = np.zeros(V if m == 0 else 1, dtype=np.float32); ep = np.zeros(V if m == 0 else 1, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int64)
    screen = Qt.shape[1] == V
    for t in range(n - 1):
        step_fast(seq, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                  Kt, Vc, heads, h, x, y, a, u, sc, hf)
        if t < P - 1:
            continue
        if m == 0:
            if screen:
                pred[t + 1] = _full_argmax_screened(emb, Qt, sw, cw, hf, z, ep, stats)
            else:
                _full_logits(embT, hf, z)
                pred[t + 1] = _argmax(z)
        else:
            c = shortlist_fast(seq, t, m, ck2, nt2, dr2, sh2, ck3, nt3, dr3, sh3, ck4, nt4, dr4, sh4, uni, stamp, t + 1, cand)
            best, bv = cand[0], np.float32(-1e30)
            for i in range(c):
                v = _dot(emb[cand[i]], hf)
                if v > bv:
                    bv, best = v, cand[i]
            pred[t + 1] = best
    return pred


@njit(cache=True)
def forced_escape_fast(seq, P, m, tail_mode, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b,
                       nfw, nfb, mem_in, mem_out, heads, esc_w, esc_b, a_, off,
                       ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls, Qt, sw, cw):
    """tail_mode 0 exact greedy (tail on demand), 1 tail at every token, 2 never (head-only, approximate)."""
    L, d, T = qkvT.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    dh = d // heads
    n = len(seq)
    pred = seq.copy()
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
    for t in range(n - 1):
        step_fast(seq, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                  Kt, Vc, heads, h, x, y, a, u, sc, hf)
        if t < P - 1:
            continue
        _cands_fast(seq, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                    stamp, t, cand, feat, lev)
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
        pred[t + 1] = best
    return pred, tails
