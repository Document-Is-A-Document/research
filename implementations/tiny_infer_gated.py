"""Compiled single-stream engine for the two-exit ("surprisal-gated") models of gated_lm.py (worker q1).
Extends tiny_infer_fast.py (same kernels, imported from it; nothing there is changed).

Exact greedy decoding of   P(w | context) = P_exit(g(context))(w):
  every position : shortlist lookup, cheap hidden state, cheap head (m candidate scores + ESC), gate
  gate = skip    : token from the cheap exit (tail on demand, as in generate_escape_fast); the keys/values later
                   positions will attend to are produced the cheap way (see below)
  gate = full    : the remaining transformer layers, full head, token from the full exit (tail on demand)

Keys/values (kvmode):
  0 "std"    a skipped position computes W_kv LN1(stream) of the first skipped layer (2 d^2 multiply-adds); supported
             when exactly one layer is skipped (L=1 with exit_layer=0, or L=2 with exit_layer=1)
  1 "static" keys/values are table rows  TAB_l[token] + PKV_l[position]  for every layer and every position; a full
             position computes only the query (d^2 instead of 3 d^2)
  2 "mix"    2 layers: layer 1 static; layer 2 static rows at skipped positions, W_kv LN1(stream) at full positions

Gate (gate_mode): 0 full iff log P_cheap(best candidate) < gate_thr;  1 always full;  2 never full;
                  3 learned: full iff MLP(features) + token bias > gate_thr (features: gated_tools.SCALAR_FEATURES).
Cached summary (models with summ=1): a full position stores U hf; a gated position adds it, and AGE[tokens since],
to the cheap exit's input.
Trigger features (cema): K running exponential averages of table rows, updated at every position.
Combined head (comb < 1): at a full position the head scores are comb * full + (1 - comb) * cheap, the tail is the full exit's.
Prompt positions before the last one emit nothing; when no exit depends on the gate pattern (kvmode 0, 1 without
summary) they are processed as skipped positions (keys/values only), otherwise they are gated like every other.

Use:  G = prepare_gated(model)            # gated_lm.GatedHead (exits=2), eval mode
      E = tiny_infer_fast.prepare_index_escape(*IDX);  SC = tiny_infer_fast.prepare_screen(G[0]) or NO_SCREEN
      GP = gate_params(...)               # or NO_GATE_NET
      toks, n_full, n_tail, stats, gates = generate_gated(prompt, n_new, m, tail_mode, gate_mode, gate_thr, teacher,
                                                           *cfg(model), *G, *GP, *E, *SC)
"""
import numpy as np
import torch
from numba import njit
import tiny_infer as ti
from tiny_infer_fast import (_mv_acc, _dot, _ln, _gelu_inplace, _exp_shift, _max, _sum32, _wsum4, _scores, _cands_fast,
                             _full_logits, _argmax, _tail_wins, _tail_screened, pack)

KV_CODE = {"std": 0, "static": 1, "mix": 2}
NF = 17                                             # number of scalar gate features (gated_tools.SCALAR_FEATURES)


@njit(cache=True)
def _layer(l, t, heads, write_kv, n1w, n1b, qT, kvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, Kt, Vc, h, x, y, a, u, sc):
    """one transformer layer for position t, in place on the stream h. write_kv: compute this position's key/value
    from the stream (standard) and store them; otherwise the cache row t of this layer is already filled."""
    d = h.shape[0]
    dh = d // heads
    scale = np.float32(1.0 / np.sqrt(dh))
    n = t + 1
    _ln(h, n1w[l], n1b[l], x)
    for i in range(d):
        y[i] = np.float32(0.0)
    _mv_acc(qT[l], x, y[:d])
    if write_kv:
        for i in range(d, 3 * d):
            y[i] = np.float32(0.0)
        _mv_acc(kvT[l], x, y[d:])
        for hd in range(heads):
            lo = hd * dh
            for k in range(dh):
                Kt[l, hd, k, t] = y[d + lo + k]
                Vc[l, hd, t, k] = y[2 * d + lo + k]
    for hd in range(heads):
        lo = hd * dh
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


@njit(cache=True)
def _kv_only(l, t, heads, n1w, n1b, kvT, Kt, Vc, h, x, y):
    """standard key/value of layer l at position t from the stream h, without running the layer."""
    d = h.shape[0]
    dh = d // heads
    _ln(h, n1w[l], n1b[l], x)
    for i in range(2 * d):
        y[i] = np.float32(0.0)
    _mv_acc(kvT[l], x, y[:2 * d])
    for hd in range(heads):
        lo = hd * dh
        for k in range(dh):
            Kt[l, hd, k, t] = y[lo + k]
            Vc[l, hd, t, k] = y[d + lo + k]


@njit(cache=True)
def _kv_static(l, t, tok, heads, tabkv, pkv, Kt, Vc):
    d = tabkv.shape[2] // 2
    dh = d // heads
    row = tabkv[l, tok]
    pr = pkv[l, t]
    for hd in range(heads):
        lo = hd * dh
        for k in range(dh):
            Kt[l, hd, k, t] = row[lo + k] + pr[lo + k]
            Vc[l, hd, t, k] = row[d + lo + k] + pr[d + lo + k]


@njit(cache=True)
def _head(emb, cand, feat, lev, m, hv, a_, off, sc):
    """sc[i] = E[cand_i] . hv + a feat_i + off[lev_i]; returns (index of the best candidate, its score)."""
    bi, bv = 0, np.float32(-1e30)
    for i in range(m):
        v = _dot(emb[cand[i]], hv) + a_ * feat[i] + off[lev[i]]
        sc[i] = v
        if v > bv:
            bv, bi = v, i
    return bi, bv


@njit(cache=True)
def _head_stats(sc, m, e, bi, bv, lev, feat, fv):
    """gate features of a head (float64): fills fv (order of gated_tools.SCALAR_FEATURES); returns log P(best)."""
    mx = np.float64(bv) if bv > e else np.float64(e)
    S = np.exp(np.float64(e) - mx)
    T1 = S * (np.float64(e) - mx)
    b2 = -1e30
    for i in range(m):
        z = np.float64(sc[i]) - mx
        w = np.exp(z)
        S += w
        T1 += w * z
        if i != bi and np.float64(sc[i]) > b2:
            b2 = np.float64(sc[i])
    lS = np.log(S)
    lp1 = np.float64(bv) - mx - lS
    lp2 = b2 - mx - lS
    fv[0] = lp1; fv[1] = lp2; fv[2] = np.exp(lp1); fv[3] = np.exp(lp2); fv[4] = np.exp(np.float64(e) - mx - lS)
    fv[5] = lS - T1 / S                                   # entropy of the (m+1)-way head, nats
    fv[6] = feat[0]; fv[7] = feat[1]; fv[8] = np.exp(np.float64(feat[0]))
    n3 = 0; n2 = 0; n1 = 0
    for i in range(m):
        if lev[i] == 3:
            n3 += 1
        elif lev[i] == 2:
            n2 += 1
        elif lev[i] == 1:
            n1 += 1
    for j in range(4):
        fv[9 + j] = 1.0 if lev[0] == j else 0.0
    fv[13] = n3 / 64.0; fv[14] = n2 / 64.0; fv[15] = n1 / 64.0
    fv[16] = lp1 - lp2
    return lp1


@njit(cache=True)
def _top_logp(sc, m, e, bv):
    """log P(best candidate) of a head (float64 log-sum-exp over the m candidates and ESC)."""
    mx = np.float64(bv) if bv > e else np.float64(e)
    S = np.exp(np.float64(e) - mx)
    for i in range(m):
        S += np.exp(np.float64(sc[i]) - mx)
    return np.float64(bv) - mx - np.log(S)


@njit(cache=True)
def _gate_net(fv, tok, gW1, gb1, gw2, gb2, gmu, gsd, gtok):
    """learned gate score: w2 . relu(W1 f~ + b1) + b2 + tokbias[tok] with f~ = (f - mu) / sd  (no hidden units:
    gW1 has one row and gw2 = [1], i.e. a linear gate)."""
    s = np.float64(gb2) + np.float64(gtok[tok])
    for i in range(gW1.shape[0]):
        z = np.float64(gb1[i])
        for j in range(gW1.shape[1]):
            z += np.float64(gW1[i, j]) * (fv[j] - np.float64(gmu[j])) / np.float64(gsd[j])
        if gW1.shape[0] > 1 and z < 0.0:
            z = 0.0
        s += np.float64(gw2[i]) * z
    return s


@njit(cache=True)
def generate_gated(prompt, n_new, m, tail_mode, gate_mode, gate_thr, teacher, e_layer, kvmode, heads, comb,
                   emb, embT, pos, n1w, n1b, qT, kvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb,
                   esc_w, esc_b, a_, off, cdelta, cprev, clev, cnw, cnb, cesc_w, cesc_b, ca_, coff, cUt, cage, cemaB, cemaD, femaB, femaD, mnw, mnb, m1T, mb1, m2T, mb2, tabkv, pkv,
                   gW1, gb1, gw2, gb2, gmu, gsd, gtok,
                   ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls, Qt, sw, cw):
    """Exact greedy decoding of the gated two-exit model (tail_mode 0: tail on demand; 2: never, head-only greedy).
    teacher=False: prompt (P tokens) is continued by n_new tokens.
    teacher=True : `prompt` is a whole sequence; nothing is fed back; the token the model would emit after every
                   position is returned instead (out[t+1] = prediction after position t, out[0] = prompt[0]).
    Returns (tokens, full-exit positions among the emitting ones, tail evaluations, stats, gates) where gates[t] is
    1 if position t took the full exit, 0 if it took the cheap exit, -1 if it emitted nothing (prompt)."""
    L, d, T = qT.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    dh = d // heads
    P = len(prompt)
    ntot = P if teacher else P + n_new
    toks = np.zeros(ntot, dtype=np.int64)
    out = np.zeros(ntot, dtype=np.int64)
    toks[:P] = prompt
    out[:P] = prompt
    gates = np.full(ntot, -1, dtype=np.int64)
    Kt = np.zeros((max(L, 1), heads, dh, T), dtype=np.float32); Vc = np.zeros((max(L, 1), heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    hf = np.zeros(d, dtype=np.float32); hc = np.zeros(d, dtype=np.float32); c = np.zeros(d, dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    s1 = np.zeros(m, dtype=np.float32); s2 = np.zeros(m, dtype=np.float32)
    fv = np.zeros(NF, dtype=np.float64)
    z = np.zeros(V, dtype=np.float32); w64 = np.zeros(V, dtype=np.float64); ep = np.zeros(V, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int64)
    screen = Qt.shape[1] == V
    cwmax = np.float32(0.0)
    for i in range(cw.shape[0]):
        if cw[i] > cwmax:
            cwmax = cw[i]
    summ = cUt.shape[0] == d                         # cached summary of the last full state feeds the cheap exit
    us = np.zeros(d, dtype=np.float32)
    last = -1
    A = cage.shape[0] - 1
    KE = cemaB.shape[0]                               # exponential-average context features of the cheap exit
    ema = np.zeros((max(KE, 1), d), dtype=np.float32)
    Hm = mb1.shape[0] if m1T.shape[0] == d else 0     # hidden units of the cheap exit's MLP (0: none)
    um = np.zeros(max(Hm, 1), dtype=np.float32)
    KF = femaB.shape[0]                               # the same in the input of the core
    fem = np.zeros((max(KF, 1), d), dtype=np.float32)
    n_full = 0
    tails = 0
    first_emit = 0 if teacher else P - 1
    for t in range(ntot - 1):
        tok = toks[t]
        for i in range(d):
            h[i] = emb[tok, i] + pos[t, i]
        for k in range(KF):
            dk = femaD[k]
            for i in range(d):
                fem[k, i] = dk * fem[k, i] + femaB[k, tok, i]
                h[i] += fem[k, i]
        for k in range(KE):
            dk = cemaD[k]
            for i in range(d):
                ema[k, i] = dk * ema[k, i] + cemaB[k, tok, i]
        if kvmode != 0:
            for l in range(L):
                _kv_static(l, t, tok, heads, tabkv, pkv, Kt, Vc)
        for l in range(e_layer):
            _layer(l, t, heads, kvmode == 0, n1w, n1b, qT, kvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, Kt, Vc, h, x, y, a, u, sc)
        emit = t >= first_emit
        full = False
        bi = 0
        bv = np.float32(0.0)
        e = np.float32(0.0)
        ec = np.float32(0.0)
        if emit or kvmode == 2 or summ:
            _cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                        stamp, t, cand, feat, lev)
            if gate_mode == 1:
                full = True
            if gate_mode != 1 or comb < 1.0:                      # the cheap head (the combined head needs it at full positions too)
                l0 = lev[0]
                for i in range(d):
                    c[i] = h[i] + cdelta[tok, i] + clev[l0, i]
                for k in range(KE):
                    for i in range(d):
                        c[i] += ema[k, i]
                if summ:
                    if last >= 0:
                        ai = min(t - last - 1, A - 1)
                        for i in range(d):
                            c[i] += us[i] + cage[ai, i]
                    else:
                        for i in range(d):
                            c[i] += cage[A, i]
                for j in range(cprev.shape[0]):
                    if t - 1 - j >= 0:
                        pt = toks[t - 1 - j]
                        for i in range(d):
                            c[i] += cprev[j, pt, i]
                if Hm > 0:
                    _ln(c, mnw, mnb, hc)
                    for i in range(Hm):
                        um[i] = mb1[i]
                    _mv_acc(m1T, hc, um)
                    _gelu_inplace(um)
                    for i in range(d):
                        c[i] += mb2[i]
                    _mv_acc(m2T, um, c)
                _ln(c, cnw, cnb, hc)
                bi, bv = _head(emb, cand, feat, lev, m, hc, ca_, coff, s1)
                e = _dot(cesc_w, hc) + cesc_b
                ec = e
                if gate_mode == 0:
                    full = _top_logp(s1, m, e, bv) < gate_thr
                elif gate_mode == 3:
                    _head_stats(s1, m, e, bi, bv, lev, feat, fv)
                    full = _gate_net(fv, tok, gW1, gb1, gw2, gb2, gmu, gsd, gtok) > gate_thr
        if full:
            for l in range(e_layer, L):
                _layer(l, t, heads, kvmode == 0 or (kvmode == 2 and l >= 1), n1w, n1b, qT, kvT, owT, n2w, n2b, f1T, f1b, f2T, f2b,
                       Kt, Vc, h, x, y, a, u, sc)
            _ln(h, nfw, nfb, hf)
            if summ:
                for i in range(d):
                    us[i] = np.float32(0.0)
                _mv_acc(cUt, hf, us)
                last = t
            if emit:
                bi, bv = _head(emb, cand, feat, lev, m, hf, a_, off, s2)
                e = _dot(esc_w, hf) + esc_b
                if comb < 1.0:                                      # combined head: alpha * full + (1 - alpha) * cheap scores
                    bv = np.float32(-1e30)
                    for i in range(m):
                        v = comb * s2[i] + (np.float32(1.0) - comb) * s1[i]
                        s2[i] = v
                        if v > bv:
                            bv, bi = v, i
                    e = comb * e + (np.float32(1.0) - comb) * ec
        else:
            if kvmode == 0 and e_layer < L:
                _kv_only(e_layer, t, heads, n1w, n1b, kvT, Kt, Vc, h, x, y)
        if not emit:
            continue
        gates[t] = 1 if full else 0
        if full:
            n_full += 1
        best = cand[bi]
        if e > bv and tail_mode == 0:
            tails += 1
            hv = hf if full else hc
            if screen:
                win, tb = _tail_screened(emb, embT, Qt, sw, cw, cwmax, hv, z, ep, cand, m, e, bv, w64, stats, False)
                if win:
                    best = tb
            else:
                _full_logits(embT, hv, z)
                for i in range(m):
                    z[cand[i]] = np.float32(-1e30)
                tb = _argmax(z)
                if _tail_wins(z, e, bv, z[tb], w64, stats, False):
                    best = tb
        out[t + 1] = best
        if not teacher:
            toks[t + 1] = best
    return out, n_full, tails, stats, gates


# ------------------------------------------------------------------------------------------ preparation
def cfg(model):
    """(e_layer, kvmode, heads, comb) of a gated_lm.GatedHead."""
    return int(model.exit_layer), KV_CODE[model.kv], max(1, model.d // 32), np.float32(getattr(model, "comb_alpha", 1.0))


def prepare_gated(model, packed=True):
    """gated_lm.GatedHead (exits=2) -> weight tuple for generate_gated (the block of arguments from emb to pkv)."""
    assert model.exits == 2
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    core = {k[3:]: v for k, v in sd.items() if k.startswith("lm.")}
    (emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, _mi, _mo), heads = ti.load(core)
    L, d, V = qkv.shape[0], emb.shape[1], emb.shape[0]
    tr = lambda a_: np.ascontiguousarray(np.transpose(a_, (0, 2, 1)))
    g = lambda k: np.ascontiguousarray(sd[k].numpy().astype(np.float32))
    qT = tr(qkv[:, :d]) if L else np.zeros((0, d, d), dtype=np.float32)
    kvT = tr(qkv[:, d:]) if L else np.zeros((0, d, 2 * d), dtype=np.float32)
    cdelta = g("c_emb.weight") if model.c_emb is not None else np.zeros((V, d), dtype=np.float32)
    cprev = (np.ascontiguousarray(np.stack([g(f"c_prev.{j}.weight") for j in range(len(model.c_prev))]))
             if len(model.c_prev) else np.zeros((0, 1, d), dtype=np.float32))
    clev = g("c_lev.weight") if model.c_lev is not None else np.zeros((4, d), dtype=np.float32)
    if model.kv in ("static", "mix"):
        with torch.no_grad():
            tab = [torch.nn.functional.linear(model.kvn[l](model.lm.emb.weight), model.lm.blocks[l].qkv.weight[d:]) for l in range(L)]
        tabkv = np.ascontiguousarray(torch.stack(tab).numpy().astype(np.float32))              # [L, V, 2d]
        pkv = g("pkv")
    else:
        tabkv = np.zeros((1, 1, 2 * d), dtype=np.float32); pkv = np.zeros((1, 1, 2 * d), dtype=np.float32)
    if getattr(model, "summ", 0):
        cUt = np.ascontiguousarray(g("c_U.weight").T); cage = g("c_age.weight")
    else:
        cUt = np.zeros((1, 1), dtype=np.float32); cage = np.zeros((1, d), dtype=np.float32)
    KE = len(getattr(model, "c_ema", []))
    if KE:
        from gated_lm import EMA_DECAYS
        cemaB = np.ascontiguousarray(np.stack([g(f"c_ema.{k}.weight") for k in range(KE)])); cemaD = np.asarray(EMA_DECAYS[:KE], dtype=np.float32)
    else:
        cemaB = np.zeros((0, 1, d), dtype=np.float32); cemaD = np.zeros(0, dtype=np.float32)
    if getattr(model, "cmlp", 0):
        mlp = (g("c_mn.weight"), g("c_mn.bias"), np.ascontiguousarray(g("c_m1.weight").T), g("c_m1.bias"), np.ascontiguousarray(g("c_m2.weight").T), g("c_m2.bias"))
    else:
        z1 = np.zeros(1, dtype=np.float32)
        mlp = (z1, z1, np.zeros((1, 1), dtype=np.float32), z1, np.zeros((1, 1), dtype=np.float32), z1)
    KF = len(getattr(model, "f_ema", []))
    if KF:
        from gated_lm import EMA_DECAYS
        femaB = np.ascontiguousarray(np.stack([g(f"f_ema.{k}.weight") for k in range(KF)])); femaD = np.asarray(EMA_DECAYS[:KF], dtype=np.float32)
    else:
        femaB = np.zeros((0, 1, d), dtype=np.float32); femaD = np.zeros(0, dtype=np.float32)
    G = (emb, np.ascontiguousarray(emb.T), pos, n1w, n1b, qT, kvT, tr(ow), n2w, n2b, tr(f1w), f1b, tr(f2w), f2b, nfw, nfb,
         g("esc.weight")[0].copy(), np.float32(sd["esc.bias"][0]), np.float32(sd["a"][0]), g("off"),
         cdelta, cprev, clev, g("c_nf.weight"), g("c_nf.bias"), g("c_esc.weight")[0].copy(), np.float32(sd["c_esc.bias"][0]),
         np.float32(sd["c_a"][0]), g("c_off"), cUt, cage, cemaB, cemaD, femaB, femaD, *mlp, tabkv, pkv)
    return pack(G, max_bytes=8 << 20) if packed else G


NO_GATE_NET = (np.zeros((1, NF), dtype=np.float32), np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32), np.float32(0.0),
               np.zeros(NF, dtype=np.float32), np.ones(NF, dtype=np.float32), np.zeros(1, dtype=np.float32))


def gate_params(W1, b1, w2, b2, mu, sd, tokbias, V):
    """learned gate -> arguments gW1..gtok of generate_gated (tokbias None -> zeros)."""
    f = lambda a_: np.ascontiguousarray(np.asarray(a_, dtype=np.float32))
    tb = f(tokbias) if tokbias is not None else np.zeros(V, dtype=np.float32)
    return f(W1), f(b1), f(w2), np.float32(b2), f(mu), f(sd), tb
