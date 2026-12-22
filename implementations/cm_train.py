"""One-pass online training and evaluation of the context-mixing head in compiled code (worker n7).

The mixer (cm_head.CMHead) is linear in its parameters given the count statistics, so it is trained the way PAQ-class
mixers are: one sequential pass, an update after every scored position, here with per-parameter Adagrad steps
    theta -= lr * g / sqrt(acc),  acc += g^2   (acc starts at acc0)
on the gradient of -log P(target in head-or-ESCAPE). No autograd, no batches; ~10 microseconds per position on one
thread. Weight arrays are those of cm_infer.pack_weights (float64), so the trained mixer is decoded by
cm_infer.cm_generate and can be loaded into the PyTorch reference model (cm_head.CMHead.load_arrays) for checks.

  W  = init_weights(V, m, N, h2bits, h3bits)
  fl = make_flags(use=("tok", "h2", "tu", "ntr", "candw"), layers=1, skip=False, bias_tok=True, bias_rank=True)
  stats = run_pass(1, arr, starts, T, score_from, feat, W, fl, AC, lr)          # train; AC = init_acc(W, acc0)
  stats = run_pass(0, arr, starts, T, score_from, feat, W, fl)                 # evaluate
stats [n_scored, 9]: log P(y) (nat), y in head, P(ESC), head argmax == y, exact argmax == y, tail compared,
                     tail token is the argmax, n_tr, tail type (1 = order-N count model, 0 = level-2 count model).
"""
import numpy as np
from numba import njit
from cm_cache_guard import guard
guard(__file__, ("cm_head.py", "cm_infer.py", "cm_index.py", "tiny_infer.py"))
from cm_head import cm_position, cache_push, cache_reset, tail_best, NSKIP, C_M, C_N, C_CACHE, C_CPOL, dims
from cm_infer import position_weights, score_candidates
from cm_index import NTU

WKEYS = ("w0", "u0", "Wtok", "Utok", "Wh2", "Uh2", "Wh3", "Uh3", "Wtu", "Utu", "Wntr", "Untr", "Wc", "Btok", "A", "Bd", "Bc", "Bs", "R", "G",
         "Wcw")
FAMILIES = ("tok", "h2", "h3", "tu", "ntr", "candw")


def make_flags(use=("tok", "h2", "tu", "ntr", "candw"), layers=1, skip=False, bias_tok=True, bias_rank=True, cache=False, lean=False):
    return np.array(["tok" in use, "h2" in use, "h3" in use, "tu" in use, "ntr" in use, "candw" in use, layers == 2, skip,
                     bias_tok, bias_rank, cache, lean], dtype=np.int64)


def init_weights(V, m, N, h2bits=16, h3bits=18):
    F, NC, NS, FE = dims(N)
    z = lambda *s: np.zeros(s, dtype=np.float64)
    nf = 3 + (N - 1) + 1
    W = {"w0": z(F), "u0": z(FE + 1), "Wtok": z(V, F), "Utok": z(V, FE + 1), "Wh2": z(1 << h2bits, F), "Uh2": z(1 << h2bits, FE + 1),
         "Wh3": z(1 << h3bits, F), "Uh3": z(1 << h3bits, FE + 1), "Wtu": z(N - 1, NTU, F), "Utu": z(N - 1, NTU, FE + 1),
         "Wntr": z(N + 1, F), "Untr": z(N + 1, FE + 1), "Wc": z((N + 1) * 16, F), "Btok": z(V), "A": z(N - 1, NTU * 16),
         "Bd": z((N + 1) * 16), "Bc": z(27), "Bs": z(NSKIP, 8), "R": z(m), "G": np.ones(((N + 1) * NTU, 2 * nf)), "Wcw": z(V, 3)}
    W["w0"][N - 1] = 1.0          # start as the count model: z = log p_N(w), e = log(mass outside the candidates)
    W["u0"][0] = 1.0
    return W


def init_acc(W, acc0=1.0):
    return {k: np.full(v.shape, acc0, dtype=np.float64) for k, v in W.items()}


def n_params(W, fl, N, cache, skip):
    """number of trained parameters that the flags switch on (inputs that are always zero are not counted)."""
    F, NC, NS, FE = dims(N)
    lean = bool(fl[11])
    f_on = (1 if lean else N) + (3 if cache else 0) + (NSKIP if skip else 0)
    n = f_on + FE + 1 + (0 if lean else W["A"].size) + W["Bd"].size
    for i, (w, u) in enumerate((("Wtok", "Utok"), ("Wh2", "Uh2"), ("Wh3", "Uh3"), ("Wtu", "Utu"), ("Wntr", "Untr"))):
        if fl[i]:
            rows = W[w].size // F
            n += rows * (f_on + FE + 1)
    if fl[5]:
        n += W["Wc"].shape[0] * f_on
    if fl[6]:
        n += W["G"].size
    if fl[8]:
        n += W["Btok"].size
    if fl[9]:
        n += W["R"].size
    if cache:
        n += W["Bc"].size + W["Wcw"].size
    if skip:
        n += W["Bs"].size
    return int(n)


@njit(cache=True)
def _ada(theta, acc, g, lr):
    """Adagrad step on vector rows theta, acc with gradient g."""
    for j in range(theta.shape[0]):
        gj = g[j]
        if gj != 0.0:
            a = acc[j] + gj * gj
            acc[j] = a
            theta[j] -= lr * gj / np.sqrt(a)


@njit(cache=True)
def _ada_s(theta, acc, g, sc, lr):
    for j in range(theta.shape[0]):
        gj = g[j] * sc
        if gj != 0.0:
            a = acc[j] + gj * gj
            acc[j] = a
            theta[j] -= lr * gj / np.sqrt(a)


@njit(cache=True)
def _ada1(theta, acc, i, g, lr):
    a = acc[i] + g * g
    acc[i] = a
    theta[i] -= lr * g / np.sqrt(a)


@njit(cache=True)
def _dotv(a, b):
    s = 0.0
    for j in range(a.shape[0]):
        s += a[j] * b[j]
    return s


@njit(cache=True)
def _run_pass(mode, arr, starts, T, score_from, lr, cfg, keys, metas, ents, drs, shifts, uni, lq1, p1, T2, U2, Dk, C2, exptab, logtab,
              sk_first, sk_keys, sk_ent, sk_dir, top, topq, fl,
              w0, u0, Wtok, Utok, Wh2, Uh2, Wh3, Uh3, Wtu, Utu, Wntr, Untr, Wc, Btok, A, Bd, Bc, Bs, R, G, Wcw,
              a_w0, a_u0, a_Wtok, a_Utok, a_Wh2, a_Uh2, a_Wh3, a_Uh3, a_Wtu, a_Utu, a_Wntr, a_Untr, a_Wc, a_Btok, a_A, a_Bd,
              a_Bc, a_Bs, a_R, a_G, a_Wcw, stats):
    m = cfg[C_M]; N = cfg[C_N]
    V = lq1.shape[0]
    F = N + 3 + NSKIP; NC = N + 2 + NSKIP; NS = N + 3; FE = N + 3
    nf = 3 + (N - 1) + 1
    stamp = np.zeros(V, dtype=np.int64); slot_of = np.zeros(V, dtype=np.int32); wst = np.zeros(V, dtype=np.int64)
    wcnt = np.zeros(V, dtype=np.int32); lastp = np.zeros(V, dtype=np.int32); prevocc = np.zeros(T + 1, dtype=np.int32)
    wlist = np.zeros(T + 1, dtype=np.int32); fst = np.zeros(V, dtype=np.int64); fc1 = np.zeros(V, dtype=np.int32)
    fc2 = np.zeros(V, dtype=np.int32); wk = np.zeros((6, 8), dtype=np.int64); ctr = np.zeros(4, dtype=np.int64)
    wpl = np.zeros(V, dtype=np.int32)
    cand = np.zeros(m, dtype=np.int32); disc = np.zeros(m, dtype=np.int32); lq = np.zeros((m + 1, N), dtype=np.int64)
    cnt = np.zeros((m, N), dtype=np.int64); src = np.zeros(m, dtype=np.int32)
    X = np.zeros((m, F), dtype=np.float32); codes = np.zeros((m, NC), dtype=np.int32); sel = np.zeros(NS, dtype=np.int32)
    escf = np.zeros(FE, dtype=np.float32); out = np.zeros(8, dtype=np.float64)
    wpos = np.zeros(F, dtype=np.float64); upos = np.zeros(FE + 1, dtype=np.float64); z = np.zeros(m, dtype=np.float64)
    g = np.zeros(m, dtype=np.float64); v = np.zeros(F, dtype=np.float64); ue = np.zeros(FE + 1, dtype=np.float64)
    rg = np.zeros((Wc.shape[0], F), dtype=np.float64); rtouch = np.zeros(Wc.shape[0], dtype=np.int64)
    use_cache = cfg[C_CACHE] != 0
    candw = fl[5] != 0
    gate = fl[6] != 0
    lean = fl[11] != 0
    row = 0
    gw = 0.0; gu = 0.0
    for b in range(starts.shape[0]):
        s0 = starts[b]
        cache_reset(ctr)
        for p in range(T):
            t = s0 + p
            if use_cache:
                cache_push(arr, t, s0, cfg[C_CPOL], lq1, wst, wcnt, lastp, prevocc, wlist, wpl, ctr)
            if p < score_from:
                continue
            y = arr[t + 1]
            cm_position(arr, t, s0, y, cfg, keys, metas, ents, drs, shifts, uni, lq1, p1, T2, U2, Dk, C2, exptab, logtab,
                        sk_first, sk_keys, sk_ent, sk_dir,
                        stamp, slot_of, wst, wcnt, lastp, prevocc, wlist, fst, fc1, fc2, wk, ctr,
                        cand, disc, lq, cnt, src, X, codes, sel, escf, out)
            position_weights(sel, N, fl, w0, u0, Wtok, Utok, Wh2, Uh2, Wh3, Uh3, Wtu, Utu, Wntr, Untr, G, wpos, upos)
            bs = score_candidates(m, N, fl, use_cache, X, codes, wpos, Wc, Btok, A, Bd, Bc, Bs, R, Wcw, z)
            e = upos[FE]
            for j in range(FE):
                e += upos[j] * escf[j]
            mx = z[bs] if z[bs] > e else e
            sm = np.exp(e - mx)
            for i in range(m):
                sm += np.exp(z[i] - mx)
            lse = mx + np.log(sm)
            tgt = np.int64(out[2])
            lph = (z[tgt] if tgt < m else e) - lse
            # ---- statistics
            xt = arr[t]
            sid = ctr[0]
            head_tok = np.int64(cand[bs])
            exact_tok = head_tok
            need = e > z[bs]
            if need:
                bw, bp = tail_best(np.int64(out[4]), xt, np.int64(out[1]), N, ents, wk, uni, p1, Dk, top, topq, stamp, sid, lq[m])
                if bw >= 0 and e + np.log(bp) - np.log(out[0]) > z[bs]:
                    exact_tok = bw
            stats[row, 0] = lph + out[3]
            stats[row, 1] = 1.0 if tgt < m else 0.0
            stats[row, 2] = np.exp(e - lse)
            stats[row, 3] = 1.0 if head_tok == y else 0.0
            stats[row, 4] = 1.0 if exact_tok == y else 0.0
            stats[row, 5] = 1.0 if need else 0.0
            stats[row, 6] = 1.0 if exact_tok != head_tok else 0.0
            stats[row, 7] = out[1]
            stats[row, 8] = out[4]
            row += 1
            if mode == 0:
                continue
            # ---- gradient of -log P(target slot) and Adagrad updates
            for j in range(F):
                v[j] = 0.0
            for i in range(m):
                gi_ = np.exp(z[i] - lse)
                if i == tgt:
                    gi_ -= 1.0
                g[i] = gi_
                for j in range(F):
                    v[j] += gi_ * X[i, j]
            ge = np.exp(e - lse) - (1.0 if tgt == m else 0.0)
            for j in range(FE):
                ue[j] = ge * escf[j]
            ue[FE] = ge
            gidx = 0
            if gate:
                tp = 0
                for k in range(N - 1):
                    if sel[3 + k] > 0:
                        tp = sel[3 + k]
                gidx = sel[N + 2] * NTU + tp
            if fl[0] != 0:
                r = sel[0]
                if gate:
                    gw = _dotv(Wtok[r], v); gu = _dotv(Utok[r], ue)
                _ada_s(Wtok[r], a_Wtok[r], v, G[gidx, 0], lr); _ada_s(Utok[r], a_Utok[r], ue, G[gidx, nf], lr)
                if gate:
                    _ada1(G[gidx], a_G[gidx], 0, gw, lr); _ada1(G[gidx], a_G[gidx], nf, gu, lr)
            if fl[1] != 0:
                r = sel[1]
                if gate:
                    gw = _dotv(Wh2[r], v); gu = _dotv(Uh2[r], ue)
                _ada_s(Wh2[r], a_Wh2[r], v, G[gidx, 1], lr); _ada_s(Uh2[r], a_Uh2[r], ue, G[gidx, nf + 1], lr)
                if gate:
                    _ada1(G[gidx], a_G[gidx], 1, gw, lr); _ada1(G[gidx], a_G[gidx], nf + 1, gu, lr)
            if fl[2] != 0:
                r = sel[2]
                if gate:
                    gw = _dotv(Wh3[r], v); gu = _dotv(Uh3[r], ue)
                _ada_s(Wh3[r], a_Wh3[r], v, G[gidx, 2], lr); _ada_s(Uh3[r], a_Uh3[r], ue, G[gidx, nf + 2], lr)
                if gate:
                    _ada1(G[gidx], a_G[gidx], 2, gw, lr); _ada1(G[gidx], a_G[gidx], nf + 2, gu, lr)
            if fl[3] != 0:
                for k in range(N - 1):
                    r = sel[3 + k]
                    if gate:
                        gw = _dotv(Wtu[k, r], v); gu = _dotv(Utu[k, r], ue)
                    _ada_s(Wtu[k, r], a_Wtu[k, r], v, G[gidx, 3 + k], lr); _ada_s(Utu[k, r], a_Utu[k, r], ue, G[gidx, nf + 3 + k], lr)
                    if gate:
                        _ada1(G[gidx], a_G[gidx], 3 + k, gw, lr); _ada1(G[gidx], a_G[gidx], nf + 3 + k, gu, lr)
            if fl[4] != 0:
                r = sel[N + 2]
                if gate:
                    gw = _dotv(Wntr[r], v); gu = _dotv(Untr[r], ue)
                _ada_s(Wntr[r], a_Wntr[r], v, G[gidx, 2 + N], lr); _ada_s(Untr[r], a_Untr[r], ue, G[gidx, nf + 2 + N], lr)
                if gate:
                    _ada1(G[gidx], a_G[gidx], 2 + N, gw, lr); _ada1(G[gidx], a_G[gidx], nf + 2 + N, gu, lr)
            _ada(w0, a_w0, v, lr); _ada(u0, a_u0, ue, lr)
            nt_ = 0
            for i in range(m):
                gi_ = g[i]
                cd = codes[i, N]
                if candw:
                    if rtouch[cd] == 0:
                        rtouch[cd] = 1
                        nt_ += 1
                    for j in range(F):
                        rg[cd, j] += gi_ * X[i, j]
                _ada1(Bd, a_Bd, cd, gi_, lr)
                if not lean:
                    for k in range(N - 1):
                        _ada1(A[k], a_A[k], codes[i, 1 + k], gi_, lr)
                if fl[8] != 0:
                    _ada1(Btok, a_Btok, codes[i, 0], gi_, lr)
                if fl[9] != 0:
                    _ada1(R, a_R, i, gi_, lr)
                if use_cache:
                    _ada1(Bc, a_Bc, codes[i, N + 1], gi_, lr)
                    if X[i, N] != 0.0:
                        w = codes[i, 0]
                        for j in range(3):
                            _ada1(Wcw[w], a_Wcw[w], j, gi_ * X[i, N + j], lr)
                if fl[7] != 0:
                    for k in range(NSKIP):
                        _ada1(Bs[k], a_Bs[k], codes[i, N + 2 + k], gi_, lr)
            if candw:
                for i in range(m):
                    cd = codes[i, N]
                    if rtouch[cd] != 0:
                        rtouch[cd] = 0
                        _ada(Wc[cd], a_Wc[cd], rg[cd], lr)
                        for j in range(F):
                            rg[cd, j] = 0.0
    return row


def n_scored(n_windows, T, score_from):
    return int(n_windows * (T - score_from))


def run_pass(mode, arr, starts, T, score_from, feat, W, fl, AC=None, lr=0.0):
    """mode 1: train (updates W and AC in place), mode 0: evaluate. Returns stats [scored positions, 8]."""
    starts = np.asarray(starts, dtype=np.int64)
    stats = np.zeros((n_scored(len(starts), T, score_from), 9), dtype=np.float64)
    if AC is None:
        assert mode == 0
        AC = W
    assert fl[6] or (W["G"] == 1.0).all(), "without the second layer the gates must be 1"
    n = _run_pass(mode, arr, starts, T, score_from, float(lr), *feat.args(), feat.top, feat.topq, fl,
                  *[W[k] for k in WKEYS], *[AC[k] for k in WKEYS], stats)
    assert n == len(stats)
    return stats


def to_decoder(W, fl):
    """argument tuple of cm_infer.cm_generate after the index arguments (flags + weights)."""
    return (fl,) + tuple(np.ascontiguousarray(W[k]) for k in WKEYS)
