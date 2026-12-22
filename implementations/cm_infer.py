"""Single-stream compiled decoder (numba) for the context-mixing head (implementations/cm_head.py).

No matrix product: per token a few index lookups, one scan of at most a few hundred successor entries, and for each of
the m candidates one dot product of F ~ 11 inputs with the weight set selected for the position plus a handful of
bias-table reads. Exact greedy decoding of the model: a tail token can only win when ESCAPE beats the best candidate,
and then the best tail token is the first entry of the precomputed list top[x_t] that is not a candidate.

  WT = pack_weights(export_weights(model), model)
  toks, n_checks, n_tail = cm_generate(prompt, n_new, mode, *feat.args(), idx["top"], idx["topq"], *WT)
mode 0: exact greedy; mode 2: head only (never a tail token). Checked against the PyTorch model in tests/test_cm.py.
"""
import numpy as np
from numba import njit
from cm_cache_guard import guard
guard(__file__, ("cm_head.py", "cm_index.py", "tiny_infer.py"))
from cm_head import cm_position, cache_push, cache_reset, tail_best, NSKIP, C_M, C_N, C_CACHE, C_CPOL
from cm_index import NTU


def pack_weights(W, model):
    """tuple of contiguous float64 arrays + flags for cm_generate (order matters)."""
    use = model.use
    fl = np.array(["tok" in use, "h2" in use, "h3" in use, "tu" in use, "ntr" in use, "candw" in use, model.layers == 2,
                   model.skipf, model.bias_tok, model.bias_rank, model.cache, model.lean], dtype=np.int64)
    c = np.ascontiguousarray
    return (fl, c(W["w0"]), c(W["u0"]), c(W["Wtok"]), c(W["Utok"]), c(W["Wh2"]), c(W["Uh2"]), c(W["Wh3"]), c(W["Uh3"]),
            c(W["Wtu"]), c(W["Utu"]), c(W["Wntr"]), c(W["Untr"]), c(W["Wc"]), c(W["Btok"]), c(W["A"]), c(W["Bd"]), c(W["Bc"]),
            c(W["Bs"]), c(W["R"]), c(W["G"]), c(W["Wcw"]))


@njit(cache=True)
def _acc(dst, src, g):
    for j in range(dst.shape[0]):
        dst[j] += g * src[j]


@njit(cache=True)
def position_weights(sel, N, fl, w0, u0, Wtok, Utok, Wh2, Uh2, Wh3, Uh3, Wtu, Utu, Wntr, Untr, G, wpos, upos):
    """wpos [F], upos [FE + 1] for the selectors of one position (CMHead.weights)."""
    for j in range(wpos.shape[0]):
        wpos[j] = w0[j]
    for j in range(upos.shape[0]):
        upos[j] = u0[j]
    nf = 3 + (N - 1) + 1
    gi = 0
    if fl[6] != 0:
        top = 0
        for k in range(N - 1):
            if sel[3 + k] > 0:
                top = sel[3 + k]
        gi = sel[N + 2] * NTU + top
    if fl[0] != 0:
        _acc(wpos, Wtok[sel[0]], G[gi, 0]); _acc(upos, Utok[sel[0]], G[gi, nf])
    if fl[1] != 0:
        _acc(wpos, Wh2[sel[1]], G[gi, 1]); _acc(upos, Uh2[sel[1]], G[gi, nf + 1])
    if fl[2] != 0:
        _acc(wpos, Wh3[sel[2]], G[gi, 2]); _acc(upos, Uh3[sel[2]], G[gi, nf + 2])
    if fl[3] != 0:
        for k in range(N - 1):
            _acc(wpos, Wtu[k, sel[3 + k]], G[gi, 3 + k]); _acc(upos, Utu[k, sel[3 + k]], G[gi, nf + 3 + k])
    if fl[4] != 0:
        _acc(wpos, Wntr[sel[N + 2]], G[gi, 2 + N]); _acc(upos, Untr[sel[N + 2]], G[gi, nf + 2 + N])


@njit(cache=True)
def score_candidates(m, N, fl, use_cache, X, codes, wpos, Wc, Btok, A, Bd, Bc, Bs, R, Wcw, z):
    """z[s] = logit of candidate s (CMHead.forward without the ESCAPE unit); returns the best slot."""
    F = wpos.shape[0]
    best = 0
    bv = -1e300
    candw = fl[5] != 0
    skip = fl[7] != 0
    lean = fl[11] != 0
    for s in range(m):
        cd = codes[s, N]
        v = Btok[codes[s, 0]] + Bd[cd] + R[s]
        if not lean:
            for k in range(N - 1):
                v += A[k, codes[s, 1 + k]]
        if use_cache:
            v += Bc[codes[s, N + 1]]
            if X[s, N] != 0.0:                                 # w occurred in the window
                cw = Wcw[codes[s, 0]]
                v += cw[0] * X[s, N] + cw[1] * X[s, N + 1] + cw[2] * X[s, N + 2]
        if skip:
            for k in range(NSKIP):
                v += Bs[k, codes[s, N + 2 + k]]
        if candw:
            wc = Wc[cd]
            for j in range(F):
                v += (wpos[j] + wc[j]) * X[s, j]
        else:
            for j in range(F):
                v += wpos[j] * X[s, j]
        z[s] = v
        if v > bv:
            bv = v; best = s
    return best


@njit(cache=True)
def cm_generate(prompt, n_new, mode, cfg, keys, metas, ents, drs, shifts, uni, lq1, p1, T2, U2, Dk, C2, exptab, logtab,
                sk_first, sk_keys, sk_ent, sk_dir, top, topq,
                fl, w0, u0, Wtok, Utok, Wh2, Uh2, Wh3, Uh3, Wtu, Utu, Wntr, Untr, Wc, Btok, A, Bd, Bc, Bs, R, G, Wcw):
    """greedy continuation of `prompt` by n_new tokens. Returns (tokens, tail comparisons, tail tokens emitted)."""
    m = cfg[C_M]; N = cfg[C_N]
    V = lq1.shape[0]
    F = N + 3 + NSKIP; NC = N + 2 + NSKIP; NS = N + 3; FE = N + 3
    P = len(prompt)
    n = P + n_new
    toks = np.zeros(n, dtype=np.int64)
    toks[:P] = prompt
    stamp = np.zeros(V, dtype=np.int64); slot_of = np.zeros(V, dtype=np.int32); wst = np.zeros(V, dtype=np.int64)
    wcnt = np.zeros(V, dtype=np.int32); lastp = np.zeros(V, dtype=np.int32); prevocc = np.zeros(n + 1, dtype=np.int32)
    wlist = np.zeros(n + 1, dtype=np.int32); fst = np.zeros(V, dtype=np.int64); fc1 = np.zeros(V, dtype=np.int32)
    fc2 = np.zeros(V, dtype=np.int32); wk = np.zeros((6, 8), dtype=np.int64); ctr = np.zeros(4, dtype=np.int64)
    wpl = np.zeros(V, dtype=np.int32)
    cand = np.zeros(m, dtype=np.int32); disc = np.zeros(m, dtype=np.int32); lq = np.zeros((m + 1, N), dtype=np.int64)
    cnt = np.zeros((m, N), dtype=np.int64); src = np.zeros(m, dtype=np.int32)
    X = np.zeros((m, F), dtype=np.float32); codes = np.zeros((m, NC), dtype=np.int32); sel = np.zeros(NS, dtype=np.int32)
    escf = np.zeros(FE, dtype=np.float32); out = np.zeros(8, dtype=np.float64)
    wpos = np.zeros(F, dtype=np.float64); upos = np.zeros(FE + 1, dtype=np.float64); z = np.zeros(m, dtype=np.float64)
    use_cache = cfg[C_CACHE] != 0
    nchk = 0; ntail = 0
    cache_reset(ctr)
    for t in range(n - 1):
        if use_cache:
            cache_push(toks, t, 0, cfg[C_CPOL], lq1, wst, wcnt, lastp, prevocc, wlist, wpl, ctr)
        if t < P - 1:
            continue
        cm_position(toks, t, 0, -1, cfg, keys, metas, ents, drs, shifts, uni, lq1, p1, T2, U2, Dk, C2, exptab, logtab,
                    sk_first, sk_keys, sk_ent, sk_dir,
                    stamp, slot_of, wst, wcnt, lastp, prevocc, wlist, fst, fc1, fc2, wk, ctr,
                    cand, disc, lq, cnt, src, X, codes, sel, escf, out)
        position_weights(sel, N, fl, w0, u0, Wtok, Utok, Wh2, Uh2, Wh3, Uh3, Wtu, Utu, Wntr, Untr, G, wpos, upos)
        bs = score_candidates(m, N, fl, use_cache, X, codes, wpos, Wc, Btok, A, Bd, Bc, Bs, R, Wcw, z)
        best = np.int64(cand[bs])
        if mode == 0:
            e = upos[FE]
            for j in range(FE):
                e += upos[j] * escf[j]
            if e > z[bs]:                                   # only then can a tail token be the argmax
                nchk += 1
                bw, bp = tail_best(np.int64(out[4]), toks[t], np.int64(out[1]), N, ents, wk, uni, p1, Dk, top, topq,
                                   stamp, ctr[0], lq[m])
                if bw >= 0 and e + np.log(bp) - np.log(out[0]) > z[bs]:
                    best = bw
                    ntail += 1
        toks[t + 1] = best
    return toks, nchk, ntail
