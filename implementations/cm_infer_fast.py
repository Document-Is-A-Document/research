"""Faster single-stream decoder for the context-mixing head: same model and same tokens as cm_infer.cm_generate
(checked token for token in tests/test_cm.py and at every timing run).

Differences from cm_infer.py (none changes a value other than by float64 summation order; the weights must be
float32-representable, see round_weights32, so that the float32 copies used here hold the same numbers):
  * context lookup: one table row per context (key and packed first-entry / length / backoff / state in 16 bytes)
    behind a fine bucket directory: two dependent cache misses per order instead of four to five; all orders are
    looked up, and the first rows of all their lists touched, before anything is used, so the misses overlap;
  * the weight sets of the position that do not depend on the scan are fetched before the scan (one row per selector
    holding the candidate and the ESCAPE weights together, float32);
  * one pass over the lists accumulates each candidate's bias-table sum; no input / code matrices are written;
  * duplicate detection and slot lookup share one int32 word per token; per-token constants share one row;
  * exact arithmetic for the tail (tail mass from exact counts, p1 sums) is done only when ESCAPE beats the best
    candidate, i.e. when a tail token could be the argmax.

  FX = prepare_fast(feat, W)       # W: weight dict of cm_train (after round_weights32) -> packed tables
  toks, n_checks, n_tail = cm_generate_fast(prompt, n_new, mode, *feat.args(), feat.top, feat.topq, fl, *FX)
"""
import numpy as np
from numba import njit
from tiny_infer import _key
from cm_head import (cache_push, cache_reset, tail_best, _dbucket, _skip_rank_bucket, NSKIP, _ILPQ, dims,
                     C_M, C_N, C_CC1, C_CC2, C_CACHE, C_SKIP, C_H2, C_H3, C_CPOL, C_CTHR, C_CMIN, C_TAIL)
from cm_index import LPQ, QMAX, NTU, count_bucket

ULEN_MAX = 511
WNAMES = ("w0", "u0", "Wtok", "Utok", "Wh2", "Uh2", "Wh3", "Uh3", "Wtu", "Utu", "Wntr", "Untr", "Wc", "Btok", "A", "Bd", "Bc", "Bs", "R", "G",
          "Wcw")


def round_weights32(W):
    """round every weight to the nearest float32 (in place; the dict keeps float64 arrays holding float32 values).
    The model is DEFINED with these weights: evaluation, the reference decoder and the fast decoder all use them."""
    for k in W:
        W[k][...] = W[k].astype(np.float32).astype(np.float64)
    return W


@njit(cache=True)
def _fill_ctx(keys, meta, ctx):
    for i in range(keys.shape[0]):
        U = np.int64(meta[i + 1, 0]) - np.int64(meta[i, 0])
        if U > ULEN_MAX:
            U = ULEN_MAX
        pk = np.uint64(meta[i, 2])
        ctx[i, 0] = keys[i]
        ctx[i, 1] = (np.uint64(meta[i, 0]) | (np.uint64(U) << np.uint64(32)) | ((pk >> np.uint64(16)) << np.uint64(41))
                     | ((pk & np.uint64(0xFFFF)) << np.uint64(48)))


def prepare_fast(feat, W):
    """packed tables for cm_generate_fast (the reference index arrays stay in use for the exact tail arithmetic)."""
    V, N = feat.V, feat.N
    F, NC, NS, FE = dims(N)
    keys, metas, ents, drs, shifts = feat.L
    ctxs, dirs, shs = [], [], []
    for n in range(2, N + 1):
        k, mt = keys[n - 2], metas[n - 2]
        ctx = np.zeros((len(k) + 1, 2), dtype=np.uint64)
        _fill_ctx(k, mt, ctx)
        ctx[-1, 0] = np.uint64(0xFFFFFFFFFFFFFFFF)
        bits = int(max(1, min(27, int(np.ceil(np.log2(max(len(k), 2)))))))
        edges = np.arange(2 ** bits, dtype=np.uint64) << np.uint64(64 - bits)
        dr = np.empty(2 ** bits + 1, dtype=np.uint32)
        dr[:-1] = np.searchsorted(k, edges)
        dr[-1] = len(k)
        ctxs.append(ctx); dirs.append(dr); shs.append(64 - bits)
    f32 = lambda a: np.ascontiguousarray(a.astype(np.float32))
    for name in WNAMES:
        assert (W[name].astype(np.float32).astype(np.float64) == W[name]).all(), "weights must be float32-representable (round_weights32)"
    cat = lambda a, b: f32(np.concatenate([a, b], axis=-1))
    tokrow = np.zeros((V, 2), dtype=np.float32)
    tokrow[:, 0] = -feat.tab[1].astype(np.float32) * _ILPQ
    tokrow[:, 1] = W["Btok"]
    cbt = count_bucket(np.arange(4098)).astype(np.int32)
    return (tuple(ctxs), tuple(dirs), np.array(shs, dtype=np.uint64), tokrow, cbt,
            cat(W["w0"], W["u0"]), cat(W["Wtok"], W["Utok"]), cat(W["Wh2"], W["Uh2"]), cat(W["Wh3"], W["Uh3"]), cat(W["Wtu"], W["Utu"]),
            cat(W["Wntr"], W["Untr"]), f32(W["Wc"]), f32(W["A"]), f32(W["Bd"]), f32(W["Bc"]), f32(W["Bs"]), f32(W["R"]), f32(W["G"]),
            f32(W["Wcw"]))


def fast_bytes(FX):
    """bytes of the packed context tables and directories (the part of the index the fast decoder adds)."""
    return int(sum(a.nbytes for a in FX[0]) + sum(a.nbytes for a in FX[1]))


@njit(cache=True)
def _accw(dst, src, g):
    for j in range(dst.shape[0]):
        dst[j] += g * np.float64(src[j])


@njit(cache=True)
def _accg(wu, row, gw, gu, F):
    for j in range(F):
        wu[j] += gw * np.float64(row[j])
    for j in range(F, wu.shape[0]):
        wu[j] += gu * np.float64(row[j])


@njit(cache=True)
def cm_generate_fast(prompt, n_new, mode, cfg, keys, metas, ents, drs, shifts, uni, lq1, p1, T2, U2, Dk, C2, exptab, logtab,
                     sk_first, sk_keys, sk_ent, sk_dir, top, topq, fl,
                     ctxs, dirs, shs, tokrow, cbt, WU0, WUtok, WUh2, WUh3, WUtu, WUntr, Wc, A, Bd, Bc, Bs, R, G, Wcw):
    """same output as cm_infer.cm_generate (mode 0 exact greedy, 2 head only)."""
    m = cfg[C_M]; N = cfg[C_N]
    V = lq1.shape[0]
    F = N + 3 + NSKIP; FE = N + 3
    FW = F + FE + 1
    nf = 3 + (N - 1) + 1
    P = len(prompt)
    n_tok = P + n_new
    toks = np.zeros(n_tok, dtype=np.int64)
    toks[:P] = prompt
    stamp = np.zeros(V, dtype=np.int64)                       # only for the tail check (reference structure)
    ss = np.zeros(V, dtype=np.int32)                          # sid * 256 + slot of the position at which w became a candidate
    wst = np.zeros(V, dtype=np.int64)
    wcnt = np.zeros(V, dtype=np.int32); lastp = np.zeros(V, dtype=np.int32); prevocc = np.zeros(n_tok + 1, dtype=np.int32)
    wlist = np.zeros(n_tok + 1, dtype=np.int32); fst = np.zeros(V, dtype=np.int64); fc1 = np.zeros(V, dtype=np.int32)
    fc2 = np.zeros(V, dtype=np.int32); wk = np.zeros((6, 8), dtype=np.int64); ctr = np.zeros(4, dtype=np.int64)
    wpl = np.zeros(V, dtype=np.int32)
    cand = np.zeros(m, dtype=np.int64); disc = np.zeros(m, dtype=np.int64); lq = np.zeros((m + 1, N), dtype=np.int64)
    cnt = np.zeros((m, N), dtype=np.int64); src = np.zeros(m, dtype=np.int64)
    zb = np.zeros(m, dtype=np.float64)
    sx = np.zeros((m, NSKIP), dtype=np.float64); scode = np.zeros((m, NSKIP), dtype=np.int64)
    wu = np.zeros(FW, dtype=np.float64)                       # position weights: candidates [0, F), ESCAPE [F, FW)
    abase = np.zeros(N + 2, dtype=np.float64); arow = np.zeros(N + 1, dtype=np.int64)
    sck = np.zeros(N + 1, dtype=np.int64); nk = np.zeros(N + 1, dtype=np.int64)
    cidx = np.zeros(N + 1, dtype=np.int64)
    use_cache = cfg[C_CACHE] != 0
    use_skip = cfg[C_SKIP] != 0
    tail_on = cfg[C_TAIL] != 0
    candw = fl[5] != 0
    gate = fl[6] != 0
    cc1 = cfg[C_CC1]; cc2 = cfg[C_CC2]; cpol = cfg[C_CPOL]
    h2mask = np.uint64((1 << cfg[C_H2]) - 1); h3mask = np.uint64((1 << cfg[C_H3]) - 1)
    D2 = Dk[2]
    nchk = 0; ntail = 0
    touch = 0
    assert n_tok < (1 << 22)
    cache_reset(ctr)
    sid = 0
    for t in range(n_tok - 1):
        if use_cache:
            cache_push(toks, t, 0, cpol, lq1, wst, wcnt, lastp, prevocc, wlist, wpl, ctr)
        if t < P - 1:
            continue
        sid += 1
        sbase = np.int32(sid * 256)
        wid = ctr[1]
        xt = toks[t]
        # ---- cache candidates (as cm_head.cm_position)
        c0 = 0
        if use_cache:
            p = prevocc[t]
            has_prev = t - 1 >= 0
            while p >= 0:
                f = toks[p + 1]
                if fst[f] != sid:
                    fst[f] = sid; fc1[f] = 0; fc2[f] = 0
                fc1[f] += 1
                if has_prev and p - 1 >= 0 and toks[p - 1] == toks[t - 1]:
                    fc2[f] += 1
                if c0 < cc1 and (ss[f] >> 8) != sid:
                    ss[f] = sbase + c0; cand[c0] = f; disc[c0] = 0; src[c0] = 1
                    c0 += 1
                p = prevocc[p]
            lim = c0 + cc2
            if lim > m:
                lim = m
            if cc2 > 0:
                if cpol == 0:
                    for i in range(ctr[2]):
                        if c0 >= lim:
                            break
                        w = wlist[i]
                        if (ss[w] >> 8) != sid:
                            ss[w] = sbase + c0; cand[c0] = w; disc[c0] = 0; src[c0] = 2
                            c0 += 1
                elif cpol == 2:
                    thr = cfg[C_CTHR]; cmin = cfg[C_CMIN]
                    for i in range(ctr[2]):
                        if c0 >= lim:
                            break
                        w = wlist[i]
                        if wcnt[w] < cmin:
                            break
                        if lq1[w] >= thr and (ss[w] >> 8) != sid:
                            ss[w] = sbase + c0; cand[c0] = w; disc[c0] = 0; src[c0] = 2
                            c0 += 1
                else:
                    p = t
                    while p >= 0 and c0 < lim:
                        w = toks[p]
                        if (ss[w] >> 8) != sid:
                            ss[w] = sbase + c0; cand[c0] = w; disc[c0] = 0; src[c0] = 2
                            c0 += 1
                        p -= 1
        # ---- lookups: directory -> context row (key, packed value)
        h2 = np.uint64(0); h3 = np.uint64(0)
        for n in range(N, 1, -1):
            L = n - 1
            wk[0, n] = 0; wk[1, n] = 0; wk[2, n] = 0; wk[3, n] = 0
            cidx[n] = -1
            if t - L + 1 >= 0:
                q = _key(toks, t, L)
                if L == 2:
                    h2 = q
                elif L == 3:
                    h3 = q
                elif L == 1:
                    if h2 == 0:
                        h2 = q
                cx = ctxs[n - 2]
                i = np.int64(dirs[n - 2][np.int64(q >> shs[n - 2])])
                while cx[i, 0] < q:
                    i += 1
                if cx[i, 0] == q:
                    v = cx[i, 1]
                    lo = np.int64(v & np.uint64(0xFFFFFFFF))
                    wk[0, n] = lo; wk[1, n] = lo + np.int64((v >> np.uint64(32)) & np.uint64(0x1FF))
                    wk[3, n] = np.int64((v >> np.uint64(41)) & np.uint64(0x7F))
                    wk[2, n] = np.int64(v >> np.uint64(48))
                    cidx[n] = i
                    touch += ents[n - 2][lo, 0]                # start reading the list now
        if N < 3 and t - 1 >= 0:
            h2 = _key(toks, t, 2)
        if h3 == 0:
            h3 = _key(toks, t, 3) if t - 2 >= 0 else h2 + np.uint64(1)
        s1 = np.int64(h2 & h2mask); s2 = np.int64(h3 & h3mask)
        # ---- weight sets that do not depend on the scan
        gi = 0
        for j in range(FW):
            wu[j] = np.float64(WU0[j])
        tp = 0
        for k in range(N - 1):
            if wk[3, k + 2] > 0:
                tp = wk[3, k + 2]
        if not gate:
            if fl[0] != 0:
                _accw(wu, WUtok[xt], 1.0)
            if fl[1] != 0:
                _accw(wu, WUh2[s1], 1.0)
            if fl[2] != 0:
                _accw(wu, WUh3[s2], 1.0)
            if fl[3] != 0:
                for k in range(N - 1):
                    _accw(wu, WUtu[k, wk[3, k + 2]], 1.0)
        abase[N + 1] = 0.0
        abase[N] = 0.0
        for k in range(N, 1, -1):
            arow[k] = wk[3, k] * 16
            abase[k - 1] = abase[k] + np.float64(A[k - 2, arow[k]])
        # ---- scan
        for k in range(2, N + 1):
            sck[k] = 0; nk[k] = 0
        c = c0
        ntr = 1
        for n in range(N, 1, -1):
            ent = ents[n - 2]
            j = wk[0, n]; hi = wk[1, n]
            full = False
            top_n = n == N
            while j < hi:
                w = np.int64(ent[j, 0])
                sw = ss[w]
                if (sw >> 8) != sid:
                    if c >= m:
                        full = True
                        break
                    ss[w] = sbase + c; cand[c] = w; src[c] = 0
                    s = c
                    c += 1
                else:
                    s = np.int64(sw & 255)
                    if disc[s] != 0:
                        j += 1
                        continue
                disc[s] = n
                b = abase[n]
                for k in range(2, n + 1):
                    lq[s, k - 1] = ent[j, 1 + n - k]
                    if k == N:
                        ck_ = np.int64(ent[j, n]) | (np.int64(ent[j, n + 1]) << 16)
                    elif top_n:
                        ck_ = np.int64(ent[j, n + 2 + (n - 1 - k)])
                    else:
                        ck_ = np.int64(ent[j, n + (n - k)])
                    cnt[s, k - 1] = ck_
                    cb = cbt[ck_ if ck_ < 4097 else 4097]
                    b += np.float64(A[k - 2, arow[k] + cb])
                    if k == n:
                        b += np.float64(Bd[n * 16 + cb])
                    sck[k] += ck_; nk[k] += 1
                for k in range(n + 1, N + 1):
                    cnt[s, k - 1] = 0
                zb[s] = b
                j += 1
            wk[5, n] = j
            if full:
                ntr = n
                break
        # ---- unresolved cache candidates
        t2 = T2[xt]; u2 = U2[xt]
        unres = 0
        for s in range(c0):
            if disc[s] == 0:
                unres += 1
                w = cand[s]
                cn2 = np.int64(C2[xt, w]) if t2 > 0 else np.int64(0)
                for k in range(2, N + 1):
                    cnt[s, k - 1] = 0
                cnt[s, 1] = cn2
                if cn2 > 0:
                    disc[s] = 2
                    pp = (cn2 - D2 + D2 * u2 * p1[w]) / t2
                    v_ = np.int64(-np.log(pp) * LPQ + 0.5)
                    lq[s, 1] = v_ if v_ < QMAX else QMAX
                    cb2 = cbt[cn2 if cn2 < 4097 else 4097]
                    zb[s] = abase[2] + np.float64(Bd[2 * 16 + cb2]) + np.float64(A[0, arow[2] + cb2])
                    sck[2] += cn2; nk[2] += 1
                else:
                    disc[s] = 1
                    zb[s] = abase[1] + np.float64(Bd[16])
        # ---- unigram fill
        i = 0
        while c < m:
            w = np.int64(uni[i])
            i += 1
            if (ss[w] >> 8) != sid:
                ss[w] = sbase + c; cand[c] = w; src[c] = 0; disc[c] = 1
                for k in range(2, N + 1):
                    cnt[c, k - 1] = 0
                zb[c] = abase[1] + np.float64(Bd[16])
                c += 1
        # ---- the rest of the position's weights (second layer and / or the n_tr family)
        if gate:
            gi = ntr * NTU + tp
            if fl[0] != 0:
                _accg(wu, WUtok[xt], np.float64(G[gi, 0]), np.float64(G[gi, nf]), F)
            if fl[1] != 0:
                _accg(wu, WUh2[s1], np.float64(G[gi, 1]), np.float64(G[gi, nf + 1]), F)
            if fl[2] != 0:
                _accg(wu, WUh3[s2], np.float64(G[gi, 2]), np.float64(G[gi, nf + 2]), F)
            if fl[3] != 0:
                for k in range(N - 1):
                    _accg(wu, WUtu[k, wk[3, k + 2]], np.float64(G[gi, 3 + k]), np.float64(G[gi, nf + 3 + k]), F)
        if fl[4] != 0:
            _accg(wu, WUntr[ntr], np.float64(G[gi, 2 + N]), np.float64(G[gi, nf + 2 + N]), F)
        # ---- skip inputs
        if use_skip:
            for s in range(m):
                for k in range(NSKIP):
                    sx[s, k] = 0.0; scode[s, k] = 0
            for typ in range(NSKIP):
                lo = np.int64(0); hi = np.int64(0)
                if typ == 0:
                    if t - 1 >= 0:
                        a = toks[t - 1]
                        lo = sk_first[0][a]; hi = sk_first[0][a + 1]
                else:
                    if t - 2 >= 0:
                        a = toks[t - 2]
                        b_ = toks[t] if typ == 1 else toks[t - 1]
                        q32 = np.uint32(a * V + b_)
                        ks = sk_keys[typ]
                        l = np.int64(sk_dir[typ][a]); h = np.int64(sk_dir[typ][a + 1])
                        while l < h:
                            mid = (l + h) >> 1
                            if ks[mid] < q32:
                                l = mid + 1
                            else:
                                h = mid
                        if l < sk_dir[typ][a + 1] and ks[l] == q32:
                            lo = sk_first[typ][l]; hi = sk_first[typ][l + 1]
                ent = sk_ent[typ]
                for j in range(lo, hi):
                    w = np.int64(ent[j, 0])
                    sw = ss[w]
                    if (sw >> 8) == sid:
                        s = sw & 255
                        sx[s, typ] = np.float64(-np.float32(ent[j, 1]) * _ILPQ)
                        scode[s, typ] = _skip_rank_bucket(j - lo)
        # ---- scores
        best = 0
        bv = -1e300
        qn = np.float32(0.0)
        for s in range(m):
            w = cand[s]; d = disc[s]
            tr = tokrow[w]
            v = zb[s] + np.float64(tr[1]) + np.float64(R[s])
            lqv = np.int64(lq1[w])
            if candw:
                cd = d * 16 + (cbt[cnt[s, d - 1] if cnt[s, d - 1] < 4097 else 4097] if d >= 2 else 0)
                wc = Wc[cd]
                v += (wu[0] + np.float64(wc[0])) * np.float64(tr[0])
                for k in range(2, N + 1):
                    if k <= d:
                        lqv = lq[s, k - 1]
                    else:
                        lqv = lqv + wk[2, k]
                        if lqv > QMAX:
                            lqv = QMAX
                    v += (wu[k - 1] + np.float64(wc[k - 1])) * np.float64(-np.float32(lqv) * _ILPQ)
            else:
                v += wu[0] * np.float64(tr[0])
                for k in range(2, N + 1):
                    if k <= d:
                        lqv = lq[s, k - 1]
                    else:
                        lqv = lqv + wk[2, k]
                        if lqv > QMAX:
                            lqv = QMAX
                    v += wu[k - 1] * np.float64(-np.float32(lqv) * _ILPQ)
            qn += exptab[lqv >> 4]
            if use_cache:
                dc = 0
                if wst[w] == wid:
                    x0 = np.float64(logtab[wcnt[w]])
                    dc = _dbucket(t - lastp[w])
                    x1 = 0.0; x2 = 0.0
                    if fst[w] == sid:
                        x1 = np.float64(logtab[fc1[w]]); x2 = np.float64(logtab[fc2[w]])
                    cw = Wcw[w]
                    if candw:
                        v += ((wu[N] + np.float64(wc[N]) + np.float64(cw[0])) * x0 + (wu[N + 1] + np.float64(wc[N + 1]) + np.float64(cw[1])) * x1
                              + (wu[N + 2] + np.float64(wc[N + 2]) + np.float64(cw[2])) * x2)
                    else:
                        v += (wu[N] + np.float64(cw[0])) * x0 + (wu[N + 1] + np.float64(cw[1])) * x1 + (wu[N + 2] + np.float64(cw[2])) * x2
                v += np.float64(Bc[dc + 9 * src[s]])
            if use_skip:
                for k in range(NSKIP):
                    v += np.float64(Bs[k, scode[s, k]])
                    if sx[s, k] != 0.0:
                        if candw:
                            v += (wu[N + 3 + k] + np.float64(wc[N + 3 + k])) * sx[s, k]
                        else:
                            v += wu[N + 3 + k] * sx[s, k]
            if v > bv:
                bv = v; best = s
        tok = cand[best]
        if mode == 0:
            r32 = np.float32(1.0) - qn
            e = wu[F + FE] + wu[F] * np.float64(np.log(r32 if r32 > np.float32(1e-6) else np.float32(1e-6)))
            for k in range(2, N + 1):
                e += wu[F + k] * np.float64(-np.float32(wk[2, k]) * _ILPQ)
            if use_cache:
                e += wu[F + N + 1] * np.float64(logtab[t + 1]) + wu[F + N + 2] * np.float64(logtab[c0])
            if e > bv:
                # ---- a tail token could be the argmax: exact tail mass and best tail token (reference structures)
                nchk += 1
                sp1 = 0.0
                for s in range(m):
                    stamp[cand[s]] = sid
                    sp1 += p1[cand[s]]
                for k in range(2, N + 1):
                    if cidx[k] >= 0:
                        mt = metas[k - 2]
                        wk[0, k] = mt[cidx[k], 0]; wk[1, k] = mt[cidx[k] + 1, 0]; wk[4, k] = mt[cidx[k], 1]
                ttype = 1 if (tail_on and not (ntr >= 3 and unres > 0)) else 0
                Z1 = 1.0 - sp1
                Z = Z1
                if ttype == 1:
                    for k in range(2, N + 1):
                        if wk[1, k] > wk[0, k]:
                            T = np.float64(wk[4, k]); U = np.float64(wk[1, k] - wk[0, k])
                            Z = ((T - sck[k]) - Dk[k] * (U - nk[k])) / T + (Dk[k] * U / T) * Z
                elif t2 > 0:
                    Z = ((t2 - sck[2]) - D2 * (u2 - nk[2])) / t2 + (D2 * u2 / t2) * Z1
                bw, bp = tail_best(ttype, xt, ntr, N, ents, wk, uni, p1, Dk, top, topq, stamp, sid, lq[m])
                if bw >= 0 and e + np.log(bp) - np.log(Z) > bv:
                    tok = bw
                    ntail += 1
        toks[t + 1] = tok
    sck[0] = touch                                                # (keeps the early row reads alive)
    return toks, nchk, ntail
