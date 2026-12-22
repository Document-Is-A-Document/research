"""Faster single-stream decoder for the context-mixing head: same model and same tokens as cm_infer.cm_generate
(checked token for token in tests/test_cm.py and at every timing run), about half the work per token.

Differences from cm_infer.py (none changes a value other than by float64 summation order):
  * one pass: the candidate scan accumulates each candidate's bias-table sum directly, instead of writing the input
    matrix X and the code matrix and reading them back;
  * the weight sets of the position that do not depend on the scan (token, hashed contexts, per-order context state)
    are fetched before the scan, so their cache misses overlap with the list reads; the first rows of all lists are
    touched right after the lookups for the same reason;
  * per-token constants (log p1, p1, token bias) sit in one row of one table; count buckets come from a table;
  * nothing is computed for inputs that are switched off (cache, skip).

  FX = prepare_fast(feat, W)       # W: weight dict (cm_train) -> extra tables
  toks, n_checks, n_tail = cm_generate_fast(prompt, n_new, mode, *feat.args(), feat.top, feat.topq, *cmt.to_decoder(W, fl), *FX)
"""
import numpy as np
from numba import njit
from tiny_infer import _key
from cm_head import (cache_push, cache_reset, tail_best, _row_counts, _find, _dbucket, _skip_rank_bucket, NSKIP, LOGTAB, _ILPQ,
                     C_M, C_N, C_CC1, C_CC2, C_CACHE, C_SKIP, C_H2, C_H3, C_CPOL, C_CTHR, C_CMIN, C_TAIL)
from cm_index import LPQ, QMAX, NTU, count_bucket


def prepare_fast(feat, W):
    """(tokrow float64 [V, 4] = (log p1 as the float32 input value, p1, token bias, 0); cbt uint8 [4098] count buckets)."""
    V = feat.V
    lq1 = feat.tab[1]
    tokrow = np.zeros((V, 4), dtype=np.float64)
    tokrow[:, 0] = (-lq1.astype(np.float32) * _ILPQ).astype(np.float64)
    tokrow[:, 1] = feat.tab[2]
    tokrow[:, 2] = W["Btok"]
    cbt = count_bucket(np.arange(4098)).astype(np.int64)
    return tokrow, cbt


@njit(cache=True)
def _acc2(dst, src, g):
    for j in range(dst.shape[0]):
        dst[j] += g * src[j]


@njit(cache=True)
def cm_generate_fast(prompt, n_new, mode, cfg, keys, metas, ents, drs, shifts, uni, lq1, p1, T2, U2, Dk, C2, logtab,
                     sk_first, sk_keys, sk_ent, sk_dir, top, topq,
                     fl, w0, u0, Wtok, Utok, Wh2, Uh2, Wh3, Uh3, Wtu, Utu, Wntr, Untr, Wc, Btok, A, Bd, Bc, Bs, R, G, Wcw,
                     tokrow, cbt):
    """same output as cm_infer.cm_generate (mode 0 exact greedy, 2 head only)."""
    m = cfg[C_M]; N = cfg[C_N]
    V = lq1.shape[0]
    F = N + 3 + NSKIP; FE = N + 3
    nf = 3 + (N - 1) + 1
    P = len(prompt)
    n_tok = P + n_new
    toks = np.zeros(n_tok, dtype=np.int64)
    toks[:P] = prompt
    stamp = np.zeros(V, dtype=np.int64); slot_of = np.zeros(V, dtype=np.int32); wst = np.zeros(V, dtype=np.int64)
    wcnt = np.zeros(V, dtype=np.int32); lastp = np.zeros(V, dtype=np.int32); prevocc = np.zeros(n_tok + 1, dtype=np.int32)
    wlist = np.zeros(n_tok + 1, dtype=np.int32); fst = np.zeros(V, dtype=np.int64); fc1 = np.zeros(V, dtype=np.int32)
    fc2 = np.zeros(V, dtype=np.int32); wk = np.zeros((6, 8), dtype=np.int64); ctr = np.zeros(4, dtype=np.int64)
    wpl = np.zeros(V, dtype=np.int32)
    cand = np.zeros(m, dtype=np.int64); disc = np.zeros(m, dtype=np.int64); lq = np.zeros((m + 1, N), dtype=np.int64)
    cnt = np.zeros((m, N), dtype=np.int64); src = np.zeros(m, dtype=np.int64)
    zb = np.zeros(m, dtype=np.float64); z = np.zeros(m, dtype=np.float64)
    sx = np.zeros((m, NSKIP), dtype=np.float64); scode = np.zeros((m, NSKIP), dtype=np.int64)
    wpos = np.zeros(F, dtype=np.float64); upos = np.zeros(FE + 1, dtype=np.float64)
    abase = np.zeros(N + 2, dtype=np.float64); arow = np.zeros(N + 1, dtype=np.int64)
    sck = np.zeros(N + 1, dtype=np.int64); nk = np.zeros(N + 1, dtype=np.int64)
    escf = np.zeros(FE, dtype=np.float64)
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
    cache_reset(ctr)
    for t in range(n_tok - 1):
        if use_cache:
            cache_push(toks, t, 0, cpol, lq1, wst, wcnt, lastp, prevocc, wlist, wpl, ctr)
        if t < P - 1:
            continue
        ctr[0] += 1
        sid = ctr[0]; wid = ctr[1]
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
                if c0 < cc1 and stamp[f] != sid:
                    stamp[f] = sid; slot_of[f] = c0; cand[c0] = f; disc[c0] = 0; src[c0] = 1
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
                        if stamp[w] != sid:
                            stamp[w] = sid; slot_of[w] = c0; cand[c0] = w; disc[c0] = 0; src[c0] = 2
                            c0 += 1
                elif cpol == 2:
                    thr = cfg[C_CTHR]; cmin = cfg[C_CMIN]
                    for i in range(ctr[2]):
                        if c0 >= lim:
                            break
                        w = wlist[i]
                        if wcnt[w] < cmin:
                            break
                        if lq1[w] >= thr and stamp[w] != sid:
                            stamp[w] = sid; slot_of[w] = c0; cand[c0] = w; disc[c0] = 0; src[c0] = 2
                            c0 += 1
                else:
                    p = t
                    while p >= 0 and c0 < lim:
                        w = toks[p]
                        if stamp[w] != sid:
                            stamp[w] = sid; slot_of[w] = c0; cand[c0] = w; disc[c0] = 0; src[c0] = 2
                            c0 += 1
                        p -= 1
        # ---- lookups
        h2 = np.uint64(0); h3 = np.uint64(0)
        for n in range(N, 1, -1):
            L = n - 1
            wk[0, n] = 0; wk[1, n] = 0; wk[2, n] = 0; wk[3, n] = 0; wk[4, n] = 0; wk[5, n] = 0
            if t - L + 1 >= 0:
                q = _key(toks, t, L)
                if L == 2:
                    h2 = q
                elif L == 3:
                    h3 = q
                elif L == 1:
                    if h2 == 0:
                        h2 = q
                i = _find(keys[n - 2], drs[n - 2], shifts[n - 2], q)
                if i >= 0:
                    mt = metas[n - 2]
                    wk[0, n] = mt[i, 0]; wk[1, n] = mt[i + 1, 0]; wk[4, n] = mt[i, 1]
                    pk = np.int64(mt[i, 2])
                    wk[2, n] = pk & 0xFFFF; wk[3, n] = pk >> 16
                    touch += ents[n - 2][mt[i, 0], 0]            # start the read of the list's first row now
        if N < 3 and t - 1 >= 0:
            h2 = _key(toks, t, 2)
        if h3 == 0:
            h3 = _key(toks, t, 3) if t - 2 >= 0 else h2 + np.uint64(1)
        s1 = np.int64(h2 & h2mask); s2 = np.int64(h3 & h3mask)
        # ---- weight sets that do not depend on the scan
        gi = 0
        for j in range(F):
            wpos[j] = w0[j]
        for j in range(FE + 1):
            upos[j] = u0[j]
        tp = 0
        for k in range(N - 1):
            if wk[3, k + 2] > 0:
                tp = wk[3, k + 2]
        if fl[0] != 0 and not gate:
            _acc2(wpos, Wtok[xt], 1.0); _acc2(upos, Utok[xt], 1.0)
        if fl[1] != 0 and not gate:
            _acc2(wpos, Wh2[s1], 1.0); _acc2(upos, Uh2[s1], 1.0)
        if fl[2] != 0 and not gate:
            _acc2(wpos, Wh3[s2], 1.0); _acc2(upos, Uh3[s2], 1.0)
        if fl[3] != 0 and not gate:
            for k in range(N - 1):
                _acc2(wpos, Wtu[k, wk[3, k + 2]], 1.0); _acc2(upos, Utu[k, wk[3, k + 2]], 1.0)
        # per-order bias rows and the bias of "absent at every level above n"
        abase[N + 1] = 0.0
        abase[N] = 0.0
        for k in range(N, 1, -1):
            arow[k] = wk[3, k] * 16
            abase[k - 1] = abase[k] + A[k - 2, arow[k]]          # sum over levels >= k of A[level][tu * 16 + 0]
        # ---- scan
        for k in range(2, N + 1):
            sck[k] = 0; nk[k] = 0
        c = c0
        ntr = 1
        for n in range(N, 1, -1):
            ent = ents[n - 2]
            j = wk[0, n]; hi = wk[1, n]
            full = False
            while j < hi:
                w = np.int64(ent[j, 0])
                if stamp[w] != sid:
                    if c >= m:
                        full = True
                        break
                    stamp[w] = sid; slot_of[w] = c; cand[c] = w; src[c] = 0
                    s = c
                    c += 1
                elif disc[slot_of[w]] == 0:
                    s = np.int64(slot_of[w])
                else:
                    j += 1
                    continue
                disc[s] = n
                _row_counts(ent, j, n, N, cnt[s])
                b = abase[n] + Bd[n * 16 + cbt[cnt[s, n - 1] if cnt[s, n - 1] < 4097 else 4097]]
                for k in range(2, n + 1):
                    lq[s, k - 1] = ent[j, 1 + n - k]
                    ck_ = cnt[s, k - 1]
                    b += A[k - 2, arow[k] + cbt[ck_ if ck_ < 4097 else 4097]]
                    sck[k] += ck_; nk[k] += 1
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
                    v = np.int64(-np.log(pp) * LPQ + 0.5)
                    lq[s, 1] = v if v < QMAX else QMAX
                    cb2 = cbt[cn2 if cn2 < 4097 else 4097]
                    zb[s] = abase[2] + Bd[2 * 16 + cb2] + A[0, arow[2] + cb2]
                    sck[2] += cn2; nk[2] += 1
                else:
                    disc[s] = 1
                    zb[s] = abase[1] + Bd[16]
        # ---- unigram fill
        i = 0
        while c < m:
            w = np.int64(uni[i])
            i += 1
            if stamp[w] != sid:
                stamp[w] = sid; slot_of[w] = c; cand[c] = w; src[c] = 0; disc[c] = 1
                for k in range(2, N + 1):
                    cnt[c, k - 1] = 0
                zb[c] = abase[1] + Bd[16]
                c += 1
        # ---- the rest of the position's weights (second layer and / or the n_tr family)
        if gate:
            gi = ntr * NTU + tp
            if fl[0] != 0:
                _acc2(wpos, Wtok[xt], G[gi, 0]); _acc2(upos, Utok[xt], G[gi, nf])
            if fl[1] != 0:
                _acc2(wpos, Wh2[s1], G[gi, 1]); _acc2(upos, Uh2[s1], G[gi, nf + 1])
            if fl[2] != 0:
                _acc2(wpos, Wh3[s2], G[gi, 2]); _acc2(upos, Uh3[s2], G[gi, nf + 2])
            if fl[3] != 0:
                for k in range(N - 1):
                    _acc2(wpos, Wtu[k, wk[3, k + 2]], G[gi, 3 + k]); _acc2(upos, Utu[k, wk[3, k + 2]], G[gi, nf + 3 + k])
        if fl[4] != 0:
            _acc2(wpos, Wntr[ntr], G[gi, 2 + N]); _acc2(upos, Untr[ntr], G[gi, nf + 2 + N])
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
                    w = ent[j, 0]
                    if stamp[w] == sid:
                        s = slot_of[w]
                        sx[s, typ] = np.float64(-np.float32(ent[j, 1]) * _ILPQ)
                        scode[s, typ] = _skip_rank_bucket(j - lo)
        # ---- scores
        best = 0
        bv = -1e300
        sp1 = 0.0
        for s in range(m):
            w = cand[s]; d = disc[s]
            tr = tokrow[w]
            sp1 += tr[1]
            cd = d * 16 + (cbt[cnt[s, d - 1] if cnt[s, d - 1] < 4097 else 4097] if d >= 2 else 0)
            v = zb[s] + tr[2] + R[s]
            # level inputs: stored below and at the discovery level, backed off above it
            lqv = np.int64(lq1[w])
            if candw:
                wc = Wc[cd]
                v += (wpos[0] + wc[0]) * tr[0]
                for k in range(2, N + 1):
                    if k <= d:
                        lqv = lq[s, k - 1]
                    else:
                        lqv = lqv + wk[2, k]
                        if lqv > QMAX:
                            lqv = QMAX
                    v += (wpos[k - 1] + wc[k - 1]) * np.float64(-np.float32(lqv) * _ILPQ)
            else:
                v += wpos[0] * tr[0]
                for k in range(2, N + 1):
                    if k <= d:
                        lqv = lq[s, k - 1]
                    else:
                        lqv = lqv + wk[2, k]
                        if lqv > QMAX:
                            lqv = QMAX
                    v += wpos[k - 1] * np.float64(-np.float32(lqv) * _ILPQ)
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
                        v += (wpos[N] + wc[N] + cw[0]) * x0 + (wpos[N + 1] + wc[N + 1] + cw[1]) * x1 + (wpos[N + 2] + wc[N + 2] + cw[2]) * x2
                    else:
                        v += (wpos[N] + cw[0]) * x0 + (wpos[N + 1] + cw[1]) * x1 + (wpos[N + 2] + cw[2]) * x2
                v += Bc[dc + 9 * src[s]]
            if use_skip:
                for k in range(NSKIP):
                    v += Bs[k, scode[s, k]]
                    if sx[s, k] != 0.0:
                        if candw:
                            v += (wpos[N + 3 + k] + wc[N + 3 + k]) * sx[s, k]
                        else:
                            v += wpos[N + 3 + k] * sx[s, k]
            z[s] = v
            if v > bv:
                bv = v; best = s
        tok = cand[best]
        if mode == 0:
            # ---- tail mass and the ESCAPE unit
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
            e = upos[FE] + upos[0] * np.float64(np.float32(np.log(Z))) + upos[1] * np.float64(np.float32(np.log(Z1)))
            for k in range(2, N + 1):
                e += upos[k] * np.float64(-np.float32(wk[2, k]) * _ILPQ)
            if use_cache:
                e += upos[N + 1] * np.float64(logtab[t + 1]) + upos[N + 2] * np.float64(logtab[c0])
            if e > bv:
                nchk += 1
                bw, bp = tail_best(ttype, xt, ntr, N, ents, wk, uni, p1, Dk, top, topq, stamp, sid, lq[m])
                if bw >= 0 and e + np.log(bp) - np.log(Z) > bv:
                    tok = bw
                    ntail += 1
        toks[t + 1] = tok
    sck[0] = touch                                                # (keeps the early row reads alive)
    return toks, nchk, ntail
