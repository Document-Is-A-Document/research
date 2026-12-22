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
from cm_cache_guard import guard
guard(__file__, ("cm_head.py", "cm_index.py", "tiny_infer.py"))
from tiny_infer import _key
from cm_head import (cache_reset, _row_counts, _dbucket, _skip_rank_bucket, NSKIP, _ILPQ, dims,
                     C_M, C_N, C_CC1, C_CC2, C_CACHE, C_SKIP, C_H2, C_H3, C_CPOL, C_CTHR, C_CMIN, C_TAIL, C_LEAN)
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


def prepare_fast_index(feat):
    """packed context tables of an index (weights-independent; build once per index):
    per order a row [key, first | min(U, 511) << 32 | tu << 41 | q(-log backoff) << 48] per context behind a directory
    with about one context per bucket. The reference index arrays stay in use for the exact tail arithmetic."""
    keys, metas, ents, drs, shifts = feat.L
    ctxs, dirs, shs = [], [], []
    for n in range(2, feat.N + 1):
        k, mt = keys[n - 2], metas[n - 2]
        ctx = np.zeros((len(k) + 1, 2), dtype=np.uint64)
        _fill_ctx(k, mt, ctx)
        ctx[-1, 0] = np.uint64(0xFFFFFFFFFFFFFFFF)
        bits = int(max(1, min(27, int(np.ceil(np.log2(max(len(k), 2)))))))
        dr = np.empty(2 ** bits + 1, dtype=np.uint32)
        step = 1 << 22
        for a in range(0, 2 ** bits, step):
            edges = np.arange(a, min(a + step, 2 ** bits), dtype=np.uint64) << np.uint64(64 - bits)
            dr[a:a + len(edges)] = np.searchsorted(k, edges)
        dr[-1] = len(k)
        ctxs.append(ctx); dirs.append(dr); shs.append(64 - bits)
    return tuple(ctxs), tuple(dirs), np.array(shs, dtype=np.uint64)


def prepare_fast(feat, W, FI=None):
    """argument tuple of cm_generate_fast after the flags: packed index tables (FI = prepare_fast_index(feat), built
    here when not given) and float32 copies of the weights (which must be float32-representable)."""
    V, N = feat.V, feat.N
    if FI is None:
        FI = prepare_fast_index(feat)
    f32 = lambda a: np.ascontiguousarray(a.astype(np.float32))
    for name in WNAMES:
        assert (W[name].astype(np.float32).astype(np.float64) == W[name]).all(), "weights must be float32-representable (round_weights32)"
    cat = lambda a, b: f32(np.concatenate([a, b], axis=-1))
    tokrow = np.zeros((V, 2), dtype=np.float32)
    tokrow[:, 0] = -feat.tab[1].astype(np.float32) * _ILPQ
    tokrow[:, 1] = W["Btok"]
    cbt = count_bucket(np.arange(4098)).astype(np.int32)
    return FI + (tokrow, cbt,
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
def _push(toks, t, cpol, lq1, ts, prevocc, wlist, wpl, ctr):
    """cm_head.cache_push on the packed per-token rows ts[w] = (sid * 256 + slot, window id, occurrences in the
    window, last position, sid of the follower counts, follower count after x_t, after (x_t-1, x_t), -)."""
    w = toks[t]
    wid = ctr[1]
    if ts[w, 1] != wid:
        ts[w, 1] = wid; ts[w, 2] = 0; ts[w, 3] = -1
        n = ctr[2]; i = n
        if cpol != 2:
            r = lq1[w]
            while i > 0 and lq1[wlist[i - 1]] < r:
                wlist[i] = wlist[i - 1]
                i -= 1
        wlist[i] = w; wpl[w] = i
        ctr[2] = n + 1
    prevocc[t] = ts[w, 3]
    ts[w, 3] = t
    ts[w, 2] += 1
    if cpol == 2:
        i = wpl[w]; c = ts[w, 2]
        while i > 0 and ts[wlist[i - 1], 2] <= c:
            u = wlist[i - 1]
            wlist[i] = u; wpl[u] = i
            i -= 1
        wlist[i] = w; wpl[w] = i


@njit(cache=True)
def _pN_(cy, p1w, N, wk, Dk):
    p = p1w
    for k in range(2, N + 1):
        if wk[1, k] > wk[0, k]:
            c = np.float64(cy[k - 1])
            d = Dk[k]
            p = ((c - d if c > 0 else 0.0) + d * np.float64(wk[1, k] - wk[0, k]) * p) / np.float64(wk[4, k])
    return p


@njit(cache=True)
def _tail_best_ts(ttype, xt, ntr, N, ents, wk, uni, p1, Dk, top, topq, ts, sid, cy):
    """cm_head.tail_best with the candidate test done on the packed rows (same arithmetic, same result)."""
    if ttype == 0:
        for i in range(top.shape[1]):
            w = top[xt, i]
            if (ts[w, 0] >> 8) != sid:
                return np.int64(w), topq[xt, i]
        return np.int64(-1), 0.0
    bw = np.int64(-1); bp = -1.0
    for n in range(ntr, 1, -1):
        ent = ents[n - 2]
        j = wk[5, n] if n == ntr else wk[0, n]
        hi = wk[1, n]
        while j < hi:
            w = np.int64(ent[j, 0])
            if (ts[w, 0] >> 8) != sid:
                _row_counts(ent, j, n, N, cy)
                p = _pN_(cy, p1[w], N, wk, Dk)
                if p > bp or (p == bp and w < bw):
                    bp = p; bw = w
                break
            j += 1
    for i in range(uni.shape[0]):
        w = np.int64(uni[i])
        if (ts[w, 0] >> 8) != sid:
            for k in range(2, N + 1):
                cy[k - 1] = 0
            p = _pN_(cy, p1[w], N, wk, Dk)
            if p > bp or (p == bp and w < bw):
                bp = p; bw = w
            break
    return bw, bp


@njit(cache=True)
def cm_generate_fast(prompt, n_new, mode, cfg, keys, metas, ents, drs, shifts, uni, lq1, p1, T2, U2, Dk, C2, exptab, logtab,
                     sk_first, sk_keys, sk_ent, sk_dir, top, topq, fl,
                     ctxs, dirs, shs, tokrow, cbt, WU0, WUtok, WUh2, WUh3, WUtu, WUntr, Wc, A, Bd, Bc, Bs, R, G, Wcw):
    """same output as cm_infer.cm_generate (mode 0 exact greedy, 2 head only).
    mode 4 / 6: REPLAY of a given text (exact / head only): `prompt` is the whole sequence, the last n_new tokens of
    it are predicted one by one from the true history and left unchanged; the third return value is then the number
    of predictions that equal the true next token (decoding cost on real text instead of on the model's own greedy
    continuation)."""
    m = cfg[C_M]; N = cfg[C_N]
    V = lq1.shape[0]
    F = N + 3 + NSKIP; FE = N + 3
    FW = F + FE + 1
    nf = 3 + (N - 1) + 1
    replay = mode >= 4
    if replay:
        mode -= 4
        n_tok = len(prompt)
        P = n_tok - n_new
        toks = prompt.astype(np.int64)
    else:
        P = len(prompt)
        n_tok = P + n_new
        toks = np.zeros(n_tok, dtype=np.int64)
        toks[:P] = prompt
    ts = np.zeros((V, 8), dtype=np.int32)                     # packed per-token state, see _push
    prevocc = np.zeros(n_tok + 1, dtype=np.int32); wlist = np.zeros(n_tok + 1, dtype=np.int32)
    wk = np.zeros((6, 8), dtype=np.int64); ctr = np.zeros(4, dtype=np.int64)
    wpl = np.zeros(V, dtype=np.int32)
    cand = np.zeros(m, dtype=np.int64); dv = np.zeros(m, dtype=np.int64); src = np.zeros(m, dtype=np.int64)
    eidx = np.zeros(m, dtype=np.int64); cdv = np.zeros(m, dtype=np.int64); c2x = np.zeros(m, dtype=np.int64)
    lqs = np.zeros((N + 1, m), dtype=np.int32); cnt = np.zeros((N + 1, m), dtype=np.int32)
    z = np.zeros(m, dtype=np.float64); cy = np.zeros(N + 1, dtype=np.int64)
    cwin = np.zeros(m, dtype=np.int64)
    sklo = np.zeros(NSKIP, dtype=np.int64); skhi = np.zeros(NSKIP, dtype=np.int64)
    wu = np.zeros(FW, dtype=np.float64)                       # position weights: candidates [0, F), ESCAPE [F, FW)
    arow = np.zeros(N + 1, dtype=np.int64)
    sck = np.zeros(N + 1, dtype=np.int64); nk = np.zeros(N + 1, dtype=np.int64)
    cidx = np.zeros(N + 1, dtype=np.int64); cum = np.zeros(N + 2, dtype=np.int64)
    qk = np.zeros(N + 1, dtype=np.uint64); di = np.zeros(N + 1, dtype=np.int64)
    use_cache = cfg[C_CACHE] != 0
    use_skip = cfg[C_SKIP] != 0
    tail_on = cfg[C_TAIL] != 0
    lean = cfg[C_LEAN] != 0
    candw = fl[5] != 0
    gate = fl[6] != 0
    cc1 = cfg[C_CC1]; cc2 = cfg[C_CC2]; cpol = cfg[C_CPOL]
    h2mask = np.uint64((1 << cfg[C_H2]) - 1); h3mask = np.uint64((1 << cfg[C_H3]) - 1)
    D2 = Dk[2]
    bc0 = np.float64(Bc[0]) if use_cache else 0.0
    if use_skip:                                              # constant part of every candidate's score
        for k in range(NSKIP):
            bc0 += np.float64(Bs[k, 0])
    bc_cache0 = np.float64(Bc[0]) if use_cache else 0.0
    nchk = 0; ntail = 0; ncorrect = 0
    touch = 0
    assert n_tok < (1 << 22)
    cache_reset(ctr)
    sid = 0
    for t in range(n_tok - 1):
        if use_cache:
            _push(toks, t, cpol, lq1, ts, prevocc, wlist, wpl, ctr)
        if t < P - 1:
            continue
        sid += 1
        sbase = np.int32(sid * 256)
        wid = np.int32(ctr[1])
        xt = toks[t]
        # ---- lookups, three passes so that the misses of the orders overlap: keys and directory, context rows, lists
        h2 = np.uint64(0); h3 = np.uint64(0)
        for n in range(N, 1, -1):
            L = n - 1
            wk[0, n] = 0; wk[1, n] = 0; wk[2, n] = 0; wk[3, n] = 0
            cidx[n] = -1; di[n] = -1
            if t - L + 1 >= 0:
                q = _key(toks, t, L)
                if L == 2:
                    h2 = q
                elif L == 3:
                    h3 = q
                elif L == 1:
                    if h2 == 0:
                        h2 = q
                qk[n] = q
                di[n] = np.int64(dirs[n - 2][np.int64(q >> shs[n - 2])])
        if N < 3 and t - 1 >= 0:
            h2 = _key(toks, t, 2)
        if h3 == 0:
            h3 = _key(toks, t, 3) if t - 2 >= 0 else h2 + np.uint64(1)
        s1 = np.int64(h2 & h2mask); s2 = np.int64(h3 & h3mask)
        if fl[1] != 0:
            touch += np.int64(WUh2[s1, 0] > 0)                 # start the read of the hashed weight row
        for n in range(N, 1, -1):
            i = di[n]
            if i >= 0:
                cx = ctxs[n - 2]
                q = qk[n]
                while cx[i, 0] < q:
                    i += 1
                if cx[i, 0] == q:
                    v = cx[i, 1]
                    lo = np.int64(v & np.uint64(0xFFFFFFFF))
                    wk[0, n] = lo; wk[1, n] = lo + np.int64((v >> np.uint64(32)) & np.uint64(0x1FF))
                    wk[3, n] = np.int64((v >> np.uint64(41)) & np.uint64(0x7F))
                    wk[2, n] = np.int64(v >> np.uint64(48))
                    cidx[n] = i
        for n in range(N, 1, -1):
            if cidx[n] >= 0:
                touch += ents[n - 2][wk[0, n], 0]              # start reading the lists
        cum[1] = 0
        for k in range(2, N + 1):
            cum[k] = cum[k - 1] + wk[2, k]
        if use_skip:                                           # skip-context lists: found now, read after the scores
            for typ in range(NSKIP):
                sklo[typ] = 0; skhi[typ] = 0
                if typ == 0:
                    if t - 1 >= 0:
                        a = toks[t - 1]
                        sklo[0] = sk_first[0][a]; skhi[0] = sk_first[0][a + 1]
                elif t - 2 >= 0:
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
                        sklo[typ] = sk_first[typ][l]; skhi[typ] = sk_first[typ][l + 1]
                if skhi[typ] > sklo[typ]:
                    touch += sk_ent[typ][sklo[typ], 0]
        # ---- cache candidates (as cm_head.cm_position)
        c0 = 0
        nwin = 0
        if use_cache:
            p = prevocc[t]
            has_prev = t - 1 >= 0
            while p >= 0:
                f = toks[p + 1]
                if ts[f, 4] != sid:
                    ts[f, 4] = sid; ts[f, 5] = 0; ts[f, 6] = 0
                ts[f, 5] += 1
                if has_prev and p - 1 >= 0 and toks[p - 1] == toks[t - 1]:
                    ts[f, 6] += 1
                if c0 < cc1 and (ts[f, 0] >> 8) != sid:
                    ts[f, 0] = sbase + c0; cand[c0] = f; dv[c0] = 0; src[c0] = 1
                    c0 += 1
                    touch += C2[xt, f]                         # its level-2 count may be needed after the scan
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
                        if (ts[w, 0] >> 8) != sid:
                            ts[w, 0] = sbase + c0; cand[c0] = w; dv[c0] = 0; src[c0] = 2
                            c0 += 1
                elif cpol == 2:
                    thr = cfg[C_CTHR]; cmin = cfg[C_CMIN]
                    for i in range(ctr[2]):
                        if c0 >= lim:
                            break
                        w = wlist[i]
                        if ts[w, 2] < cmin:
                            break
                        if lq1[w] >= thr and (ts[w, 0] >> 8) != sid:
                            ts[w, 0] = sbase + c0; cand[c0] = w; dv[c0] = 0; src[c0] = 2
                            c0 += 1
                else:
                    p = t
                    while p >= 0 and c0 < lim:
                        w = toks[p]
                        if (ts[w, 0] >> 8) != sid:
                            ts[w, 0] = sbase + c0; cand[c0] = w; dv[c0] = 0; src[c0] = 2
                            c0 += 1
                        p -= 1
            for s in range(c0):                                # every cache candidate is in the window
                cwin[nwin] = s
                nwin += 1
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
        for k in range(2, N + 1):
            arow[k] = wk[3, k] * 16
        # ---- scan: per candidate only the stored integers are copied; everything else is done per level afterwards
        c = c0
        ntr = 1
        for n in range(N, 1, -1):
            ent = ents[n - 2]
            j = wk[0, n]; hi = wk[1, n]
            full = False
            top_n = n == N
            off = n + 2 if top_n else n + 1
            dN = cum[N] - cum[n]
            while j < hi:
                w = np.int64(ent[j, 0])
                sw = ts[w, 0]
                if (sw >> 8) != sid:
                    if c >= m:
                        full = True
                        break
                    ts[w, 0] = sbase + c; cand[c] = w; src[c] = 0
                    s = c
                    c += 1
                    if use_cache and ts[w, 1] == wid:
                        cwin[nwin] = s
                        nwin += 1
                else:
                    s = np.int64(sw & 255)
                    if dv[s] != 0:
                        j += 1
                        continue
                dv[s] = n; eidx[s] = j
                lqn = np.int64(ent[j, 1])
                if top_n:
                    cown = np.int64(ent[j, n]) | (np.int64(ent[j, n + 1]) << 16)
                    if cown > 4097:
                        cown = 4097
                else:
                    cown = np.int64(ent[j, n])
                    if cown > 4097:
                        cown = 4097
                cdv[s] = n * 16 + cbt[cown]
                if lean:
                    v_ = lqn + dN
                    lqs[N, s] = v_ if v_ < QMAX else QMAX
                else:
                    cnt[n, s] = cown
                    for i in range(n - 1):
                        lqs[n - i, s] = ent[j, 1 + i]
                    for i in range(1, n - 1):
                        ck_ = np.int64(ent[j, off + i - 1])
                        cnt[n - i, s] = ck_ if ck_ < 4097 else 4097
                    for k in range(n + 1, N + 1):
                        v_ = lqn + cum[k] - cum[n]
                        lqs[k, s] = v_ if v_ < QMAX else QMAX
                        cnt[k, s] = 0
                j += 1
            wk[5, n] = j
            if full:
                ntr = n
                break
        # ---- unresolved cache candidates (exact level-2 statistics from the dense table), then the unigram fill
        t2 = T2[xt]; u2 = U2[xt]
        unres = 0
        for s in range(c0):
            if dv[s] == 0:
                unres += 1
                w = cand[s]
                eidx[s] = -1
                cn2 = np.int64(C2[xt, w]) if t2 > 0 else np.int64(0)
                c2x[s] = cn2
                if cn2 > 0:
                    dv[s] = 2
                    pp = (cn2 - D2 + D2 * u2 * p1[w]) / t2
                    lqn = np.int64(-np.log(pp) * LPQ + 0.5)
                    if lqn > QMAX:
                        lqn = QMAX
                    cb2 = cbt[cn2 if cn2 < 4097 else 4097]
                    cdv[s] = 2 * 16 + cb2
                    kd = 2
                else:
                    dv[s] = 1
                    lqn = np.int64(lq1[w])
                    cdv[s] = 16
                    kd = 1
                if lean:
                    v_ = lqn + cum[N] - cum[kd]
                    lqs[N, s] = v_ if v_ < QMAX else QMAX
                else:
                    for k in range(2, N + 1):
                        if k <= kd:
                            lqs[k, s] = lqn
                            cnt[k, s] = cn2 if cn2 < 4097 else 4097
                        else:
                            v_ = lqn + cum[k] - cum[kd]
                            lqs[k, s] = v_ if v_ < QMAX else QMAX
                            cnt[k, s] = 0
        i = 0
        while c < m:
            w = np.int64(uni[i])
            i += 1
            if (ts[w, 0] >> 8) != sid:
                ts[w, 0] = sbase + c; cand[c] = w; src[c] = 0; dv[c] = 1; eidx[c] = -1; c2x[c] = 0
                cdv[c] = 16
                lqn = np.int64(lq1[w])
                if lean:
                    v_ = lqn + cum[N]
                    lqs[N, c] = v_ if v_ < QMAX else QMAX
                else:
                    for k in range(2, N + 1):
                        v_ = lqn + cum[k]
                        lqs[k, c] = v_ if v_ < QMAX else QMAX
                        cnt[k, c] = 0
                if use_cache and ts[w, 1] == wid:
                    cwin[nwin] = c
                    nwin += 1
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
        # ---- scores, one level at a time over all candidates
        qn = np.float32(0.0)
        if lean:
            wN = wu[N - 1]
            if candw:
                for s in range(m):
                    q_ = lqs[N, s]
                    z[s] = (np.float64(R[s]) + bc0 + np.float64(tokrow[cand[s], 1]) + np.float64(Bd[cdv[s]])
                            + (wN + np.float64(Wc[cdv[s], N - 1])) * np.float64(-np.float32(q_) * _ILPQ))
                    qn += exptab[q_ >> 4]
            else:
                for s in range(m):
                    q_ = lqs[N, s]
                    z[s] = (np.float64(R[s]) + bc0 + np.float64(tokrow[cand[s], 1]) + np.float64(Bd[cdv[s]])
                            + wN * np.float64(-np.float32(q_) * _ILPQ))
                    qn += exptab[q_ >> 4]
        else:
            w1 = wu[0]
            if candw:
                for s in range(m):
                    tr = tokrow[cand[s]]
                    z[s] = np.float64(R[s]) + bc0 + np.float64(tr[1]) + np.float64(Bd[cdv[s]]) + (w1 + np.float64(Wc[cdv[s], 0])) * np.float64(tr[0])
                for k in range(2, N + 1):
                    base = arow[k]
                    Ak = A[k - 2]
                    wk_ = wu[k - 1]
                    for s in range(m):
                        z[s] += np.float64(Ak[base + cbt[cnt[k, s]]]) + (wk_ + np.float64(Wc[cdv[s], k - 1])) * np.float64(-np.float32(lqs[k, s]) * _ILPQ)
            else:
                for s in range(m):
                    tr = tokrow[cand[s]]
                    z[s] = np.float64(R[s]) + bc0 + np.float64(tr[1]) + np.float64(Bd[cdv[s]]) + w1 * np.float64(tr[0])
                for k in range(2, N + 1):
                    base = arow[k]
                    Ak = A[k - 2]
                    wk_ = wu[k - 1]
                    for s in range(m):
                        z[s] += np.float64(Ak[base + cbt[cnt[k, s]]]) + wk_ * np.float64(-np.float32(lqs[k, s]) * _ILPQ)
            for s in range(m):
                qn += exptab[lqs[N, s] >> 4]
        # ---- cache inputs of the candidates that are in the window
        if use_cache:
            for i in range(nwin):
                s = cwin[i]
                w = cand[s]
                x0 = np.float64(logtab[ts[w, 2]])
                dc = _dbucket(t - ts[w, 3])
                x1 = 0.0; x2 = 0.0
                if ts[w, 4] == sid:
                    x1 = np.float64(logtab[ts[w, 5]]); x2 = np.float64(logtab[ts[w, 6]])
                cw = Wcw[w]
                a0 = wu[N] + np.float64(cw[0]); a1 = wu[N + 1] + np.float64(cw[1]); a2 = wu[N + 2] + np.float64(cw[2])
                if candw:
                    wc = Wc[cdv[s]]
                    a0 += np.float64(wc[N]); a1 += np.float64(wc[N + 1]); a2 += np.float64(wc[N + 2])
                z[s] += a0 * x0 + a1 * x1 + a2 * x2 + np.float64(Bc[dc + 9 * src[s]]) - bc_cache0
        # ---- skip inputs: only the candidates met in the three lists get a term (the bias of "not in the list"
        #      is part of the constant added to every candidate above)
        if use_skip:
            for typ in range(NSKIP):
                ent = sk_ent[typ]
                lo = sklo[typ]
                wsk = wu[N + 3 + typ]
                bs_typ0 = np.float64(Bs[typ, 0])
                for j in range(lo, skhi[typ]):
                    w = np.int64(ent[j, 0])
                    sw = ts[w, 0]
                    if (sw >> 8) == sid:
                        s = np.int64(sw & 255)
                        x = np.float64(-np.float32(ent[j, 1]) * _ILPQ)
                        ws = wsk + np.float64(Wc[cdv[s], N + 3 + typ]) if candw else wsk
                        z[s] += ws * x + np.float64(Bs[typ, _skip_rank_bucket(j - lo)]) - bs_typ0
        best = 0
        bv = z[0]
        for s in range(1, m):
            if z[s] > bv:
                bv = z[s]; best = s
        tok = cand[best]
        if mode == 0:
            r32 = np.float32(1.0) - qn
            e = wu[F + FE] + wu[F] * np.float64(np.log(r32 if r32 > np.float32(1e-6) else np.float32(1e-6)))
            for k in range(2, N + 1):
                e += wu[F + k] * np.float64(-np.float32(wk[2, k]) * _ILPQ)
            if use_cache:
                e += wu[F + N + 1] * np.float64(logtab[t + 1]) + wu[F + N + 2] * np.float64(logtab[c0])
            if e > bv:
                nchk += 1
                # ---- a tail token could be the argmax. Cheap proof that it is not (see the notes): every tail token
                #      has p_N <= max_k (prod_{j>k} backoff_j) * (largest p_k of the level-k list), and the tail mass
                #      is >= 1 - 1.0051 * qn; both from the stored (rounded) values with the rounding allowance.
                ttype = 1 if (tail_on and not (ntr >= 3 and unres > 0)) else 0
                need = True
                if ttype == 1:
                    ubq = np.int64(lq1[uni[0]]) + cum[N]
                    for k in range(2, ntr + 1):
                        if cidx[k] >= 0:
                            v_ = np.int64(ents[k - 2][wk[0, k], 1]) + cum[N] - cum[k]
                            if v_ < ubq:
                                ubq = v_
                    zlb = 1.0 - 1.0051 * np.float64(qn)
                    if zlb > 1e-3 and e - (np.float64(ubq) - 0.5 * N) / LPQ - np.log(zlb) <= bv - 1e-9:
                        need = False
                elif not lean:
                    # level-2 tail: every tail token has q2 <= the largest q2 of the context (exact, top list), and
                    # the level-2 mass of the candidates is <= 1.0051 * the sum of their quantised level-2 values
                    q2n = np.float32(0.0)
                    for s in range(m):
                        q2n += exptab[lqs[2, s] >> 4]
                    zlb = 1.0 - 1.0051 * np.float64(q2n)
                    if zlb > 1e-3 and e + np.log(topq[xt, 0]) - np.log(zlb) <= bv - 1e-9:
                        need = False
                if need:
                    # ---- exact tail mass and best tail token (reference arithmetic; exact counts re-read from the rows)
                    sp1 = 0.0
                    for k in range(2, N + 1):
                        sck[k] = 0; nk[k] = 0
                    for s in range(m):
                        sp1 += p1[cand[s]]
                        if eidx[s] >= 0:
                            n = dv[s]
                            _row_counts(ents[n - 2], eidx[s], n, N, cy)
                            for k in range(2, n + 1):
                                sck[k] += cy[k - 1]; nk[k] += 1
                        elif c2x[s] > 0:
                            sck[2] += c2x[s]; nk[2] += 1
                    for k in range(2, N + 1):
                        if cidx[k] >= 0:
                            mt = metas[k - 2]
                            wk[0, k] = mt[cidx[k], 0]; wk[1, k] = mt[cidx[k] + 1, 0]; wk[4, k] = mt[cidx[k], 1]
                    Z1 = 1.0 - sp1
                    Z = Z1
                    if ttype == 1:
                        for k in range(2, N + 1):
                            if wk[1, k] > wk[0, k]:
                                T = np.float64(wk[4, k]); U = np.float64(wk[1, k] - wk[0, k])
                                Z = ((T - sck[k]) - Dk[k] * (U - nk[k])) / T + (Dk[k] * U / T) * Z
                    elif t2 > 0:
                        Z = ((t2 - sck[2]) - D2 * (u2 - nk[2])) / t2 + (D2 * u2 / t2) * Z1
                    bw, bp = _tail_best_ts(ttype, xt, ntr, N, ents, wk, uni, p1, Dk, top, topq, ts, sid, cy)
                    if bw >= 0 and e + np.log(bp) - np.log(Z) > bv:
                        tok = bw
                        ntail += 1
        if replay:
            if tok == toks[t + 1]:
                ncorrect += 1
        else:
            toks[t + 1] = tok
    sck[0] = touch                                                # (keeps the early row reads alive)
    if replay:
        return toks, nchk, ncorrect
    return toks, nchk, ntail
