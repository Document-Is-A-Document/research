"""Fast exact greedy decoder for the bitwise context-mixing model of cm_bit.py (worker n7, form B).

Same model, same mixer inputs (computed by the same arithmetic in the same order as cm_bit.node_feat), same tokens as
cm_bit.bit_generate; what differs is bookkeeping:
  * the weight rows that depend on the position only (const, current token, context states) are summed once per
    position and depth class instead of at every node;
  * an open node carries, per order, its part of the successor list AND the cumulative counts at its two ends, and
    the highest order that still has a successor inside it (successor sets are nested: orders above it are skipped);
  * the search follows the better child directly while it stays ahead of the heap (no pop / push pair per node);
  * work arrays live in a workspace that is reused between calls (no allocation per sequence);
  * successor lists with more than L0 entries get a small table (prepare_fast): for each of the 2^D0 - 1 tree nodes of
    depth < D0 the position of the node's split point in the list and the cumulative count there (the result of the
    binary search and of the read of the cumulative-count array, precomputed), in heap order, so that the nodes near
    the root, where the list parts are long and every probe is a cache miss, cost a few reads of one small table.
The logit of a node is the same sum of products in a different order, so it can differ from cm_bit.node_logit in the
last bits; tests and every timing run check that the generated tokens are identical.

  fx = prepare_fast(model);  ws = workspace(model);  toks, st = generate_fast(model, fx, ws, prompt, n_new, mode)
mode 0: exact greedy (best-first search); mode 1: descent (approximate: the more probable branch at every node);
mode 4 / 5: replay (prompt = a real sequence; its last n_new tokens are each predicted from the true history, by the
exact search / by descent). st[0] = nodes evaluated, st[1] = tokens predicted, st[2] = heap pops, st[3] = replay hits.
"""
import math
import numpy as np
from numba import njit
from cm_cache_guard import guard
guard(__file__, ("tiny_infer.py", "cm_index.py", "cm_head.py", "cm_bit.py"))
from cm_index import NTU  # noqa: E402
from cm_head import _cbucket  # noqa: E402
from cm_bit import NST, NDC, K_N, K_V, K_B, K_CACHE, K_DN, K_CD, bit_ctx, ctx_classes, win_add, followers, _lsig  # noqa: E402

# layout of an open node (int64 row): heap id, depth, highest order with a successor inside, then per order n = 2..5
# [first entry, end, cumulative count at first, at end], then the follower-list parts
E_H, E_D, E_TOP, E_LV, E_F = 0, 1, 2, 3, 19
E_W = 23
_CBT = np.array([_cbucket(i) for i in range(4098)], dtype=np.int64)      # count bucket by table (4097 and more: 15)


@njit(cache=True)
def _cb(c):
    return _CBT[c] if c < 4097 else 15


@njit(cache=True)
def _eval(row, cl, cr, cfg, off, lam, c1, stoks, gcums, cx, fx, wn, fcode, f2code, pn, Wt, ws, a, wv, auxt, auxid, gfirst, D0):
    """evaluate an open node; fill its children (cl, cr). Returns (1, 0.0) if the right subtree holds no token
    (only cl is valid), else (0, logit of the right branch)."""
    N = cfg[K_N]; V = cfg[K_V]; B = cfg[K_B]
    F = N + 3
    h = row[E_H]; d = row[E_D]; tope = row[E_TOP]
    p = h - (1 << d)
    s = B - d
    lo_c = p << s
    mid = lo_c + (1 << (s - 1))
    hi_c = lo_c + (1 << s)
    cl[E_H] = 2 * h; cl[E_D] = d + 1
    if mid >= V:
        for i in range(E_TOP, E_W):
            cl[i] = row[i]
        return 1, 0.0
    cr[E_H] = 2 * h + 1; cr[E_D] = d + 1
    if hi_c > V:
        hi_c = V
    dc = (3 * d) // B
    w0 = ws[dc]
    for j in range(F + 1):
        wv[j] = w0[j]
    if off[1] >= 0:
        w = Wt[off[1] + d]
        for j in range(F + 1):
            wv[j] += w[j]
    if off[2] >= 0:
        w = Wt[off[2] + (h if d <= cfg[K_DN] else 0)]
        for j in range(F + 1):
            wv[j] += w[j]
    if off[5] >= 0:
        w = Wt[off[5] + tope * B + d]
        for j in range(F + 1):
            wv[j] += w[j]
    if d < cfg[K_CD]:
        if off[10] >= 0:
            w = Wt[off[10] + (cx[0, 0] << cfg[K_CD]) + h]
            for j in range(F + 1):
                wv[j] += w[j]
        if off[11] >= 0 and cx[0, 1] >= 0:
            w = Wt[off[11] + (cx[0, 1] << cfg[K_CD]) + h]
            for j in range(F + 1):
                wv[j] += w[j]
    PL = c1[mid] - c1[lo_c]
    PR = c1[hi_c] - c1[mid]
    al = math.log(PR / PL)
    a[0] = al
    topl = 1; topr = 1
    o3 = off[3]
    for n in range(2, tope + 1):
        b = E_LV + 4 * (n - 2)
        lo = row[b]; hi = row[b + 1]; ga = row[b + 2]; gb = row[b + 3]
        if d < D0 and auxid[n] >= 0:
            e = auxt[n - 2][auxid[n], h]
            x = cx[n, 0] + np.int64(e >> np.uint64(32))
            gm = gfirst[n] + np.int64(e & np.uint64(0xFFFFFFFF))
        else:
            sk = stoks[n - 2]
            x = lo; y = hi
            while y - x > 8:
                m_ = (x + y) >> 1
                if sk[m_] < mid:
                    x = m_ + 1
                else:
                    y = m_
            while x < y and sk[x] < mid:
                x += 1
            gm = np.int64(gcums[n - 2][x])
        nL = gm - ga; nR = gb - gm
        D = fx[n, 2]
        PL = (nL - D * (x - lo)) * fx[n, 0] + fx[n, 1] * PL
        PR = (nR - D * (hi - x)) * fx[n, 0] + fx[n, 1] * PR
        al = math.log(PR / PL)
        a[n - 1] = al
        if o3 >= 0:
            w = Wt[o3 + ((n - 2) * NDC + dc) * NST + 3 * _cb(nL + nR) + (1 if nL == 0 else (2 if nR == 0 else 0))]
            for j in range(F + 1):
                wv[j] += w[j]
        cl[b] = lo; cl[b + 1] = x; cl[b + 2] = ga; cl[b + 3] = gm
        cr[b] = x; cr[b + 1] = hi; cr[b + 2] = gm; cr[b + 3] = gb
        if x > lo:
            topl = n
        if hi > x:
            topr = n
    for n in range(tope + 1, N + 1):
        if cx[n, 2] != 0:
            PL *= fx[n, 1]; PR *= fx[n, 1]
        a[n - 1] = al
    cl[E_TOP] = topl; cr[E_TOP] = topr
    z = wv[F]
    if cfg[K_CACHE] != 0:
        a[N] = 0.0; a[N + 1] = 0.0; a[N + 2] = 0.0
        nwL = wn[2 * h]; nwR = wn[2 * h + 1]
        if nwL + nwR > 0:
            r = lam[0] / wn[1]
            a[N] = math.log((PR + r * nwR) / (PL + r * nwL)) - al
            if off[6] >= 0:
                w = Wt[off[6] + dc * NST + 3 * _cb(nwL + nwR) + (1 if nwL == 0 else (2 if nwR == 0 else 0))]
                for j in range(F + 1):
                    wv[j] += w[j]
        lo = row[E_F]; hi = row[E_F + 1]
        x = lo
        if hi > lo:
            while x < hi and fcode[x] < mid:
                x += 1
            r = lam[1] / pn[0]
            a[N + 1] = math.log((PR + r * (hi - x)) / (PL + r * (x - lo))) - al
            if off[7] >= 0:
                w = Wt[off[7] + dc * NST + 3 * _cb(hi - lo) + (1 if x == lo else (2 if x == hi else 0))]
                for j in range(F + 1):
                    wv[j] += w[j]
        cl[E_F] = lo; cl[E_F + 1] = x; cr[E_F] = x; cr[E_F + 1] = hi
        lo = row[E_F + 2]; hi = row[E_F + 3]
        x = lo
        if hi > lo:
            while x < hi and f2code[x] < mid:
                x += 1
            r = lam[2] / pn[1]
            a[N + 2] = math.log((PR + r * (hi - x)) / (PL + r * (x - lo))) - al
            if off[8] >= 0:
                w = Wt[off[8] + dc * NST + 3 * _cb(hi - lo) + (1 if x == lo else (2 if x == hi else 0))]
                for j in range(F + 1):
                    wv[j] += w[j]
        cl[E_F + 2] = lo; cl[E_F + 3] = x; cr[E_F + 2] = x; cr[E_F + 3] = hi
        z = wv[F]
        for j in range(N, N + 3):
            z += wv[j] * a[j]
    # the orders above the node's highest order share its input value
    sw = 0.0
    for j in range(tope - 1, N):
        sw += wv[j]
    z += sw * al
    for j in range(tope - 1):
        z += wv[j] * a[j]
    return 0, z


@njit(cache=True)
def _position(toks, t, cfg, off, lam, keys, metas, drs, shifts, Dk, code_of, Wt, prevocc, cx, fx, fcode, f2code, pn, ws, root,
              gcums, hks, hvs, hbits, auxid, gfirst, L0):
    """contexts, follower lists, position-level weight sums and the root node for the token after position t."""
    N = cfg[K_N]; B = cfg[K_B]
    F = N + 3
    xt = toks[t]
    bit_ctx(toks, t, 0, N, keys, metas, drs, shifts, Dk, cx, fx)
    ctx_classes(toks, t, 0, cfg, code_of, cx)
    pn[0] = 0; pn[1] = 0
    if cfg[K_CACHE] != 0:
        followers(toks, t, 0, code_of, prevocc, fcode, f2code, pn)
    w0 = Wt[off[0]]
    for dc in range(NDC):
        w = ws[dc]
        for j in range(F + 1):
            w[j] = w0[j]
        if off[9] >= 0:
            r = Wt[off[9] + xt * NDC + dc]
            for j in range(F + 1):
                w[j] += r[j]
        if off[4] >= 0:
            for n in range(2, N + 1):
                if cx[n, 3] != 0:
                    r = Wt[off[4] + ((n - 2) * NDC + dc) * NTU + cx[n, 3]]
                    for j in range(F + 1):
                        w[j] += r[j]
    root[E_H] = 1; root[E_D] = 0
    top = 1
    for n in range(2, N + 1):
        b = E_LV + 4 * (n - 2)
        root[b] = cx[n, 0]; root[b + 1] = cx[n, 1]
        if cx[n, 2] != 0:
            top = n
    root[E_TOP] = top
    root[E_F] = 0; root[E_F + 1] = pn[0]; root[E_F + 2] = 0; root[E_F + 3] = pn[1]
    for n in range(2, top + 1):
        b = E_LV + 4 * (n - 2)
        g = gcums[n - 2]
        f = root[b]; e = root[b + 1]
        g0 = np.int64(g[f])
        root[b + 2] = g0; root[b + 3] = np.int64(g[e])
        gfirst[n] = g0
        auxid[n] = -1
        if e - f > L0:                                 # a long list: its table of split points
            hk = hks[n - 2]
            i = np.int64((np.uint64(f) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - hbits[n - 2]))
            msk = hk.shape[0] - 1
            while hk[i] != f and hk[i] >= 0:
                i = (i + 1) & msk
            if hk[i] == f:
                auxid[n] = hvs[n - 2][i]


@njit(cache=True)
def _build_aux(first, stok, gcum, B, D0, L0, hbits):
    """tables of the long lists of one order: aux [n_long, 2^D0] (for the tree node with heap id h < 2^D0:
    (split position - first) << 32 | (cumulative count at the split - cumulative count at first)), and an open-addressing
    hash table first -> row (hk, hv)."""
    C = first.shape[0] - 1
    n_long = 0
    for i in range(C):
        if first[i + 1] - first[i] > L0:
            n_long += 1
    aux = np.zeros((max(n_long, 1), 1 << D0), dtype=np.uint64)
    H = 1 << hbits
    hk = np.full(H, -1, dtype=np.int64); hv = np.zeros(H, dtype=np.int32)
    k = 0
    for i in range(C):
        f = first[i]; e = first[i + 1]
        if e - f <= L0:
            continue
        g0 = np.int64(gcum[f])
        for h in range(1, 1 << D0):
            d = 0
            while (h >> (d + 1)) > 0:
                d += 1
            p = h - (1 << d)
            mid = (p << (B - d)) + (1 << (B - d - 1))
            x = f; y = e
            while x < y:
                m_ = (x + y) >> 1
                if stok[m_] < mid:
                    x = m_ + 1
                else:
                    y = m_
            aux[k, h] = (np.uint64(x - f) << np.uint64(32)) | np.uint64(np.int64(gcum[x]) - g0)
        j = np.int64((np.uint64(f) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - hbits))
        while hk[j] >= 0:
            j = (j + 1) & (H - 1)
        hk[j] = f; hv[j] = k
        k += 1
    return aux, hk, hv, n_long


def prepare_fast(model, D0=6, L0=64):
    """split-point tables for the successor lists with more than L0 entries (see the module docstring)."""
    D0 = int(min(D0, model.B))
    auxt, hks, hvs, hb, nl = [], [], [], [], []
    for n in range(2, model.N + 1):
        first = np.ascontiguousarray(model.idx["levels"][n]["meta"][:, 0]).astype(np.int64)
        U = np.diff(first)
        n_long = int((U > L0).sum())
        hbits = max(4, int(np.ceil(np.log2(max(2 * n_long, 2)))))
        aux, hk, hv, k = _build_aux(first, model.ix[6][n - 2], model.ix[7][n - 2], model.B, D0, int(L0), hbits)
        assert k == n_long
        auxt.append(aux); hks.append(hk); hvs.append(hv); hb.append(hbits); nl.append(n_long)
    return (tuple(auxt), tuple(hks), tuple(hvs), np.array(hb, dtype=np.int64), np.array([D0, L0], dtype=np.int64))


def fast_bytes(fx):
    return int(sum(a.nbytes for part in fx[:3] for a in part))


@njit(cache=True)
def _search(mode, cfg, off, lam, c1, stoks, gcums, cx, fx, wn, fcode, f2code, pn, Wt, tok_of, ws, PI, PLP, heap, a, wv, res,
            auxt, auxid, gfirst, D0):
    """PI[0] holds the root. mode 0: exact argmax (lowest token id among exact ties); mode 1: descent."""
    B = cfg[K_B]
    leaf0 = 1 << B
    npool = 1; hn = 0
    cur = 0; curlp = 0.0
    PLP[0] = 0.0
    best = -1; bestlp = 0.0
    nexp = 0; npop = 0
    while True:
        if best >= 0 and curlp < bestlp:
            break
        row = PI[cur]
        if row[E_D] == B:
            tk = tok_of[row[E_H] - leaf0]
            if best < 0:
                best = tk; bestlp = curlp
            elif tk < best:
                best = tk
            if hn == 0 or mode == 1:
                break
            nxt = -1                                   # pop the best open node
        else:
            fo, z = _eval(row, PI[npool], PI[npool + 1], cfg, off, lam, c1, stoks, gcums, cx, fx, wn, fcode, f2code, pn, Wt, ws, a, wv,
                          auxt, auxid, gfirst, D0)
            nexp += 1
            if fo == 1:
                PLP[npool] = curlp
                cur = npool
                npool += 1
                continue
            lpr = _lsig(z); lpl = lpr - z
            il = npool; ir = npool + 1
            npool += 2
            PLP[il] = curlp + lpl; PLP[ir] = curlp + lpr
            if lpr > lpl:
                ca = ir; cb_ = il
            else:
                ca = il; cb_ = ir
            if mode == 1:
                cur = ca; curlp = PLP[ca]
                continue
            # push the worse child
            i = hn
            hn += 1
            vj = PLP[cb_]
            while i > 0:
                par = (i - 1) >> 1
                if PLP[heap[par]] >= vj:
                    break
                heap[i] = heap[par]
                i = par
            heap[i] = cb_
            if PLP[heap[0]] > PLP[ca]:                 # an older open node is ahead: push the better child, pop that one
                i = hn
                hn += 1
                vj = PLP[ca]
                while i > 0:
                    par = (i - 1) >> 1
                    if PLP[heap[par]] >= vj:
                        break
                    heap[i] = heap[par]
                    i = par
                heap[i] = ca
                nxt = -1
            else:
                nxt = ca
        if nxt < 0:
            nxt = heap[0]
            npop += 1
            hn -= 1
            if hn > 0:
                last = heap[hn]
                i = 0
                lv = PLP[last]
                while True:
                    c = 2 * i + 1
                    if c >= hn:
                        break
                    if c + 1 < hn and PLP[heap[c + 1]] > PLP[heap[c]]:
                        c += 1
                    if PLP[heap[c]] <= lv:
                        break
                    heap[i] = heap[c]
                    i = c
                heap[i] = last
        cur = nxt; curlp = PLP[nxt]
    res[0] = bestlp; res[1] = nexp; res[2] = npop
    return best


@njit(cache=True)
def bit_generate_fast(prompt, n_new, mode, cfg, off, lam, keys, metas, drs, shifts, Dk, c1, stoks, gcums, code_of, tok_of, Wt,
                      auxt, hks, hvs, hbits, dl, wn, lastp, lst, ctr, prevocc, fcode, f2code, PI, PLP, heap):
    N = cfg[K_N]; B = cfg[K_B]
    F = N + 3
    use_cache = cfg[K_CACHE] != 0
    replay = mode >= 4
    n0 = prompt.shape[0] - n_new if replay else prompt.shape[0]      # tokens given before the first prediction
    T = n0 + n_new
    assert T + 1 <= prevocc.shape[0] and n0 >= 1
    toks = np.zeros(T, dtype=np.int64)
    cx = np.zeros((8, 4), dtype=np.int64); fx = np.zeros((8, 3), dtype=np.float64)
    pn = np.zeros(2, dtype=np.int64)
    ws = np.zeros((NDC, F + 1), dtype=np.float64); a = np.zeros(F, dtype=np.float64); wv = np.zeros(F + 1, dtype=np.float64)
    res = np.zeros(3, dtype=np.float64); st = np.zeros(4, dtype=np.float64)
    auxid = np.full(8, -1, dtype=np.int64); gfirst = np.zeros(8, dtype=np.int64)
    D0 = dl[0]; L0 = dl[1]
    ctr[0] += 1
    wid = ctr[0]
    for t in range(T - 1):
        if t < n0:
            toks[t] = prompt[t]
        xt = toks[t]
        if use_cache:
            win_add(code_of[xt], B, wn, 1)
            if lst[xt] != wid:
                lst[xt] = wid; lastp[xt] = -1
            prevocc[t] = lastp[xt]
            lastp[xt] = t
        if t + 1 < n0:
            continue
        _position(toks, t, cfg, off, lam, keys, metas, drs, shifts, Dk, code_of, Wt, prevocc, cx, fx, fcode, f2code, pn, ws, PI[0],
                  gcums, hks, hvs, hbits, auxid, gfirst, L0)
        tk = -1
        res[1] = 0.0; res[2] = 0.0
        if (mode & 2) == 0:                    # mode 6: replay without the search (the per-position set-up alone; profiling)
            tk = _search(mode & 1, cfg, off, lam, c1, stoks, gcums, cx, fx, wn, fcode, f2code, pn, Wt, tok_of, ws, PI, PLP, heap, a, wv, res,
                         auxt, auxid, gfirst, D0)
        if replay:
            toks[t + 1] = prompt[t + 1]
            if tk == prompt[t + 1]:
                st[3] += 1
        else:
            toks[t + 1] = tk
        st[0] += res[1]; st[1] += 1; st[2] += res[2]
    if use_cache:
        for t in range(T - 1):
            win_add(code_of[toks[t]], B, wn, -1)
    return toks, st


def workspace(model, max_len=4096):
    """reusable work arrays for generate_fast (one per thread)."""
    B, V = model.B, model.V
    npool = (2 << B) + 2
    return (np.zeros(2 << B, dtype=np.int64), np.zeros(V, dtype=np.int64), np.zeros(V, dtype=np.int64), np.zeros(2, dtype=np.int64),
            np.zeros(max_len + 1, dtype=np.int64), np.zeros(max_len + 1, dtype=np.int64), np.zeros(max_len + 1, dtype=np.int64),
            np.zeros((npool, E_W), dtype=np.int64), np.zeros(npool, dtype=np.float64), np.zeros(npool, dtype=np.int64))


def generate_fast(model, fx, ws, prompt, n_new, mode=0):
    assert model.N <= 5
    return bit_generate_fast(np.asarray(prompt, dtype=np.int64), int(n_new), int(mode), *model.args(), model.Wt, *fx, *ws)
