"""Context-mixing head with no matrix product (worker n7, IDEAS_ROUND3 N7 form A).

Model. For the context c = (window start .. x_t) let S(c) be m distinct candidate tokens:
  optional cache candidates (tokens that followed x_t earlier in the window, then rare / recent window tokens),
  then the successors of the longest index context (N-1 tokens), then of each shorter suffix, each list in order of
  decreasing Kneser-Ney probability at its level and scanned completely before the next one, then frequent unigrams.
Head: softmax over S(c) + ESCAPE of
  z(w)   = sum_j (Wpos[j] + Wc[state(w)][j]) * f_j(w) + sum of bias-table entries selected by small integer codes of w
  e      = sum_j Upos[j] * g_j + Upos[bias]
  Wpos   = w0 + Wtok[x_t] + Wh2[hash(x_t-1, x_t)] + Wh3[hash(x_t-2..x_t)] + sum_k Wtu_k[tu_k] + Wntr[n_tr]   (Upos alike)
i.e. a log-linear ("geometric") mixture of count statistics whose weight set is the sum of weight sets selected by
small (hashed) contexts: the softmax analogue of the logistic mixing of PAQ / gated linear networks. The inputs are
  f_0..f_{N-1}  log p_k(w | k-1 tokens), k = 1..N: the Kneser-Ney level distributions of the index (cm_index.py)
  f_N..f_{N+2}  cache: log(1 + occurrences of w in the window), log(1 + times w followed x_t), log(1 + times w
                followed (x_t-1, x_t)) in the window
  f_{N+3}..     skip-context statistics (log share of w after (x_t-1, *), (x_t-2, *, x_t), (x_t-2, x_t-1, *)), 0 if absent
  g             log(1 - sum_S p_N(s)) from the quantised inputs (the count model's mass outside the candidates),
                (one unused slot), log backoff weight of every order,
                log(1 + tokens in the window), log(1 + number of cache candidates)
  cache inputs additionally get a weight set selected by the candidate token itself (Wcw[w]: how bursty w is)
  codes         token; per order k: 16 * tu_k + count bucket of w at level k; 16 * discovery order + its count bucket;
                cache distance bucket and candidate source; skip rank buckets; slot index
Tail (no vocabulary-sized product anywhere): for w outside S(c)
  P(w | c) = P(ESC | c) * q2(w | x_t) / Z2(c),   Z2(c) = sum_{v not in S(c)} q2(v | x_t)
with q2 the level-2 count distribution of the index. Z2 is computed from the exact level-2 counts of the candidates
(integers) and their unigram probabilities, with non-negative terms only, so the model is a proper distribution over
the vocabulary up to float64 rounding. Exact greedy: the best tail token is the first entry of top[x_t] outside S.

Everything at position t reads only tokens w0..t of the window (w0 = window start): causal by construction.

Numba:   cm_position (one position: candidates, features, tail mass), cm_batch (windows, parallel)
PyTorch: CMHead (the mixer), export_weights (flat arrays for implementations/cm_infer.py)
"""
import math
import numpy as np
import torch
import torch.nn as nn
from numba import njit, prange
from tiny_infer import _key
from cm_cache_guard import guard
guard(__file__, ("tiny_infer.py", "cm_index.py"))
from cm_index import LPQ, QMAX, NCB, NTU

NSKIP = 3
EXPTAB = np.exp(-(np.arange(4096) * 16 + 7.5) / LPQ).astype(np.float32)       # exp(-q / LPQ) for q >> 4
LOGTAB = np.log1p(np.arange(1024)).astype(np.float32)
_ILPQ = np.float32(1.0 / LPQ)

# cfg layout (int64 array)
C_M, C_N, C_CC1, C_CC2, C_CACHE, C_SKIP, C_H2, C_H3, C_CPOL, C_CTHR, C_CMIN, C_TAIL, C_LEAN = range(13)


def make_cfg(m=64, N=5, cc1=0, cc2=0, cache=0, skip=0, h2bits=16, h3bits=18, cpol=0, cthr=0, cmin=1, tail=1, lean=0):
    """cc1: cache candidates that followed x_t earlier in the window; cc2: further window tokens chosen by cpol
    (0: rarest first, 1: most recent first, 2: most frequent in the window first, skipping tokens whose q(-log p1) is
    below cthr and stopping below cmin occurrences). tail: 1 = the order-N count model outside the candidates wherever
    every candidate's counts are known exactly (else the level-2 model), 0 = always the level-2 model.
    lean: 1 = the only count input of a candidate is log p_N(w) (the inputs of the levels below N are zero and the
    per-level count-bucket biases are off): the cheapest head, one stored value per candidate."""
    return np.array([m, N, cc1, cc2, cache, skip, h2bits, h3bits, cpol, cthr, cmin, tail, lean], dtype=np.int64)


def dims(N):
    """F (candidate inputs), NC (candidate codes), NS (position selectors), FE (escape inputs)."""
    return N + 3 + NSKIP, N + 2 + NSKIP, N + 3, N + 3


@njit(cache=True)
def _cbucket(c):
    if c <= 4:
        return c
    if c <= 6:
        return 5
    if c <= 8:
        return 6
    if c <= 12:
        return 7
    if c <= 16:
        return 8
    if c <= 32:
        return 9
    if c <= 64:
        return 10
    if c <= 128:
        return 11
    if c <= 256:
        return 12
    if c <= 1024:
        return 13
    if c <= 4096:
        return 14
    return 15


@njit(cache=True)
def _dbucket(d):
    """distance since the last occurrence: 0 -> 1, 1 -> 2, 2-3 -> 3, 4-7 -> 4, ..., >= 64 -> 8."""
    if d <= 0:
        return 1
    b = 2
    while d > 1 and b < 8:
        d >>= 1
        b += 1
    return b


@njit(cache=True)
def _find(keys, dr, shift, q):
    """index of q in the sorted keys, or -1 (bucket directory, then a short search)."""
    b = np.int64(q >> shift)
    lo = np.int64(dr[b]); hi = np.int64(dr[b + 1])
    while hi - lo > 8:
        mid = (lo + hi) >> 1
        if keys[mid] < q:
            lo = mid + 1
        else:
            hi = mid
    n = keys.shape[0]
    while lo <= hi and lo < n:                    # hi itself can be the answer once the search above has moved it
        k = keys[lo]
        if k == q:
            return lo
        if k > q:
            return np.int64(-1)
        lo += 1
    return np.int64(-1)


@njit(cache=True)
def cache_reset(ctr):
    ctr[1] += 1                  # new window id
    ctr[2] = 0                   # number of distinct tokens in the window


@njit(cache=True)
def cache_push(toks, t, w0, cpol, lq1, wst, wcnt, lastp, prevocc, wlist, wpl, ctr):
    """add toks[t] to the window statistics (call once per position, in order, before cm_position(t)).
    wlist: the distinct window tokens, rarest first (cpol != 2) or most frequent in the window first, the most
    recently counted first among equals (cpol == 2; wpl[w] = position of w in wlist)."""
    w = toks[t]
    wid = ctr[1]
    if wst[w] != wid:
        wst[w] = wid; wcnt[w] = 0; lastp[w] = -1
        n = ctr[2]; i = n
        if cpol != 2:
            r = lq1[w]
            while i > 0 and lq1[wlist[i - 1]] < r:
                wlist[i] = wlist[i - 1]
                i -= 1
        wlist[i] = w; wpl[w] = i
        ctr[2] = n + 1
    prevocc[t - w0] = lastp[w]
    lastp[w] = t
    wcnt[w] += 1
    if cpol == 2:
        i = wpl[w]; c = wcnt[w]
        while i > 0 and wcnt[wlist[i - 1]] <= c:
            u = wlist[i - 1]
            wlist[i] = u; wpl[u] = i
            i -= 1
        wlist[i] = w; wpl[w] = i


@njit(cache=True)
def _row_counts(ent, j, n, N, cy):
    """exact counts of the successor in row j of a level-n list: cy[k - 1] for k = 2..N (0 above n)."""
    for k in range(2, N + 1):
        if k > n:
            cy[k - 1] = 0
        elif k == N:
            cy[k - 1] = np.int64(ent[j, n]) | (np.int64(ent[j, n + 1]) << 16)
        elif n == N:
            cy[k - 1] = ent[j, n + 2 + (n - 1 - k)]
        else:
            cy[k - 1] = ent[j, n + (n - k)]


@njit(cache=True)
def _pN(cy, p1w, N, wk, Dk):
    """exact level-N Kneser-Ney probability of a token from its exact counts cy[k - 1] (k = 2..N), its unigram
    probability and the statistics of the current contexts (wk: per order lo, hi, -, -, T)."""
    p = p1w
    for k in range(2, N + 1):
        if wk[1, k] > wk[0, k]:
            c = np.float64(cy[k - 1])
            d = Dk[k]
            p = ((c - d if c > 0 else 0.0) + d * np.float64(wk[1, k] - wk[0, k]) * p) / np.float64(wk[4, k])
    return p


@njit(cache=True)
def tail_target(ttype, y, xt, ntr, N, ents, wk, p1, T2, U2, C2, Dk, cy):
    """probability of the token y (not a candidate) under the tail distribution of this position (not yet divided
    by the tail mass). ttype 1: the order-N model; y is looked for in the unread part of the list that filled the
    candidate set, then in the shorter contexts' lists. ttype 0: the level-2 model."""
    if ttype == 0:
        t2 = T2[xt]
        if t2 > 0:
            c = np.float64(C2[xt, y]) - Dk[2]
            if c < 0:
                c = 0.0
            return (c + Dk[2] * U2[xt] * p1[y]) / t2
        return p1[y]
    for k in range(2, N + 1):
        cy[k - 1] = 0
    found = False
    for n in range(ntr, 2, -1):
        ent = ents[n - 2]
        j = wk[5, n] if n == ntr else wk[0, n]
        hi = wk[1, n]
        while j < hi:
            if ent[j, 0] == y:
                _row_counts(ent, j, n, N, cy)
                found = True
                break
            j += 1
        if found:
            break
    if not found and T2[xt] > 0:
        cy[1] = C2[xt, y]
    return _pN(cy, p1[y], N, wk, Dk)


@njit(cache=True)
def tail_best(ttype, xt, ntr, N, ents, wk, uni, p1, Dk, top, topq, stamp, sid, cy):
    """(most probable token outside the candidate set under the tail distribution, that probability before the
    division by the tail mass). ttype 0: first entry of top[x_t] that is not a candidate. ttype 1: the best of the
    first non-candidate entry of each list from the one that filled the set down to level 2, and the first
    non-candidate unigram (each list is in order of its own level's probability; see the notes for the proof)."""
    if ttype == 0:
        for i in range(top.shape[1]):
            w = top[xt, i]
            if stamp[w] != sid:
                return np.int64(w), topq[xt, i]
        return np.int64(-1), 0.0
    bw = np.int64(-1); bp = -1.0
    for n in range(ntr, 1, -1):
        ent = ents[n - 2]
        j = wk[5, n] if n == ntr else wk[0, n]
        hi = wk[1, n]
        while j < hi:
            w = np.int64(ent[j, 0])
            if stamp[w] != sid:
                _row_counts(ent, j, n, N, cy)
                p = _pN(cy, p1[w], N, wk, Dk)
                if p > bp or (p == bp and w < bw):
                    bp = p; bw = w
                break
            j += 1
    for i in range(uni.shape[0]):
        w = np.int64(uni[i])
        if stamp[w] != sid:
            for k in range(2, N + 1):
                cy[k - 1] = 0
            p = _pN(cy, p1[w], N, wk, Dk)
            if p > bp or (p == bp and w < bw):
                bp = p; bw = w
            break
    return bw, bp


@njit(cache=True)
def cm_position(toks, t, w0, y, cfg, keys, metas, ents, drs, shifts, uni, lq1, p1, T2, U2, Dk, C2, exptab, logtab,
                sk_first, sk_keys, sk_ent, sk_dir,
                stamp, slot_of, wst, wcnt, lastp, prevocc, wlist, fst, fc1, fc2, wk, ctr,
                cand, disc, lq, cnt, src, X, codes, sel, escf, out):
    """Candidates, mixer inputs and tail mass for the token after position t, from toks[w0..t] only.
    y >= 0: also the target slot (out[2]; m = ESCAPE) and, for a tail target, out[3] = log(q(y) / Z).
    out[0] = Z (mass of the tail distribution outside the candidates), out[1] = n_tr (order of the list that filled
    the candidate set; 1 = none), out[4] = tail type (1: order-N count model, 0: level-2 count model).
    wk [6, 8] per order n: first entry, end, q(-log backoff), tu code, T, index of the first unread entry."""
    m = cfg[C_M]; N = cfg[C_N]
    ctr[0] += 1
    sid = ctr[0]; wid = ctr[1]
    xt = toks[t]
    c0 = 0
    use_cache = cfg[C_CACHE] != 0
    if use_cache:
        cc1 = cfg[C_CC1]
        p = prevocc[t - w0]
        has_prev = t - 1 >= w0
        while p >= 0:                                   # earlier occurrences of the current token, most recent first
            f = toks[p + 1]
            if fst[f] != sid:
                fst[f] = sid; fc1[f] = 0; fc2[f] = 0
            fc1[f] += 1
            if has_prev and p - 1 >= w0 and toks[p - 1] == toks[t - 1]:
                fc2[f] += 1
            if c0 < cc1 and stamp[f] != sid:
                stamp[f] = sid; slot_of[f] = c0; cand[c0] = f; disc[c0] = 0; src[c0] = 1
                c0 += 1
            p = prevocc[p - w0]
        lim = c0 + cfg[C_CC2]
        if lim > m:
            lim = m
        if cfg[C_CC2] > 0:
            if cfg[C_CPOL] == 0:                        # rarest distinct window tokens
                for i in range(ctr[2]):
                    if c0 >= lim:
                        break
                    w = wlist[i]
                    if stamp[w] != sid:
                        stamp[w] = sid; slot_of[w] = c0; cand[c0] = w; disc[c0] = 0; src[c0] = 2
                        c0 += 1
            elif cfg[C_CPOL] == 2:                      # most frequent in the window, common tokens skipped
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
            else:                                       # most recent distinct window tokens
                p = t
                while p >= w0 and c0 < lim:
                    w = toks[p]
                    if stamp[w] != sid:
                        stamp[w] = sid; slot_of[w] = c0; cand[c0] = w; disc[c0] = 0; src[c0] = 2
                        c0 += 1
                    p -= 1
    # ---- index lookups, all orders first so that their cache misses overlap
    h2 = np.uint64(0); h3 = np.uint64(0)
    for n in range(N, 1, -1):
        L = n - 1
        wk[0, n] = 0; wk[1, n] = 0; wk[2, n] = 0; wk[3, n] = 0; wk[4, n] = 0; wk[5, n] = 0
        if t - L + 1 >= w0:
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
    if N < 3 and t - 1 >= w0:
        h2 = _key(toks, t, 2)
    if h3 == 0:
        h3 = _key(toks, t, 3) if t - 2 >= w0 else h2 + np.uint64(1)
    # ---- scan the lists, longest context first
    c = c0
    ntr = 1
    for n in range(N, 1, -1):
        ent = ents[n - 2]
        j = wk[0, n]; hi = wk[1, n]
        full = False
        while j < hi:
            w = ent[j, 0]
            fill = False
            if stamp[w] != sid:
                if c >= m:
                    full = True
                    break
                stamp[w] = sid; slot_of[w] = c; cand[c] = w; src[c] = 0
                s = c
                c += 1
                fill = True
            else:
                s = slot_of[w]
                fill = disc[s] == 0
            if fill:
                disc[s] = n
                for k in range(2, n + 1):
                    lq[s, k - 1] = ent[j, 1 + n - k]
                _row_counts(ent, j, n, N, cnt[s])
            j += 1
        wk[5, n] = j
        if full:
            ntr = n
            break
    # ---- cache candidates that the scan did not meet: exact level-2 statistics from the dense table; their counts
    #      at the levels 3..n_tr are then unknown when a list of level >= 3 was not read to its end
    t2 = T2[xt]; u2 = U2[xt]
    D2 = Dk[2]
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
            else:
                disc[s] = 1
    # ---- unigram fill (only reached when every list was consumed: these tokens have no count at any level >= 2)
    i = 0
    while c < m:
        w = uni[i]
        i += 1
        if stamp[w] != sid:
            stamp[w] = sid; slot_of[w] = c; cand[c] = w; src[c] = 0; disc[c] = 1
            for k in range(2, N + 1):
                cnt[c, k - 1] = 0
            c += 1
    # ---- level log probabilities above the discovery order (backoff), inputs, codes, sums for the tail mass
    sp1 = 0.0
    qn = np.float32(0.0)
    lean = cfg[C_LEAN] != 0
    for s in range(m):
        w = cand[s]; d = disc[s]
        lq[s, 0] = lq1[w]
        for k in range(d + 1, N + 1):
            v = lq[s, k - 2] + wk[2, k]
            lq[s, k - 1] = v if v < QMAX else QMAX
        qn += exptab[lq[s, N - 1] >> 4]
        for k in range(N):
            X[s, k] = -np.float32(lq[s, k]) * _ILPQ if (k == N - 1 or not lean) else np.float32(0.0)
        dc = 0
        if use_cache:
            if wst[w] == wid:
                X[s, N] = logtab[wcnt[w]]
                dc = _dbucket(t - lastp[w])
            else:
                X[s, N] = 0.0
            if fst[w] == sid:
                X[s, N + 1] = logtab[fc1[w]]; X[s, N + 2] = logtab[fc2[w]]
            else:
                X[s, N + 1] = 0.0; X[s, N + 2] = 0.0
        else:
            X[s, N] = 0.0; X[s, N + 1] = 0.0; X[s, N + 2] = 0.0
        for k in range(NSKIP):
            X[s, N + 3 + k] = 0.0
            codes[s, N + 2 + k] = 0
        codes[s, 0] = w
        for k in range(2, N + 1):
            codes[s, k - 1] = wk[3, k] * 16 + _cbucket(cnt[s, k - 1])
        codes[s, N] = d * 16 + (_cbucket(cnt[s, d - 1]) if d >= 2 else 0)
        codes[s, N + 1] = dc + 9 * src[s]
        sp1 += p1[w]
    if cfg[C_SKIP] != 0:
        _skip_features(toks, t, w0, N, sk_first, sk_keys, sk_ent, sk_dir, stamp, sid, slot_of, X, codes)
    # ---- tail mass: sum over the tokens outside the candidate set of the tail distribution, from exact counts
    ttype = 1 if (cfg[C_TAIL] != 0 and not (ntr >= 3 and unres > 0)) else 0
    Z1 = 1.0 - sp1
    Z = Z1
    if ttype == 1:
        for k in range(2, N + 1):
            if wk[1, k] > wk[0, k]:
                sc = np.int64(0); npos = 0
                for s in range(m):
                    ck_ = cnt[s, k - 1]
                    if ck_ > 0:
                        sc += ck_; npos += 1
                T = np.float64(wk[4, k]); U = np.float64(wk[1, k] - wk[0, k])
                Z = ((T - sc) - Dk[k] * (U - npos)) / T + (Dk[k] * U / T) * Z
    elif t2 > 0:
        sc = np.int64(0); npos = 0
        for s in range(m):
            ck_ = cnt[s, 1]
            if ck_ > 0:
                sc += ck_; npos += 1
        Z = ((t2 - sc) - D2 * (u2 - npos)) / t2 + (D2 * u2 / t2) * Z1
    out[0] = Z; out[1] = ntr; out[4] = ttype
    r = np.float32(1.0) - qn                            # the count model's mass outside the candidates, from the
    escf[0] = np.log(r if r > np.float32(1e-6) else np.float32(1e-6))   # quantised inputs (cheap: no exact arithmetic)
    escf[1] = 0.0
    for k in range(2, N + 1):
        escf[k] = -np.float32(wk[2, k]) * _ILPQ
        sel[3 + k - 2] = wk[3, k]
    if use_cache:
        escf[N + 1] = logtab[t - w0 + 1]; escf[N + 2] = logtab[c0]
    else:
        escf[N + 1] = 0.0; escf[N + 2] = 0.0
    sel[0] = xt
    sel[1] = np.int64(h2 & np.uint64((1 << cfg[C_H2]) - 1))
    sel[2] = np.int64(h3 & np.uint64((1 << cfg[C_H3]) - 1))
    sel[N + 2] = ntr
    if y >= 0:
        if stamp[y] == sid:
            out[2] = slot_of[y]; out[3] = 0.0
        else:
            out[2] = m
            out[3] = np.log(tail_target(ttype, y, xt, ntr, N, ents, wk, p1, T2, U2, C2, Dk, lq[m])) - np.log(Z)


@njit(cache=True)
def _skip_rank_bucket(i):
    if i == 0:
        return 1
    if i < 4:
        return 2
    if i < 16:
        return 3
    return 4


@njit(cache=True)
def _skip_features(toks, t, w0, N, sk_first, sk_keys, sk_ent, sk_dir, stamp, sid, slot_of, X, codes):
    """skip-context statistics of the candidates. Three truncated successor lists (cm_skip.build_skip):
    type 0: context (x_t-1), next token two positions later; 1: (x_t-2, x_t); 2: (x_t-2, x_t-1).
    sk_first[typ] uint32 offsets, sk_keys[typ] uint32 sorted context ids a * V + b (type 0: unused),
    sk_ent[typ] uint16 [E, 2] (token, q(-log share)), sk_dir[typ] uint32 [V + 1] first key index per token a."""
    V = sk_dir[0].shape[0] - 1
    for typ in range(NSKIP):
        lo = np.int64(0); hi = np.int64(0)
        if typ == 0:
            if t - 1 >= w0:
                a = toks[t - 1]
                lo = sk_first[0][a]; hi = sk_first[0][a + 1]
        else:
            if t - 2 >= w0:
                a = toks[t - 2]
                b = toks[t] if typ == 1 else toks[t - 1]
                q = np.uint32(a * V + b)
                ks = sk_keys[typ]
                l = np.int64(sk_dir[typ][a]); h = np.int64(sk_dir[typ][a + 1])
                while l < h:
                    mid = (l + h) >> 1
                    if ks[mid] < q:
                        l = mid + 1
                    else:
                        h = mid
                if l < sk_dir[typ][a + 1] and ks[l] == q:
                    lo = sk_first[typ][l]; hi = sk_first[typ][l + 1]
        ent = sk_ent[typ]
        for j in range(lo, hi):
            w = ent[j, 0]
            if stamp[w] == sid:
                s = slot_of[w]
                X[s, N + 3 + typ] = -np.float32(ent[j, 1]) * _ILPQ
                codes[s, N + 2 + typ] = _skip_rank_bucket(j - lo)


NO_SKIP = (tuple(np.zeros(2, dtype=np.uint32) for _ in range(NSKIP)), tuple(np.zeros(1, dtype=np.uint32) for _ in range(NSKIP)),
           tuple(np.zeros((1, 2), dtype=np.uint16) for _ in range(NSKIP)), tuple(np.zeros(2, dtype=np.uint32) for _ in range(NSKIP)))


@njit(cache=True)
def dense_tail(toks, t, w0, ttype, N, keys, metas, ents, drs, shifts, p1, T2, U2, Dk, C2, out):
    """Reference (slow, independent of the candidate machinery): the tail distribution of the position over the WHOLE
    vocabulary, out[w] = p_N(w | toks[..t]) for ttype 1 (the Kneser-Ney model, by the dense level recursion) or the
    level-2 model for ttype 0. For tests and for checking the decoder."""
    V = p1.shape[0]
    xt = toks[t]
    for w in range(V):
        out[w] = p1[w]
    if ttype == 0:
        if T2[xt] > 0:
            for w in range(V):
                c = np.float64(C2[xt, w]) - Dk[2]
                out[w] = ((c if c > 0 else 0.0) + Dk[2] * U2[xt] * p1[w]) / T2[xt]
        return
    for n in range(2, N + 1):
        L = n - 1
        if t - L + 1 < w0:
            break
        i = _find(keys[n - 2], drs[n - 2], shifts[n - 2], _key(toks, t, L))
        if i < 0:
            continue
        mt = metas[n - 2]; ent = ents[n - 2]
        lo = np.int64(mt[i, 0]); hi = np.int64(mt[i + 1, 0])
        T = np.float64(mt[i, 1]); U = np.float64(hi - lo)
        d = Dk[n]
        for w in range(V):
            out[w] = d * U * out[w] / T
        for j in range(lo, hi):
            if n == N:
                c = np.float64(np.int64(ent[j, n]) | (np.int64(ent[j, n + 1]) << 16))
            else:
                c = np.float64(ent[j, n])
            out[ent[j, 0]] += (c - d) / T


@njit(parallel=True, cache=True)
def cm_batch(arr, starts, T, score_from, cfg, keys, metas, ents, drs, shifts, uni, lq1, p1, T2, U2, Dk, C2, exptab, logtab,
             sk_first, sk_keys, sk_ent, sk_dir, top, topq, Xb, codesb, selb, escfb, candb, tgtb, auxb):
    """Windows arr[s : s + T + 1] for s in starts; position p of a window (token index s + p) predicts arr[s + p + 1]
    from arr[s .. s + p]; positions p >= score_from are written to the output arrays [B, T - score_from, ...].
    auxb[b, i] = (Z, n_tr, log(q(y) / Z) for a tail target else 0, tail type, best tail token, log q of it)."""
    B = starts.shape[0]
    m = cfg[C_M]; N = cfg[C_N]
    V = lq1.shape[0]
    use_cache = cfg[C_CACHE] != 0
    for b in prange(B):
        s0 = starts[b]
        stamp = np.zeros(V, dtype=np.int64); slot_of = np.zeros(V, dtype=np.int32); wst = np.zeros(V, dtype=np.int64)
        wcnt = np.zeros(V, dtype=np.int32); lastp = np.zeros(V, dtype=np.int32); prevocc = np.zeros(T + 1, dtype=np.int32)
        wlist = np.zeros(T + 1, dtype=np.int32); fst = np.zeros(V, dtype=np.int64); fc1 = np.zeros(V, dtype=np.int32)
        fc2 = np.zeros(V, dtype=np.int32); wk = np.zeros((6, 8), dtype=np.int64); ctr = np.zeros(4, dtype=np.int64)
        disc = np.zeros(m, dtype=np.int32); lq = np.zeros((m + 1, N), dtype=np.int64); cnt = np.zeros((m, N), dtype=np.int64)
        src = np.zeros(m, dtype=np.int32); out = np.zeros(8, dtype=np.float64)
        wpl = np.zeros(V, dtype=np.int32)
        cache_reset(ctr)
        for p in range(T):
            t = s0 + p
            if use_cache:
                cache_push(arr, t, s0, cfg[C_CPOL], lq1, wst, wcnt, lastp, prevocc, wlist, wpl, ctr)
            if p < score_from:
                continue
            i = p - score_from
            cm_position(arr, t, s0, arr[t + 1], cfg, keys, metas, ents, drs, shifts, uni, lq1, p1, T2, U2, Dk, C2, exptab, logtab,
                        sk_first, sk_keys, sk_ent, sk_dir,
                        stamp, slot_of, wst, wcnt, lastp, prevocc, wlist, fst, fc1, fc2, wk, ctr,
                        candb[b, i], disc, lq, cnt, src, Xb[b, i], codesb[b, i], selb[b, i], escfb[b, i], out)
            tgtb[b, i] = np.int64(out[2])
            auxb[b, i, 0] = out[0]; auxb[b, i, 1] = out[1]; auxb[b, i, 2] = out[3]; auxb[b, i, 3] = out[4]
            bw, bp = tail_best(np.int64(out[4]), arr[t], np.int64(out[1]), N, ents, wk, uni, p1, Dk, top, topq, stamp, ctr[0], lq[m])
            auxb[b, i, 4] = bw; auxb[b, i, 5] = np.log(bp)


class Features:
    """holds the packed index and produces batches of mixer inputs."""

    def __init__(self, idx, cfg, skip=None):
        from cm_index import pack_levels
        self.idx, self.cfg = idx, cfg
        self.m, self.N, self.V = int(cfg[C_M]), int(cfg[C_N]), int(idx["V"])
        assert self.N == idx["N"], "the mixer's top order must be the index's order (p_N is the model probability)"
        self.L = pack_levels(idx)
        self.tab = (np.ascontiguousarray(idx["uni"]), np.ascontiguousarray(idx["lq1"]), np.ascontiguousarray(idx["p1"]),
                    np.ascontiguousarray(idx["T2"]), np.ascontiguousarray(idx["U2"]), np.array(idx["D"], dtype=np.float64),
                    np.ascontiguousarray(idx["C2"]), EXPTAB, LOGTAB)
        self.top, self.topq = np.ascontiguousarray(idx["top"]), np.ascontiguousarray(idx["topq"])
        assert self.top.shape[1] >= min(self.m + 1, self.V), "the tail's top list must be longer than the candidate set"
        self.skip = skip if skip is not None else NO_SKIP
        assert skip is not None or int(cfg[C_SKIP]) == 0

    def args(self):
        return (self.cfg,) + self.L + self.tab + self.skip

    def batch(self, arr, starts, T, score_from):
        """arr: int64 token stream; returns dict of numpy arrays [B, P, ...] with P = T - score_from."""
        F, NC, NS, FE = dims(self.N)
        B, P, m = len(starts), T - score_from, self.m
        o = {"X": np.zeros((B, P, m, F), dtype=np.float32), "codes": np.zeros((B, P, m, NC), dtype=np.int32),
             "sel": np.zeros((B, P, NS), dtype=np.int32), "escf": np.zeros((B, P, FE), dtype=np.float32),
             "cand": np.zeros((B, P, m), dtype=np.int32), "tgt": np.zeros((B, P), dtype=np.int64),
             "aux": np.zeros((B, P, 6), dtype=np.float64)}
        cm_batch(arr, np.asarray(starts, dtype=np.int64), T, score_from, *self.args(), self.top, self.topq,
                 o["X"], o["codes"], o["sel"], o["escf"], o["cand"], o["tgt"], o["aux"])
        return o

    def dense_tail(self, toks, t, w0, ttype):
        """reference tail distribution over the whole vocabulary at position t (see dense_tail)."""
        out = np.zeros(self.V, dtype=np.float64)
        dense_tail(np.asarray(toks, dtype=np.int64), t, w0, ttype, self.N, *self.L[:5], self.tab[2], self.tab[3], self.tab[4],
                   self.tab[5], self.tab[6], out)
        return out


# --------------------------------------------------------------------------------------------- the mixer
COMPONENTS = ("tok", "h2", "h3", "tu", "ntr", "candw")


class CMHead(nn.Module):
    """Gated log-linear mixer over the candidates of Features.batch (see the module docstring).

    use: which selectors contribute weight sets ("tok", "h2", "h3", "tu", "ntr", "candw"); fmask: 0/1 per input
    (cache / skip inputs off for the count-only arm); bias_cache / bias_skip / bias_tok / bias_rank: bias tables on.
    layers=2: a second mixing layer scales every weight-set family by a factor selected by (n_tr, tu of the longest
    seen context)  [the softmax analogue of a second PAQ mixer: the normalisers of the first layer cancel]."""

    def __init__(self, V, m, N, h2bits=16, h3bits=18, use=("tok", "h2", "tu", "ntr", "candw"), cache=False, skip=False,
                 bias_tok=True, bias_rank=True, layers=1, lean=False):
        super().__init__()
        F, NC, NS, FE = dims(N)
        self.V, self.m, self.N, self.F, self.FE = V, m, N, F, FE
        self.use = tuple(use)
        self.lean = bool(lean)                       # (with Features built with lean=1: level inputs below N are zero)
        self.cache, self.skipf, self.bias_tok, self.bias_rank, self.layers = bool(cache), bool(skip), bool(bias_tok), bool(bias_rank), int(layers)
        fm = torch.ones(F)
        if not cache:
            fm[N:N + 3] = 0
        if not skip:
            fm[N + 3:] = 0
        self.register_buffer("fmask", fm)
        emb = lambda n, d, sparse=False: nn.Embedding(n, d, sparse=sparse)
        self.w0 = nn.Parameter(torch.zeros(F)); self.u0 = nn.Parameter(torch.zeros(FE + 1))
        with torch.no_grad():
            self.w0[N - 1] = 1.0                       # start as the count model: z = log p_N(w), e = log(tail mass)
            self.u0[0] = 1.0
        self.Wtok, self.Utok = emb(V, F, True), emb(V, FE + 1, True)
        self.Wh2, self.Uh2 = emb(1 << h2bits, F, True), emb(1 << h2bits, FE + 1, True)
        self.Wh3, self.Uh3 = emb(1 << h3bits, F, True), emb(1 << h3bits, FE + 1, True)
        self.Wtu = nn.ModuleList([emb(NTU, F) for _ in range(N - 1)]); self.Utu = nn.ModuleList([emb(NTU, FE + 1) for _ in range(N - 1)])
        self.Wntr, self.Untr = emb(N + 1, F), emb(N + 1, FE + 1)
        self.Wc = emb((N + 1) * 16, F)
        self.Wcw = emb(V, 3, True)                    # cache inputs: weight set selected by the candidate token
        self.Btok = emb(V, 1, True)
        self.A = nn.ModuleList([emb(NTU * 16, 1) for _ in range(N - 1)])
        self.Bd = emb((N + 1) * 16, 1)
        self.Bc = emb(27, 1)
        self.Bs = nn.ModuleList([emb(8, 1) for _ in range(NSKIP)])
        self.R = nn.Parameter(torch.zeros(m))
        self.n_fam = 3 + (N - 1) + 1                   # tok, h2, h3, tu_2..tu_N, ntr
        self.V2 = emb((N + 1) * NTU, 2 * self.n_fam) if self.layers == 2 else None
        for mod in self.modules():
            if isinstance(mod, nn.Embedding):
                nn.init.zeros_(mod.weight)

    def sparse_params(self):
        return [p for n, p in self.named_parameters() if n.split(".")[0] in ("Wtok", "Utok", "Wh2", "Uh2", "Wh3", "Uh3", "Btok", "Wcw")]

    def dense_params(self):
        sp = {id(p) for p in self.sparse_params()}
        return [p for p in self.parameters() if id(p) not in sp]

    def _families(self, sel):
        """per-position weight-set families: list of (W [B, F], U [B, FE + 1]) in the order tok, h2, h3, tu.., ntr."""
        N = self.N
        z = lambda W, U, on, i: (W(i), U(i)) if on else (None, None)
        fam = [z(self.Wtok, self.Utok, "tok" in self.use, sel[:, 0]), z(self.Wh2, self.Uh2, "h2" in self.use, sel[:, 1]),
               z(self.Wh3, self.Uh3, "h3" in self.use, sel[:, 2])]
        for k in range(N - 1):
            fam.append(z(self.Wtu[k], self.Utu[k], "tu" in self.use, sel[:, 3 + k]))
        fam.append(z(self.Wntr, self.Untr, "ntr" in self.use, sel[:, N + 2]))
        return fam

    def gate_index(self, sel):
        """second-layer selector: (n_tr, tu code of the longest seen context)."""
        N = self.N
        tu = sel[:, 3:3 + N - 1]
        top = torch.zeros_like(sel[:, 0])
        for k in range(N - 1):
            top = torch.where(tu[:, k] > 0, tu[:, k], top)
        return sel[:, N + 2] * NTU + top

    def weights(self, sel):
        """Wpos [B, F], Upos [B, FE + 1]."""
        B = sel.shape[0]
        W = self.w0.expand(B, -1); U = self.u0.expand(B, -1)
        fam = self._families(sel)
        if self.layers == 2:
            g = 1.0 + self.V2(self.gate_index(sel))
        for i, (w, u) in enumerate(fam):
            if w is None:
                continue
            if self.layers == 2:
                w = w * g[:, i:i + 1]; u = u * g[:, self.n_fam + i:self.n_fam + i + 1]
            W = W + w; U = U + u
        return W, U

    def forward(self, X, codes, sel, escf):
        """X [B, m, F], codes [B, m, NC], sel [B, NS], escf [B, FE] -> logits [B, m + 1] (last = ESCAPE)."""
        N = self.N
        W, U = self.weights(sel)
        Wf = W[:, None, :]
        if "candw" in self.use:
            Wf = Wf + self.Wc(codes[..., N])
        z = (Wf * (X * self.fmask)).sum(-1)
        if not self.lean:
            for k in range(N - 1):
                z = z + self.A[k](codes[..., 1 + k])[..., 0]
        z = z + self.Bd(codes[..., N])[..., 0]
        if self.bias_tok:
            z = z + self.Btok(codes[..., 0])[..., 0]
        if self.cache:
            z = z + self.Bc(codes[..., N + 1])[..., 0]
            z = z + (self.Wcw(codes[..., 0]) * X[..., N:N + 3]).sum(-1)
        if self.skipf:
            for k in range(NSKIP):
                z = z + self.Bs[k](codes[..., N + 2 + k])[..., 0]
        if self.bias_rank:
            z = z + self.R
        e = (U[:, :self.FE] * escf).sum(-1) + U[:, self.FE]
        return torch.cat([z, e[:, None]], -1)

    def logp(self, batch):
        """batch: dict from Features.batch (numpy). Returns dict of tensors over the flattened positions:
        lp (exact log P(y), float64), in_head, pesc, head_tok (argmax over the candidates)."""
        m = self.m
        t = lambda a, dt=None: torch.from_numpy(a.reshape((-1,) + a.shape[2:]))
        X, codes, sel, escf = t(batch["X"]), t(batch["codes"]), t(batch["sel"]), t(batch["escf"])
        tgt, aux, cand = t(batch["tgt"]), t(batch["aux"]), t(batch["cand"])
        ls = torch.log_softmax(self.forward(X, codes, sel, escf).double(), -1)
        lp_head = ls.gather(1, tgt[:, None])[:, 0]
        lp = lp_head + aux[:, 2]                         # aux[:, 2] = log(q2(y) / Z2) for a tail target, else 0
        bi = ls[:, :m].argmax(-1)
        head_tok = cand.gather(1, bi[:, None].long())[:, 0].long()
        best = ls[:, :m].max(-1).values
        tail_lp = ls[:, m] + aux[:, 5] - aux[:, 0].log()   # log P of the best tail token
        need = ls[:, m] > best                             # only then can a tail token be the argmax
        exact_tok = torch.where(need & (tail_lp > best), aux[:, 4].long(), head_tok)
        return {"lp": lp, "nll_head": -lp_head, "in_head": tgt < m, "pesc": ls[:, m].exp(), "head_tok": head_tok,
                "best_head_lp": best, "lesc": ls[:, m], "exact_tok": exact_tok, "need_tail": need, "tail_lp": tail_lp}


def from_arrays(W, fl, V, m, N, h2bits, h3bits, cache, skip):
    """the PyTorch reference model (float64) holding the weight arrays of cm_train / cm_infer (flags fl as
    cm_train.make_flags)."""
    use = tuple(f for i, f in enumerate(COMPONENTS) if fl[i])
    model = CMHead(V, m, N, h2bits=h2bits, h3bits=h3bits, use=use, cache=cache, skip=skip, bias_tok=True, bias_rank=True,
                   layers=2 if fl[6] else 1, lean=bool(fl[11]) if len(fl) > 11 else False).double()
    t = lambda a: torch.from_numpy(np.array(a, dtype=np.float64))
    with torch.no_grad():
        model.w0.copy_(t(W["w0"])); model.u0.copy_(t(W["u0"])); model.R.copy_(t(W["R"]))
        for name in ("Wtok", "Utok", "Wh2", "Uh2", "Wh3", "Uh3", "Wntr", "Untr", "Wc"):
            getattr(model, name).weight.copy_(t(W[name]))
        for k in range(N - 1):
            model.Wtu[k].weight.copy_(t(W["Wtu"][k])); model.Utu[k].weight.copy_(t(W["Utu"][k]))
            model.A[k].weight.copy_(t(W["A"][k])[:, None])
        for k in range(NSKIP):
            model.Bs[k].weight.copy_(t(W["Bs"][k])[:, None])
        model.Btok.weight.copy_(t(W["Btok"])[:, None]); model.Bd.weight.copy_(t(W["Bd"])[:, None]); model.Bc.weight.copy_(t(W["Bc"])[:, None])
        model.Wcw.weight.copy_(t(W["Wcw"]))
        if fl[6]:
            model.V2.weight.copy_(t(W["G"]) - 1.0)
    return model


def export_weights(model):
    """flat float64 arrays for cm_infer (masks applied; second layer folded in is NOT possible, so layers must be 1
    or the gates are exported separately)."""
    N, F, FE = model.N, model.F, model.FE
    g = lambda t: t.detach().double().numpy().copy()
    fm = g(model.fmask)
    on = lambda name: name in model.use
    zW = lambda e: g(e.weight) * fm
    W = {"w0": g(model.w0) * fm, "u0": g(model.u0),
         "Wtok": zW(model.Wtok) * on("tok"), "Utok": g(model.Utok.weight) * on("tok"),
         "Wh2": zW(model.Wh2) * on("h2"), "Uh2": g(model.Uh2.weight) * on("h2"),
         "Wh3": zW(model.Wh3) * on("h3"), "Uh3": g(model.Uh3.weight) * on("h3"),
         "Wtu": np.stack([zW(e) for e in model.Wtu]) * on("tu"), "Utu": np.stack([g(e.weight) for e in model.Utu]) * on("tu"),
         "Wntr": zW(model.Wntr) * on("ntr"), "Untr": g(model.Untr.weight) * on("ntr"),
         "Wc": zW(model.Wc) * on("candw"), "Wcw": g(model.Wcw.weight) * float(model.cache),
         "Btok": g(model.Btok.weight)[:, 0] * float(model.bias_tok),
         "A": np.stack([g(e.weight)[:, 0] for e in model.A]) * float(not model.lean), "Bd": g(model.Bd.weight)[:, 0],
         "Bc": g(model.Bc.weight)[:, 0] * float(model.cache),
         "Bs": np.stack([g(e.weight)[:, 0] for e in model.Bs]) * float(model.skipf),
         "R": g(model.R) * float(model.bias_rank),
         "G": (g(model.V2.weight) + 1.0) if model.layers == 2 else np.ones(((N + 1) * NTU, 2 * model.n_fam))}
    return {k: np.ascontiguousarray(v) for k, v in W.items()}


def reference_greedy(model, feat, idx, toks, P):
    """exact greedy token of the PyTorch reference model at every generated position of toks (teacher forced along
    toks; the first P tokens are the prompt). The best tail token is found by brute force over the vocabulary from the
    dense reference tail distribution (Features.dense_tail). Returns a list of
    (head-only token, exact token, |log P(best tail token) - log P(best candidate)|, log P(best tail token), tail type)."""
    n = len(toks)
    arr = np.concatenate([np.asarray(toks, dtype=np.int64), [0]])
    b = feat.batch(arr, np.array([0]), n, P - 1)
    with torch.no_grad():
        r = model.logp(b)
    out = []
    for i in range(n - P + 1):
        cand = b["cand"][0, i]
        ttype = int(b["aux"][0, i, 3])
        q = feat.dense_tail(arr, P - 1 + i, 0, ttype)
        q[cand] = -1
        tt = int(np.argmax(q))
        ptail = float(r["lesc"][i]) + np.log(q[tt]) - np.log(b["aux"][0, i, 0])
        bh = float(r["best_head_lp"][i])
        out.append((int(r["head_tok"][i]), tt if ptail > bh else int(r["head_tok"][i]), abs(ptail - bh), ptail, ttype))
    return out


def reference_check(model, feat, idx, toks, P, head_only=False):
    """number of generated positions of toks (a compiled decoder's output, prompt = first P tokens) whose token is NOT
    the PyTorch reference model's greedy token. A position passes when the token equals the reference token, when the
    best tail token and the best candidate are tied within 1e-9 nat, or when the emitted tail token has the same tail
    probability as the brute-force maximum within 1e-12 (an exact tie between two tail tokens)."""
    n = len(toks)
    arr = np.concatenate([np.asarray(toks, dtype=np.int64), [0]])
    b = feat.batch(arr, np.array([0]), n, P - 1)
    with torch.no_grad():
        r = model.logp(b)
    bad = 0
    for i in range(n - P):
        tok = int(toks[P + i])
        ht = int(r["head_tok"][i])
        if head_only:
            bad += int(tok != ht)
            continue
        cand = b["cand"][0, i]
        q = feat.dense_tail(arr, P - 1 + i, 0, int(b["aux"][0, i, 3]))
        qs = q.copy()
        qs[cand] = -1
        tt = int(np.argmax(qs))
        ptail = float(r["lesc"][i]) + np.log(qs[tt]) - np.log(b["aux"][0, i, 0])
        bh = float(r["best_head_lp"][i])
        ref = tt if ptail > bh else ht
        if tok == ref or abs(ptail - bh) < 1e-9:
            continue
        if ptail > bh and tok not in cand.tolist() and q[tok] >= qs[tt] * (1 - 1e-12):
            continue
        bad += 1
    return bad
