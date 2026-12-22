"""Bitwise context mixing over a binary code tree (worker n7, IDEAS_ROUND3 N7 form B).

Model. Every token has a B-bit code (B = ceil(log2 V); code = code_of[token], by default the token id). The next token
is predicted by B binary decisions down the code tree: at the node with code prefix p of depth d the model outputs
  q = sigmoid( sum_j W[j] * a_j + bias ),            P(next bit = 1 | prefix, context) = q,
and P(token | context) is the product of the B branch probabilities: a proper distribution over the vocabulary by
construction (no candidate set, no ESCAPE, no tail). A node whose right subtree holds no token (codes >= V) is
skipped (left with probability 1).
Inputs a_j of a node (L / R = the token sets under its left / right child):
  a_1..a_N   log( P_k(R) / P_k(L) ),  P_k(S) = sum over S of the level-k Kneser-Ney distribution of the index
             (cm_index.py: raw counts at level N, continuation counts below). From token-sorted successor lists with
             cumulative counts (build_bit_index) P_k(S) = (n_k(S) - D_k u_k(S)) / T_k + backoff_k * P_{k-1}(S) costs one
             binary search per level and node: n_k(S) = total level-k count inside S, u_k(S) = number of distinct
             successors inside S. With weight 1 on a_N and 0 elsewhere (the initial weights) q = P_N(R) / (P_N(L) + P_N(R))
             and the model IS the order-N Kneser-Ney model.
  a_{N+1}    window cache: log( (P_N(R) + r c(R)) / (P_N(L) + r c(L)) ) - a_N,  c(S) = occurrences of tokens of S in the
             window so far, r = lam[0] / window length (the log-odds change of a linear interpolation with the window's
             unigram distribution); 0 if the window holds no token of the node.
  a_{N+2}    the same with the tokens that followed the current token earlier in the window (lam[1] / their number),
  a_{N+3}    and with those that followed the current two tokens (lam[2] / their number).
Weight sets ("selected by small contexts", summed as in form A): the weight vector of a node is the sum of one row from
each enabled family of one table Wt [rows, F + 1] (F weights and a bias):
  const | depth | node id (depth <= DN) | per order k: state of the node (count bucket of n_k, which side is empty)
  x depth class | per order k: state of the context (bucketed T_k, U_k: cm_index.tu_code) x depth class |
  highest order with a successor inside the node x depth | cache states (three, as the node states) x depth class |
  current token x depth class | class of the current token (the top CB bits of its code) x node id (depth < CD) |
  class of the token before it x node id (depth < CD).
  A family whose state is 0 at a node (no successor of that order inside the node, context unseen, no cache token
  inside the node) selects no row: state 0 is the baseline the other families already cover.
Everything at position t reads tokens w0..t of the window only: causal by construction.

Exact greedy decoding: best-first search over the tree (a max-heap of open nodes by path log probability; the first
leaf popped is the argmax; exact ties are resolved to the lowest token id as np.argmax does).

Numba: bit_ctx, node_feat, node_rows, node_logit, all_logps (every token: tests), best_first, descend, _bit_pass
(one-pass online Adagrad trainer / evaluator), bit_generate (decoder). PyTorch: BitRef (dense reference model).
"""
import json
import math
import os
import numpy as np
from numba import njit
from tiny_infer import _key
from cm_cache_guard import guard
guard(__file__, ("tiny_infer.py", "cm_index.py", "cm_head.py"))
from cm_index import cnt_col, NTU  # noqa: E402
from cm_head import _find, _cbucket  # noqa: E402

NST = 48                       # node states: 3 * count bucket (0..15) + (0: both sides, 1: left empty, 2: right empty)
NDC = 3                        # depth classes: (3 * depth) // B
NFAM = 12
FAMILIES = ("const", "depth", "node", "st", "tu", "top", "cu", "cf", "cf2", "tok", "cls", "cls1")
K_N, K_V, K_B, K_CACHE, K_DN, K_CB, K_CD = range(7)


# ------------------------------------------------------------------------------------------------ index
def build_bit_index(idx, code_of=None, verbose=False):
    """token-sorted successor lists of a cm index. Per order n = 2..N (same context order and row ranges as
    idx['levels'][n]): stok uint16 [E] the codes of each context's successors in increasing order; gcum uint32 [E + 1]
    cumulative level-n counts in that order (gcum[0] = 0). c1 float64 [V + 1]: cumulative level-1 probabilities in
    code order. code_of / tok_of: token <-> code."""
    V, N = int(idx["V"]), int(idx["N"])
    B = max(1, int(math.ceil(math.log2(V))))
    code_of = np.arange(V, dtype=np.int64) if code_of is None else np.asarray(code_of, dtype=np.int64)
    tok_of = np.argsort(code_of).astype(np.int64)
    assert (code_of[tok_of] == np.arange(V)).all(), "code_of must be a permutation of 0..V-1"
    c1 = np.zeros(V + 1, dtype=np.float64)
    c1[1:] = np.cumsum(np.asarray(idx["p1"], dtype=np.float64)[tok_of])
    bidx = {"N": N, "V": V, "B": B, "code_of": code_of, "tok_of": tok_of, "c1": c1, "stok": {}, "gcum": {}}
    for n in range(2, N + 1):
        lv = idx["levels"][n]
        ent, meta = lv["ent"], lv["meta"]
        first = np.asarray(meta[:, 0]).astype(np.int64)
        E, C = int(first[-1]), len(first) - 1
        code = code_of[np.asarray(ent[:, 0]).astype(np.int64)]
        ctx = np.repeat(np.arange(C, dtype=np.int64), np.diff(first))
        o = np.argsort(ctx * V + code, kind="stable")
        del ctx
        col = cnt_col(n, n, N)
        cnt = np.asarray(ent[:, col]).astype(np.int64)
        if n == N:
            cnt += np.asarray(ent[:, col + 1]).astype(np.int64) << 16
        g = np.zeros(E + 1, dtype=np.int64)
        np.cumsum(cnt[o], out=g[1:])
        assert g[-1] < 2 ** 32
        assert (g[first[1:]] - g[first[:-1]] == np.asarray(meta[:-1, 1]).astype(np.int64)).all(), "counts do not add up to T"
        bidx["stok"][n] = code[o].astype(np.uint16)
        bidx["gcum"][n] = g.astype(np.uint32)
        del o, cnt, g, code
        if verbose:
            print("bit index level", n, "entries", E, flush=True)
    return bidx


def bit_index_bytes(bidx):
    return int(bidx["c1"].nbytes + sum(a.nbytes for a in bidx["stok"].values()) + sum(a.nbytes for a in bidx["gcum"].values()))


def save_bit_index(bidx, path):
    os.makedirs(path, exist_ok=True)
    for k in ("code_of", "tok_of", "c1"):
        np.save(os.path.join(path, k + ".npy"), bidx[k])
    for n in bidx["stok"]:
        np.save(os.path.join(path, f"L{n}_stok.npy"), bidx["stok"][n])
        np.save(os.path.join(path, f"L{n}_gcum.npy"), bidx["gcum"][n])
    json.dump({"N": bidx["N"], "V": bidx["V"], "B": bidx["B"]}, open(os.path.join(path, "meta.json"), "w"))


def load_bit_index(path, mmap=False, concat=False):
    """concat=True (not with mmap): the lists of all orders are read into two arrays, SK (codes) and GC (cumulative
    counts; one more entry per order), the per-order arrays are views of them (no second copy); sbase[n] = offset of
    order n. This is the layout the fast decoder reads (cm_bit_fast.prepare_fast)."""
    m = json.load(open(os.path.join(path, "meta.json")))
    bidx = {"N": m["N"], "V": m["V"], "B": m["B"], "stok": {}, "gcum": {}}
    for k in ("code_of", "tok_of", "c1"):
        bidx[k] = np.load(os.path.join(path, k + ".npy"))
    if concat:
        assert not mmap
        files = {n: np.load(os.path.join(path, f"L{n}_stok.npy"), mmap_mode="r") for n in range(2, m["N"] + 1)}
        sbase = np.zeros(8, dtype=np.int64)
        E = 0
        for n in range(2, m["N"] + 1):
            sbase[n] = E
            E += len(files[n])
        SK = np.zeros(E, dtype=np.uint16); GC = np.zeros(E + m["N"] - 1, dtype=np.uint32)
        for n in range(2, m["N"] + 1):
            e = len(files[n])
            SK[sbase[n]:sbase[n] + e] = files[n]
            GC[sbase[n] + n - 2:sbase[n] + n - 2 + e + 1] = np.load(os.path.join(path, f"L{n}_gcum.npy"), mmap_mode="r")
            bidx["stok"][n] = SK[sbase[n]:sbase[n] + e]
            bidx["gcum"][n] = GC[sbase[n] + n - 2:sbase[n] + n - 2 + e + 1]
        bidx.update(SK=SK, GC=GC, sbase=sbase)
        return bidx
    for n in range(2, m["N"] + 1):
        bidx["stok"][n] = np.load(os.path.join(path, f"L{n}_stok.npy"), mmap_mode="r" if mmap else None)
        bidx["gcum"][n] = np.load(os.path.join(path, f"L{n}_gcum.npy"), mmap_mode="r" if mmap else None)
    return bidx


def layout(N, V, B, DN, use, cache, CB=6, CD=6):
    """offsets of the weight-set families in the weight table (-1: family off) and the number of rows."""
    use = set(use) | {"const"}
    assert use <= set(FAMILIES), f"unknown family in {use}"
    if not cache:
        use -= {"cu", "cf", "cf2"}
    size = {"const": 1, "depth": B, "node": 2 ** (DN + 1), "st": (N - 1) * NDC * NST, "tu": (N - 1) * NDC * NTU,
            "top": (N + 1) * B, "cu": NDC * NST, "cf": NDC * NST, "cf2": NDC * NST, "tok": V * NDC,
            "cls": 2 ** (CB + CD), "cls1": 2 ** (CB + CD)}
    off = np.full(NFAM, -1, dtype=np.int64)
    R = 0
    for i, f in enumerate(FAMILIES):
        if f in use:
            off[i] = R
            R += size[f]
    return off, R


# ------------------------------------------------------------------------------------------------ compiled model
@njit(cache=True)
def bit_ctx(toks, t, w0, N, keys, metas, drs, shifts, Dk, cx, fx):
    """the index contexts of position t. cx[n] = [first entry, end, seen, tu code], fx[n] = [1 / T, backoff weight, D]
    for the orders n = 2..N (context = the n - 1 tokens ending at t, inside the window)."""
    for n in range(2, N + 1):
        L = n - 1
        cx[n, 0] = 0; cx[n, 1] = 0; cx[n, 2] = 0; cx[n, 3] = 0
        if t - L + 1 >= w0:
            i = _find(keys[n - 2], drs[n - 2], shifts[n - 2], _key(toks, t, L))
            if i >= 0:
                mt = metas[n - 2]
                f = np.int64(mt[i, 0]); e = np.int64(mt[i + 1, 0])
                T = np.float64(mt[i, 1])
                cx[n, 0] = f; cx[n, 1] = e; cx[n, 2] = 1; cx[n, 3] = np.int64(mt[i, 2]) >> 16
                fx[n, 0] = 1.0 / T; fx[n, 1] = Dk[n] * (e - f) / T; fx[n, 2] = Dk[n]


@njit(cache=True)
def ctx_classes(toks, t, w0, cfg, code_of, cx):
    """cx[0, 0] = class of the current token (the top CB bits of its code), cx[0, 1] = class of the token before it
    (-1 at the start of the window)."""
    sh = cfg[K_B] - cfg[K_CB]
    cx[0, 0] = code_of[toks[t]] >> sh
    cx[0, 1] = (code_of[toks[t - 1]] >> sh) if t - 1 >= w0 else -1


@njit(cache=True)
def win_add(code, B, wn, delta):
    """add (delta = 1) or remove (-1) a token from the window's node counts (wn[h], h = heap id of a tree node;
    wn[1] = number of tokens in the window, wn[2^B + code] = occurrences of the token)."""
    h = (1 << B) | code
    while h >= 1:
        wn[h] += delta
        h >>= 1


@njit(cache=True)
def followers(toks, t, w0, code_of, prevocc, fcode, f2code, pn):
    """codes (sorted, with repeats) of the tokens that followed toks[t] earlier in the window (fcode[:pn[0]]) and of
    those that followed (toks[t-1], toks[t]) (f2code[:pn[1]]). prevocc[p - w0] = previous position of toks[p] or -1."""
    nf = 0; nf2 = 0
    q = prevocc[t - w0]
    has_prev = t - 1 >= w0
    while q >= 0:
        c = code_of[toks[q + 1]]
        i = nf
        while i > 0 and fcode[i - 1] > c:
            fcode[i] = fcode[i - 1]
            i -= 1
        fcode[i] = c
        nf += 1
        if has_prev and q - 1 >= w0 and toks[q - 1] == toks[t - 1]:
            i = nf2
            while i > 0 and f2code[i - 1] > c:
                f2code[i] = f2code[i - 1]
                i -= 1
            f2code[i] = c
            nf2 += 1
        q = prevocc[q - w0]
    pn[0] = nf; pn[1] = nf2


@njit(cache=True)
def node_feat(d, p, cfg, lam, c1, stoks, gcums, cx, fx, pa, pb, wn, fcode, f2code, pn, pm, a, sv):
    """mixer inputs a[0..N+3) and states of the node of depth d with code prefix p. pa[n], pb[n]: the part of the
    level-n list (n = 2..N), of the follower list (N + 1) and of the bigram-follower list (N + 2) inside the node;
    pm[n]: its split point (left child [pa, pm), right child [pm, pb)). sv[0] = highest order with a successor in the
    node, sv[1] = window state, sv[n] = level-n state, sv[N + 1], sv[N + 2] = follower states.
    Returns 1 if the right subtree holds no token (the node is skipped), else 0."""
    N = cfg[K_N]; V = cfg[K_V]; B = cfg[K_B]
    s = B - d
    lo_c = p << s
    mid = lo_c + (1 << (s - 1))
    hi_c = lo_c + (1 << s)
    if mid >= V:
        for n in range(2, N + 3):
            pm[n] = pb[n]
        return 1
    if hi_c > V:
        hi_c = V
    PL = c1[mid] - c1[lo_c]
    PR = c1[hi_c] - c1[mid]
    al = math.log(PR / PL)
    a[0] = al
    top = 1
    for n in range(2, N + 1):
        st = 0
        lo = pa[n]; hi = pb[n]
        x = lo
        if cx[n, 2] != 0:
            if hi > lo:
                sk = stoks[n - 2]
                y = hi
                while x < y:
                    m_ = (x + y) >> 1
                    if sk[m_] < mid:
                        x = m_ + 1
                    else:
                        y = m_
                g = gcums[n - 2]
                gm = np.int64(g[x])
                nL = gm - np.int64(g[lo]); nR = np.int64(g[hi]) - gm
                D = fx[n, 2]
                PL = (nL - D * (x - lo)) * fx[n, 0] + fx[n, 1] * PL
                PR = (nR - D * (hi - x)) * fx[n, 0] + fx[n, 1] * PR
                al = math.log(PR / PL)
                st = 3 * _cbucket(nL + nR) + (1 if nL == 0 else (2 if nR == 0 else 0))
                top = n
            else:
                PL *= fx[n, 1]; PR *= fx[n, 1]
        pm[n] = x
        a[n - 1] = al
        sv[n] = st
    sv[0] = top
    cu = 0; cf = 0; cf2 = 0
    a[N] = 0.0; a[N + 1] = 0.0; a[N + 2] = 0.0
    pm[N + 1] = pa[N + 1]; pm[N + 2] = pa[N + 2]
    if cfg[K_CACHE] != 0:
        h = (1 << d) | p
        nwL = wn[2 * h]; nwR = wn[2 * h + 1]
        if nwL + nwR > 0:
            r = lam[0] / wn[1]
            a[N] = math.log((PR + r * nwR) / (PL + r * nwL)) - al
            cu = 3 * _cbucket(nwL + nwR) + (1 if nwL == 0 else (2 if nwR == 0 else 0))
        lo = pa[N + 1]; hi = pb[N + 1]
        if hi > lo:
            x = lo
            while x < hi and fcode[x] < mid:
                x += 1
            r = lam[1] / pn[0]
            a[N + 1] = math.log((PR + r * (hi - x)) / (PL + r * (x - lo))) - al
            cf = 3 * _cbucket(hi - lo) + (1 if x == lo else (2 if x == hi else 0))
            pm[N + 1] = x
        lo = pa[N + 2]; hi = pb[N + 2]
        if hi > lo:
            x = lo
            while x < hi and f2code[x] < mid:
                x += 1
            r = lam[2] / pn[1]
            a[N + 2] = math.log((PR + r * (hi - x)) / (PL + r * (x - lo))) - al
            cf2 = 3 * _cbucket(hi - lo) + (1 if x == lo else (2 if x == hi else 0))
            pm[N + 2] = x
    sv[1] = cu; sv[N + 1] = cf; sv[N + 2] = cf2
    return 0


@njit(cache=True)
def node_rows(d, p, cfg, off, xt, cx, sv, rows):
    """rows of the weight table selected at this node (one per enabled family). Returns their number."""
    N = cfg[K_N]; B = cfg[K_B]
    dc = (3 * d) // B
    k = 0
    rows[k] = off[0]; k += 1
    if off[1] >= 0:
        rows[k] = off[1] + d; k += 1
    if off[2] >= 0:
        rows[k] = off[2] + (((1 << d) | p) if d <= cfg[K_DN] else 0); k += 1
    if off[3] >= 0:
        for n in range(2, N + 1):
            if sv[n] != 0:
                rows[k] = off[3] + ((n - 2) * NDC + dc) * NST + sv[n]; k += 1
    if off[4] >= 0:
        for n in range(2, N + 1):
            if cx[n, 3] != 0:
                rows[k] = off[4] + ((n - 2) * NDC + dc) * NTU + cx[n, 3]; k += 1
    if off[5] >= 0:
        rows[k] = off[5] + sv[0] * B + d; k += 1
    if off[6] >= 0 and sv[1] != 0:
        rows[k] = off[6] + dc * NST + sv[1]; k += 1
    if off[7] >= 0 and sv[N + 1] != 0:
        rows[k] = off[7] + dc * NST + sv[N + 1]; k += 1
    if off[8] >= 0 and sv[N + 2] != 0:
        rows[k] = off[8] + dc * NST + sv[N + 2]; k += 1
    if off[9] >= 0:
        rows[k] = off[9] + xt * NDC + dc; k += 1
    if d < cfg[K_CD]:
        if off[10] >= 0:
            rows[k] = off[10] + (cx[0, 0] << cfg[K_CD]) + ((1 << d) | p); k += 1
        if off[11] >= 0 and cx[0, 1] >= 0:
            rows[k] = off[11] + (cx[0, 1] << cfg[K_CD]) + ((1 << d) | p); k += 1
    return k


@njit(cache=True)
def node_logit(F, Wt, rows, k, a):
    z = 0.0
    for s in range(k):
        w = Wt[rows[s]]
        z += w[F]
        for j in range(F):
            z += w[j] * a[j]
    return z


@njit(cache=True)
def _lsig(z):
    """log sigmoid(z)"""
    if z >= 0:
        return -math.log1p(math.exp(-z))
    return z - math.log1p(math.exp(z))


@njit(cache=True)
def _root(cfg, cx, pn, pa, pb):
    N = cfg[K_N]
    for n in range(2, N + 1):
        pa[n] = cx[n, 0]; pb[n] = cx[n, 1]
    pa[N + 1] = 0; pb[N + 1] = pn[0]
    pa[N + 2] = 0; pb[N + 2] = pn[1]


@njit(cache=True)
def all_logps(cfg, off, lam, xt, c1, stoks, gcums, cx, fx, wn, fcode, f2code, pn, Wt, tok_of, out):
    """log P(token | context) for every token (out[token]): a walk over the whole tree with the functions the trainer
    and the decoder use (tests, checks)."""
    N = cfg[K_N]; V = cfg[K_V]; B = cfg[K_B]
    F = N + 3
    SPA = np.zeros((B + 1, 8), dtype=np.int64); SPB = np.zeros((B + 1, 8), dtype=np.int64)
    SLP = np.zeros(B + 1, dtype=np.float64); SP = np.zeros(B + 1, dtype=np.int64); SS = np.zeros(B + 1, dtype=np.int64)
    pm = np.zeros(8, dtype=np.int64); a = np.zeros(F, dtype=np.float64); sv = np.zeros(8, dtype=np.int64)
    rows = np.zeros(32, dtype=np.int64)
    _root(cfg, cx, pn, SPA[0], SPB[0])
    d = 0
    SS[0] = 0                                    # 0: not expanded, 1: left child done, 2: both done
    lpl = np.zeros(B + 1, dtype=np.float64); lpr = np.zeros(B + 1, dtype=np.float64)
    forced = np.zeros(B + 1, dtype=np.int64)
    SPM = np.zeros((B + 1, 8), dtype=np.int64)
    while d >= 0:
        if d == B:
            out[tok_of[SP[d]]] = SLP[d]
            d -= 1
            continue
        if SS[d] == 0:
            fo = node_feat(d, SP[d], cfg, lam, c1, stoks, gcums, cx, fx, SPA[d], SPB[d], wn, fcode, f2code, pn, SPM[d], a, sv)
            forced[d] = fo
            if fo == 0:
                k = node_rows(d, SP[d], cfg, off, xt, cx, sv, rows)
                z = node_logit(F, Wt, rows, k, a)
                lpr[d] = _lsig(z); lpl[d] = lpr[d] - z
            else:
                lpl[d] = 0.0
            SS[d] = 1
            for n in range(2, N + 3):
                SPA[d + 1, n] = SPA[d, n]; SPB[d + 1, n] = SPM[d, n]
            SP[d + 1] = SP[d] << 1; SLP[d + 1] = SLP[d] + lpl[d]; SS[d + 1] = 0
            d += 1
        elif SS[d] == 1 and forced[d] == 0:
            SS[d] = 2
            for n in range(2, N + 3):
                SPA[d + 1, n] = SPM[d, n]; SPB[d + 1, n] = SPB[d, n]
            SP[d + 1] = (SP[d] << 1) | 1; SLP[d + 1] = SLP[d] + lpr[d]; SS[d + 1] = 0
            d += 1
        else:
            d -= 1
    return V


@njit(cache=True)
def best_first(cfg, off, lam, xt, c1, stoks, gcums, cx, fx, wn, fcode, f2code, pn, Wt, tok_of,
               heap, plp, ph, pd, ppa, ppb, pm, a, sv, rows, res):
    """the most probable token (exact; the lowest token id among exact ties). res[0] = its log probability,
    res[1] = number of nodes evaluated."""
    N = cfg[K_N]; B = cfg[K_B]
    F = N + 3
    plp[0] = 0.0; ph[0] = 1; pd[0] = 0
    _root(cfg, cx, pn, ppa[0], ppb[0])
    npool = 1; hn = 1
    heap[0] = 0
    best = -1; bestlp = 0.0
    nexp = 0
    leaf0 = 1 << B
    while hn > 0:
        e = heap[0]
        v = plp[e]
        if best >= 0 and v < bestlp:
            break
        hn -= 1                                   # pop
        if hn > 0:
            last = heap[hn]
            i = 0
            lv = plp[last]
            while True:
                c = 2 * i + 1
                if c >= hn:
                    break
                if c + 1 < hn and plp[heap[c + 1]] > plp[heap[c]]:
                    c += 1
                if plp[heap[c]] <= lv:
                    break
                heap[i] = heap[c]
                i = c
            heap[i] = last
        d = pd[e]
        if d == B:
            tk = tok_of[ph[e] - leaf0]
            if best < 0:
                best = tk; bestlp = v
            elif tk < best:
                best = tk
            continue
        h = ph[e]
        fo = node_feat(d, h - (1 << d), cfg, lam, c1, stoks, gcums, cx, fx, ppa[e], ppb[e], wn, fcode, f2code, pn, pm, a, sv)
        nexp += 1
        lpl = 0.0; lpr = 0.0
        if fo == 0:
            k = node_rows(d, h - (1 << d), cfg, off, xt, cx, sv, rows)
            z = node_logit(F, Wt, rows, k, a)
            lpr = _lsig(z); lpl = lpr - z
        for side in range(2 - fo):
            j = npool
            npool += 1
            if side == 0:
                plp[j] = v + lpl; ph[j] = 2 * h
                for n in range(2, N + 3):
                    ppa[j, n] = ppa[e, n]; ppb[j, n] = pm[n]
            else:
                plp[j] = v + lpr; ph[j] = 2 * h + 1
                for n in range(2, N + 3):
                    ppa[j, n] = pm[n]; ppb[j, n] = ppb[e, n]
            pd[j] = d + 1
            i = hn                                # push
            hn += 1
            vj = plp[j]
            while i > 0:
                par = (i - 1) >> 1
                if plp[heap[par]] >= vj:
                    break
                heap[i] = heap[par]
                i = par
            heap[i] = j
    res[0] = bestlp; res[1] = nexp
    return best


@njit(cache=True)
def descend(cfg, off, lam, xt, c1, stoks, gcums, cx, fx, wn, fcode, f2code, pn, Wt, tok_of, pa, pb, pm, a, sv, rows):
    """approximate greedy: the more probable branch at every node (B node evaluations). Not the argmax in general."""
    N = cfg[K_N]; B = cfg[K_B]
    F = N + 3
    _root(cfg, cx, pn, pa, pb)
    p = 0
    for d in range(B):
        bit = 0
        if node_feat(d, p, cfg, lam, c1, stoks, gcums, cx, fx, pa, pb, wn, fcode, f2code, pn, pm, a, sv) == 0:
            k = node_rows(d, p, cfg, off, xt, cx, sv, rows)
            if node_logit(F, Wt, rows, k, a) > 0.0:
                bit = 1
        if bit == 1:
            for n in range(2, N + 3):
                pa[n] = pm[n]
        else:
            for n in range(2, N + 3):
                pb[n] = pm[n]
        p = (p << 1) | bit
    return tok_of[p]


@njit(cache=True)
def _bit_pass(mode, arr, starts, T, score_from, lr, cfg, off, lam, keys, metas, drs, shifts, Dk, c1, stoks, gcums,
              code_of, tok_of, Wt, AC, stats):
    """mode 0: log P(target) per scored position; mode 2: also the exact argmax and the descent token; mode 1: train
    (one Adagrad step per scored position on the gradient of -log P(target)). Windows as cm_train._run_pass.
    stats [positions, 5]: log P, descent token = target, argmax = target, nodes evaluated by the search, top order."""
    N = cfg[K_N]; V = cfg[K_V]; B = cfg[K_B]
    F = N + 3
    use_cache = cfg[K_CACHE] != 0
    R = Wt.shape[0]
    cx = np.zeros((8, 4), dtype=np.int64); fx = np.zeros((8, 3), dtype=np.float64)
    wn = np.zeros(2 << B, dtype=np.int64)
    lastp = np.zeros(V, dtype=np.int64); lst = np.zeros(V, dtype=np.int64); prevocc = np.zeros(T + 1, dtype=np.int64)
    fcode = np.zeros(T + 1, dtype=np.int64); f2code = np.zeros(T + 1, dtype=np.int64); pn = np.zeros(2, dtype=np.int64)
    pa = np.zeros(8, dtype=np.int64); pb = np.zeros(8, dtype=np.int64); pm = np.zeros(8, dtype=np.int64)
    a = np.zeros(F, dtype=np.float64); sv = np.zeros(8, dtype=np.int64); rows = np.zeros(32, dtype=np.int64)
    KS = np.zeros(B, dtype=np.int64); RS = np.zeros((B, 32), dtype=np.int64); AS = np.zeros((B, F), dtype=np.float64)
    GS = np.zeros(B, dtype=np.float64)
    rg = np.zeros((R, F + 1), dtype=np.float64); rst = np.zeros(R, dtype=np.int64); touched = np.zeros(B * 32, dtype=np.int64)
    npool = (2 << B) + 2
    heap = np.zeros(npool, dtype=np.int64); plp = np.zeros(npool, dtype=np.float64); ph = np.zeros(npool, dtype=np.int64)
    pd = np.zeros(npool, dtype=np.int64); ppa = np.zeros((npool, 8), dtype=np.int64); ppb = np.zeros((npool, 8), dtype=np.int64)
    res = np.zeros(2, dtype=np.float64)
    row = 0
    sid = 0
    for b in range(starts.shape[0]):
        s0 = starts[b]
        wid = b + 1
        for q in range(T):
            t = s0 + q
            xt = arr[t]
            if use_cache:
                win_add(code_of[xt], B, wn, 1)
                if lst[xt] != wid:
                    lst[xt] = wid; lastp[xt] = -1
                prevocc[q] = lastp[xt]
                lastp[xt] = t
            if q < score_from:
                continue
            y = code_of[arr[t + 1]]
            bit_ctx(arr, t, s0, N, keys, metas, drs, shifts, Dk, cx, fx)
            ctx_classes(arr, t, s0, cfg, code_of, cx)
            pn[0] = 0; pn[1] = 0
            if use_cache:
                followers(arr, t, s0, code_of, prevocc, fcode, f2code, pn)
            _root(cfg, cx, pn, pa, pb)
            lp = 0.0
            p = 0
            nn = 0
            for d in range(B):
                bit = (y >> (B - 1 - d)) & 1
                if node_feat(d, p, cfg, lam, c1, stoks, gcums, cx, fx, pa, pb, wn, fcode, f2code, pn, pm, a, sv) == 0:
                    k = node_rows(d, p, cfg, off, xt, cx, sv, rows)
                    z = node_logit(F, Wt, rows, k, a)
                    lr_ = _lsig(z)
                    if bit == 1:
                        lp += lr_
                    else:
                        lp += lr_ - z
                    if mode == 1:
                        KS[nn] = k
                        for s in range(k):
                            RS[nn, s] = rows[s]
                        for j in range(F):
                            AS[nn, j] = a[j]
                        GS[nn] = math.exp(lr_) - bit
                        nn += 1
                if bit == 1:
                    for n in range(2, N + 3):
                        pa[n] = pm[n]
                else:
                    for n in range(2, N + 3):
                        pb[n] = pm[n]
                p = (p << 1) | bit
            stats[row, 0] = lp
            top = 1
            for n in range(2, N + 1):
                if cx[n, 2] != 0:
                    top = n
            stats[row, 4] = top
            if mode == 2:
                tk = descend(cfg, off, lam, xt, c1, stoks, gcums, cx, fx, wn, fcode, f2code, pn, Wt, tok_of, pa, pb, pm, a, sv, rows)
                stats[row, 1] = 1.0 if tk == arr[t + 1] else 0.0
                tk = best_first(cfg, off, lam, xt, c1, stoks, gcums, cx, fx, wn, fcode, f2code, pn, Wt, tok_of,
                                heap, plp, ph, pd, ppa, ppb, pm, a, sv, rows, res)
                stats[row, 2] = 1.0 if tk == arr[t + 1] else 0.0
                stats[row, 3] = res[1]
            row += 1
            if mode != 1:
                continue
            sid += 1
            nt = 0
            for i in range(nn):
                g = GS[i]
                for s in range(KS[i]):
                    r = RS[i, s]
                    if rst[r] != sid:
                        rst[r] = sid
                        touched[nt] = r
                        nt += 1
                    rr = rg[r]
                    for j in range(F):
                        rr[j] += g * AS[i, j]
                    rr[F] += g
            for i in range(nt):
                r = touched[i]
                rr = rg[r]; w = Wt[r]; ac = AC[r]
                for j in range(F + 1):
                    gj = rr[j]
                    if gj != 0.0:
                        acc = ac[j] + gj * gj
                        ac[j] = acc
                        w[j] -= lr * gj / math.sqrt(acc)
                        rr[j] = 0.0
        if use_cache:
            for q in range(T):
                win_add(code_of[arr[s0 + q]], B, wn, -1)
    return row


@njit(cache=True)
def _bit_paths(arr, starts, T, score_from, cfg, off, lam, keys, metas, drs, shifts, Dk, c1, stoks, gcums, code_of, tok_of, Wt,
               nodes, zs, bits):
    """for every scored position (windows as _bit_pass) the nodes on the path of the target token: heap id (-1 for a
    skipped node), the mixer's logit of the right branch, and the target's bit. For models that add to the logits
    (cm_bit_core.py)."""
    N = cfg[K_N]; V = cfg[K_V]; B = cfg[K_B]
    F = N + 3
    use_cache = cfg[K_CACHE] != 0
    cx = np.zeros((8, 4), dtype=np.int64); fx = np.zeros((8, 3), dtype=np.float64)
    wn = np.zeros(2 << B, dtype=np.int64)
    lastp = np.zeros(V, dtype=np.int64); lst = np.zeros(V, dtype=np.int64); prevocc = np.zeros(T + 1, dtype=np.int64)
    fcode = np.zeros(T + 1, dtype=np.int64); f2code = np.zeros(T + 1, dtype=np.int64); pn = np.zeros(2, dtype=np.int64)
    pa = np.zeros(8, dtype=np.int64); pb = np.zeros(8, dtype=np.int64); pm = np.zeros(8, dtype=np.int64)
    a = np.zeros(F, dtype=np.float64); sv = np.zeros(8, dtype=np.int64); rows = np.zeros(32, dtype=np.int64)
    row = 0
    for b in range(starts.shape[0]):
        s0 = starts[b]
        wid = b + 1
        for q in range(T):
            t = s0 + q
            xt = arr[t]
            if use_cache:
                win_add(code_of[xt], B, wn, 1)
                if lst[xt] != wid:
                    lst[xt] = wid; lastp[xt] = -1
                prevocc[q] = lastp[xt]
                lastp[xt] = t
            if q < score_from:
                continue
            y = code_of[arr[t + 1]]
            bit_ctx(arr, t, s0, N, keys, metas, drs, shifts, Dk, cx, fx)
            ctx_classes(arr, t, s0, cfg, code_of, cx)
            pn[0] = 0; pn[1] = 0
            if use_cache:
                followers(arr, t, s0, code_of, prevocc, fcode, f2code, pn)
            _root(cfg, cx, pn, pa, pb)
            p = 0
            for d in range(B):
                bit = (y >> (B - 1 - d)) & 1
                nodes[row, d] = -1; zs[row, d] = 0.0; bits[row, d] = bit
                if node_feat(d, p, cfg, lam, c1, stoks, gcums, cx, fx, pa, pb, wn, fcode, f2code, pn, pm, a, sv) == 0:
                    k = node_rows(d, p, cfg, off, xt, cx, sv, rows)
                    nodes[row, d] = (1 << d) | p
                    zs[row, d] = node_logit(F, Wt, rows, k, a)
                if bit == 1:
                    for n in range(2, N + 3):
                        pa[n] = pm[n]
                else:
                    for n in range(2, N + 3):
                        pb[n] = pm[n]
                p = (p << 1) | bit
            row += 1
        if use_cache:
            for q in range(T):
                win_add(code_of[arr[s0 + q]], B, wn, -1)
    return row


@njit(cache=True)
def bit_generate(prompt, n_new, mode, cfg, off, lam, keys, metas, drs, shifts, Dk, c1, stoks, gcums, code_of, tok_of, Wt):
    """greedy continuation of `prompt` (one window from its first token). mode 0: exact greedy (best-first search);
    mode 1: descent (approximate). Returns (tokens, st) with st[0] = nodes evaluated, st[1] = tokens generated."""
    N = cfg[K_N]; V = cfg[K_V]; B = cfg[K_B]
    F = N + 3
    use_cache = cfg[K_CACHE] != 0
    n0 = prompt.shape[0]
    T = n0 + n_new
    toks = np.zeros(T, dtype=np.int64)
    cx = np.zeros((8, 4), dtype=np.int64); fx = np.zeros((8, 3), dtype=np.float64)
    wn = np.zeros(2 << B, dtype=np.int64)
    lastp = np.full(V, -1, dtype=np.int64); prevocc = np.zeros(T + 1, dtype=np.int64)
    fcode = np.zeros(T + 1, dtype=np.int64); f2code = np.zeros(T + 1, dtype=np.int64); pn = np.zeros(2, dtype=np.int64)
    pa = np.zeros(8, dtype=np.int64); pb = np.zeros(8, dtype=np.int64); pm = np.zeros(8, dtype=np.int64)
    a = np.zeros(F, dtype=np.float64); sv = np.zeros(8, dtype=np.int64); rows = np.zeros(32, dtype=np.int64)
    npool = (2 << B) + 2
    heap = np.zeros(npool, dtype=np.int64); plp = np.zeros(npool, dtype=np.float64); ph = np.zeros(npool, dtype=np.int64)
    pd = np.zeros(npool, dtype=np.int64); ppa = np.zeros((npool, 8), dtype=np.int64); ppb = np.zeros((npool, 8), dtype=np.int64)
    res = np.zeros(2, dtype=np.float64)
    st = np.zeros(4, dtype=np.float64)
    for t in range(T - 1):
        if t < n0:
            toks[t] = prompt[t]
        xt = toks[t]
        if use_cache:
            win_add(code_of[xt], B, wn, 1)
            prevocc[t] = lastp[xt]
            lastp[xt] = t
        if t + 1 < n0:
            continue
        bit_ctx(toks, t, 0, N, keys, metas, drs, shifts, Dk, cx, fx)
        ctx_classes(toks, t, 0, cfg, code_of, cx)
        pn[0] = 0; pn[1] = 0
        if use_cache:
            followers(toks, t, 0, code_of, prevocc, fcode, f2code, pn)
        if mode == 0:
            toks[t + 1] = best_first(cfg, off, lam, xt, c1, stoks, gcums, cx, fx, wn, fcode, f2code, pn, Wt, tok_of,
                                     heap, plp, ph, pd, ppa, ppb, pm, a, sv, rows, res)
            st[0] += res[1]
        else:
            toks[t + 1] = descend(cfg, off, lam, xt, c1, stoks, gcums, cx, fx, wn, fcode, f2code, pn, Wt, tok_of, pa, pb, pm, a, sv, rows)
            st[0] += B
        st[1] += 1
    return toks, st


# ------------------------------------------------------------------------------------------------ python side
class BitModel:
    """holds the index arrays, the configuration and the weight table."""

    def __init__(self, idx, bidx, cache=0, use=("node", "st", "tu", "top", "cu", "cf", "cf2", "tok"),
                 lam=(1.0, 3.0, 6.0), DN=None, CB=6, CD=6):
        from cm_index import pack_levels
        self.idx, self.bidx = idx, bidx
        self.N, self.V, self.B = int(idx["N"]), int(idx["V"]), int(bidx["B"])
        assert bidx["N"] == self.N and bidx["V"] == self.V
        self.DN = self.B - 1 if DN is None else int(DN)
        self.cache = int(bool(cache))
        self.use = tuple(use)
        self.CB, self.CD = min(int(CB), self.B), min(int(CD), self.B)
        self.cfg = np.array([self.N, self.V, self.B, self.cache, self.DN, self.CB, self.CD], dtype=np.int64)
        self.lam = np.array(lam, dtype=np.float64)
        self.off, self.R = layout(self.N, self.V, self.B, self.DN, use, self.cache, self.CB, self.CD)
        self.F = self.N + 3
        keys, metas, ents, drs, shifts = pack_levels(idx)
        self.ix = (keys, metas, drs, shifts, np.array(idx["D"], dtype=np.float64), np.ascontiguousarray(bidx["c1"]),
                   tuple(np.ascontiguousarray(bidx["stok"][n]) for n in range(2, self.N + 1)),
                   tuple(np.ascontiguousarray(bidx["gcum"][n]) for n in range(2, self.N + 1)),
                   np.ascontiguousarray(bidx["code_of"]), np.ascontiguousarray(bidx["tok_of"]))
        self.Wt = self.init_weights()

    def init_weights(self):
        Wt = np.zeros((self.R, self.F + 1), dtype=np.float64)
        Wt[self.off[0], self.N - 1] = 1.0                    # the order-N Kneser-Ney model
        return Wt

    def n_params(self):
        """trained numbers: the cache inputs' weights only count with the cache."""
        return int(self.R * ((self.F if self.cache else self.N) + 1))

    def args(self):
        return (self.cfg, self.off, self.lam) + self.ix

    def run_pass(self, mode, arr, starts, T, score_from, AC=None, lr=0.0):
        starts = np.asarray(starts, dtype=np.int64)
        stats = np.zeros((len(starts) * (T - score_from), 5), dtype=np.float64)
        if AC is None:
            assert mode != 1
            AC = self.Wt
        n = _bit_pass(mode, np.asarray(arr), starts, T, score_from, float(lr), *self.args(), self.Wt, AC, stats)
        assert n == len(stats)
        return stats

    def paths(self, arr, starts, T, score_from):
        """(nodes int64 [P, B] (-1: skipped node), mixer logits float64 [P, B], target bits int64 [P, B]) of the scored
        positions of the windows (order as run_pass)."""
        starts = np.asarray(starts, dtype=np.int64)
        P = len(starts) * (T - score_from)
        nodes = np.zeros((P, self.B), dtype=np.int64); zs = np.zeros((P, self.B), dtype=np.float64); bits = np.zeros((P, self.B), dtype=np.int64)
        n = _bit_paths(np.asarray(arr), starts, T, score_from, *self.args(), self.Wt, nodes, zs, bits)
        assert n == P
        return nodes, zs, bits

    def generate(self, prompt, n_new, mode=0):
        return bit_generate(np.asarray(prompt, dtype=np.int64), int(n_new), int(mode), *self.args(), self.Wt)

    def _position_state(self, toks, t, w0):
        toks = np.asarray(toks, dtype=np.int64)
        B, V = self.B, self.V
        code_of = self.ix[8]
        cx = np.zeros((8, 4), dtype=np.int64); fx = np.zeros((8, 3), dtype=np.float64)
        bit_ctx(toks, t, w0, self.N, *self.ix[:5], cx, fx)
        ctx_classes(toks, t, w0, self.cfg, code_of, cx)
        wn = np.zeros(2 << B, dtype=np.int64)
        n = t - w0 + 1
        prevocc = np.zeros(n + 1, dtype=np.int64); fcode = np.zeros(n + 1, dtype=np.int64); f2code = np.zeros(n + 1, dtype=np.int64)
        pn = np.zeros(2, dtype=np.int64)
        if self.cache:
            last = {}
            for p in range(w0, t + 1):
                win_add(code_of[toks[p]], B, wn, 1)
                prevocc[p - w0] = last.get(int(toks[p]), -1)
                last[int(toks[p])] = p
            followers(toks, t, w0, code_of, prevocc, fcode, f2code, pn)
        return toks, cx, fx, wn, fcode, f2code, pn

    def logps(self, toks, t, w0):
        """log P(. | toks[w0..t]) over the vocabulary by the compiled functions (tests, checks)."""
        toks, cx, fx, wn, fcode, f2code, pn = self._position_state(toks, t, w0)
        out = np.full(self.V, np.nan)
        all_logps(self.cfg, self.off, self.lam, toks[t], self.ix[5], self.ix[6], self.ix[7], cx, fx, wn, fcode, f2code, pn,
                  self.Wt, self.ix[9], out)
        return out

    def argmax(self, toks, t, w0):
        """(exact argmax token, its log probability, nodes evaluated) by the best-first search."""
        toks, cx, fx, wn, fcode, f2code, pn = self._position_state(toks, t, w0)
        npool = (2 << self.B) + 2
        res = np.zeros(2)
        tk = best_first(self.cfg, self.off, self.lam, toks[t], self.ix[5], self.ix[6], self.ix[7], cx, fx, wn, fcode, f2code, pn,
                        self.Wt, self.ix[9], np.zeros(npool, dtype=np.int64), np.zeros(npool), np.zeros(npool, dtype=np.int64),
                        np.zeros(npool, dtype=np.int64), np.zeros((npool, 8), dtype=np.int64), np.zeros((npool, 8), dtype=np.int64),
                        np.zeros(8, dtype=np.int64), np.zeros(self.F), np.zeros(8, dtype=np.int64), np.zeros(32, dtype=np.int64), res)
        return int(tk), float(res[0]), int(res[1])


# ------------------------------------------------------------------------------------------------ dense reference
def _cb(c):
    from cm_index import count_bucket
    return count_bucket(c).astype(np.int64)


class BitRef:
    """Dense reference of the same model in numpy / PyTorch: every subtree mass is a sum over a dense probability
    vector, independent of the token-sorted lists and of the compiled code (it reads the cm index rows directly)."""

    def __init__(self, model):
        self.m = model

    def node_tables(self, toks, t, w0):
        """a [2^B, F] inputs, rows [2^B, S] selected rows and their mask (a family whose state is 0 selects no row),
        live [2^B] (False: skipped node), by heap id h (1..2^B - 1)."""
        from ngram import keys_at
        m = self.m
        N, V, B, F = m.N, m.V, m.B, m.F
        idx, code_of = m.idx, m.bidx["code_of"]
        toks = np.asarray(toks, dtype=np.int64)
        NL = 1 << B
        Dk = idx["D"]
        p = np.zeros(NL); p[:V] = np.asarray(idx["p1"])[m.bidx["tok_of"]]
        P = [None, p]                                                   # dense level distributions over codes
        C = [None, None]; tu = [0, 0]; seen = [False, False]
        for n in range(2, N + 1):
            cnt = np.zeros(NL)
            ok = False
            tun = 0
            if t - (n - 1) + 1 >= w0:
                lv = idx["levels"][n]
                key = keys_at(toks, np.array([t]), n - 1)[0]
                i = int(np.searchsorted(lv["keys"], key))
                if i < len(lv["keys"]) and lv["keys"][i] == key:
                    ok = True
                    f, e = int(lv["meta"][i, 0]), int(lv["meta"][i + 1, 0])
                    ent = np.asarray(lv["ent"][f:e]).astype(np.int64)
                    col = cnt_col(n, n, N)
                    c = ent[:, col] + ((ent[:, col + 1] << 16) if n == N else 0)
                    cnt[code_of[ent[:, 0]]] = c
                    T = float(lv["meta"][i, 1]); U = e - f
                    assert c.sum() == T
                    tun = int(lv["meta"][i, 2]) >> 16
                    p = (np.maximum(cnt - Dk[n], 0) + Dk[n] * U * p) / T
            P.append(p); C.append(cnt); tu.append(tun); seen.append(ok)
        wc = np.zeros(NL); fc = np.zeros(NL); f2 = np.zeros(NL)
        if m.cache:
            for q in range(w0, t + 1):
                wc[code_of[toks[q]]] += 1
            for q in range(w0, t):
                if toks[q] == toks[t]:
                    fc[code_of[toks[q + 1]]] += 1
                    if q - 1 >= w0 and t - 1 >= w0 and toks[q - 1] == toks[t - 1]:
                        f2[code_of[toks[q + 1]]] += 1
        A = np.zeros((NL, F)); live = np.zeros(NL, dtype=bool)
        S = np.zeros((NL, 0), dtype=np.int64)
        cols = []
        off = m.off
        hs, ds, dcs = [], [], []

        def halves(v, d):
            x = v.reshape(1 << d, 2, -1).sum(2)
            return x[:, 0], x[:, 1]

        sts = np.zeros((NL, 8), dtype=np.int64)
        for d in range(B):
            h = (1 << d) + np.arange(1 << d)
            s = B - d
            mid = (np.arange(1 << d) << s) + (1 << (s - 1))
            lv_ = mid < V
            live[h] = lv_
            top = np.ones(1 << d, dtype=np.int64)
            with np.errstate(divide="ignore", invalid="ignore"):
                for n in range(1, N + 1):
                    L, R_ = halves(P[n], d)
                    A[h, n - 1] = np.where(lv_, np.log(R_ / L), 0.0)
                    if n >= 2:
                        cl, cr = halves(C[n], d)
                        st = 3 * _cb(cl + cr) + np.where(cl + cr == 0, 0, np.where(cl == 0, 1, np.where(cr == 0, 2, 0)))
                        sts[h, n] = st
                        top = np.where(cl + cr > 0, n, top)
                PL, PR = halves(P[N], d)
                aN = A[h, N - 1]
                for j, (v, lam, tot) in enumerate(((wc, m.lam[0], wc.sum()), (fc, m.lam[1], fc.sum()), (f2, m.lam[2], f2.sum()))):
                    cl, cr = halves(v, d)
                    r = lam / max(tot, 1.0)
                    val = np.log((PR + r * cr) / (PL + r * cl)) - aN
                    A[h, N + j] = np.where(lv_ & (cl + cr > 0), val, 0.0)
                    st = 3 * _cb(cl + cr) + np.where(cl + cr == 0, 0, np.where(cl == 0, 1, np.where(cr == 0, 2, 0)))
                    sts[h, (1, N + 1, N + 2)[j]] = st
            sts[h, 0] = top
            hs.append(h); ds.append(np.full(1 << d, d)); dcs.append(np.full(1 << d, (3 * d) // B))
        h = np.concatenate(hs); d = np.concatenate(ds); dc = np.concatenate(dcs)
        ones = np.ones(len(h), dtype=bool)
        rows = [np.full(len(h), off[0])]; mask = [ones]
        if off[1] >= 0:
            rows.append(off[1] + d); mask.append(ones)
        if off[2] >= 0:
            rows.append(off[2] + np.where(d <= m.DN, h, 0)); mask.append(ones)
        if off[3] >= 0:
            for n in range(2, N + 1):
                rows.append(off[3] + ((n - 2) * NDC + dc) * NST + sts[h, n]); mask.append(sts[h, n] != 0)
        if off[4] >= 0:
            for n in range(2, N + 1):
                rows.append(off[4] + ((n - 2) * NDC + dc) * NTU + tu[n]); mask.append(ones & (tu[n] != 0))
        if off[5] >= 0:
            rows.append(off[5] + sts[h, 0] * B + d); mask.append(ones)
        if off[6] >= 0:
            rows.append(off[6] + dc * NST + sts[h, 1]); mask.append(sts[h, 1] != 0)
        if off[7] >= 0:
            rows.append(off[7] + dc * NST + sts[h, N + 1]); mask.append(sts[h, N + 1] != 0)
        if off[8] >= 0:
            rows.append(off[8] + dc * NST + sts[h, N + 2]); mask.append(sts[h, N + 2] != 0)
        if off[9] >= 0:
            rows.append(off[9] + int(toks[t]) * NDC + dc); mask.append(ones)
        sh = B - m.CB
        if off[10] >= 0:
            rows.append(np.where(d < m.CD, off[10] + (int(code_of[toks[t]] >> sh) << m.CD) + h, 0)); mask.append(d < m.CD)
        if off[11] >= 0:
            c1_ = int(code_of[toks[t - 1]] >> sh) if t - 1 >= w0 else -1
            rows.append(np.where(d < m.CD, off[11] + (max(c1_, 0) << m.CD) + h, 0)); mask.append((d < m.CD) & (c1_ >= 0))
        Rw = np.zeros((NL, len(rows)), dtype=np.int64); Mk = np.zeros((NL, len(rows)))
        Rw[h] = np.stack(rows, 1); Mk[h] = np.stack(mask, 1)
        return A, Rw, Mk, live

    def logp(self, toks, t, w0, Wt=None):
        """torch tensor [V]: log P(token | toks[w0..t]) by token id (differentiable in Wt)."""
        import torch
        m = self.m
        B, F, V = m.B, m.F, m.V
        A, Rw, Mk, live = self.node_tables(toks, t, w0)
        Wt = torch.as_tensor(m.Wt, dtype=torch.float64) if Wt is None else Wt
        W = (Wt[torch.as_tensor(Rw)] * torch.as_tensor(Mk)[:, :, None]).sum(1)      # [2^B, F + 1]
        z = (W[:, :F] * torch.as_tensor(A)).sum(1) + W[:, F]
        lv = torch.as_tensor(live)
        lr = torch.where(lv, torch.nn.functional.logsigmoid(z), torch.full_like(z, -float("inf")))
        ll = torch.where(lv, torch.nn.functional.logsigmoid(-z), torch.zeros_like(z))
        lp = torch.zeros(1, dtype=torch.float64)
        for d in range(B):
            sl = slice(1 << d, 2 << d)
            lp = torch.stack([lp + ll[sl], lp + lr[sl]], 1).reshape(-1)
        return lp[:V][torch.as_tensor(m.bidx["code_of"])]


def reference_check(model, toks, P):
    """number of positions >= P whose token is not the argmax (lowest token id among ties) of the dense PyTorch
    reference given the tokens before it (one window from position 0)."""
    ref = BitRef(model)
    toks = np.asarray(toks, dtype=np.int64)
    bad = 0
    for t in range(P - 1, len(toks) - 1):
        bad += int(np.argmax(ref.logp(toks, t, 0).numpy())) != int(toks[t + 1])
    return bad
