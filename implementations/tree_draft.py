"""Ranked candidate drafter and draft trees for multi-draft ("tree") lossless speculation (task p9).

Prior art, not claimed here: SpecTr (2310.15141), Sequoia (2402.12374), The N-Grammys (2411.03786),
SuffixDecoding. This file only builds the free (lookup-only) drafter and the trees that the experiments measure.

RankedStore   static store over a token corpus: for n = 1..max_n, every n-gram (64-bit hash, same hash as
              suffix_store.SuffixStore) -> its successors by count (ties: most recent occurrence), top 16.
candidates()  for a context (a prefix of one token array) the ORDERED list of up to 16 distinct candidate
              next tokens, best first. Levels are (source, n): source 0 = the running context (successors of
              earlier occurrences whose preceding n tokens equal the current last n tokens; within a level by
              count, ties to the most recent), source 1 = the store. Levels are visited by a priority table;
              the default is longest n first, the context before the store at equal n (the rule of M15).
              The list is a pure function of the tokens before the position, so a candidate tree can be
              drafted for hypothetical continuations exactly as for real ones.
TreeDrafter   builds one draft tree per weight pass:
                static     : a fixed prefix-closed set of rank paths (r1, r2, ...), as a trie
                bestfirst  : the N nodes with the highest path score prod_i P[key_i, r_i], where key_i is a
                             feature of the context of node i's parent (its match lengths; optionally how many
                             tokens in a row before it were first-candidate hits) and P a table fitted
                             elsewhere; optional score threshold (variable-size trees)
                legacy     : the single chain of M15 (suffix_store draft: copy the continuation of one match)
accept()      longest path from the root whose tokens equal a given continuation.
replay()      offline pass counting against known greedy outputs (hardware-independent).
"""
import numpy as np
from numba import njit

MAXC = 16                     # candidates per context
_P = np.uint64(0x9E3779B97F4A7C15)
_M = np.uint64(0xBF58476D1CE4E5B9)
BUCKET = np.array([0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 7], dtype=np.int64)   # match length -> 8 buckets
KEY_SIZES = {0: 1, 1: 17, 2: 64, 3: 256, 4: 192, 5: 384}
RUN_CAP = 9
RUNB = np.array([0, 1, 2, 3, 3, 4, 4, 4, 4, 5], dtype=np.int64)                         # run of first-candidate hits -> 6 classes


def _mix_np(h):
    h = h ^ (h >> np.uint64(31))
    h = h * _M
    return h ^ (h >> np.uint64(29))


class RankedStore:
    """Successor tables of a token corpus whose documents are separated by the id `sep`."""

    def __init__(self, tokens, sep, max_n=16, topk=MAXC, ahead=1):
        """ahead = 1: the successors of every n-gram. ahead = 2: the tokens two positions after it (a lookup that
        treats the token in between as a wildcard; used only by the p9h diagnostic)."""
        tok = np.asarray(tokens, dtype=np.int64)
        self.n_tokens, self.sep, self.max_n = len(tok), int(sep), max_n
        t = (tok + 1).astype(np.uint64)
        N = len(t)
        keys, ktot, kept_all, stok, scnt = [], [], [], [], []
        klo, khi = np.zeros(max_n + 2, np.int64), np.zeros(max_n + 2, np.int64)
        h = np.zeros(N, dtype=np.uint64)
        pw = np.uint64(1)
        nk = 0
        with np.errstate(over="ignore"):
            for n in range(1, max_n + 1):
                shifted = np.zeros(N, dtype=np.uint64)
                shifted[n - 1:] = t[: N - n + 1]
                h = h + shifted * pw              # h[i] = sum_{j<n} t[i-j] * P^j
                pw = pw * _P
                hm = _mix_np(h + np.uint64(n))
                valid = np.arange(n - 1, N - ahead)
                for a in range(1, ahead + 1):
                    valid = valid[tok[valid + a] != self.sep]
                hv, nx = hm[valid], tok[valid + ahead]
                if len(hv) == 0:
                    klo[n], khi[n] = nk, nk
                    continue
                o = np.lexsort((valid, nx, hv))
                hv, nx, pos = hv[o], nx[o], valid[o]
                new = np.ones(len(hv), bool)
                new[1:] = (hv[1:] != hv[:-1]) | (nx[1:] != nx[:-1])
                gs = np.nonzero(new)[0]
                ge = np.append(gs[1:], len(hv))
                gh, gnx, gc, glast = hv[gs], nx[gs], ge - gs, pos[ge - 1]
                o2 = np.lexsort((-glast, -gc, gh))          # within a key: count desc, then most recent
                gh, gnx, gc = gh[o2], gnx[o2], gc[o2]
                knew = np.ones(len(gh), bool)
                knew[1:] = gh[1:] != gh[:-1]
                ks = np.nonzero(knew)[0]
                klen = np.diff(np.append(ks, len(gh)))
                rank = np.arange(len(gh)) - np.repeat(ks, klen)
                tot = np.add.reduceat(gc, ks)
                keep = rank < topk
                keys.append(gh[ks]); ktot.append(tot); kept_all.append(np.minimum(klen, topk))
                stok.append(gnx[keep]); scnt.append(gc[keep])
                klo[n], khi[n] = nk, nk + len(ks)
                nk += len(ks)
        self.keys = np.concatenate(keys) if keys else np.zeros(0, np.uint64)
        self.ktot = np.concatenate(ktot).astype(np.int64) if ktot else np.zeros(0, np.int64)
        self.soff = np.concatenate([np.zeros(1, np.int64)] + ([np.cumsum(np.concatenate(kept_all))] if kept_all else [])).astype(np.int64)
        self.stok = np.concatenate(stok).astype(np.int64) if stok else np.zeros(0, np.int64)
        self.scnt = np.concatenate(scnt).astype(np.int64) if scnt else np.zeros(0, np.int64)
        self.klo, self.khi = klo, khi
        pows = [np.uint64(1)]
        with np.errstate(over="ignore"):
            for _ in range(max_n):
                pows.append(pows[-1] * _P)
        self.pows = np.asarray(pows, dtype=np.uint64)

    def nbytes(self):
        return sum(a.nbytes for a in (self.keys, self.ktot, self.soff, self.stok, self.scnt))

    def arrays(self):
        return (self.keys, self.klo, self.khi, self.soff, self.stok, self.scnt, self.ktot, self.pows)


def empty_store(max_n=16):
    return RankedStore(np.zeros(0, np.int64), -1, max_n=max_n)


def default_prio(max_n=16, ctx_min_n=1):
    """prio[source, n]; levels are visited by descending priority; negative = level not used."""
    p = np.zeros((2, max_n + 1))
    for n in range(1, max_n + 1):
        p[0, n] = n + 0.5 if n >= ctx_min_n else -1.0     # context first at equal n
        p[1, n] = n
    p[:, 0] = -1.0
    return p


@njit(cache=True)
def _mix(h):
    h = h ^ (h >> np.uint64(31))
    h = h * np.uint64(0xBF58476D1CE4E5B9)
    return h ^ (h >> np.uint64(29))


@njit(cache=True)
def candidates(seq, L, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk):
    """Candidates for the token at position L given seq[:L]. Returns (number of candidates, longest context
    match, longest store match). out = (ctok, cn, csrc, ccnt, ctot): token, level n, source, count of the
    token at its level, number of matches at its level."""
    keys, klo, khi, soff, stok, scnt, ktot, pows = st
    ctok, cn, csrc, ccnt, ctot = out
    wk_e, wk_m, wk_t, wk_c, wk_k, lv_src, lv_n, lv_p, has = wk
    nc = 0
    mc = 0
    ms = 0
    if use_store and L > 0:
        h = np.uint64(0)
        top = max_n if max_n < L else L
        for n in range(1, top + 1):
            h = h + np.uint64(seq[L - n] + 1) * pows[n - 1]
            q = _mix(h + np.uint64(n))
            lo = klo[n]
            hi = khi[n]
            while lo < hi:
                mid = (lo + hi) >> 1
                if keys[mid] < q:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < khi[n] and keys[lo] == q:
                wk_k[n] = lo
                ms = n
            else:
                break
    nm = 0
    for n in range(max_n + 1):
        has[n] = 0
    if use_ctx and L >= 2:
        last = seq[L - 1]
        e = L - 2
        while e >= 0 and nm < ctx_cap:
            if seq[e] == last:
                m = 1
                while m < max_n and e - m >= 0 and seq[e - m] == seq[L - 1 - m]:
                    m += 1
                while m > 0 and prio[0, m] < 0:       # a level that is switched off counts as the next lower one
                    m -= 1
                if m > 0:
                    wk_e[nm] = e
                    wk_m[nm] = m
                    nm += 1
                    has[m] = 1
                    if m > mc:
                        mc = m
            e -= 1
    # levels by priority (insertion sort, stable)
    nl = 0
    top = mc if mc > ms else ms
    for n in range(top, 0, -1):
        for src in range(2):
            if (src == 0 and n <= mc and has[n] == 1) or (src == 1 and n <= ms):
                p = prio[src, n]
                if p < 0:
                    continue
                j = nl
                while j > 0 and lv_p[j - 1] < p:
                    lv_p[j] = lv_p[j - 1]; lv_src[j] = lv_src[j - 1]; lv_n[j] = lv_n[j - 1]
                    j -= 1
                lv_p[j] = p; lv_src[j] = src; lv_n[j] = n
                nl += 1
    for li in range(nl):
        if nc >= MAXC:
            break
        n = lv_n[li]
        if lv_src[li] == 0:
            u = 0
            tot = 0
            for i in range(nm):                       # most recent first
                if wk_m[i] >= n:
                    tot += 1
                    s = seq[wk_e[i] + 1]
                    j = 0
                    while j < u and wk_t[j] != s:
                        j += 1
                    if j == u:
                        wk_t[u] = s; wk_c[u] = 1; u += 1
                    else:
                        wk_c[j] += 1
            while nc < MAXC:
                best = -1
                bc = 0
                for j in range(u):
                    if wk_c[j] > bc:
                        bc = wk_c[j]; best = j
                if best < 0:
                    break
                s = wk_t[best]
                wk_c[best] = 0
                dup = False
                for j in range(nc):
                    if ctok[j] == s:
                        dup = True
                        break
                if not dup:
                    ctok[nc] = s; cn[nc] = n; csrc[nc] = 0; ccnt[nc] = bc; ctot[nc] = tot
                    nc += 1
        else:
            k = wk_k[n]
            for j in range(soff[k], soff[k + 1]):
                if nc >= MAXC:
                    break
                s = stok[j]
                dup = False
                for i in range(nc):
                    if ctok[i] == s:
                        dup = True
                        break
                if not dup:
                    ctok[nc] = s; cn[nc] = n; csrc[nc] = 1; ccnt[nc] = scnt[j]; ctot[nc] = ktot[k]
                    nc += 1
    return nc, mc, ms


@njit(cache=True)
def feat_key(mode, mc, ms, nc, cnt0, tot0, prev=2):
    """Feature of a context used to condition the rank distribution of its candidate list.
    prev (mode 4 only): how the context's last token ranked in the list of the context before it:
    0 = it was the first candidate, 1 = a lower candidate, 2 = not in the list (or no earlier context)."""
    if mode == 0 or nc == 0:
        return 0
    if mode == 1:
        return mc if mc > ms else ms
    k2 = BUCKET[mc] * 8 + BUCKET[ms]
    if mode == 2:
        return k2
    if mode == 4:
        return k2 * 3 + prev
    if mode == 5:                     # prev = number of tokens in a row, ending at the context's last token, that were
        return k2 * 6 + RUNB[prev]    # the first candidate of their own context (capped at RUN_CAP)
    if tot0 <= 1:
        conf = 0                      # a single match
    elif cnt0 == tot0:
        conf = 1                      # several matches, all with the same successor
    elif 2 * cnt0 >= tot0:
        conf = 2                      # majority
    else:
        conf = 3
    return k2 * 4 + conf


@njit(cache=True)
def prev_class(seq, L, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk):
    """class of the token seq[L-1] in the candidate list of seq[:L-1] (see feat_key)."""
    if L < 2:
        return 2
    ctok = out[0]
    nc, mc, ms = candidates(seq, L - 1, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk)
    for r in range(nc):
        if ctok[r] == seq[L - 1]:
            return 0 if r == 0 else 1
    return 2


@njit(cache=True)
def run_length(seq, L, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk):
    """number of consecutive tokens ending at seq[L-1] that were the first candidate of their own context (<= RUN_CAP)."""
    r = 0
    while r < RUN_CAP and L - r >= 2:
        if prev_class(seq, L - r, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk) == 0:
            r += 1
        else:
            break
    return r


@njit(cache=True)
def _write_path(seq, L, npar, ntok, ndep, i):
    d = ndep[i]
    j = i
    while j >= 0:
        seq[L + ndep[j] - 1] = ntok[j]
        j = npar[j]
    return d


@njit(cache=True)
def _push(heap, hsc, size, eid):
    i = size
    heap[i] = eid
    while i > 0:
        p = (i - 1) >> 1
        a = heap[i]; b = heap[p]
        if hsc[a] > hsc[b] or (hsc[a] == hsc[b] and a < b):
            heap[i] = b; heap[p] = a; i = p
        else:
            break
    return size + 1


@njit(cache=True)
def _pop(heap, hsc, size):
    top = heap[0]
    size -= 1
    if size > 0:
        heap[0] = heap[size]
        i = 0
        while True:
            l = 2 * i + 1
            r = l + 1
            b = i
            if l < size and (hsc[heap[l]] > hsc[heap[b]] or (hsc[heap[l]] == hsc[heap[b]] and heap[l] < heap[b])):
                b = l
            if r < size and (hsc[heap[r]] > hsc[heap[b]] or (hsc[heap[r]] == hsc[heap[b]] and heap[r] < heap[b])):
                b = r
            if b == i:
                break
            x = heap[i]; heap[i] = heap[b]; heap[b] = x
            i = b
    return top, size


@njit(cache=True)
def build_bestfirst(seq, L, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk,
                    table, key_mode, N, max_depth, eos, min_score, nodes, hp, nrun):
    """The N highest-scoring candidate nodes, score = product over the path of table[key, rank]. seq[L:] is scratch.
    Returns the number of nodes; nodes = (parent (-1 = root), token, depth, rank, score, key of the parent context)."""
    npar, ntok, ndep, nrank, nscore, nkey = nodes
    heap, hsc, hpar, htok, hrank, hkey = hp
    ctok, cn, csrc, ccnt, ctot = out
    n = 0
    ne = 0
    size = 0
    if N <= 0 or max_depth <= 0:
        return 0
    prev = 2
    if key_mode == 4:
        prev = prev_class(seq, L, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk)
    elif key_mode == 5:
        prev = run_length(seq, L, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk)
    root_aux = prev
    nc, mc, ms = candidates(seq, L, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk)
    key = feat_key(key_mode, mc, ms, nc, ccnt[0], ctot[0], prev)
    for r in range(nc):
        s = table[key, r]
        if s > 0.0 and s >= min_score:
            hsc[ne] = s; hpar[ne] = -1; htok[ne] = ctok[r]; hrank[ne] = r; hkey[ne] = key
            size = _push(heap, hsc, size, ne)
            ne += 1
    while n < N and size > 0:
        e, size = _pop(heap, hsc, size)
        p = hpar[e]
        d = 1 if p < 0 else ndep[p] + 1
        npar[n] = p; ntok[n] = htok[e]; ndep[n] = d; nrank[n] = hrank[e]; nscore[n] = hsc[e]; nkey[n] = hkey[e]
        i = n
        n += 1
        aux = 0 if nrank[i] == 0 else 1
        if key_mode == 5:                # run of first-candidate hits ending at this node
            aux = 0
            if nrank[i] == 0:
                aux = (nrun[p] if p >= 0 else root_aux) + 1
                if aux > RUN_CAP:
                    aux = RUN_CAP
            nrun[i] = aux
        if n < N and d < max_depth and ntok[i] != eos:
            _write_path(seq, L, npar, ntok, ndep, i)
            nc, mc, ms = candidates(seq, L + d, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk)
            key = feat_key(key_mode, mc, ms, nc, ccnt[0], ctot[0], aux)
            base = nscore[i]
            for r in range(nc):
                s = base * table[key, r]
                if s > 0.0 and s >= min_score:
                    hsc[ne] = s; hpar[ne] = i; htok[ne] = ctok[r]; hrank[ne] = r; hkey[ne] = key
                    size = _push(heap, hsc, size, ne)
                    ne += 1
    return n


@njit(cache=True)
def build_static(seq, L, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk,
                 trie, N, max_depth, eos, nodes, nstat):
    """A fixed set of rank paths given as a trie: trie[s, r] = id of the child of trie node s with rank r+1, or -1.
    Rank paths whose candidate does not exist are simply missing from the tree. Breadth-first order."""
    npar, ntok, ndep, nrank, nscore, nkey = nodes
    ctok, cn, csrc, ccnt, ctot = out
    n = 0
    if N <= 0 or max_depth <= 0:
        return 0
    nc, mc, ms = candidates(seq, L, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk)
    for r in range(nc):
        s = trie[0, r]
        if s >= 0 and n < N:
            npar[n] = -1; ntok[n] = ctok[r]; ndep[n] = 1; nrank[n] = r; nscore[n] = 1.0; nkey[n] = 0; nstat[n] = s
            n += 1
    i = 0
    while i < n and n < N:
        s = nstat[i]
        d = ndep[i]
        if d < max_depth and ntok[i] != eos:
            anyc = False
            for r in range(MAXC):
                if trie[s, r] >= 0:
                    anyc = True
                    break
            if anyc:
                _write_path(seq, L, npar, ntok, ndep, i)
                nc, mc, ms = candidates(seq, L + d, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk)
                for r in range(nc):
                    c = trie[s, r]
                    if c >= 0 and n < N:
                        npar[n] = i; ntok[n] = ctok[r]; ndep[n] = d + 1; nrank[n] = r; nscore[n] = 1.0
                        nkey[n] = 0; nstat[n] = c
                        n += 1
        i += 1
    return n


@njit(cache=True)
def accept(npar, ntok, n, y, t, T, path):
    """Longest root path whose tokens equal y[t:], y[t+1], ... Returns its length; path[:L] = node indices."""
    cur = -1
    acc = 0
    while t + acc < T:
        target = y[t + acc]
        found = -1
        for i in range(cur + 1, n):
            if npar[i] == cur and ntok[i] == target:
                found = i
                break
        if found < 0:
            break
        path[acc] = found
        cur = found
        acc += 1
    return acc


@njit(cache=True)
def tf_stats(seq, P, y, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk, res):
    """Teacher-forced candidate statistics along y. res[t] = (rank 0-based or -1, n candidates, mc, ms,
    count of the top candidate at its level, matches at that level, source of the top candidate, its level n,
    source of the hit candidate or -1, level n of the hit candidate or 0, class of the previous token, run of
    first-candidate hits before the position (see feat_key))."""
    ctok, cn, csrc, ccnt, ctot = out
    prev = prev_class(seq, P, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk)
    run = run_length(seq, P, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk)
    for t in range(len(y)):
        L = P + t
        nc, mc, ms = candidates(seq, L, st, max_n, use_ctx, use_store, ctx_cap, prio, out, wk)
        rank = -1
        for r in range(nc):
            if ctok[r] == y[t]:
                rank = r
                break
        res[t, 0] = rank; res[t, 1] = nc; res[t, 2] = mc; res[t, 3] = ms
        if nc > 0:
            res[t, 4] = ccnt[0]; res[t, 5] = ctot[0]; res[t, 6] = csrc[0]; res[t, 7] = cn[0]
        else:
            res[t, 4] = 0; res[t, 5] = 0; res[t, 6] = -1; res[t, 7] = 0
        if rank >= 0:
            res[t, 8] = csrc[rank]; res[t, 9] = cn[rank]
        else:
            res[t, 8] = -1; res[t, 9] = 0
        res[t, 10] = prev
        res[t, 11] = run
        prev = 2 if rank < 0 else (0 if rank == 0 else 1)
        run = (run + 1 if run < RUN_CAP else RUN_CAP) if rank == 0 else 0
        seq[L] = y[t]


def make_trie(paths):
    """paths: iterable of tuples of 1-based ranks; the prefix closure is taken. Returns (trie array, n nodes)."""
    closed = set()
    for p in paths:
        for i in range(1, len(p) + 1):
            closed.add(tuple(p[:i]))
    order = sorted(closed, key=lambda p: (len(p), p))
    ids = {(): 0}
    for p in order:
        ids[p] = len(ids)
    trie = np.full((len(ids), MAXC), -1, dtype=np.int64)
    for p in order:
        trie[ids[p[:-1]], p[-1] - 1] = ids[p]
    return trie, len(order)


def chain_paths(depth):
    return [tuple([1] * depth)]


def full_paths(w, depth):
    """width w at every depth up to `depth`: w + w^2 + ... + w^depth nodes."""
    out, level = [], [()]
    for _ in range(depth):
        level = [p + (r,) for p in level for r in range(1, w + 1)]
        out += level
    return out


def comb_paths(w, depth):
    """width w at depth 1 and a single rank-1 chain below each: w * depth nodes."""
    return [(r,) + tuple([1] * (depth - 1)) for r in range(1, w + 1)]


def top_paths(q, n_nodes, max_depth=64):
    """The n_nodes most probable rank paths when rank r has probability q[r-1] at every depth (independence)."""
    import heapq
    q = np.asarray(q, dtype=np.float64)
    heap = [(-q[r], (r + 1,)) for r in range(len(q)) if q[r] > 0]
    heapq.heapify(heap)
    out = []
    while heap and len(out) < n_nodes:
        s, p = heapq.heappop(heap)
        out.append(p)
        if len(p) < max_depth:
            for r in range(len(q)):
                if q[r] > 0:
                    heapq.heappush(heap, (s * q[r], p + (r + 1,)))
    return out


class TreeDrafter:
    """One draft tree per weight pass for one decoding stream. Usage: start(prompt); n = build(max_depth);
    advance(tokens emitted by the pass); ... The tree is in .npar, .ntok, .ndep, .nrank, .nscore (first n)."""

    def __init__(self, store=None, policy=None, eos=-1, max_n=16, use_ctx=True, use_store=True, ctx_min_n=1,
                 ctx_cap=256, prio=None, max_len=4096, max_nodes=1024, legacy=None):
        self.store = store if store is not None else empty_store(max_n)
        self.st = self.store.arrays()
        self.max_n, self.use_ctx, self.use_store, self.ctx_cap = max_n, bool(use_ctx), bool(use_store and store is not None), ctx_cap
        self.prio = np.ascontiguousarray(prio if prio is not None else default_prio(max_n, ctx_min_n), dtype=np.float64)
        self.eos = int(eos)
        self.seq = np.zeros(max_len, dtype=np.int64)
        self.L = 0
        self.out = tuple(np.zeros(MAXC, np.int64) for _ in range(5))
        self.wk = (np.zeros(max_len, np.int64), np.zeros(max_len, np.int64), np.zeros(max_len, np.int64),
                   np.zeros(max_len, np.int64), np.zeros(max_n + 2, np.int64), np.zeros(2 * max_n + 4, np.int64),
                   np.zeros(2 * max_n + 4, np.int64), np.zeros(2 * max_n + 4, np.float64), np.zeros(max_n + 2, np.int64))
        self.max_nodes = max_nodes
        self.npar, self.ntok, self.ndep, self.nrank = (np.zeros(max_nodes, np.int64) for _ in range(4))
        self.nscore, self.nkey, self.nstat = np.zeros(max_nodes), np.zeros(max_nodes, np.int64), np.zeros(max_nodes, np.int64)
        self.nodes = (self.npar, self.ntok, self.ndep, self.nrank, self.nscore, self.nkey)
        hs = MAXC * (max_nodes + 2)
        self.hp = (np.zeros(hs, np.int64), np.zeros(hs), np.zeros(hs, np.int64), np.zeros(hs, np.int64),
                   np.zeros(hs, np.int64), np.zeros(hs, np.int64))
        self.legacy = legacy              # dict(store=SuffixStore or None, ctx=bool) for policy kind "legacy"
        self._cs = None
        self.set_policy(policy or {"kind": "none"})

    def set_policy(self, policy):
        self.policy = policy
        k = policy["kind"]
        if k == "static":
            self._trie = np.ascontiguousarray(policy["trie"], dtype=np.int64)
        elif k == "bestfirst":
            self._table = np.ascontiguousarray(policy["table"], dtype=np.float64)
            assert self._table.shape[0] >= KEY_SIZES[policy["key_mode"]] and self._table.shape[1] >= MAXC
        assert policy.get("N", 0) <= self.max_nodes

    def start(self, prompt):
        P = len(prompt)
        self.seq[:P] = prompt
        self.L = P
        if self.policy["kind"] == "legacy":
            from suffix_store import ContextStore
            self._cs = ContextStore(max_n=self.max_n, min_n=2)
            if self.legacy.get("ctx", True):
                self._cs.extend(prompt)

    def advance(self, new):
        k = len(new)
        self.seq[self.L:self.L + k] = new
        self.L += k
        if self._cs is not None and self.legacy.get("ctx", True):
            self._cs.extend(new)

    def cands(self, L=None):
        """candidate list for position L (default: the next token). Returns (tokens, level n, source, mc, ms)."""
        L = self.L if L is None else L
        nc, mc, ms = candidates(self.seq, L, self.st, self.max_n, self.use_ctx, self.use_store, self.ctx_cap,
                                self.prio, self.out, self.wk)
        return self.out[0][:nc].copy(), self.out[1][:nc].copy(), self.out[2][:nc].copy(), mc, ms

    def build(self, max_depth=1 << 30):
        p = self.policy
        k = p["kind"]
        if k == "none" or max_depth <= 0:
            return 0
        if k == "bestfirst":
            return build_bestfirst(self.seq, self.L, self.st, self.max_n, self.use_ctx, self.use_store, self.ctx_cap,
                                   self.prio, self.out, self.wk, self._table, p["key_mode"], p["N"], max_depth,
                                   self.eos, p.get("min_score", 0.0), self.nodes, self.hp, self.nstat)
        if k == "static":
            return build_static(self.seq, self.L, self.st, self.max_n, self.use_ctx, self.use_store, self.ctx_cap,
                                self.prio, self.out, self.wk, self._trie, p["N"], max_depth, self.eos, self.nodes,
                                self.nstat)
        if k == "legacy":                     # the chain of M15: longest match wins, context first at ties
            best, bn = [], 0
            if self.legacy.get("ctx", True):
                d, n = self._cs.draft(p["N"])
                if n > bn and len(d):
                    best, bn = d, n
            if self.legacy.get("store") is not None:
                d, n, _, _ = self.legacy["store"].draft(self.seq[max(0, self.L - self.max_n):self.L], p["N"])
                if n > bn and len(d):
                    best, bn = d, n
            best = [int(x) for x in best][:max_depth]
            for i, x in enumerate(best):
                self.npar[i] = i - 1; self.ntok[i] = x; self.ndep[i] = i + 1; self.nrank[i] = 0; self.nscore[i] = 1.0
            return len(best)
        raise ValueError(k)


def replay(drafter, items, max_new, on_pass=None):
    """Offline replay against known greedy outputs. items: dicts with "prompt" and "gen".
    Returns per item (T, passes, total nodes drafted, [accepted L per pass]). on_pass(drafter, n_nodes, accepted,
    path) is called after every pass if given."""
    out = []
    path = np.zeros(max_new + 2, np.int64)
    for it in items:
        y = np.asarray(it["gen"], dtype=np.int64)
        T = len(y)
        drafter.start(np.asarray(it["prompt"], dtype=np.int64))
        t, passes, nodes, Ls = 0, 0, 0, []
        while t < T:
            n = drafter.build(max_new - t - 1)
            acc = accept(drafter.npar, drafter.ntok, n, y, t, T, path)
            if on_pass is not None:
                on_pass(drafter, n, acc, path)
            adv = min(acc + 1, T - t)
            drafter.advance(y[t:t + adv])
            t += adv; passes += 1; nodes += n; Ls.append(acc)
        out.append((T, passes, nodes, Ls))
    return out


def teacher_forced(drafter, items):
    """Per item an array [T, 12] of candidate statistics (see tf_stats)."""
    out = []
    for it in items:
        y = np.asarray(it["gen"], dtype=np.int64)
        P = len(it["prompt"])
        drafter.seq[:P] = it["prompt"]
        res = np.zeros((len(y), 12), dtype=np.int64)
        tf_stats(drafter.seq, P, y, drafter.st, drafter.max_n, drafter.use_ctx, drafter.use_store, drafter.ctx_cap,
                 drafter.prio, drafter.out, drafter.wk, res)
        out.append(res)
    return out


def keys_of(res, mode):
    """feature key per position from a tf_stats array (same definition as feat_key)."""
    nc, mc, ms, c0, t0 = res[:, 1], res[:, 2], res[:, 3], res[:, 4], res[:, 5]
    if mode == 0:
        k = np.zeros(len(res), np.int64)
    elif mode == 1:
        k = np.maximum(mc, ms)
    else:
        k = BUCKET[mc] * 8 + BUCKET[ms]
        if mode == 3:
            conf = np.where(t0 <= 1, 0, np.where(c0 == t0, 1, np.where(2 * c0 >= t0, 2, 3)))
            k = k * 4 + conf
        elif mode == 4:
            k = k * 3 + res[:, 10]
        elif mode == 5:
            k = k * 6 + RUNB[res[:, 11]]
    return np.where(nc == 0, 0, k)


def fit_tables(res_list, tau=4.0):
    """Rank-probability tables P[key, r] (r = 0..15) for key modes 0..5, from teacher-forced statistics.
    Smoothing: P = (count + tau * parent) / (n + tau); parents: mode 1, 2 -> unconditional; mode 3, 4, 5 -> mode 2."""
    res = np.concatenate(res_list)
    rank = res[:, 0]
    tabs = {}
    c0 = np.bincount(rank[rank >= 0], minlength=MAXC).astype(np.float64)
    tabs[0] = ((c0 + 0.5 / MAXC) / (len(res) + 0.5))[None, :]
    for mode in (1, 2, 3, 4, 5):
        K = KEY_SIZES[mode]
        key = keys_of(res, mode)
        C = np.zeros((K, MAXC))
        hit = rank >= 0
        np.add.at(C, (key[hit], rank[hit]), 1.0)
        n = np.bincount(key, minlength=K).astype(np.float64)
        parent = np.repeat(tabs[0], K, axis=0) if mode < 3 else np.repeat(tabs[2], K // 64, axis=0)
        tabs[mode] = (C + tau * parent) / (n[:, None] + tau)
    return tabs
