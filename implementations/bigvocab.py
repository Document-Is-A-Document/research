"""Two-level shortlist model with a COUNT tail for LARGE vocabularies (worker q2, EXP-q2).

Copies of escape_lm.build_index / batch_shortlists, escape_tail_lm.build_tail_table / batch_tail / TailHead and
tiny_infer_tail.generate_tail in which nothing but the tables themselves is sized by the vocabulary V:

  * tokens may be uint16 or uint32 (ngram.KneserNey hashes uint64 and is dtype-agnostic; checked in tests);
  * the successor index is ONE flat set of arrays for any order (context lengths 1 .. order-1):
        IDX = (ck uint64[E], nt int32[E], ls float32[E], bounds int64[order], uni int32[U], uls float32[U])
    level with context length n occupies [bounds[n-1], bounds[n]); for order 4 the slices are exactly the arrays of
    escape_lm.build_index (as_ref_layout);
  * duplicate candidates are detected with a small open-addressing table (4m slots) instead of a V-sized stamp
    array per batch row (escape_lm: 64 rows x V x 8 bytes per batch = 268 MB at V = 524,288);
  * the bigram tail table is built from sorted pair keys, never from a dense V x V count matrix
    (escape_tail_lm.build_tail_table: 8 V^2 bytes = 8.6 GB at V = 32,768), and its per-context top list is found
    among the context's own successors and the globally most probable unigrams (exact, see build_tail_table_sparse);
  * TailHeadN: same parameters and same function as escape_tail_lm.TailHead (state_dict compatible for order 4);
    candidate logits come from a custom autograd function (numba kernels) that never materialises the
    [B, T, m, d] candidate-embedding tensor; training needs no tail table at all (the tail term of the loss does
    not depend on the parameters, w9 note 2), evaluation uses it;
  * generate_tail_n: exact greedy decoding, the engine of tiny_infer_tail.generate_tail with the flat index.

No full-vocabulary product, and no array of length V other than the embedding table and the tail-table columns
(row pointers, back-off weights, unigram probabilities, top lists), appears in training, scoring or decoding.
"""
import os
import numpy as np
import torch
import torch.nn as nn
from numba import njit, prange
from tiny_lm import LM
from ngram import KneserNey
from tiny_infer import _key, step
from escape_tail_lm import tail_q


# ----------------------------------------------------------------------------------------------- successor index
def index_from_kn(kn, V):
    """flat successor index from a KneserNey(..., keep_successors=True) object of any order >= 2
    (same candidate lists, order and log-share features as escape_lm.build_index, which is the order-4 case)."""
    cks, nts, lss = [], [], []
    for n in range(2, kn.N + 1):
        ck, nt, cn = kn.succ[n]
        new = np.r_[True, ck[1:] != ck[:-1]]
        tot = np.add.reduceat(cn.astype(np.float64), np.flatnonzero(new))
        cks.append(ck); nts.append(nt); lss.append(np.log(cn / tot[np.cumsum(new) - 1]).astype(np.float32))
    bounds = np.cumsum([0] + [len(c) for c in cks]).astype(np.int64)
    order_u = np.asarray(kn.top_unigrams, dtype=np.int32)
    cnt_by_tok = np.bincount(kn.succ[2][1], weights=kn.succ[2][2].astype(np.float64), minlength=V)
    uls = np.log(np.maximum(cnt_by_tok[order_u], 0.5) / cnt_by_tok.sum()).astype(np.float32)
    return [np.concatenate(cks), np.concatenate(nts), np.concatenate(lss), bounds, order_u, uls]


def build_index_n(train, V, order=4):
    return index_from_kn(KneserNey(train, order, V, keep_successors=True), V)


def build_index_lean(train, V, order=4):
    """The same flat index as build_index_n (array-for-array equal, tested), built without the Kneser-Ney tables:
    ngram.KneserNey.__init__ restricted to what the successor lists need (same calls in the same order, so ties are
    broken identically), freeing every array as soon as it is used. About half the peak memory, which is what lets an
    order-5 index over ~1e8 phrase tokens be built in a 15 GB container."""
    from ngram import keys_all, keys_at

    def first_and_counts(keys):
        """(index of the first occurrence, count) of every distinct key, in increasing key order: what
        np.unique(keys, return_index=True, return_counts=True) returns, without the array of unique keys and with
        fewer temporaries (the keys array is consumed)."""
        perm = np.argsort(keys, kind="stable")
        keys = keys[perm]
        start = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        n = len(keys)
        del keys
        first = perm[start]
        del perm
        return first, np.diff(np.r_[start, n])

    tok = np.ascontiguousarray(train)
    first, cnt = first_and_counts(keys_all(tok, order))
    rep = first.astype(np.int64) + (order - 1)
    del first
    cks, nts, lss, cnt_by_tok, order_u = {}, {}, {}, None, None
    for n in range(order, 0, -1):
        cnt = cnt.astype(np.int64)
        if n > 1:
            ck = keys_at(tok, rep - 1, n - 1)
            o = np.lexsort((-cnt, ck))                        # by context, most frequent successor first
            ck = ck[o]
            nt = tok[rep[o]].astype(np.int32)
            cn = cnt[o].astype(np.uint32)
            del o
            new = np.r_[True, ck[1:] != ck[:-1]]
            tot = np.add.reduceat(cn.astype(np.float64), np.flatnonzero(new))
            cks[n], nts[n], lss[n] = ck, nt, np.log(cn / tot[np.cumsum(new) - 1]).astype(np.float32)
            if n == 2:
                cnt_by_tok = np.bincount(nt, weights=cn.astype(np.float64), minlength=V)
            del ck, nt, cn, new, tot
            first, cnt = first_and_counts(keys_at(tok, rep, n - 1))   # suffix (n-1)-gram of each unique n-gram
            rep = rep[first]
            del first
        else:
            o = np.argsort(-cnt, kind="stable")
            order_u = tok[rep[o]].astype(np.int32)
    bounds = np.cumsum([0] + [len(cks[n]) for n in range(2, order + 1)]).astype(np.int64)
    uls = np.log(np.maximum(cnt_by_tok[order_u], 0.5) / cnt_by_tok.sum()).astype(np.float32)
    cat = lambda d: np.concatenate([d.pop(n) for n in range(2, order + 1)])
    return [cat(cks), cat(nts), cat(lss), bounds, order_u, uls]


def as_ref_layout(IDX):
    """the 11 arrays of escape_lm.build_index (views) from a flat order-4 index."""
    ck, nt, ls, b, uni, uls = IDX
    assert len(b) == 4, "only an order-4 index has the reference layout"
    out = []
    for n in range(1, 4):
        out += [ck[b[n - 1]:b[n]], nt[b[n - 1]:b[n]], ls[b[n - 1]:b[n]]]
    return out + [uni, uls]


_IDX_NAMES = ("ck", "nt", "ls", "bounds", "uni", "uls")


def save_index(path, IDX):
    os.makedirs(path, exist_ok=True)
    for n, a in zip(_IDX_NAMES, IDX):
        np.save(os.path.join(path, n + ".npy"), a)


def load_index(path, mmap=True):
    """mmap=True: copy-on-write memory maps, so several processes share one copy in the page cache."""
    return [np.asarray(np.load(os.path.join(path, n + ".npy"), mmap_mode="c" if mmap else None)) for n in _IDX_NAMES]


def index_nbytes(IDX):
    return int(sum(a.nbytes for a in IDX))


@njit(cache=True)
def _lb(ck, lo, hi, q):
    while lo < hi:
        mid = (lo + hi) >> 1
        if ck[mid] < q:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _put(hk, hs, sid, w):
    """insert token w into the small set (hk keys, hs stamps == sid mark live slots). False if already present."""
    H = hk.shape[0] - 1
    j = ((np.int64(w) * 2654435761) >> 12) & H
    while hs[j] == sid:
        if hk[j] == w:
            return False
        j = (j + 1) & H
    hs[j] = sid; hk[j] = w
    return True


@njit(cache=True)
def _has(hk, hs, sid, w):
    H = hk.shape[0] - 1
    j = ((np.int64(w) * 2654435761) >> 12) & H
    while hs[j] == sid:
        if hk[j] == w:
            return True
        j = (j + 1) & H
    return False


@njit(cache=True)
def cands_n(toks, t, m, ck, nt, ls, bounds, uni, uls, hk, hs, sid, cand, feat, lev):
    """Shortlist for the token after position t: successors of the longest matching context first (at most m per
    context length, most frequent first), then shorter contexts, then frequent unigrams; with the log-share feature
    and the context length of each candidate. Same result as escape_lm._one / tiny_infer._cands for an order-4
    index. hk, hs: the small set (>= 2m slots, power of two); sid: a stamp not used before on this set."""
    c = 0
    for n in range(bounds.shape[0] - 1, 0, -1):
        if t - n + 1 < 0:
            continue
        q = _key(toks, t, n)
        hi = bounds[n]
        i = _lb(ck, bounds[n - 1], hi, q)
        end = min(hi, i + m)
        while i < end and ck[i] == q:
            w = nt[i]
            if _put(hk, hs, sid, w):
                cand[c] = w; feat[c] = ls[i]; lev[c] = n
                c += 1
                if c >= m:
                    return c
            i += 1
    for i in range(uni.shape[0]):
        w = uni[i]
        if _put(hk, hs, sid, w):
            cand[c] = w; feat[c] = uls[i]; lev[c] = 0
            c += 1
            if c >= m:
                return c
    return c


def set_size(m):
    s = 4
    while s < 4 * m:
        s *= 2
    return s


@njit(parallel=True, cache=True)
def batch_shortlists_n(x, m, ck, nt, ls, bounds, uni, uls):
    B, T_ = x.shape
    cand = np.zeros((B, T_, m), dtype=np.int64); feat = np.zeros((B, T_, m), dtype=np.float32)
    lev = np.zeros((B, T_, m), dtype=np.int64)
    S = 4
    while S < 4 * m:
        S *= 2
    for b in prange(B):
        hk = np.zeros(S, dtype=np.int64); hs = np.full(S, -1, dtype=np.int64)
        for t in range(T_):
            cands_n(x[b], t, m, ck, nt, ls, bounds, uni, uls, hk, hs, t, cand[b, t], feat[b, t], lev[b, t])
    return cand, feat, lev


# --------------------------------------------------------------------------------------------------- tail table
@njit(parallel=True, cache=True)
def _top_lists(rowptr, col, val, bow, p1, utop, K):
    V = rowptr.shape[0] - 1
    top = np.zeros((V, K), dtype=np.int32)
    for c in prange(V):
        lo, hi = rowptr[c], rowptr[c + 1]
        n = hi - lo
        if n == 0:
            top[c] = utop
            continue
        tk = np.empty(n + K, dtype=np.int32); q = np.empty(n + K, dtype=np.float64)
        for i in range(n):
            tk[i] = col[lo + i]; q[i] = val[lo + i] + bow[c] * p1[col[lo + i]]
        k = n
        for i in range(K):
            w = utop[i]
            a, b = lo, hi
            while a < b:
                mid = (a + b) >> 1
                if col[mid] < w:
                    a = mid + 1
                else:
                    b = mid
            if not (a < hi and col[a] == w):
                tk[k] = w; q[k] = bow[c] * p1[w]
                k += 1
        o = np.argsort(-q[:k], kind="mergesort")
        for i in range(K):
            top[c, i] = tk[o[i]]
    return top


def build_tail_table_sparse(tok, V, K, info=None):
    """Interpolated Kneser-Ney bigram tail table, identical in content to escape_tail_lm.build_tail_table(tok, V,
    'bigram', K) (same rowptr / col / val / bow / p1; the top list holds the same probabilities, ties in any order),
    built without a V x V matrix:  q(w | c) = val[c, w] + bow[c] * p1[w].
    Top list: a token outside the row of c has q = bow[c] * p1[w], and every row token with a larger p1 has a larger q,
    so the K best tokens of q(. | c) lie among the row of c and the K globally most probable unigrams."""
    tok = np.ascontiguousarray(tok)
    K = min(int(K), V)
    key = tok[:-1].astype(np.int64)
    key *= V
    key += tok[1:]
    key.sort()
    new = np.r_[True, key[1:] != key[:-1]]
    start = np.flatnonzero(new)
    cnt = np.diff(np.r_[start, len(key)]).astype(np.int64)
    uq = key[start]
    del key, new
    c, w = uq // V, uq % V
    del uq
    n1, n2 = int((cnt == 1).sum()), int((cnt == 2).sum())
    D2 = n1 / (n1 + 2 * n2) if n1 + n2 > 0 else 0.5
    c1 = np.bincount(w, minlength=V).astype(np.int64)                    # continuation counts N1+(. w)
    m1, m2 = int((c1 == 1).sum()), int((c1 == 2).sum())
    D1 = m1 / (m1 + 2 * m2) if m1 + m2 > 0 else 0.5
    T1, U1 = float(c1.sum()), float((c1 > 0).sum())
    p1 = (np.maximum(c1 - D1, 0) + D1 * U1 / V) / T1
    T2 = np.bincount(c, weights=cnt.astype(np.float64), minlength=V)
    U2 = np.bincount(c, minlength=V).astype(np.float64)
    bow = np.where(T2 > 0, D2 * U2 / np.maximum(T2, 1.0), 1.0)
    rowptr = np.zeros(V + 1, dtype=np.int64); rowptr[1:] = np.cumsum(U2.astype(np.int64))
    col = w.astype(np.int32)
    val = (cnt - D2) / T2[c]
    utop = np.argsort(-p1, kind="stable")[:K].astype(np.int32)
    top = _top_lists(rowptr, col, val, bow, p1, utop, K)
    if info is not None:
        info.update(bigram_types=int(len(col)), bigram_types_seen_once=n1, bigram_types_seen_twice=n2, discount_bigram=D2,
                    tokens_with_one_left_neighbour=m1, tokens_with_two_left_neighbours=m2, discount_unigram=D1,
                    tokens_seen_as_successor=int(U1), smallest_unigram_probability=float(p1.min()),
                    contexts_seen=int((T2 > 0).sum()), top_list_length=K)
    return rowptr, col, val, bow, p1, top


_TAB_NAMES = ("rowptr", "col", "val", "bow", "p1", "top")


def save_tail(path, TAB):
    os.makedirs(path, exist_ok=True)
    for n, a in zip(_TAB_NAMES, TAB):
        np.save(os.path.join(path, n + ".npy"), a)


def load_tail(path, mmap=True):
    return tuple(np.asarray(np.load(os.path.join(path, n + ".npy"), mmap_mode="c" if mmap else None)) for n in _TAB_NAMES)


@njit(parallel=True, cache=True)
def batch_tail_n(x, y, cand, rowptr, col, val, bow, p1, top):
    """escape_tail_lm.batch_tail without the V-sized stamp array. For every position (context token c = x[b, t]):
    lqy = log q(y | c);  mass = sum over the shortlist of q(s | c);  ttok = argmax of q(. | c) outside the shortlist
    (first entry of top[c] that is not in it);  lqt = log q(ttok | c)."""
    B, T_ = x.shape
    m = cand.shape[2]
    lqy = np.zeros((B, T_), dtype=np.float64); mass = np.zeros((B, T_), dtype=np.float64)
    ttok = np.zeros((B, T_), dtype=np.int64); lqt = np.zeros((B, T_), dtype=np.float64)
    S = 4
    while S < 4 * m:
        S *= 2
    for b in prange(B):
        hk = np.zeros(S, dtype=np.int64); hs = np.full(S, -1, dtype=np.int64)
        for t in range(T_):
            c = x[b, t]
            s = 0.0
            for i in range(m):
                w = cand[b, t, i]
                _put(hk, hs, t, w)
                s += tail_q(c, w, rowptr, col, val, bow, p1)
            mass[b, t] = s
            lqy[b, t] = np.log(tail_q(c, y[b, t], rowptr, col, val, bow, p1))
            for i in range(top.shape[1]):
                w = top[c, i]
                if not _has(hk, hs, t, w):
                    ttok[b, t] = w
                    lqt[b, t] = np.log(tail_q(c, w, rowptr, col, val, bow, p1))
                    break
    return lqy, mass, ttok, lqt


# ------------------------------------------------------------------------------- candidate logits without a gather
@njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
def _cdot_fwd(emb, h, cand):
    N, m = cand.shape
    d = emb.shape[1]
    z = np.empty((N, m), dtype=np.float32)
    for n in prange(N):
        for i in range(m):
            e = emb[cand[n, i]]
            s = np.float32(0.0)
            for k in range(d):
                s += e[k] * h[n, k]
            z[n, i] = s
    return z


@njit(parallel=True, cache=True)
def _cdot_bwd_h(emb, cand, g):
    N, m = cand.shape
    d = emb.shape[1]
    gh = np.zeros((N, d), dtype=np.float32)
    for n in prange(N):
        for i in range(m):
            e = emb[cand[n, i]]
            gi = g[n, i]
            for k in range(d):
                gh[n, k] += gi * e[k]
    return gh


@njit(parallel=True, cache=True)
def _cdot_bwd_emb(V, h, cand, g, nthreads):
    """gradient of the candidate logits w.r.t. the embedding table (dense [V, d]); thread p owns the rows with
    id % nthreads == p, so the scatter-add is race-free and its result does not depend on the thread count."""
    N, m = cand.shape
    d = h.shape[1]
    ge = np.zeros((V, d), dtype=np.float32)
    for p in prange(nthreads):
        for n in range(N):
            for i in range(m):
                w = cand[n, i]
                if w % nthreads == p:
                    gi = g[n, i]
                    for k in range(d):
                        ge[w, k] += gi * h[n, k]
    return ge


class CandDot(torch.autograd.Function):
    """z[n, i] = <emb[cand[n, i]], h[n]>  (emb [V, d], h [N, d], cand int64 [N, m]) with numba kernels."""

    @staticmethod
    def forward(ctx, emb, h, cand):
        ctx.save_for_backward(emb, h, cand)
        return torch.from_numpy(_cdot_fwd(emb.detach().numpy(), h.detach().numpy(), cand.numpy()))

    @staticmethod
    def backward(ctx, g):
        emb, h, cand = ctx.saved_tensors
        g = np.ascontiguousarray(g.numpy())
        ge = gh = None
        if ctx.needs_input_grad[0]:
            ge = torch.from_numpy(_cdot_bwd_emb(emb.shape[0], h.detach().numpy(), cand.numpy(), g, 4))
        if ctx.needs_input_grad[1]:
            gh = torch.from_numpy(_cdot_bwd_h(emb.detach().numpy(), cand.numpy(), g))
        return ge, gh, None


# ---------------------------------------------------------------------------------------------------------- model
class TailHeadN(nn.Module):
    """escape_tail_lm.TailHead (learned ESCAPE, count tail) for any vocabulary size and index order.
    IDX: flat index; TAB: tail table or None (then only the training loss is available, see logp)."""

    def __init__(self, V, d, L, T, m, IDX, TAB=None, prior=True, gather=False):
        super().__init__()
        self.V, self.m, self.IDX, self.TAB, self.gather = V, m, IDX, TAB, bool(gather)
        self.lm = LM(V, d, L, T, 0, 0)
        nn.init.normal_(self.lm.emb.weight, std=0.02); nn.init.normal_(self.lm.pos.weight, std=0.02)
        self.esc = nn.Linear(d, 1)
        self.a = nn.Parameter(torch.ones(1) if prior else torch.zeros(1), requires_grad=bool(prior))
        self.off = nn.Parameter(torch.zeros(len(IDX[3])), requires_grad=bool(prior))     # one offset per context length 0..order-1

    def head(self, x):
        """log-probabilities of the m candidates and of ESCAPE at every position: [B, T, m + 1]."""
        B, T_ = x.shape
        cand, feat, lev = batch_shortlists_n(x.numpy(), self.m, *self.IDX)
        cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
        h = self.lm.hidden(x)
        if self.gather:                                                      # the formula of TailHead, for tests
            zc = (self.lm.emb(cand) * h[:, :, None, :]).sum(-1)
        else:
            zc = CandDot.apply(self.lm.emb.weight, h.reshape(B * T_, -1), cand.view(B * T_, self.m)).view(B, T_, self.m)
        zc = zc + self.a * feat + self.off[lev]
        return torch.log_softmax(torch.cat([zc, self.esc(h)], -1), -1), cand

    def loss_parts(self, x, y):
        """(log P of the true candidate or of ESCAPE, in-list mask). The training loss is minus the mean of the
        first: for a position whose token is outside the list, log P(y) = log P(ESC) + [log q(y|c) - log(1 - list
        mass)], and the bracket does not depend on the parameters."""
        head, cand = self.head(x)
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        tgt = torch.where(in_sl, hit.float().argmax(-1), torch.full_like(y, self.m))
        return head.gather(-1, tgt[..., None])[..., 0], in_sl

    def logp(self, x, y):
        """exact log P(y) and decoding diagnostics (same keys as TailHead.logp). No [.., V] tensor is formed."""
        m = self.m
        head, cand = self.head(x)
        lqy, mass, ttok, lqt = batch_tail_n(x.numpy(), y.numpy(), cand.numpy(), *self.TAB)
        lqy, mass, ttok, lqt = (torch.from_numpy(v) for v in (lqy, mass, ttok, lqt))
        ltm = (1.0 - mass).clamp_min(1e-300).log()                           # float64
        lc, lesc = head[..., :m], head[..., m]
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        lp_tail = lesc + (lqy - ltm).float()
        tail_best = lesc + (lqt - ltm).float()
        lp = torch.where(in_sl, (lc * hit).sum(-1), lp_tail)
        with torch.no_grad():
            bh, bi = lc.max(-1)
            head_tok = cand.gather(2, bi[..., None])[..., 0]
            tail_wins = tail_best > bh
            exact_tok = torch.where(tail_wins, ttok, head_tok)
        return {"lp": lp, "in_sl": in_sl, "pesc": lesc.exp(), "head_tok": head_tok, "exact_tok": exact_tok,
                "tail_wins": tail_wins, "lc": lc, "cand": cand, "lesc": lesc, "lp_tail_y": lp_tail,
                "tail_const": (lqy - ltm).float(), "list_mass": mass}

    @torch.no_grad()
    def full_distribution(self, x):
        """log P(w | context) for every w in the vocabulary at every position: [B, T, V] (slow; for tests)."""
        B, T_ = x.shape
        y = torch.zeros_like(x)
        out = torch.empty(B, T_, self.V, dtype=torch.float64)
        for w in range(self.V):
            out[..., w] = self.logp(x, y + w)["lp"].double()
        return out


# --------------------------------------------------------------------------------------------------------- engine
@njit(cache=True)
def generate_tail_n(prompt, n_new, m, mode, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb,
                    mem_in, mem_out, heads, esc_w, esc_b, a, off, ck, nt, ls, bounds, uni, uls,
                    rowptr, col, val, bow, p1, top):
    """Exact greedy decoding of TailHeadN (tiny_infer_tail.generate_tail with the flat index and the small set).
    mode 0: exact greedy (the count tail is consulted only when P(ESC) > best candidate probability).
    mode 2: head-only greedy (never a tail token; an approximation of mode 0).
    Returns (tokens, number of tail comparisons, number of tail tokens emitted)."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    toks = np.zeros(len(prompt) + n_new, dtype=np.int64)
    toks[:len(prompt)] = prompt
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    S = 4
    while S < 4 * m:
        S *= 2
    hk = np.zeros(S, dtype=np.int64); hs = np.full(S, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    h = np.zeros(d, dtype=np.float32)
    ncmp = 0; ntail = 0
    for t in range(len(prompt)):
        h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
    for t in range(len(prompt) - 1, len(prompt) + n_new - 1):
        if t >= len(prompt):
            h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        cands_n(toks, t, m, ck, nt, ls, bounds, uni, uls, hk, hs, t, cand, feat, lev)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = np.dot(emb[cand[i]], h) + a * feat[i] + off[lev[i]]
            if v > bv:
                bv, best = v, cand[i]
        if mode == 0:
            e = np.dot(esc_w, h) + esc_b
            if e > bv:
                ncmp += 1
                c = toks[t]
                mass = 0.0
                for i in range(m):
                    mass += tail_q(c, cand[i], rowptr, col, val, bow, p1)
                tt = -1
                for i in range(top.shape[1]):
                    if not _has(hk, hs, t, top[c, i]):
                        tt = top[c, i]
                        break
                lqt = np.log(tail_q(c, tt, rowptr, col, val, bow, p1))
                if e + (lqt - np.log(max(1.0 - mass, 1e-300))) > bv:
                    best = tt
                    ntail += 1
        toks[t + 1] = best
    return toks, ncmp, ntail


# ------------------------------------------------- the same decoding loop on the faster core of tiny_infer_fast (w8)
from tiny_infer_fast import step_fast, _dot  # noqa: E402


@njit(cache=True)
def generate_tail_fast_n(prompt, n_new, m, mode, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b,
                         nfw, nfb, mem_in, mem_out, heads, esc_w, esc_b, a_, off, ck, nt, ls, bounds, uni, uls,
                         rowptr, col, val, bow, p1, top):
    """generate_tail_n with the core step of tiny_infer_fast (weights from tiny_infer_fast.prepare). Same decoding
    rule; the hidden state can differ from the reference engine's in the last float32 bits (different summation
    order), so tokens can differ at numerical near-ties only."""
    L, d, T = qkvT.shape[0], emb.shape[1], pos.shape[0]
    dh = d // heads
    P = len(prompt)
    toks = np.zeros(P + n_new, dtype=np.int64)
    toks[:P] = prompt
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    hf = np.zeros(d, dtype=np.float32)
    S = 4
    while S < 4 * m:
        S *= 2
    hk = np.zeros(S, dtype=np.int64); hs = np.full(S, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    ncmp = 0; ntail = 0
    for t in range(P + n_new - 1):
        step_fast(toks, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                  Kt, Vc, heads, h, x, y, a, u, sc, hf)
        if t < P - 1:
            continue
        cands_n(toks, t, m, ck, nt, ls, bounds, uni, uls, hk, hs, t, cand, feat, lev)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = _dot(emb[cand[i]], hf) + a_ * feat[i] + off[lev[i]]
            if v > bv:
                bv, best = v, cand[i]
        if mode == 0:
            e = _dot(esc_w, hf) + esc_b
            if e > bv:
                ncmp += 1
                c = toks[t]
                mass = 0.0
                for i in range(m):
                    mass += tail_q(c, cand[i], rowptr, col, val, bow, p1)
                tt = -1
                for i in range(top.shape[1]):
                    if not _has(hk, hs, t, top[c, i]):
                        tt = top[c, i]
                        break
                lqt = np.log(tail_q(c, tt, rowptr, col, val, bow, p1))
                if e + (lqt - np.log(max(1.0 - mass, 1e-300))) > bv:
                    best = tt
                    ntail += 1
        toks[t + 1] = best
    return toks, ncmp, ntail


# ---------------------------------------------- a Kneser-Ney table on disk (to score with it later without rebuilding)
def save_kn(path, kn):
    """the arrays KneserNey.logprob needs (not the successor lists)."""
    import json
    os.makedirs(path, exist_ok=True)
    for n in range(1, kn.N + 1):
        np.save(os.path.join(path, f"G{n}.npy"), kn.G[n]); np.save(os.path.join(path, f"Cnt{n}.npy"), kn.Cnt[n])
        if n > 1:
            np.save(os.path.join(path, f"C{n}.npy"), kn.C[n]); np.save(os.path.join(path, f"T{n}.npy"), kn.T[n])
            np.save(os.path.join(path, f"U{n}.npy"), kn.U[n])
    json.dump({"N": kn.N, "V": kn.V, "D": {str(n): float(d) for n, d in kn.D.items()}, "T1": kn.T[1], "U1": kn.U[1]},
              open(os.path.join(path, "meta.json"), "w"))


def load_kn(path, mmap=True):
    """KneserNey object with the saved tables (memory-mapped read-only by default); logprob() works as on the original."""
    import json
    mt = json.load(open(os.path.join(path, "meta.json")))
    kn = object.__new__(KneserNey)
    kn.N, kn.V = mt["N"], mt["V"]
    kn.D = {int(n): d for n, d in mt["D"].items()}
    kn.G, kn.Cnt, kn.C, kn.T, kn.U, kn.succ, kn.succ_pos = {}, {}, {}, {1: mt["T1"]}, {1: mt["U1"]}, {}, {}
    ld = lambda f: np.load(os.path.join(path, f), mmap_mode="r" if mmap else None)
    for n in range(1, kn.N + 1):
        kn.G[n], kn.Cnt[n] = ld(f"G{n}.npy"), ld(f"Cnt{n}.npy")
        if n > 1:
            kn.C[n], kn.T[n], kn.U[n] = ld(f"C{n}.npy"), ld(f"T{n}.npy"), ld(f"U{n}.npy")
    return kn


@njit(cache=True)
def head_cost_probe(toks, m, mode, emb, ck, nt, ls, bounds, uni, uls, rowptr, col, val, bow, p1, top):
    """Timing probe for everything in a decoding step that is NOT the core network, replayed over a token sequence:
    mode 0: the index lookups (cands_n);  mode 1: + the m candidate products with a fixed vector (the embedding rows
    are fetched);  mode 2: + the count mass of the list under the bigram tail table at EVERY position (in decoding it
    is needed only where P(ESC) exceeds the best candidate). Returns a checksum (so that nothing is optimised away)."""
    d = emb.shape[1]
    S = 4
    while S < 4 * m:
        S *= 2
    hk = np.zeros(S, dtype=np.int64); hs = np.full(S, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    h = np.full(d, np.float32(0.01), dtype=np.float32)
    acc = 0.0
    for t in range(len(toks) - 1):
        cands_n(toks, t, m, ck, nt, ls, bounds, uni, uls, hk, hs, t, cand, feat, lev)
        acc += cand[0] + feat[m - 1]
        if mode >= 1:
            for i in range(m):
                acc += np.dot(emb[cand[i]], h)
        if mode >= 2:
            c = toks[t]
            for i in range(m):
                acc += tail_q(c, cand[i], rowptr, col, val, bow, p1)
    return acc
