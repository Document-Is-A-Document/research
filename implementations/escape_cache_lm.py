"""Two-level shortlist output layer (escape_lm.py) extended with a context cache (experiments/04h_escape_cache.py).

For position t of a window, using ONLY tokens at positions <= t:
  cache candidates (up to c of the m slots, placed first, de-duplicated):
    source 1: tokens that followed earlier occurrences of the 2-gram (x[t-1], x[t]) in the window, most recent first
    source 2: tokens that followed earlier occurrences of x[t], most recent first
    source 3: (optional) the most recent distinct tokens of the window
  then the index successors exactly as in escape_lm (longest context first, unigram fill), skipping duplicates,
  until there are exactly m distinct candidates.
  The model is set-based, so "cache first" only decides WHICH index candidates are dropped: the lowest-ranked ones.

Per candidate w:
  feat, lev : index log-share and context order (0..3) if w is among the first m index candidates of this context;
              otherwise feat = 0 and lev = 4 (a learned constant off[4] takes the place of the count prior)
  src       : 0 index slot, 1/2/3 the cache source that produced it
  cf[0..4]  : log(1 + #earlier occurrences of (x[t-1], x[t]) followed by w), log(1 + #earlier x[t] followed by w),
              log(1 + #occurrences of w at positions <= t), 1[w occurred], 1[w occurred] * 0.2 * log(1 + t - last position of w)
              (computed for every candidate, cache slot or index slot)

logit(w) = E_w.h + a*feat + off[lev] + wc . cf + soff[src]      (new parameters: off[4], wc (5), soff (3) = 9 scalars)
Everything else (ESC unit, tail softmax over the rest of the vocabulary, diagnostics) is escape_lm.Head.logp.
"""
import numpy as np
import torch
import torch.nn as nn
from numba import njit, prange
from tiny_lm import LM
from tiny_infer import _key
from escape_lm import build_index  # noqa: F401  (re-exported)

NCF = 5


@njit(cache=True)
def _index_cands(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, bpos, cand, feat, lev):
    """escape_lm._one, returning the number of candidates and recording each token's slot in bpos (stamp id = t)."""
    c = 0
    for n in (3, 2, 1):
        if t - n + 1 < 0:
            continue
        if n == 3:
            ck, nt, ls = ck4, nt4, ls4
        elif n == 2:
            ck, nt, ls = ck3, nt3, ls3
        else:
            ck, nt, ls = ck2, nt2, ls2
        q = _key(toks, t, n)
        i = np.searchsorted(ck, q)
        lo = i
        while i < ck.shape[0] and ck[i] == q and i < lo + m:
            w = nt[i]
            if stamp[w] != t:
                stamp[w] = t; bpos[w] = c
                cand[c] = w; feat[c] = ls[i]; lev[c] = n
                c += 1
                if c >= m:
                    return c
            i += 1
    for i in range(uni.shape[0]):
        w = uni[i]
        if stamp[w] != t:
            stamp[w] = t; bpos[w] = c
            cand[c] = w; feat[c] = uls[i]; lev[c] = 0
            c += 1
            if c >= m:
                return c
    return c


@njit(cache=True)
def _row(toks, m, c, recent, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, cand, feat, lev, src, cf):
    T_ = toks.shape[0]
    stamp = np.full(V, -1, dtype=np.int64); bpos = np.zeros(V, dtype=np.int64)
    seen = np.full(V, -1, dtype=np.int64)
    s0 = np.full(V, -1, dtype=np.int64); c0 = np.zeros(V, dtype=np.int64); last = np.zeros(V, dtype=np.int64)
    s1 = np.full(V, -1, dtype=np.int64); c1 = np.zeros(V, dtype=np.int64); c2 = np.zeros(V, dtype=np.int64)
    bc = np.zeros(m, dtype=np.int64); bf = np.zeros(m, dtype=np.float32); bl = np.zeros(m, dtype=np.int64)
    for t in range(T_):                                  # everything below reads toks[0..t] only
        nb = _index_cands(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, bpos, bc, bf, bl)
        xt = toks[t]
        xp = toks[t - 1] if t > 0 else -1
        for s in range(t + 1):                           # window statistics
            w = toks[s]
            if s0[w] != t:
                s0[w] = t; c0[w] = 0
            c0[w] += 1; last[w] = s
        for s in range(t):                               # successor toks[s+1] has index <= t
            if toks[s] == xt:
                w = toks[s + 1]
                if s1[w] != t:
                    s1[w] = t; c1[w] = 0; c2[w] = 0
                c1[w] += 1
                if s > 0 and toks[s - 1] == xp:
                    c2[w] += 1
        k = 0
        if c > 0:
            for s in range(t - 1, 0, -1):                # source 1: earlier occurrences of the 2-gram
                if k >= c:
                    break
                if toks[s] == xt and toks[s - 1] == xp:
                    w = toks[s + 1]
                    if seen[w] != t:
                        seen[w] = t; cand[t, k] = w; src[t, k] = 1; k += 1
            for s in range(t - 1, -1, -1):               # source 2: earlier occurrences of the token
                if k >= c:
                    break
                if toks[s] == xt:
                    w = toks[s + 1]
                    if seen[w] != t:
                        seen[w] = t; cand[t, k] = w; src[t, k] = 2; k += 1
            if recent:
                for s in range(t, -1, -1):               # source 3: most recent distinct tokens
                    if k >= c:
                        break
                    w = toks[s]
                    if seen[w] != t:
                        seen[w] = t; cand[t, k] = w; src[t, k] = 3; k += 1
        for i in range(nb):                              # index successors, best first
            if k >= m:
                break
            w = bc[i]
            if seen[w] != t:
                seen[w] = t; cand[t, k] = w; src[t, k] = 0; k += 1
        w = 0
        while k < m:                                     # only if the index has fewer than m distinct tokens (toy vocabularies)
            if seen[w] != t:
                seen[w] = t; cand[t, k] = w; src[t, k] = 0; k += 1
            w += 1
        for j in range(m):
            w = cand[t, j]
            if stamp[w] == t:
                feat[t, j] = bf[bpos[w]]; lev[t, j] = bl[bpos[w]]
            else:
                feat[t, j] = 0.0; lev[t, j] = 4
            n0 = c0[w] if s0[w] == t else 0
            n1 = c1[w] if s1[w] == t else 0
            n2 = c2[w] if s1[w] == t else 0
            cf[t, j, 0] = np.log(1.0 + n2); cf[t, j, 1] = np.log(1.0 + n1); cf[t, j, 2] = np.log(1.0 + n0)
            if n0 > 0:
                cf[t, j, 3] = 1.0; cf[t, j, 4] = 0.2 * np.log(1.0 + t - last[w])
            else:
                cf[t, j, 3] = 0.0; cf[t, j, 4] = 0.0


@njit(parallel=True, cache=True)
def batch_cache_shortlists(x, m, c, recent, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """x [B,T] int64 -> cand [B,T,m] (m distinct tokens), feat, lev (0..4), src (0..3), cf [B,T,m,NCF]."""
    B, T_ = x.shape
    cand = np.zeros((B, T_, m), dtype=np.int64); feat = np.zeros((B, T_, m), dtype=np.float32)
    lev = np.zeros((B, T_, m), dtype=np.int64); src = np.zeros((B, T_, m), dtype=np.int64)
    cf = np.zeros((B, T_, m, NCF), dtype=np.float32)
    for b in prange(B):
        _row(x[b], m, c, recent, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, cand[b], feat[b], lev[b], src[b], cf[b])
    return cand, feat, lev, src, cf


class CacheHead(nn.Module):
    def __init__(self, V, d, L, T, m, IDX, c=16, feats=True, recent=True, mem_in=0, prior=True):
        super().__init__()
        assert V >= m
        self.V, self.m, self.IDX, self.c, self.feats, self.recent = V, m, IDX, int(c), bool(feats), bool(recent)
        self.lm = LM(V, d, L, T, mem_in, 0)
        nn.init.normal_(self.lm.emb.weight, std=0.02); nn.init.normal_(self.lm.pos.weight, std=0.02)
        if self.lm.min is not None:
            for e in self.lm.min:
                nn.init.zeros_(e.weight)
        self.esc = nn.Linear(d, 1)
        self.a = nn.Parameter(torch.ones(1) if prior else torch.zeros(1), requires_grad=bool(prior))
        self.off = nn.Parameter(torch.zeros(5))                      # orders 0..3 as in escape_lm, [4] = not an index candidate
        self.wc = nn.Parameter(torch.zeros(NCF), requires_grad=self.feats)
        self.soff = nn.Parameter(torch.zeros(3), requires_grad=self.feats)   # cache source 1, 2, 3 (index slot = 0, fixed)

    def shortlists(self, x):
        return [torch.from_numpy(a) for a in batch_cache_shortlists(x.numpy(), self.m, self.c, self.recent, self.V, *self.IDX)]

    def logp(self, x, y):
        """returns log P(y), plus diagnostics (in_shortlist mask, P(esc), head-greedy token, exact-greedy token, tail needed)
        and the candidate tensors (cand, src) for extra diagnostics."""
        cand, feat, lev, src, cf = self.shortlists(x)
        h = self.lm.hidden(x)
        z = h @ self.lm.emb.weight.t()                                   # [B,T,V]
        zc = z.gather(2, cand) + self.a * feat + self.off[lev]           # [B,T,m]
        if self.feats:
            zc = zc + cf @ self.wc + torch.cat([self.soff.new_zeros(1), self.soff])[src]
        e = self.esc(h)                                                  # [B,T,1]
        head = torch.log_softmax(torch.cat([zc, e], -1), -1)             # [B,T,m+1]
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        lp_in = (head[..., :self.m] * hit).sum(-1)
        zt = z.scatter(2, cand, float("-inf"))
        lt = torch.log_softmax(zt, -1)
        lp_tail = head[..., self.m] + lt.gather(2, y[..., None])[..., 0]
        lp = torch.where(in_sl, lp_in, lp_tail)
        with torch.no_grad():
            bh, bi = head[..., :self.m].max(-1)
            head_tok = cand.gather(2, bi[..., None])[..., 0]
            need_tail = head[..., self.m] > bh                               # a tail token could beat the best candidate
            tail_best_lp, tail_tok = lt.max(-1)
            exact_tok = torch.where(need_tail & (head[..., self.m] + tail_best_lp > bh), tail_tok, head_tok)
        return lp, in_sl, head[..., self.m].exp(), head_tok, exact_tok, need_tail, cand, src
