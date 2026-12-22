"""Two-level output layer whose shortlist also uses 4-token contexts (order-5 successor index); worker p3.

Same model as escape_lm.Head; only the candidate source differs: successors of the last 4 tokens first, then of the
last 3, 2, 1, then frequent unigrams. IDX is lean_index.build_index_lean(train, V, order=5) (14 arrays).
The per-level offset vector has 5 entries (context length 0..4) instead of 4.
"""
import numpy as np
import torch
import torch.nn as nn
from numba import njit, prange
from tiny_infer import _key
from escape_lm import Head


@njit(cache=True)
def _one5(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, ck5, nt5, ls5, uni, uls, stamp, sid, cand, feat, lev):
    c = 0
    for n in (4, 3, 2, 1):
        if t - n + 1 < 0:
            continue
        if n == 4:
            ck, nt, ls = ck5, nt5, ls5
        elif n == 3:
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
            if stamp[w] != sid:
                stamp[w] = sid
                cand[c] = w; feat[c] = ls[i]; lev[c] = n
                c += 1
                if c >= m:
                    return
            i += 1
    for i in range(uni.shape[0]):
        w = uni[i]
        if stamp[w] != sid:
            stamp[w] = sid
            cand[c] = w; feat[c] = uls[i]; lev[c] = 0
            c += 1
            if c >= m:
                return


@njit(parallel=True, cache=True)
def batch_shortlists5(x, m, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, ck5, nt5, ls5, uni, uls):
    B, T_ = x.shape
    cand = np.zeros((B, T_, m), dtype=np.int64); feat = np.zeros((B, T_, m), dtype=np.float32)
    lev = np.zeros((B, T_, m), dtype=np.int64)
    for b in prange(B):
        stamp = np.full(V, -1, dtype=np.int64)
        for t in range(T_):
            _one5(x[b], t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, ck5, nt5, ls5, uni, uls, stamp, t,
                  cand[b, t], feat[b, t], lev[b, t])
    return cand, feat, lev


class Head5(Head):
    def __init__(self, V, d, L, T, m, IDX, mem_in=0, prior=True):
        assert len(IDX) == 14, "Head5 needs an order-5 index (lean_index.build_index_lean(..., order=5))"
        super().__init__(V, d, L, T, m, IDX, mem_in, prior)
        self.off = nn.Parameter(torch.zeros(5), requires_grad=bool(prior))

    def logp(self, x, y):
        """Same computation as escape_lm.Head.logp with the order-5 shortlist."""
        cand, feat, lev = batch_shortlists5(x.numpy(), self.m, self.V, *self.IDX)
        cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
        h = self.lm.hidden(x)
        z = h @ self.lm.emb.weight.t()
        zc = z.gather(2, cand) + self.a * feat + self.off[lev]
        e = self.esc(h)
        head = torch.log_softmax(torch.cat([zc, e], -1), -1)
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
            need_tail = head[..., self.m] > bh
            tail_best_lp, tail_tok = lt.max(-1)
            exact_tok = torch.where(need_tail & (head[..., self.m] + tail_best_lp > bh), tail_tok, head_tok)
        return lp, in_sl, head[..., self.m].exp(), head_tok, exact_tok, need_tail
