"""Two-level output layer with an n-gram successor shortlist as the head (see experiments/04g_escape_softmax.py).

build_index(train, V)            -> list of arrays IDX (successor lists with log shares, unigram fill)
batch_shortlists(x, m, V, *IDX)  -> candidates, log-share feature, context order for every position
Head(V, d, L, T, m, IDX, ...)    -> PyTorch model; .logp(x, y) gives exact log P(y) and decoding diagnostics
"""
import numpy as np
import torch
import torch.nn as nn
from numba import njit, prange
from tiny_lm import LM
from ngram import KneserNey
from tiny_infer import _key


def build_index(train, V):
    kn = KneserNey(train, 4, V, keep_successors=True)
    IDX = []
    for n in (2, 3, 4):
        ck, nt, cn = kn.succ[n]
        new = np.r_[True, ck[1:] != ck[:-1]]
        tot = np.add.reduceat(cn.astype(np.float64), np.flatnonzero(new))
        IDX += [ck, nt, np.log(cn / tot[np.cumsum(new) - 1]).astype(np.float32)]
    order_u = np.asarray(kn.top_unigrams, dtype=np.int32)
    cnt_by_tok = np.zeros(V)
    np.add.at(cnt_by_tok, kn.succ[2][1], kn.succ[2][2])
    IDX += [order_u, np.log(np.maximum(cnt_by_tok[order_u], 0.5) / cnt_by_tok.sum()).astype(np.float32)]
    return IDX



def build_index_kn(train, V, chunk=5_000_000):
    """Same candidate lists as build_index, but the per-candidate feature is the log of the interpolated
    Kneser-Ney probability of the candidate at the order of the context it was found under (smoothed with all
    shorter contexts), instead of the raw log share within that context. Costs nothing extra at decoding time:
    the value is stored next to each successor."""
    train = np.ascontiguousarray(train)
    kn = KneserNey(train, 4, V, keep_successors=True, keep_positions=True)
    IDX = []
    for n in (2, 3, 4):
        ck, nt, cn = kn.succ[n]
        pos = kn.succ_pos[n]
        lp = np.empty(len(pos), dtype=np.float32)
        for i in range(0, len(pos), chunk):
            lp[i:i + chunk] = kn.logprob(train, pos[i:i + chunk], order=n)[0]
        IDX += [ck, nt, lp]
        del kn.succ_pos[n]
    order_u = np.asarray(kn.top_unigrams, dtype=np.int32)
    IDX += [order_u, kn.logprob(train, kn.top_unigram_pos, order=1)[0].astype(np.float32)]
    return IDX

@njit(cache=True)
def _one(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, sid, cand, feat, lev):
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
def batch_shortlists(x, m, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    B, T_ = x.shape
    cand = np.zeros((B, T_, m), dtype=np.int64); feat = np.zeros((B, T_, m), dtype=np.float32)
    lev = np.zeros((B, T_, m), dtype=np.int64)
    for b in prange(B):
        stamp = np.full(V, -1, dtype=np.int64)
        for t in range(T_):
            _one(x[b], t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand[b, t], feat[b, t], lev[b, t])
    return cand, feat, lev



class Head(nn.Module):
    def __init__(self, V, d, L, T, m, IDX, mem_in=0, prior=True):
        super().__init__()
        self.V, self.m, self.IDX = V, m, IDX
        self.lm = LM(V, d, L, T, mem_in, 0)
        nn.init.normal_(self.lm.emb.weight, std=0.02); nn.init.normal_(self.lm.pos.weight, std=0.02)
        if self.lm.min is not None:
            for e in self.lm.min:
                nn.init.zeros_(e.weight)
        self.esc = nn.Linear(d, 1)
        self.a = nn.Parameter(torch.ones(1) if prior else torch.zeros(1), requires_grad=bool(prior))
        self.off = nn.Parameter(torch.zeros(4), requires_grad=bool(prior))
    @staticmethod
    def _cpu_tokens(x):
        """the token ids as a numpy array for the CPU lookup, whatever device x is on."""
        return x.numpy() if x.device.type == "cpu" else x.cpu().numpy()

    def logp(self, x, y):
        """returns log P(y), plus diagnostics (in_shortlist mask, P(esc), head-greedy token, exact-greedy token, tail needed)."""
        # the candidate lookup always runs on the CPU (numba); the tensors follow x's device (a no-op on the CPU)
        dev = x.device
        cand, feat, lev = batch_shortlists(self._cpu_tokens(x), self.m, self.V, *self.IDX)
        cand, feat, lev = torch.from_numpy(cand).to(dev), torch.from_numpy(feat).to(dev), torch.from_numpy(lev).to(dev)
        h = self.lm.hidden(x)
        z = h @ self.lm.emb.weight.t()                                   # [B,T,V]
        zc = z.gather(2, cand) + self.a * feat + self.off[lev]           # [B,T,m]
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
        return lp, in_sl, head[..., self.m].exp(), head_tok, exact_tok, need_tail


