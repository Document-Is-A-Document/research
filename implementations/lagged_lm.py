"""Task n1: the two-level short-list model (escape_lm.Head, unchanged) as a per-token FAST LANE that also receives
a lagged state of a frozen heavy model at its input.

    input_t = emb(x_t) + pos_t + [ W ((g_src(t) - mu) / sigma) + b ] * has_state_t + stale_emb[staleness_t]

g_src(t) is the heavy model's final hidden state at stream position src(t) <= t (n1_common.lag_sources); mu, sigma
are fixed per-dimension statistics of the heavy state (a constant affine map, foldable into W and b); stale_emb is
a learned vector per staleness value (row 0 = "no heavy state"). Within a block of K tokens the projected state is
ONE vector, computed once per block; per token the fast lane only adds two cached vectors to its input, so its
per-token arithmetic is that of the plain two-level model. With dg = 0 the class is exactly escape_lm.Head.

logp()        same outputs as Head.logp (full vocabulary product at every position); reference implementation.
logp_sparse() the same numbers with the vocabulary product evaluated only where it is needed: at positions whose
              target is outside the short list (training loss) and, with diagnostics, where the escape test fires.
              Exactly the same loss and gradients, several times cheaper at a 29k vocabulary (tests/test_lagged.py).
"""
import math
import numpy as np
import torch
import torch.nn as nn
from escape_lm import Head, batch_shortlists


class LaggedHead(Head):
    def __init__(self, V, d, L, T, m, IDX, dg=0, prior=True, max_stale=64, g_mean=None, g_std=None, adapter="linear", param="scaled"):
        super().__init__(V, d, L, T, m, IDX, 0, prior)        # identical initialisation of the shared parameters
        self.dg, self.d, self.max_stale, self.adapter, self.param = dg, d, max_stale, adapter, param
        if dg:
            self.register_buffer("g_mean", torch.zeros(dg) if g_mean is None else torch.as_tensor(g_mean, dtype=torch.float32))
            self.register_buffer("g_std", torch.ones(dg) if g_std is None else torch.as_tensor(g_std, dtype=torch.float32))
            # Both parametrisations start with a projected vector of the size of a token embedding (rms 0.02).
            #   "scaled": u = W g / sqrt(n_in), W ~ N(0, 0.02^2). An Adam step of size lr on every weight then moves
            #             u by about lr, the same rate at which a token embedding moves (the default).
            #   "plain" : u = W g, W ~ N(0, (0.02 / sqrt(n_in))^2). The same Adam step moves u by lr * sqrt(n_in):
            #             the projected state outgrows the token embeddings within a few steps.
            n_in = dg
            self.pscale = 1.0 / math.sqrt(n_in) if param == "scaled" else 1.0
            w_std = 0.02 if param == "scaled" else 0.02 / math.sqrt(n_in)
            if adapter == "linear":
                self.proj = nn.Linear(dg, d)
                nn.init.normal_(self.proj.weight, std=w_std); nn.init.zeros_(self.proj.bias)
            else:                                             # "mlp": one hidden layer of width dg (still once per block)
                self.proj = nn.Sequential(nn.Linear(dg, dg), nn.GELU(), nn.Linear(dg, d))
                nn.init.normal_(self.proj[2].weight, std=w_std); nn.init.zeros_(self.proj[2].bias)
            self.stale = nn.Embedding(max_stale + 1, d)
            nn.init.normal_(self.stale.weight, std=0.02)

    # ---- input side ----------------------------------------------------------------------------------------
    def project(self, g):
        """heavy state(s) [..., dg] -> the vector added to the fast lane's input [..., d] (once per block)."""
        return self.proj((g - self.g_mean) / self.g_std) * self.pscale

    def inject(self, g, stale):
        """g [B,T,dg] float32 (anything where stale == 0), stale [B,T] long -> [B,T,d]."""
        has = (stale > 0)[..., None]
        return self.project(g) * has + self.stale(stale)

    def hidden(self, x, inj=None):
        h = self.lm.emb(x) + self.lm.pos(torch.arange(x.shape[1]))[None]
        if inj is not None:
            h = h + inj
        for b in self.lm.blocks:
            h = b(h)
        return self.lm.nf(h)

    def shortlists(self, x):
        cand, feat, lev = batch_shortlists(x.numpy(), self.m, self.V, *self.IDX)
        return torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)

    # ---- output side: reference (full) ---------------------------------------------------------------------
    def logp(self, x, y, inj=None, sl=None):
        """Head.logp with the injected input: (log P(y), in_shortlist, P(esc), head-greedy token, exact-greedy
        token, tail needed)."""
        cand, feat, lev = self.shortlists(x) if sl is None else sl
        h = self.hidden(x, inj)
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

    # ---- output side: sparse (same numbers) ----------------------------------------------------------------
    def logp_sparse(self, x, y, inj=None, sl=None, diagnostics=False):
        """log P(y) [B,T] with the V*d product only at positions that need it. Returns (lp, in_shortlist) or, with
        diagnostics, the six outputs of logp()."""
        cand, feat, lev = self.shortlists(x) if sl is None else sl
        h = self.hidden(x, inj)
        E = self.lm.emb.weight
        zc = torch.einsum("btmd,btd->btm", E[cand], h) + self.a * feat + self.off[lev]
        e = self.esc(h)
        head = torch.log_softmax(torch.cat([zc, e], -1), -1)
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        lp_in = (head[..., :self.m] * hit).sum(-1)
        lesc = head[..., self.m]
        if diagnostics:
            with torch.no_grad():
                bh, bi = head[..., :self.m].max(-1)
                head_tok = cand.gather(2, bi[..., None])[..., 0]
                need_tail = lesc > bh
            sel = ~in_sl | need_tail
        else:
            sel = ~in_sl
        lp = lp_in
        if bool(sel.any()):
            hs, cs, ys = h[sel], cand[sel], y[sel]
            lt = torch.log_softmax((hs @ E.t()).scatter(1, cs, float("-inf")), -1)       # [n_sel, V]
            lp_tail = lesc[sel] + lt.gather(1, ys[:, None])[:, 0]
            out_sel = ~in_sl[sel]
            lp = lp_in.clone()
            lp[sel] = torch.where(out_sel, lp_tail, lp_in[sel])
        if not diagnostics:
            return lp, in_sl
        with torch.no_grad():
            exact_tok = head_tok.clone()
            if bool(sel.any()):
                tb_lp, tb_tok = lt.max(-1)
                nt = need_tail[sel]
                win = nt & (lesc[sel] + tb_lp > bh[sel])
                exact_tok[sel] = torch.where(win, tb_tok, head_tok[sel])
        return lp, in_sl, lesc.exp(), head_tok, exact_tok, need_tail

    @torch.no_grad()
    def full_distribution(self, x, inj=None):
        """log P(w | context) for every vocabulary token w at every position [B,T,V] (tests: sums to 1)."""
        cand, feat, lev = self.shortlists(x)
        h = self.hidden(x, inj)
        z = h @ self.lm.emb.weight.t()
        zc = z.gather(2, cand) + self.a * feat + self.off[lev]
        head = torch.log_softmax(torch.cat([zc, self.esc(h)], -1), -1)
        lt = torch.log_softmax(z.scatter(2, cand, float("-inf")), -1) + head[..., self.m:]
        return lt.scatter(2, cand, head[..., :self.m])


class StateFeeder:
    """Heavy states of one token stream under one lag schedule.
    Gs: one float16 array or a list of them (their columns are concatenated); rowmaps: per array None (row = stream
    position) or an int array stream position -> row (n1_common.tap_rows, for states stored only at lag sources).
    windows(starts, T) -> (g [B,T,dg] float32, stale [B,T] int64) for the input positions start .. start+T-1."""

    def __init__(self, Gs, src, stale, max_stale=64, rowmaps=None):
        self.Gs = list(Gs) if isinstance(Gs, (list, tuple)) else [Gs]
        self.rowmaps = list(rowmaps) if rowmaps is not None else [None] * len(self.Gs)
        self.G = self.Gs[0]
        self.src, self.stale = src, np.minimum(stale, max_stale)
        self.dg = int(sum(G.shape[1] for G in self.Gs))

    def rows(self, pos):
        """states [len(pos), dg] float32 of the stream positions pos (sorted; all must be stored)."""
        out = np.zeros((len(pos), self.dg), dtype=np.float32)
        c = 0
        for G, rm in zip(self.Gs, self.rowmaps):
            r = pos if rm is None else rm[pos]
            assert (r >= 0).all()
            lo, hi = int(r.min()), int(r.max()) + 1
            out[:, c:c + G.shape[1]] = np.asarray(G[lo:hi])[r - lo] if hi - lo <= 4 * len(r) + 4096 else np.asarray(G[r])
            c += G.shape[1]
        return out

    def windows(self, starts, T):
        B = len(starts)
        g = np.zeros((B, T, self.dg), dtype=np.float32)
        st = np.zeros((B, T), dtype=np.int64)
        for r, s in enumerate(starts):
            s = int(s)
            sr = self.src[s:s + T]
            st[r] = self.stale[s:s + T]
            ok = sr >= 0
            if ok.any():
                g[r, ok] = self.rows(sr[ok])                   # one contiguous read per window and state file
        return torch.from_numpy(g), torch.from_numpy(st)
