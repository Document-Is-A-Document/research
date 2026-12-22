"""Task n1: the two-level short-list model (escape_lm.Head, unchanged) as a per-token FAST LANE that also receives
a lagged state of a frozen heavy model at its input.

    input_t = emb(x_t) + pos_t + [ W ((g_src(t) - mu) / sigma) + b ] * has_state_t + stale_emb[staleness_t]

g_src(t) is the heavy model's final hidden state at stream position src(t) <= t (n1_common.lag_sources); mu, sigma
are fixed per-dimension statistics of the heavy state (a constant affine map, foldable into W and b); stale_emb is
a learned vector per staleness value (row 0 = "no heavy state"). Within a block of K tokens the projected state is
ONE vector, computed once per block; per token the fast lane only adds two cached vectors to its input, so its
per-token arithmetic is that of the plain two-level model. With dg = 0 the class is exactly escape_lm.Head.

Extensions used for the robustness checks of the result (off by default):
  inject="out"/"both"  the block's projected state is (also) added to the FINAL hidden state, i.e. it shifts the logits
                       directly; one more cached vector add per token.
  mem=True             "lagged memory": the heavy state of EVERY position up to the lag source (same story) is an
                       extra key/value slot of the fast lane's attention (read through each block's own key/value
                       projections). The fast lane then sees all the heavy model knows about the text older than the
                       lag, not just one vector per block. Per token: attention over up to T more keys per layer.

logp()        same outputs as Head.logp (full vocabulary product at every position); reference implementation.
logp_sparse() the same numbers with the vocabulary product evaluated only where it is needed: at positions whose
              target is outside the short list (training loss) and, with diagnostics, where the escape test fires.
              Exactly the same loss and gradients, several times cheaper at a 29k vocabulary (tests/test_lagged.py).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from escape_lm import Head, batch_shortlists


class LaggedHead(Head):
    def __init__(self, V, d, L, T, m, IDX, dg=0, prior=True, max_stale=64, g_mean=None, g_std=None, adapter="linear", param="scaled",
                 inject="in", mem=False):
        super().__init__(V, d, L, T, m, IDX, 0, prior)        # identical initialisation of the shared parameters
        self.dg, self.d, self.max_stale, self.adapter, self.param = dg, d, max_stale, adapter, param
        self.inject_mode, self.mem = inject, bool(mem) and dg > 0
        assert inject in ("in", "out", "both", "none")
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
            # Extensions (off by default; created after everything else so the default model is unchanged):
            if inject in ("out", "both"):                     # the block's state also added to the FINAL hidden state
                self.proj_out = nn.Linear(dg, d)
                nn.init.normal_(self.proj_out.weight, std=w_std); nn.init.zeros_(self.proj_out.bias)
            if self.mem:                                      # every heavy state up to the lag boundary as attention memory
                self.mproj = nn.Linear(dg, d)
                nn.init.normal_(self.mproj.weight, std=w_std); nn.init.zeros_(self.mproj.bias)
                self.mem_type = nn.Parameter(torch.randn(d) * 0.02)

    # ---- input side ----------------------------------------------------------------------------------------
    def project(self, g):
        """heavy state(s) [..., dg] -> the vector added to the fast lane's input [..., d] (once per block)."""
        return self.proj((g - self.g_mean) / self.g_std) * self.pscale

    def inject(self, g, stale):
        """g [B,T,dg] float32 (anything where stale == 0), stale [B,T] long -> [B,T,d]."""
        has = (stale > 0)[..., None]
        return self.project(g) * has + self.stale(stale)

    def inputs(self, g, stale, g_all=None, allowed=None):
        """Everything the fast lane receives from the heavy lane for one batch of windows, as a dict for hidden():
        "in"   [B,T,d]  added to the input (projected block state if inject is in/both, always the staleness embedding)
        "out"  [B,T,d]  added to the final hidden state (inject out/both)
        "mem"  [B,T,d], "mask" [B,T,2T]  (mem=True) one memory slot per window position holding that position's own
               heavy state; query t may attend to slot i only if allowed[b,t,i] (slot not newer than the lag source
               of t and in the same story), and to the ordinary positions <= t."""
        has = (stale > 0)[..., None]
        out = {"in": self.stale(stale) + (self.project(g) * has if self.inject_mode in ("in", "both") else 0.0)}
        if self.inject_mode in ("out", "both"):
            out["out"] = self.proj_out((g - self.g_mean) / self.g_std) * self.pscale * has
        if self.mem:
            B, T_ = stale.shape
            out["mem"] = (self.mproj((g_all - self.g_mean) / self.g_std) * self.pscale
                          + self.lm.pos(torch.arange(T_))[None] + self.mem_type)
            causal = torch.ones(T_, T_, dtype=torch.bool).tril()
            out["mask"] = torch.cat([allowed, causal[None].expand(B, -1, -1)], 2)
        return out

    @staticmethod
    def _block_mem(blk, x, mem, mask):
        """tiny_lm.Block.forward with extra keys/values: the memory slots, read through the block's own key/value
        projections; mask [B,T,M+T] True = may attend."""
        B, T_, D = x.shape
        H = blk.h
        q, k, v = blk.qkv(blk.n1(x)).view(B, T_, 3, H, D // H).permute(2, 0, 3, 1, 4)
        _, km, vm = blk.qkv(blk.n1(mem)).view(B, mem.shape[1], 3, H, D // H).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, torch.cat([km, k], 2), torch.cat([vm, v], 2), attn_mask=mask[:, None])
        x = x + blk.o(a.transpose(1, 2).reshape(B, T_, D))
        return x + blk.f2(F.gelu(blk.f1(blk.n2(x))))

    def hidden(self, x, inj=None):
        """inj: None, a tensor [B,T,d] added to the input, or the dict made by inputs()."""
        h = self.lm.emb(x) + self.lm.pos(torch.arange(x.shape[1]))[None]
        if inj is None or torch.is_tensor(inj):
            if inj is not None:
                h = h + inj
            for b in self.lm.blocks:
                h = b(h)
            return self.lm.nf(h)
        h = h + inj["in"]
        for b in self.lm.blocks:
            h = self._block_mem(b, h, inj["mem"], inj["mask"]) if "mem" in inj else b(h)
        h = self.lm.nf(h)
        return h + inj["out"] if "out" in inj else h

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

    def __init__(self, Gs, src, stale, max_stale=64, rowmaps=None, bp=None):
        self.Gs = list(Gs) if isinstance(Gs, (list, tuple)) else [Gs]
        self.rowmaps = list(rowmaps) if rowmaps is not None else [None] * len(self.Gs)
        self.G = self.Gs[0]
        self.src, self.stale = src, np.minimum(stale, max_stale)
        self.dg = int(sum(G.shape[1] for G in self.Gs))
        self.bp = bp                                           # story start of each predicted position (memory mask)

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

    def windows(self, starts, T, memory=False):
        """memory=True also returns g_all [B,T,dg] (the heavy state of every window position; one state file whose
        rows are stream positions) and allowed [B,T,T] bool: query t may read the state of window position i iff
        that position is not newer than the lag source of t and lies in the story of the token t predicts."""
        B = len(starts)
        g = np.zeros((B, T, self.dg), dtype=np.float32)
        st = np.zeros((B, T), dtype=np.int64)
        if memory:
            assert len(self.Gs) == 1 and self.rowmaps[0] is None and self.bp is not None
            g_all = np.zeros((B, T, self.dg), dtype=np.float32)
            allowed = np.zeros((B, T, T), dtype=bool)
        for r, s in enumerate(starts):
            s = int(s)
            sr = self.src[s:s + T]
            st[r] = self.stale[s:s + T]
            ok = sr >= 0
            if memory:
                blk = np.asarray(self.G[s:s + T]).astype(np.float32)
                g_all[r] = blk
                i_abs = s + np.arange(T)
                allowed[r] = (i_abs[None, :] <= sr[:, None]) & (i_abs[None, :] >= self.bp[s:s + T, None])
            if ok.any():
                g[r, ok] = self.rows(sr[ok])                   # one contiguous read per window and state file
        if memory:
            return torch.from_numpy(g), torch.from_numpy(st), torch.from_numpy(g_all), torch.from_numpy(allowed)
        return torch.from_numpy(g), torch.from_numpy(st)
