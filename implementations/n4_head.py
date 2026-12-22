"""Two-level short-list model (escape_lm.Head, same parameters and the same distribution) with the two things task
n4 needs for a 29,364-token vocabulary (worker n4):

 1. logp_fast: log P(y) computed with the vocabulary product ONLY at positions whose target is outside the short
    list. For targets inside the list the loss does not depend on the tail softmax at all, so value and gradient
    are those of Head.logp (tests/test_n4_head.py), at a fraction of the cost (the V x d product on ~10% of rows).
 2. kd_loss: logit distillation from stored teacher top-K distributions, for the exact two-level distribution
        q(w) = head(w)                          w in the list S
        q(w) = head(ESC) * tail(w)              w outside S, tail = softmax of E h over V \\ S
    KL(teacher || student) over the partition {each teacher top-K token} + {all other tokens}:
        sum_j p_j log(p_j / q_j) + p_rest log(p_rest / q_rest),   q_rest = 1 - sum_j q_j,  p_rest = 1 - sum_j p_j.
    Exact when tail_eps = 0. With tail_eps > 0 the tail softmax is evaluated only at positions where the teacher's
    top-K tokens outside S carry at least tail_eps of probability; elsewhere those tokens are merged into the
    "other" cell (a coarser partition: still a KL divergence between the same two distributions, a lower bound of
    the fine one; at most tail_eps of teacher mass per position is affected).
 3. diagnostics: everything Head.logp returns (list coverage, P(ESC), head-only and exact greedy token, tail needed)
    with the vocabulary product only on the rows that need it.
"""
import numpy as np
import torch
from escape_lm import Head, batch_shortlists


class FastHead(Head):
    def shortlists(self, x):
        cand, feat, lev = batch_shortlists(x.numpy(), self.m, self.V, *self.IDX)
        return torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)

    def head_logp(self, h, cand, feat, lev):
        """log-softmax over the m candidates and ESC: [B,T,m+1] (column m = ESC)."""
        zc = torch.einsum("btmd,btd->btm", self.lm.emb.weight[cand], h) + self.a * feat + self.off[lev]
        return torch.log_softmax(torch.cat([zc, self.esc(h)], -1), -1)

    def tail_rows(self, hR, candR):
        """rows [R,d], their candidates [R,m] -> (z [R,V] with the candidates at -inf, log-sum-exp over the tail [R])."""
        z = (hR @ self.lm.emb.weight.t()).scatter(1, candR, float("-inf"))
        return z, torch.logsumexp(z, -1)

    def logp_fast(self, x, y, pre=None):
        cand, feat, lev = pre if pre is not None else self.shortlists(x)
        h = self.lm.hidden(x)
        head = self.head_logp(h, cand, feat, lev)
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        lp = (head[..., :self.m] * hit).sum(-1)
        rb, rt = torch.nonzero(~in_sl, as_tuple=True)
        if len(rb):
            z, lse = self.tail_rows(h[rb, rt], cand[rb, rt])
            lp = lp.index_put((rb, rt), head[rb, rt, self.m] + z.gather(1, y[rb, rt][:, None])[:, 0] - lse)
        return lp, in_sl

    def kd_loss(self, x, y, t_ids, t_p, tail_eps=0.0, pre=None):
        """returns (log P(y) [B,T], KL(teacher || student) [B,T], in-list mask, fraction of positions with a tail product)."""
        m = self.m
        cand, feat, lev = pre if pre is not None else self.shortlists(x)
        h = self.lm.hidden(x)
        head = self.head_logp(h, cand, feat, lev)
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        lp = (head[..., :m] * hit).sum(-1)
        match = t_ids[..., :, None] == cand[..., None, :]                    # [B,T,K,m]
        t_in = match.any(-1) & (t_p > 0)                                     # teacher token is in the list
        t_out = ~match.any(-1) & (t_p > 0)
        pos = match.float().argmax(-1)                                       # its slot (0 where absent: masked below)
        lq_in = head.gather(2, pos)                                          # [B,T,K]
        lpt = torch.log(t_p.clamp_min(1e-30))
        zero = torch.zeros_like(t_p)
        kl = torch.where(t_in, t_p * (lpt - lq_in), zero).sum(-1)
        q_in = torch.where(t_in, lq_in.exp(), zero).sum(-1)
        p_out = torch.where(t_out, t_p, zero).sum(-1)
        p_rest = (1.0 - t_p.sum(-1)).clamp_min(0.0)
        need = (~in_sl) | (p_out >= max(tail_eps, 1e-12))
        rb, rt = torch.nonzero(need, as_tuple=True)
        q_out = torch.zeros_like(p_out)
        if len(rb):
            z, lse = self.tail_rows(h[rb, rt], cand[rb, rt])
            esc = head[rb, rt, m]
            lp = lp.index_put((rb, rt), torch.where(in_sl[rb, rt], lp[rb, rt], esc + z.gather(1, y[rb, rt][:, None])[:, 0] - lse))
            to = t_out[rb, rt]
            lq = esc[:, None] + z.gather(1, t_ids[rb, rt]) - lse[:, None]     # -inf for teacher tokens inside the list
            lq = torch.where(to, lq, torch.zeros_like(lq))
            tp = t_p[rb, rt]
            kl = kl.index_put((rb, rt), kl[rb, rt] + torch.where(to, tp * (lpt[rb, rt] - lq), torch.zeros_like(tp)).sum(-1))
            q_out = q_out.index_put((rb, rt), torch.where(to, lq.exp(), torch.zeros_like(lq)).sum(-1))
            p_out = p_out.index_put((rb, rt), torch.zeros(len(rb)))          # matched token by token on these rows
        p_other = p_rest + p_out                                             # teacher mass not matched token by token
        q_other = (1.0 - q_in - q_out).clamp_min(1e-8)
        kl = kl + torch.where(p_other > 0, p_other * (torch.log(p_other.clamp_min(1e-30)) - torch.log(q_other)), torch.zeros_like(p_other))
        return lp, kl, in_sl, float(need.float().mean())

    @torch.no_grad()
    def diagnostics(self, x, y):
        """same six outputs as Head.logp: log P(y), in-list, P(ESC), head-only greedy token, exact greedy token, tail needed."""
        m = self.m
        cand, feat, lev = self.shortlists(x)
        h = self.lm.hidden(x)
        head = self.head_logp(h, cand, feat, lev)
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        lp = (head[..., :m] * hit).sum(-1)
        bh, bi = head[..., :m].max(-1)
        head_tok = cand.gather(2, bi[..., None])[..., 0]
        need_tail = head[..., m] > bh
        exact_tok = head_tok.clone()
        rb, rt = torch.nonzero(~in_sl | need_tail, as_tuple=True)
        for c in range(0, len(rb), 2048):
            b, t = rb[c:c + 2048], rt[c:c + 2048]
            z, lse = self.tail_rows(h[b, t], cand[b, t])
            esc = head[b, t, m]
            lp[b, t] = torch.where(in_sl[b, t], lp[b, t], esc + z.gather(1, y[b, t][:, None])[:, 0] - lse)
            tb, ti = z.max(-1)
            win = need_tail[b, t] & (esc + tb - lse > bh[b, t])
            exact_tok[b, t] = torch.where(win, ti, head_tok[b, t])
        return lp, in_sl, head[..., m].exp(), head_tok, exact_tok, need_tail

    @torch.no_grad()
    def full_logdist(self, x):
        """log of the whole distribution [B,T,V] (tests, small vocabularies only)."""
        cand, feat, lev = self.shortlists(x)
        h = self.lm.hidden(x)
        head = self.head_logp(h, cand, feat, lev)
        z = (h @ self.lm.emb.weight.t()).scatter(2, cand, float("-inf"))
        out = head[..., self.m:] + torch.log_softmax(z, -1)
        return out.scatter(2, cand, head[..., :self.m])
