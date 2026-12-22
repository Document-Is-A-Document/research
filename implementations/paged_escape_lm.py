"""Two-level short-list head reading a PAGED successor index (worker n6). Same model and same probability
definition as escape_lm.Head; the only difference is where the m candidates and their count features come from
(paged_index.paged_batch_shortlists on the groups currently loaded, instead of one table over the whole index)."""
import torch
from escape_lm import Head


class PagedHead(Head):
    def __init__(self, V, d, L, T, m, prior=True):
        super().__init__(V, d, L, T, m, None, 0, prior)

    def logp_c(self, x, y, cand, feat, lev):
        """Head.logp with the candidate lists given: returns log P(y) and the same diagnostics."""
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
            need_tail = head[..., self.m] > bh
            tail_best_lp, tail_tok = lt.max(-1)
            exact_tok = torch.where(need_tail & (head[..., self.m] + tail_best_lp > bh), tail_tok, head_tok)
        return lp, in_sl, head[..., self.m].exp(), head_tok, exact_tok, need_tail
