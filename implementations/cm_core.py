"""A tiny transformer core UNDER the context-mixing head (worker n7; the "use as the head under a larger core" of
IDEAS_ROUND3 N7; quality experiment only, no compiled decoder).

Same candidates, same ESCAPE unit and the same count tail as cm_head.CMHead; the logit of a candidate is
    E_w . h  +  alpha * (mixer logit of w),        ESCAPE:  esc(h) + alpha * (mixer ESCAPE logit),
with h the core's hidden state (tiny_lm.LM), E the tied token embedding and the mixer FROZEN (trained before, on the
same gradient split). It is the two-level model of escape_lm.py with its count prior "a * log share + b" replaced by
the mixer's score (which carries all orders, the window cache and the skip contexts), and with a count tail, so no
vocabulary-sized product exists. A proper distribution over the vocabulary for the same reason as CMHead.
"""
import numpy as np
import torch
import torch.nn as nn
from tiny_lm import LM


class CoreMix(nn.Module):
    def __init__(self, V, d, L, T, mixer):
        super().__init__()
        self.V, self.m = V, mixer.m
        self.lm = LM(V, d, L, T, 0, 0)
        nn.init.normal_(self.lm.emb.weight, std=0.02); nn.init.normal_(self.lm.pos.weight, std=0.02)
        self.esc = nn.Linear(d, 1)
        self.alpha = nn.Parameter(torch.ones(1))
        self.mixer = [mixer.float()]                          # in a list: not a submodule, never trained, not saved
        for p in mixer.parameters():
            p.requires_grad_(False)

    def logp(self, x, batch):
        """x [B, T] tokens of the windows; batch = Features.batch(stream, starts, T, 0) for the same windows.
        Returns per-position tensors (flattened [B * T]): lp (exact log P(y), float64), in_head, pesc, head_tok,
        exact_tok, need_tail."""
        B, T_ = x.shape
        m = self.m
        t = lambda a: torch.from_numpy(a.reshape((-1,) + a.shape[2:]))
        with torch.no_grad():
            zm = self.mixer[0].forward(t(batch["X"]), t(batch["codes"]), t(batch["sel"]), t(batch["escf"])).float()
        cand = t(batch["cand"]).long()
        tgt, aux = t(batch["tgt"]), t(batch["aux"])
        hh = self.lm.hidden(x).reshape(B * T_, -1)
        zc = (self.lm.emb(cand) * hh[:, None, :]).sum(-1) + self.alpha * zm[:, :m]
        e = self.esc(hh) + self.alpha * zm[:, m:]
        ls = torch.log_softmax(torch.cat([zc, e], 1).double(), -1)
        lp_head = ls.gather(1, tgt[:, None])[:, 0]
        best, bi = ls[:, :m].max(-1)
        head_tok = cand.gather(1, bi[:, None])[:, 0]
        tail_lp = ls[:, m] + aux[:, 5] - aux[:, 0].log()
        need = ls[:, m] > best
        exact_tok = torch.where(need & (tail_lp > best), aux[:, 4].long(), head_tok)
        return {"lp": lp_head + aux[:, 2], "nll_head": -lp_head, "in_head": tgt < m, "pesc": ls[:, m].exp(), "head_tok": head_tok,
                "exact_tok": exact_tok, "need_tail": need}
