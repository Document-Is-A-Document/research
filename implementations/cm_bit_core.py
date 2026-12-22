"""A tiny transformer core UNDER the bitwise context-mixing model (worker n7; the "use as the head under a larger core"
of IDEAS_ROUND3 N7; quality experiment only, no compiled decoder).

The model of cm_bit.py with one term added to every node's logit:
    logit(node) = alpha * (mixer logit of the node) + U[node] . h_t + c[node],
h_t the hidden state of a causal transformer core (tiny_lm.LM) at the current position, U a vector and c a bias per
tree node (a hierarchical softmax over the code tree whose logits start from the count-and-cache mixer). The mixer is
FROZEN (trained before, on the same gradient split); U and c start at 0 and alpha at 1, so training starts exactly at
the mixer. Still a product of 13 branch probabilities: a proper distribution for any core output; causal because the
core is causal and the mixer's logits are.
"""
import numpy as np
import torch
import torch.nn as nn
from tiny_lm import LM


class CoreBit(nn.Module):
    def __init__(self, V, B, d, L, T):
        super().__init__()
        self.V, self.B, self.d = V, B, d
        self.lm = LM(V, d, L, T, 0, 0)
        nn.init.normal_(self.lm.emb.weight, std=0.02); nn.init.normal_(self.lm.pos.weight, std=0.02)
        self.U = nn.Embedding(1 << B, d)
        self.c = nn.Embedding(1 << B, 1)
        nn.init.zeros_(self.U.weight); nn.init.zeros_(self.c.weight)
        self.alpha = nn.Parameter(torch.ones(1))

    def node_logits(self, h, nodes, zs):
        """h [P, d]; nodes [P, K] heap ids (-1: skipped node); zs [P, K] mixer logits -> combined logits [P, K] (float64)."""
        nd = nodes.clamp(min=0)
        z = (self.U(nd) * h[:, None, :]).sum(-1) + self.c(nd)[..., 0] + self.alpha * zs.float()
        return z.double()

    def logp(self, x, nodes, zs, bits):
        """x [B, T] window tokens; nodes / zs / bits [B * T, 13] from BitModel.paths for the same windows (every position
        scored). Returns log P(target) per position [B * T] (float64)."""
        h = self.lm.hidden(x).reshape(-1, self.d)
        z = self.node_logits(h, nodes, zs)
        lp = torch.where(bits > 0, nn.functional.logsigmoid(z), nn.functional.logsigmoid(-z))
        return torch.where(nodes >= 0, lp, torch.zeros_like(lp)).sum(-1)
