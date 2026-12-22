"""Training loss of the dense two-level short-list model (escape_lm.Head) without the V-wide output product where it
cannot matter (worker n2). escape_lm.Head.logp computes z = h E^T for every position (B*T*V*d multiply-adds, most of
a training step for a small core) and uses it for two things: the m candidate logits, and the tail distribution.
  * The candidate logits are m entries of z per position: here E is gathered at the candidates (m*d per position).
  * The tail log-probability enters the loss only at positions whose target is NOT in the short list (about 8% of the
    positions on TinyStories); at every other position its gradient is exactly zero. Here z is computed for those
    positions only.
head_train_logp(model, x, y) returns the same values as model.logp(x, y)[0] and gives the same gradients (up to
float32 rounding; tests/test_sparse_stream.py::test_dense_fast_training_loss_equals_head_logp). Evaluation and the
decoding diagnostics still use Head.logp. escape_lm.py is not changed.
"""
import torch
from escape_lm import batch_shortlists


def head_train_logp(model, x, y):
    B, T = x.shape
    N, m = B * T, model.m
    cand, feat, lev = batch_shortlists(x.numpy(), m, model.V, *model.IDX)
    cand, feat, lev = torch.from_numpy(cand).view(N, m), torch.from_numpy(feat).view(N, m), torch.from_numpy(lev).view(N, m)
    h = model.lm.hidden(x).reshape(N, -1)
    E = model.lm.emb.weight
    zc = torch.einsum("nmd,nd->nm", E[cand], h)                                   # the m candidate logits
    e = model.esc(h)                                                              # [N, 1]
    head = torch.log_softmax(torch.cat([zc + model.a * feat + model.off[lev], e], -1), -1)
    yv = y.reshape(N)
    hit = cand == yv[:, None]
    lp = (head[:, :m] * hit).sum(-1)
    t_idx = (~hit.any(-1)).nonzero()[:, 0]                                        # targets outside the short list
    if len(t_idx):
        z = h[t_idx] @ E.t()                                                      # [Nt, V]
        lt = torch.log_softmax(z.scatter(1, cand[t_idx], float("-inf")), -1)
        lp = lp.index_put((t_idx,), head[t_idx, m] + lt.gather(1, yv[t_idx, None])[:, 0])
    return lp.view(B, T)
