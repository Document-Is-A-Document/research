r"""Distillation into the two-level short-list model (escape_lm.Head, unchanged). Worker p6.

logq(model, h, cand, feat, lev, ids, dense)   exact log P_student(ids) for any tokens ids[n, k]
kd_terms(lq, t_p, t_rem)                       KL(teacher || student) on the partition {top-k tokens, the rest}
loss_backward(model, x, y, ..., w)             (1-w) * CE(true token) + w * KL, gradients accumulated in chunks

The student distribution is the model's exact one over the whole vocabulary (M17):
    q(v) = softmax_{S(c) + ESC}[ E_v.h + a*feat + off ]              v in the candidate list S(c)
    q(v) = q(ESC) * softmax_{V \ S(c)}[ E_v.h ]                      otherwise
Teacher: for every position the k most probable tokens K with probabilities p_i and the remaining mass
r = 1 - sum_i p_i (experiments/p6_teacher.py). The distillation term is the KL divergence between teacher and
student after both are coarsened to the k+1 cells {each token of K, "any other token"}:
    KL = sum_{i in K} p_i (log p_i - log q(v_i))  +  r (log r - log(1 - sum_{i in K} q(v_i)))
(0 log 0 = 0). Temperature 1. It is a lower bound on the full KL and equals it when r = 0.

Cost. dense=True forms the n x V product for every position (needed when teacher tokens fall outside the
candidate list, i.e. always in practice). dense=False forms it only for the positions that have a requested token
outside the list: with ids = the true token only this is the same loss and gradient as Head.logp at a fraction
of the cost (the tail normaliser of a position whose token is a candidate has no gradient).
"""
import numpy as np
import torch
from escape_lm import batch_shortlists


def shortlists(model, x):
    """candidate ids, count feature and context order for every position of x [B, T] (torch, int64)."""
    cand, feat, lev = batch_shortlists(np.ascontiguousarray(x.numpy()), model.m, model.V, *model.IDX)
    return torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)


def logq(model, h, cand, feat, lev, ids, dense=False):
    """h [n, d] hidden states, cand/feat/lev [n, m], ids [n, k] -> exact log q(ids) [n, k] and the head log-softmax
    [n, m+1] (last column = log q(ESC))."""
    E, m = model.lm.emb.weight, model.m
    if dense:
        z = h @ E.t()                                                         # [n, V]
        zc = z.gather(1, cand)
    else:
        zc = torch.einsum("nmd,nd->nm", E[cand], h)
    head = torch.log_softmax(torch.cat([zc + model.a * feat + model.off[lev], model.esc(h)], 1), 1)
    match = ids[:, :, None] == cand[:, None, :]                              # [n, k, m]
    in_head = match.any(-1)
    lq_head = head.gather(1, match.to(torch.uint8).argmax(-1))               # valid where in_head
    if dense:
        lse = torch.logsumexp(z.scatter(1, cand, float("-inf")), 1)
        lq_tail = head[:, m:m + 1] + z.gather(1, ids) - lse[:, None]
    else:
        r = (~in_head).any(1).nonzero()[:, 0]
        lq_tail = torch.zeros_like(lq_head)
        if len(r):
            z = h[r] @ E.t()
            lse = torch.logsumexp(z.scatter(1, cand[r], float("-inf")), 1)
            lq_tail = lq_tail.index_copy(0, r, head[r, m:m + 1] + z.gather(1, ids[r]) - lse[:, None])
    return torch.where(in_head, lq_head, lq_tail), head


def kd_terms(lq, t_p, t_rem, floor=1e-6):
    """lq [n, k] student log-probabilities of the teacher's top-k tokens, t_p [n, k] teacher probabilities,
    t_rem [n] teacher mass outside the top-k. Returns KL per position [n] (see module docstring). The student's
    remaining mass 1 - sum q is floored at `floor` (float32 cannot resolve it below ~1e-7)."""
    q_rem = (1.0 - lq.exp().sum(1)).clamp_min(floor)
    return (torch.xlogy(t_p, t_p) - t_p * lq).sum(1) + torch.xlogy(t_rem, t_rem) - t_rem * q_rem.log()


def loss_backward(model, x, y, w=0.0, t_ids=None, t_p=None, t_rem=None, chunk=2048, backward=True):
    """x, y [B, T]. Mean over positions of (1-w)*CE + w*KL. With backward=True the gradients are accumulated in
    the model's .grad fields (call zero_grad before): the core runs once, the output layer in chunks of `chunk`
    positions through a detached copy of the hidden states, so peak memory is chunk x V and not B*T x V.
    Returns (loss, mean CE, mean KL) as floats (nats)."""
    cand, feat, lev = shortlists(model, x)
    m = model.m
    N = x.numel()
    cand, feat, lev, yf = cand.view(N, m), feat.view(N, m), lev.view(N, m), y.reshape(N)
    h = model.lm.hidden(x).reshape(N, -1)
    hd = h.detach().requires_grad_(backward)
    kd = w > 0
    if kd:
        t_ids, t_p, t_rem = t_ids.reshape(N, -1), t_p.reshape(N, -1), t_rem.reshape(N)
    tot = ce_sum = kl_sum = 0.0
    with torch.set_grad_enabled(backward):
        for i in range(0, N, chunk):
            s = slice(i, i + chunk)
            ids = torch.cat([yf[s, None], t_ids[s]], 1) if kd else yf[s, None]
            lq, _ = logq(model, hd[s], cand[s], feat[s], lev[s], ids, dense=kd)
            ce = -lq[:, 0].sum()
            if kd:
                kl = kd_terms(lq[:, 1:], t_p[s], t_rem[s]).sum()
                part = ((1 - w) * ce + w * kl) / N
                kl_sum += float(kl.detach())
            else:
                part = ce / N
            if backward:
                part.backward()
            tot += float(part.detach()); ce_sum += float(ce.detach())
    if backward:
        h.backward(hd.grad)
    return tot, ce_sum / N, kl_sum / N
