"""Bengio's short-list form with the list mass taken from the SAME count model that supplies the list
(worker a1, item 5; audit finding 6), next to the learned escape, at equal tail.

Setting (experiments/04j_count_tail.py, implementations/escape_tail_lm.py): S(c) = the m successor candidates of the
context from the order-4 count index; the network scores the candidates.

  Bengio, Ducharme & Vincent's form ("fixed mass"):   P(w | c) = M(c) * softmax_S(z)[w]        w in S(c)
                                                      P(w | c) = (1 - M(c)) * tail(w | c)      w not in S(c)
      M(c) = sum_{s in S(c)} p_count(s | c)  is NOT learned. The earlier ablation (04j fixed_mass=1) took M from a
      BIGRAM although the list comes from 3-token contexts; here M comes from the interpolated Kneser-Ney model
      of order 4 whose successor lists are the short list (ngram.KneserNey(index, 4)), i.e. Bengio's choice.
  Learned escape:                                     P(w | c) = softmax_{S + ESC}(z)[w]       w in S(c)
                                                      P(w | c) = P(ESC | c) * tail(w | c)      w not in S(c)
  tail(. | c) is a count distribution renormalised outside the list, the SAME in both arms:
      bigram tail:  q2(w | x_t) / (1 - sum_S q2)          (the tail of 04j tail=bigram)
      order-4 tail: p4(w | c)  / (1 - sum_S p4)           (with the fixed order-4 mass this is Bengio's original
                                                           model exactly: P(w | c) = p4(w | c) outside the list)

Why no new training is needed for a new mass or tail: in the fixed-mass form the mass and the tail are constants
of the position, so the network receives gradient only through log softmax_S(z)[y] at positions whose token is in
the list; likewise a learned-escape model with a count tail receives gradient only through its head. One trained
network per arm therefore serves every choice of mass / tail, and the variants differ only in how the trained
network's outputs are combined with the count quantities (score_forms below). The fixed-mass network is the one
04j trains with fixed_mass=1, the learned-escape network the one it trains with fixed_mass=0 and a count tail.

Functions
  index_from_kn(kn, V)                    escape_lm.build_index from an existing KneserNey(order 4, keep_successors)
  kn_cond_prob(kn, ctx, clen, w)          p(w | last clen tokens of ctx) under the Kneser-Ney model, any w
  list_mass_and_true(kn, ctx, clen, cand, y)  ->  M = sum_S p(s | c),  p(y | c)
  head_outputs(model, x, y)               per position: candidates, log softmax over the list (fixed-mass arm) or
                                          over list + ESC (learned-escape arm), log P(ESC), bigram quantities
  score_forms(...)                        log P(y) under every (mass, tail) combination
Tests: tests/test_bengio_fixed_mass.py (count quantities against brute force; every form sums to 1 over the
vocabulary; causality).
"""
import numpy as np
import torch

from escape_lm import batch_shortlists
from escape_tail_lm import batch_tail


def index_from_kn(kn, V):
    """Same arrays as escape_lm.build_index(train, V), from kn = KneserNey(train, 4, V, keep_successors=True)."""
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


def kn_cond_prob(kn, ctx, clen, w):
    """p(w[i] | the last clen[i] tokens of ctx[i]) under the Kneser-Ney model kn (order kn.N).
    ctx: [N, kn.N - 1] ints, most recent token last (entries before the last clen[i] are ignored);
    clen: [N] ints in 0..kn.N-1; w: [N] ints. A context of k tokens is scored with the model's level k+1
    (for k = kn.N - 1 that is the full model; shorter contexts use the lower-order distribution, as at the
    start of a window where fewer tokens exist)."""
    ctx = np.asarray(ctx); w = np.asarray(w); clen = np.asarray(clen)
    N, C = ctx.shape
    assert C == kn.N - 1 and len(w) == N and len(clen) == N
    out = np.empty(N, dtype=np.float64)
    for k in range(0, C + 1):
        sel = np.flatnonzero(clen == k)
        if not len(sel):
            continue
        buf = np.empty((len(sel), k + 1), dtype=np.int64)
        if k:
            buf[:, :k] = ctx[sel, C - k:]
        buf[:, k] = w[sel]
        out[sel] = np.exp(kn.logprob(buf.reshape(-1), np.arange(len(sel)) * (k + 1) + k, order=k + 1)[0])
    return out


def list_mass_and_true(kn, ctx, clen, cand, y, chunk=20000):
    """M[i] = sum over the candidates cand[i, :] of p(s | context i), and p(y[i] | context i), float64."""
    N, m = cand.shape
    M = np.empty(N, dtype=np.float64); py = np.empty(N, dtype=np.float64)
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        n = b - a
        w = np.concatenate([cand[a:b].reshape(-1), y[a:b]])
        cx = np.concatenate([np.repeat(ctx[a:b], m, axis=0), ctx[a:b]])
        cl = np.concatenate([np.repeat(clen[a:b], m), clen[a:b]])
        p = kn_cond_prob(kn, cx, cl, w)
        M[a:b] = p[:n * m].reshape(n, m).sum(1)
        py[a:b] = p[n * m:]
    return M, py


def window_contexts(x, order=4):
    """For a batch of token windows x [B, T]: ctx [B, T, order-1] = the tokens ending at each position (zeros
    before the window start) and clen [B, T] = how many of them exist (as escape_lm._one sees the context)."""
    x = np.asarray(x)
    B, T = x.shape
    C = order - 1
    ctx = np.zeros((B, T, C), dtype=np.int64)
    for j in range(C):                                   # ctx[..., C-1-j] = x[t-j]
        ctx[:, j:, C - 1 - j] = x[:, :T - j]
    clen = np.minimum(np.arange(T) + 1, C)[None, :].repeat(B, 0)
    return ctx, clen


@torch.no_grad()
def head_outputs(model, x, y):
    """model: escape_tail_lm.TailHead (either arm). x, y: [B, T] int64 tensors. Returns numpy arrays per position:
    cand [B,T,m], in_list, r_in = log softmax over the LIST of the true token (0 where not in the list),
    lc_in = log softmax over LIST + ESC of the true token, lesc = log P(ESC) (both for the learned-escape head;
    meaningful only for a model trained with the escape), and the bigram quantities lq2y = log q2(y | x_t),
    mass2 = sum_S q2."""
    m = model.m
    xn, yn = x.numpy(), y.numpy()
    cand, feat, lev = batch_shortlists(xn, m, model.V, *model.IDX)
    lq2y, mass2, _, _ = batch_tail(xn, yn, cand, *model.TAB)
    ct, ft, lt = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
    h = model.lm.hidden(x)
    zc = (model.lm.emb(ct) * h[:, :, None, :]).sum(-1) + model.a * ft + model.off[lt]
    hit = ct == y[..., None]
    in_list = hit.any(-1)
    r = torch.log_softmax(zc.double(), -1)
    head = torch.log_softmax(torch.cat([zc, model.esc(h)], -1).double(), -1)
    return {"cand": cand, "in_list": in_list.numpy(), "r_in": (r * hit).sum(-1).numpy(),
            "lc_in": (head[..., :m] * hit).sum(-1).numpy(), "lesc": head[..., m].numpy(),
            "lq2y": lq2y, "mass2": mass2,
            "head_top1": (ct.gather(2, zc.argmax(-1, keepdim=True))[..., 0] == y).numpy()}


def score_forms(in_list, r_in, lc_in, lesc, lq2y, mass2, M4, p4y):
    """Natural-log probability of the true token under each form (arrays over positions; float64).
    in_list: true token in the short list. r_in: log softmax over the list (fixed-mass network).
    lc_in / lesc: log softmax over list + ESC of the true token / of ESC (learned-escape network; pass None to
    skip those forms). lq2y, mass2: bigram log q2(y) and list mass. M4, p4y: order-4 list mass and p4(y)."""
    tiny = 1e-300
    l1m2 = np.log(np.maximum(1.0 - mass2, tiny)); l1m4 = np.log(np.maximum(1.0 - M4, tiny))
    lm2 = np.log(np.maximum(mass2, tiny)); lm4 = np.log(np.maximum(M4, tiny))
    lp4y = np.log(p4y)
    F = {
        # fixed mass (Bengio's form), the network only ranks inside the list
        "fixed_mass_bigram__tail_bigram": np.where(in_list, lm2 + r_in, lq2y),                       # 04j fixed_mass=1 (the earlier arm)
        "fixed_mass_order4__tail_bigram": np.where(in_list, lm4 + r_in, l1m4 + lq2y - l1m2),         # the requested correction
        "fixed_mass_order4__tail_order4": np.where(in_list, lm4 + r_in, lp4y),                       # Bengio's original, one count model
    }
    if lc_in is not None:
        F["learned_escape__tail_bigram"] = np.where(in_list, lc_in, lesc + lq2y - l1m2)               # 04j tail=bigram
        F["learned_escape__tail_order4"] = np.where(in_list, lc_in, lesc + lp4y - l1m4)
    return F
