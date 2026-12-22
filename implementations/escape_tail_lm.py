"""Two-level shortlist output layer with a COUNT tail (EXP-04j): no full-vocabulary matrix product anywhere.

  head : softmax over the m n-gram-successor candidates S(c) of the context plus one ESCAPE unit (as escape_lm.Head)
  tail : P(w) = P(ESC) * q(w | c) / (1 - sum_{s in S(c)} q(s | c))     for w outside S(c)
         q is a FIXED count distribution (Bengio, Ducharme & Vincent 2000 used a count model outside the short list).
  fixed_mass=True (Bengio-style ablation of the learned escape): P(w in S(c)) is not learned but set to
         sum_{s in S(c)} q(s | c); the network only ranks inside the list:
         P(w) = [sum_S q] * softmax_S(z)[w]  for w in S(c),   P(w) = q(w | c)  otherwise.

The count distribution is stored as a "tail table" TAB = (rowptr, col, val, bow, p1, top):
  q(w | c) = val[c, w] (sparse row c: col sorted, 0 if absent) + bow[c] * p1[w]            (c = the current token x_t)
  top[c, :K] = the K tokens with the largest q(. | c), in decreasing order (K >= m + 1, so the best token outside
               any m-candidate shortlist is the first entry of top[c] that is not in the shortlist: a lookup).
  unigram tail : no sparse rows, bow = 1, p1 = add-1/2 smoothed unigram distribution.
  bigram tail  : interpolated Kneser-Ney of order 2, identical to ngram.KneserNey(tok, 2, V).logprob (tested):
                 val = max(c2 - D2, 0) / T2(c), bow = D2 * U2(c) / T2(c)  (bow = 1 for an unseen context),
                 p1(w) = (max(N1+(. w) - D1, 0) + D1 * U1 / V) / T1.
Both sum to 1 over the vocabulary for every context and give every token non-zero probability.

build_tail_table(tok, V, kind, K) -> TAB
batch_tail(x, y, cand, *TAB)      -> log q(y|c), sum_S q, tail token, log q(tail token|c)   (numba, parallel over batch)
TailHead(V, d, L, T, m, IDX, TAB, ...).logp(x, y) -> dict with exact log P(y) and decoding diagnostics
"""
import numpy as np
import torch
import torch.nn as nn
from numba import njit, prange
from tiny_lm import LM
from escape_lm import batch_shortlists, build_index  # noqa: F401  (re-exported)


def build_tail_table(tok, V, kind, K):
    """kind: 'unigram' or 'bigram'. K: length of the per-context top list (>= m + 1)."""
    tok = np.ascontiguousarray(tok).astype(np.int64)
    K = min(int(K), V)
    if kind == "unigram":
        cnt = np.bincount(tok, minlength=V).astype(np.float64)
        p1 = (cnt + 0.5) / (cnt.sum() + 0.5 * V)
        p1 = p1 / p1.sum()
        rowptr = np.zeros(V + 1, dtype=np.int64)
        col = np.zeros(0, dtype=np.int32); val = np.zeros(0, dtype=np.float64)
        bow = np.ones(V, dtype=np.float64)
        order = np.argsort(-p1, kind="stable")[:K].astype(np.int32)
        top = np.ascontiguousarray(np.broadcast_to(order, (V, K)))
        return rowptr, col, val, bow, p1, top
    assert kind == "bigram", kind
    pair = np.bincount(tok[:-1] * V + tok[1:], minlength=V * V).reshape(V, V)          # raw bigram counts [context, word]
    n1, n2 = int((pair == 1).sum()), int((pair == 2).sum())
    D2 = n1 / (n1 + 2 * n2) if n1 + n2 > 0 else 0.5
    c1 = (pair > 0).sum(0).astype(np.int64)                                            # continuation counts N1+(. w)
    m1, m2 = int((c1 == 1).sum()), int((c1 == 2).sum())
    D1 = m1 / (m1 + 2 * m2) if m1 + m2 > 0 else 0.5
    T1, U1 = float(c1.sum()), float((c1 > 0).sum())
    p1 = (np.maximum(c1 - D1, 0) + D1 * U1 / V) / T1
    T2 = pair.sum(1).astype(np.float64); U2 = (pair > 0).sum(1).astype(np.float64)
    seen = T2 > 0
    bow = np.where(seen, D2 * U2 / np.maximum(T2, 1.0), 1.0)
    rowptr = np.zeros(V + 1, dtype=np.int64); rowptr[1:] = np.cumsum(U2.astype(np.int64))
    col = np.zeros(int(rowptr[-1]), dtype=np.int32); val = np.zeros(int(rowptr[-1]), dtype=np.float64)
    top = np.zeros((V, K), dtype=np.int32)
    for c in range(V):
        row = pair[c]
        nz = np.flatnonzero(row)
        v = (row[nz] - D2) / T2[c] if len(nz) else np.zeros(0)
        col[rowptr[c]:rowptr[c + 1]] = nz; val[rowptr[c]:rowptr[c + 1]] = v
        q = bow[c] * p1
        q[nz] += v
        if K < V:
            part = np.argpartition(-q, K - 1)[:K]
        else:
            part = np.arange(V)
        top[c] = part[np.argsort(-q[part], kind="stable")]
    return rowptr, col, val, bow, p1, top


@njit(cache=True)
def tail_q(c, w, rowptr, col, val, bow, p1):
    """q(w | c) in float64."""
    lo, hi = rowptr[c], rowptr[c + 1]
    q = bow[c] * p1[w]
    while lo < hi:
        mid = (lo + hi) >> 1
        if col[mid] < w:
            lo = mid + 1
        else:
            hi = mid
    if lo < rowptr[c + 1] and col[lo] == w:
        q += val[lo]
    return q


@njit(parallel=True, cache=True)
def batch_tail(x, y, cand, rowptr, col, val, bow, p1, top):
    """For every position (context token c = x[b, t], shortlist cand[b, t]):
    lqy   = log q(y | c)
    mass  = sum_{s in shortlist} q(s | c)                       (float64)
    ttok  = argmax_{w not in shortlist} q(w | c)                (first entry of top[c] outside the shortlist)
    lqt   = log q(ttok | c)"""
    B, T_ = x.shape
    m = cand.shape[2]
    V = p1.shape[0]
    lqy = np.zeros((B, T_), dtype=np.float64); mass = np.zeros((B, T_), dtype=np.float64)
    ttok = np.zeros((B, T_), dtype=np.int64); lqt = np.zeros((B, T_), dtype=np.float64)
    for b in prange(B):
        stamp = np.full(V, -1, dtype=np.int64)
        for t in range(T_):
            c = x[b, t]
            s = 0.0
            for i in range(m):
                w = cand[b, t, i]
                stamp[w] = t
                s += tail_q(c, w, rowptr, col, val, bow, p1)
            mass[b, t] = s
            lqy[b, t] = np.log(tail_q(c, y[b, t], rowptr, col, val, bow, p1))
            for i in range(top.shape[1]):
                w = top[c, i]
                if stamp[w] != t:
                    ttok[b, t] = w
                    lqt[b, t] = np.log(tail_q(c, w, rowptr, col, val, bow, p1))
                    break
    return lqy, mass, ttok, lqt


class TailHead(nn.Module):
    def __init__(self, V, d, L, T, m, IDX, TAB, mem_in=0, prior=True, fixed_mass=False):
        super().__init__()
        assert TAB[5].shape[1] >= min(m + 1, V) and m < V
        self.V, self.m, self.IDX, self.TAB, self.fixed_mass = V, m, IDX, TAB, bool(fixed_mass)
        self.lm = LM(V, d, L, T, mem_in, 0)
        nn.init.normal_(self.lm.emb.weight, std=0.02); nn.init.normal_(self.lm.pos.weight, std=0.02)
        if self.lm.min is not None:
            for e in self.lm.min:
                nn.init.zeros_(e.weight)
        self.esc = nn.Linear(d, 1)                      # unused (and untrained) when fixed_mass
        self.a = nn.Parameter(torch.ones(1) if prior else torch.zeros(1), requires_grad=bool(prior))
        self.off = nn.Parameter(torch.zeros(4), requires_grad=bool(prior))

    def logp(self, x, y):
        """exact log P(y) and diagnostics. No [.., V] tensor is ever formed."""
        m = self.m
        xn = x.numpy()
        cand, feat, lev = batch_shortlists(xn, m, self.V, *self.IDX)
        lqy, mass, ttok, lqt = batch_tail(xn, y.numpy(), cand, *self.TAB)
        cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
        lqy, mass, ttok, lqt = (torch.from_numpy(v) for v in (lqy, mass, ttok, lqt))
        tailmass = (1.0 - mass).clamp_min(1e-300)                       # float64
        h = self.lm.hidden(x)
        zc = (self.lm.emb(cand) * h[:, :, None, :]).sum(-1) + self.a * feat + self.off[lev]     # [B,T,m]
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        if self.fixed_mass:
            lc = torch.log_softmax(zc, -1) + mass.clamp_min(1e-300).log().float()[..., None]    # log P(candidate)
            lesc = tailmass.log().float()
            lp_tail = lqy.float()
            tail_best = lqt.float()
        else:
            head = torch.log_softmax(torch.cat([zc, self.esc(h)], -1), -1)
            lc, lesc = head[..., :m], head[..., m]
            ltm = tailmass.log()
            lp_tail = lesc + (lqy - ltm).float()
            tail_best = lesc + (lqt - ltm).float()
        lp_in = (lc * hit).sum(-1)
        lp = torch.where(in_sl, lp_in, lp_tail)
        with torch.no_grad():
            bh, bi = lc.max(-1)
            head_tok = cand.gather(2, bi[..., None])[..., 0]
            tail_wins = tail_best > bh
            exact_tok = torch.where(tail_wins, ttok, head_tok)
        return {"lp": lp, "in_sl": in_sl, "pesc": lesc.exp(), "head_tok": head_tok, "exact_tok": exact_tok,
                "tail_wins": tail_wins, "lc": lc, "cand": cand, "lesc": lesc, "lp_tail_y": lp_tail}

    @torch.no_grad()
    def full_distribution(self, x):
        """log P(w | context) for every w in the vocabulary at every position: [B, T, V] (slow; for tests)."""
        B, T_ = x.shape
        y = torch.zeros_like(x)
        out = torch.empty(B, T_, self.V, dtype=torch.float64)
        for w in range(self.V):
            out[..., w] = self.logp(x, y + w)["lp"].double()
        return out
