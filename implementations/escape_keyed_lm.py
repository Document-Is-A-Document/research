"""Two-level shortlist output layer (escape_lm.py) with a second, keyed candidate source (worker n3, EXP-N3).

The second source is a set of successor lists filed under a context key (implementations/keyed_index.py). The key is
supplied by a key function, so the same head serves
  the neural-key index   : key = product-quantised code of a frozen network's state (implementations/neural_key.py)
  the non-neural controls: key = hash of a skip-gram or word-class pattern of the last tokens
  the baseline           : no keyed source (c = 0, no levels): exactly escape_lm.Head

logit(w) = tau*E_w.h + a*feat + off[lev] + wx . xf  [+ g * centred logit of a frozen second network]   for the m candidates
  (tau = 1 and not trained, except in the frozen-core variant)
  off[4] is the constant for a candidate that is not among the first m literal candidates (no literal share);
  wx has 3 scalars per keyed level (found, log share, log(1 + count)).
ESC unit, tail softmax over the rest of the vocabulary and the diagnostics are those of escape_lm.Head.logp, so the
model is a proper distribution over the vocabulary and its bits/token compare with the other heads.

Key functions (objects with .batch(x) -> uint64 [B, T, n_lev] for windows, reading tokens <= t only):
  PatternKeyFn(cls, spec)                 token / class patterns
  NeuralKeyFn(key_model, pq, levels)      codes of a frozen key model's states
  CatKeyFn([f1, f2, ...])                 levels of several key functions side by side
"""
import numpy as np
import torch
import torch.nn as nn

from keyed_index import NOKEY, NXF, batch_keyed_shortlists, make_patterns, no_levels, pattern_keys_batch
from neural_key import code_keys
from tiny_lm import LM


class PatternKeyFn:
    def __init__(self, cls, spec):
        self.cls = np.ascontiguousarray(cls, dtype=np.int32)
        self.spec = spec
        self.pat = make_patterns(spec)
        self.n_lev = len(spec)

    def batch(self, x):
        return pattern_keys_batch(np.ascontiguousarray(x), self.cls, *self.pat)


class NeuralKeyFn:
    """codes of the frozen key model's states. Position t of a window is coded from the key model's state at t - lag
    (lag = 0: the current state), which reads tokens 0..t-lag of the same window. Token parts of a key ('t', 'p')
    always are the current / previous token."""

    def __init__(self, key_model, pq, levels, lag=0):
        self.km, self.pq, self.levels, self.lag = key_model, pq, levels, int(lag)
        self.n_lev = len(levels)

    def codes(self, x):
        q8 = self.km.states(torch.as_tensor(x))                          # [B, T, d] int8
        B, T_, d = q8.shape
        return self.pq.assign(q8.reshape(B * T_, d), np.asarray(x).reshape(-1))      # [B*T, n_sub]

    def batch(self, x):
        x = np.ascontiguousarray(x)
        B, T_ = x.shape
        prev = np.concatenate([np.full((B, 1), -1, dtype=np.int64), x[:, :-1]], axis=1)      # nothing before the window start
        codes = self.codes(x)
        if self.lag:                                                     # position t is keyed by the code of position t - lag
            c3 = codes.reshape(B, T_, -1)
            codes = np.concatenate([np.zeros_like(c3[:, :self.lag]), c3[:, :T_ - self.lag]], axis=1).reshape(B * T_, -1)
        qk = code_keys(codes, x.reshape(-1), self.levels, self.pq.K, prev.reshape(-1)).reshape(B, T_, self.n_lev)
        if self.lag:
            qk[:, :self.lag] = NOKEY                                     # no state that old inside the window
        return qk


class CatKeyFn:
    def __init__(self, fns):
        self.fns = fns
        self.n_lev = sum(f.n_lev for f in fns)

    def batch(self, x):
        return np.concatenate([f.batch(x) for f in self.fns], axis=2)


class KeyedHead(nn.Module):
    def __init__(self, V, d, L, T, m, IDX, XL=None, keyfn=None, c=16, R=64, mem_in=0, prior=True, off4_init=-3.0,
                 min_count=1, min_share=0.0, feats=True, aux=None, learn_tau=False, untie=False):
        super().__init__()
        assert V >= m and 0 <= c <= m
        self.V, self.m, self.IDX, self.c, self.R = V, m, IDX, int(c), int(R)
        # a keyed row becomes a candidate only with count >= min_count and share >= min_share (defaults: always)
        self.min_lc = float(np.log1p(min_count)) - 1e-4 if min_count > 1 else 0.0
        self.min_ls = float(np.log(min_share)) - 1e-6 if min_share > 0 else -1e30
        self.XL = XL if XL is not None else no_levels()
        self.keyfn = keyfn
        self.n_lev = len(self.XL[4]) - 1
        assert (keyfn is None and self.n_lev == 0) or keyfn.n_lev == self.n_lev
        self.lm = LM(V, d, L, T, mem_in, 0)
        nn.init.normal_(self.lm.emb.weight, std=0.02); nn.init.normal_(self.lm.pos.weight, std=0.02)
        if self.lm.min is not None:
            for e in self.lm.min:
                nn.init.zeros_(e.weight)
        self.esc = nn.Linear(d, 1)
        self.a = nn.Parameter(torch.ones(1) if prior else torch.zeros(1), requires_grad=bool(prior))
        off = torch.zeros(5); off[4] = off4_init
        self.off = nn.Parameter(off)                                     # orders 0..3 as in escape_lm, [4] = not a literal candidate
        # aux: a second, FROZEN network (tiny_lm.LM). Its logits for the m candidates (centred over the candidates) are
        # added with one learned scale g: the "two cores, no extra index" control for the neural-key arm, which also
        # runs a second core per token. Kept out of the parameters and of the state dict.
        # tau: scale of the network's own candidate logits. Fixed at 1 (the core can rescale itself) unless learn_tau:
        # needed when the core is FROZEN, where the head must be able to re-weight the network against the counts.
        self.tau = nn.Parameter(torch.ones(1), requires_grad=bool(learn_tau))
        # untie: a separate OUTPUT embedding matrix (the head), so that the head can be retrained while the core and
        # its input embeddings stay frozen (the states, hence the neural keys, do not move). Call tie_output_to_input()
        # after loading the frozen weights to start it from the tied embeddings.
        self.untie = bool(untie)
        if self.untie:
            self.out = nn.Parameter(self.lm.emb.weight.detach().clone())
        self._aux = [aux] if aux is not None else []
        self.g = nn.Parameter(torch.zeros(1), requires_grad=aux is not None)
        # feats=False: keyed candidates only (their features stay at weight 0), as in the candidates-only cache run of w6
        self.wx = nn.Parameter(torch.zeros(NXF * max(self.n_lev, 1)), requires_grad=self.n_lev > 0 and bool(feats))

    def tie_output_to_input(self):
        with torch.no_grad():
            self.out.copy_(self.lm.emb.weight)

    def out_emb(self):
        return self.out if self.untie else self.lm.emb.weight

    def keys(self, x):
        if self.n_lev == 0:
            return np.zeros(tuple(x.shape) + (0,), dtype=np.uint64)
        return self.keyfn.batch(x.numpy() if torch.is_tensor(x) else x)

    def shortlists(self, x, qk=None):
        qk = self.keys(x) if qk is None else qk
        return [torch.from_numpy(a) for a in batch_keyed_shortlists(x.numpy(), qk, self.m, self.c, self.R, self.V, *self.IDX, *self.XL, self.min_lc, self.min_ls)]

    def logp(self, x, y, qk=None):
        """returns log P(y), plus diagnostics (in_shortlist mask, P(esc), head-greedy token, exact-greedy token, tail needed)
        and the candidate tensors (cand, src). qk: precomputed keys [B, T, n_lev] (optional)."""
        cand, feat, lev, src, xf = self.shortlists(x, qk)
        h = self.lm.hidden(x)
        z = h @ self.out_emb().t()                                       # [B,T,V]
        zc = self.tau * z.gather(2, cand) + self.a * feat + self.off[lev]           # [B,T,m]
        if self.n_lev:
            zc = zc + xf @ self.wx
        if self._aux:
            with torch.no_grad():
                ha = self._aux[0].hidden(x)                              # [B,T,da]
                za = torch.einsum("btd,btmd->btm", ha, self._aux[0].emb.weight[cand])
                za = za - za.mean(-1, keepdim=True)
            zc = zc + self.g * za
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
            need_tail = head[..., self.m] > bh                               # a tail token could beat the best candidate
            tail_best_lp, tail_tok = lt.max(-1)
            exact_tok = torch.where(need_tail & (head[..., self.m] + tail_best_lp > bh), tail_tok, head_tok)
        return lp, in_sl, head[..., self.m].exp(), head_tok, exact_tok, need_tail, cand, src
