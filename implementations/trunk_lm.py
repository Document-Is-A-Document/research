"""A global trunk that runs once every K tokens + the tiny two-level local decoder (worker p5, task p5).

Prior art, not claimed: MegaByte (arXiv 2305.07185), Block Transformer (arXiv 2406.02657), patch-level training
(arXiv 2407.12665), Hourglass/Funnel transformers. What is built here is that structure around the index-backed
short-list head of escape_lm.Head, for single-thread CPU decoding.

Definition. A window holds tokens x_0..x_{T-1}; the model at input position t predicts x_{t+1}. Blocks are aligned
with the window start: block b = tokens x_{bK}..x_{bK+K-1}.
  trunk input   u_b = W_in [E x_{bK}; ...; E x_{bK+K-1}] + pos_trunk[b]     (E: the local model's tied embedding)
  trunk         G = nf(blocks(u)): pre-norm transformer, causal over block positions, so G_b depends on blocks <= b
  injection     the local decoder's input at position t is   E x_t + pos[t] + P_r G_{j-1}   with
                j = (t+1) // K  (the block of the token being predicted),  r = (t+1) % K  (its place in that block);
                nothing is added while j = 0.  G_{j-1} has read x_0..x_{jK-1} and jK-1 <= t: causal. At r = 0 the
                trunk state already contains the current token; at r = K-1 it is K-1 tokens stale and the local
                decoder's own causal attention covers the gap.
  local decoder escape_lm.Head, unchanged: tiny_lm.LM core, m-candidate shortlist head with count prior, ESCAPE
                unit and tail. (The Head object is used as is; only the function that produces its hidden states
                is replaced, so Head.logp and every diagnostic of 06d apply literally.)
P (D -> K*d, one d-vector per place in the block) starts at zero: at step 0 the model IS the tiny model.
K = 0: no trunk at all (exactly escape_lm.Head; used for the tiny-model reference run).
K = 1: the trunk runs at every token: a plain larger model under the same head (upper reference for quality).

Cost per generated token (multiply-adds, attention over the caches ignored as elsewhere in the repository):
  L*12*d^2 [local core] + (Lt*12*D^2 [trunk] + 2*K*d*D [W_in and P]) / K + (m+1)*d [head] + tail_rate*V*d.

logp_train() computes the same log-probabilities as Head.logp (tested) without the V x d product at positions whose
target is in the shortlist: there the loss only involves the m+1 head logits. The full product is formed for the
positions whose target is in the tail (about 7% on TinyStories). Same loss, same gradient, several times less work.
"""
import numba
import numpy as np
from numba import njit, prange
import torch
import torch.nn as nn
import torch.nn.functional as F
from tiny_lm import LM
from escape_lm import Head, batch_shortlists


@njit(parallel=True, fastmath=True, cache=True)
def _cand_dot(E, h, cand):
    """z[n, i] = E[cand[n, i]] . h[n]"""
    N, m = cand.shape
    d = h.shape[1]
    z = np.empty((N, m), dtype=np.float32)
    for n in prange(N):
        hn = h[n]
        for i in range(m):
            row = E[cand[n, i]]
            s = np.float32(0.0)
            for k in range(d):
                s += row[k] * hn[k]
            z[n, i] = s
    return z


@njit(parallel=True, fastmath=True, cache=True)
def _cand_dot_back(E, h, cand, gz, nth):
    """gradients of _cand_dot: gE[w] = sum over (n, i) with cand[n, i] = w of gz[n, i] h[n];  gh[n] = sum_i gz[n, i] E[cand[n, i]].
    The scatter into gE is split over nth workers by token id, so no two workers write the same row."""
    N, m = cand.shape
    V, d = E.shape
    gh = np.zeros((N, d), dtype=np.float32)
    for n in prange(N):
        g = gh[n]
        for i in range(m):
            c = gz[n, i]
            row = E[cand[n, i]]
            for k in range(d):
                g[k] += c * row[k]
    gE = np.zeros((V, d), dtype=np.float32)
    for th in prange(nth):
        for n in range(N):
            hn = h[n]
            for i in range(m):
                w = cand[n, i]
                if w % nth == th:
                    c = gz[n, i]
                    row = gE[w]
                    for k in range(d):
                        row[k] += c * hn[k]
    return gE, gh


class _CandDot(torch.autograd.Function):
    """candidate logits E[cand] . h without materialising the [positions, m, d] gather (same values and gradients
    as torch.bmm(F.embedding(cand, E), h[:, :, None]); about 5x less time per training step on 4 CPU threads)."""
    @staticmethod
    def forward(ctx, E, h, cand):
        ctx.save_for_backward(E, h, cand)
        return torch.from_numpy(_cand_dot(E.detach().numpy(), np.ascontiguousarray(h.detach().numpy()), cand.numpy()))

    @staticmethod
    def backward(ctx, gz):
        E, h, cand = ctx.saved_tensors
        gE, gh = _cand_dot_back(E.detach().numpy(), np.ascontiguousarray(h.detach().numpy()), cand.numpy(),
                                np.ascontiguousarray(gz.numpy()), numba.get_num_threads())
        return torch.from_numpy(gE), torch.from_numpy(gh), None


class TrunkHead(nn.Module):
    def __init__(self, V, d, L, T, m, IDX, K=4, D=256, Lt=4, prior=True, inj_scale=1.0, gate=False, detach_in=False, aux=False):
        """inj_scale: fixed factor on the injected vector (with Adam, a factor a on a zero-initialised projection is a
                      learning rate a times smaller for it: it keeps the optimiser's per-weight noise on P from
                      drowning the token embedding, see the notes);
        gate:         instead of a zero-initialised P, a normally initialised P times ONE learned scalar that starts
                      at 0 (the injection opens only when the trunk's content helps on average);
        detach_in:    the trunk reads the token embeddings without sending gradients into them.
        All three are folded into P when the weights are exported (trunk_infer.load_trunk): no decoding cost.
        aux:          TRAINING ONLY: a second projection A (D -> K*d) + LayerNorm lets the trunk state alone predict
                      each token of the coming block through the same two-level head (candidates and count prior of
                      that position; embedding, escape unit and prior scalars used without gradient). Its loss is
                      added to the training loss (logp_train(..., aux=True)); it gives the trunk a direct signal
                      that does not depend on how much the local decoder already listens to it. Not used in
                      evaluation or decoding."""
        super().__init__()
        self.V, self.d, self.T, self.m, self.K, self.D = V, d, T, m, int(K), D
        self.detach_in = bool(detach_in)
        self.head = Head(V, d, L, T, m, IDX, 0, prior)        # created first: same initial local weights as 06d for a seed
        if self.K:
            assert T % self.K == 0
            self.trunk = LM(1, D, Lt, T // self.K)             # block stack + final LayerNorm + block positions
            nn.init.zeros_(self.trunk.emb.weight)              # the token table of LM is not used by the trunk:
            self.trunk.emb.weight.requires_grad_(False)        # one zero row, so tiny_infer.step can run the trunk
            nn.init.normal_(self.trunk.pos.weight, std=0.02)
            self.win = nn.Linear(self.K * d, D, bias=False)
            nn.init.normal_(self.win.weight, std=(self.K * d) ** -0.5)   # u has the scale of one embedding entry
            self.proj = nn.Linear(D, self.K * d, bias=False)
            self.register_buffer("inj_scale", torch.tensor(float(inj_scale)))
            if gate:
                self.gate = nn.Parameter(torch.zeros(1))
            else:
                self.gate = None
                nn.init.zeros_(self.proj.weight)
            if aux:
                self.aux = nn.Linear(D, self.K * d, bias=False)
                self.aux_nf = nn.LayerNorm(d)
            else:
                self.aux = None
        self.head.lm.hidden = self.hidden                      # Head.logp now sees the trunk-conditioned states

    def load_compat(self, state):
        """load_state_dict that also accepts checkpoints written before inj_scale existed (factor 1)."""
        if self.aux is None:                                   # the training-only auxiliary head is not needed
            state = {k: v for k, v in state.items() if not k.startswith("aux")}
        missing, unexpected = self.load_state_dict(state, strict=False)
        assert not unexpected and set(missing) <= {"inj_scale"}, (missing, unexpected)
        if "inj_scale" in missing:
            self.inj_scale.fill_(1.0)

    def effective_proj(self):
        """P with the fixed scale and the gate folded in: [K*d, D]."""
        w = self.proj.weight.detach() * self.inj_scale
        return w * self.gate.detach() if self.gate is not None else w

    # ------------------------------------------------------------------------------------------ forward
    def trunk_states(self, e):
        """e [B, T', d] token embeddings -> G [B, T'//K, D] (G[:, b] = trunk state after blocks 0..b)."""
        B, T_, d = e.shape
        nb = T_ // self.K
        u = self.win(e[:, :nb * self.K].reshape(B, nb, self.K * d)) + self.trunk.pos(torch.arange(nb))[None]
        for blk in self.trunk.blocks:
            u = blk(u)
        return self.trunk.nf(u)

    def injection(self, e):
        """[B, T', d]: what the trunk adds to the local input at every position (zeros where no block is complete)."""
        B, T_, d = e.shape
        K = self.K
        if T_ < K:
            return torch.zeros_like(e)
        p = self.project(self.trunk_states(e.detach() if self.detach_in else e)).reshape(B, -1, d)
        return F.pad(p[:, :T_ - (K - 1)], (0, 0, K - 1, 0))    # index b*K + r  <->  input position t = b*K + r + K - 1

    def project(self, G):
        """trunk states [.., D] -> the K vectors each state adds to the local input [.., K*d]."""
        p = self.proj(G) * self.inj_scale
        return p * self.gate if self.gate is not None else p

    def hidden(self, x, return_trunk=False):
        lm = self.head.lm
        e = lm.emb(x)
        h = e + lm.pos(torch.arange(x.shape[1]))[None]
        G = None
        if self.K and x.shape[1] >= self.K:
            K, T_ = self.K, x.shape[1]
            G = self.trunk_states(e.detach() if self.detach_in else e)
            h = h + F.pad(self.project(G).reshape(x.shape[0], -1, self.d)[:, :T_ - (K - 1)], (0, 0, K - 1, 0))
        for blk in lm.blocks:
            h = blk(h)
        return (lm.nf(h), G) if return_trunk else lm.nf(h)

    def logp(self, x, y):
        """exactly Head.logp (log P(y) and the decoding diagnostics), with the trunk-conditioned hidden states."""
        return self.head.logp(x, y)

    def _two_level(self, h, cand, prior_term, yf, E, esc_w, esc_b):
        """log P(y) of the two-level head for hidden states h [n, d] (the formula of Head.logp, sparse form)."""
        m = self.m
        zc = _CandDot.apply(E, h, cand) + prior_term                                                        # [n, m]
        head = torch.log_softmax(torch.cat([zc, h @ esc_w.t() + esc_b], -1), -1)                            # [n, m+1]
        hit = cand == yf[:, None]
        in_sl = hit.any(-1)
        lp = (head[:, :m] * hit).sum(-1)
        idx = (~in_sl).nonzero()[:, 0]
        if len(idx):
            zt = (h[idx] @ E.t()).scatter(1, cand[idx], float("-inf"))
            lp_tail = head[idx, m] + torch.log_softmax(zt, -1).gather(1, yf[idx][:, None])[:, 0]
            lp = lp + torch.zeros_like(lp).index_add(0, idx, lp_tail)
        return lp, in_sl

    def logp_train(self, x, y, aux=False):
        """log P(y) [B, T], equal to logp(x, y)[0]; the full-vocabulary product only where y is outside the shortlist.
        Also returns the in-shortlist mask. aux=True (models built with aux=True): additionally returns the
        log-probabilities of the trunk-only auxiliary predictor at the positions that have a trunk state
        ([B, T-K+1], positions K-1..T-1)."""
        hd = self.head
        m, V = self.m, self.V
        cand, feat, lev = batch_shortlists(x.numpy(), m, V, *hd.IDX)
        B, T_ = x.shape
        n = B * T_
        cand = torch.from_numpy(cand).view(n, m); feat = torch.from_numpy(feat).view(n, m); lev = torch.from_numpy(lev).view(n, m)
        h, G = self.hidden(x, return_trunk=True)
        h = h.reshape(n, -1)
        E = hd.lm.emb.weight
        # hd.off[lev] as a one-hot product: its backward is a matrix product instead of a slow index_put
        prior_term = hd.a * feat + F.one_hot(lev, 4).float() @ hd.off
        yf = y.reshape(n)
        lp, in_sl = self._two_level(h, cand, prior_term, yf, E, hd.esc.weight, hd.esc.bias)
        if not aux:
            return lp.view(B, T_), in_sl.view(B, T_)
        K = self.K
        ha = self.aux_nf(self.aux(G).reshape(B, -1, self.d)[:, :T_ - (K - 1)])                             # positions K-1..T-1
        sel = (torch.arange(n).view(B, T_)[:, K - 1:]).reshape(-1)
        lpa, _ = self._two_level(ha.reshape(len(sel), -1), cand[sel], prior_term[sel].detach(), yf[sel], E.detach(),
                                 hd.esc.weight.detach(), hd.esc.bias.detach())
        return lp.view(B, T_), in_sl.view(B, T_), lpa.view(B, T_ - (K - 1))

    @torch.no_grad()
    def log_dist(self, x):
        """[B, T, V]: log P(w | x_0..x_t) for every token w (the whole two-level distribution; for tests)."""
        hd = self.head
        cand, feat, lev = batch_shortlists(x.numpy(), self.m, self.V, *hd.IDX)
        cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
        h = self.hidden(x)
        z = h @ hd.lm.emb.weight.t()
        head = torch.log_softmax(torch.cat([z.gather(2, cand) + hd.a * feat + hd.off[lev], hd.esc(h)], -1), -1)
        tail = torch.log_softmax(z.scatter(2, cand, float("-inf")), -1) + head[..., self.m:]
        return tail.scatter(2, cand, head[..., :self.m])

    # ------------------------------------------------------------------------------------------ accounting
    def madds(self, tail_rate=0.0):
        d, L = self.d, len(self.head.lm.blocks)
        r = {"local_core": L * 12 * d * d, "head": (self.m + 1) * d, "tail_expected": tail_rate * self.V * d,
             "trunk_per_call": 0, "trunk_io_per_call": 0, "trunk_per_token": 0.0}
        if self.K:
            r["trunk_per_call"] = len(self.trunk.blocks) * 12 * self.D * self.D
            r["trunk_io_per_call"] = 2 * self.K * d * self.D
            r["trunk_per_token"] = (r["trunk_per_call"] + r["trunk_io_per_call"]) / self.K
        r["total_per_token"] = r["local_core"] + r["head"] + r["tail_expected"] + r["trunk_per_token"]
        return r
