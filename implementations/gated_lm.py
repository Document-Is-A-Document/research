"""Two-exit ("surprisal-gated") variant of the two-level short-list model of escape_lm.py (worker q1).

One network, two exits that share the short-list head (same candidate list, same tied embedding matrix for the
candidate scores and for the tail):

  full exit  : hidden state after all L transformer layers (exactly escape_lm.Head when exits=1)
  cheap exit : hidden state hc = LN_c(stream after `exit_layer` layers + cheap extras); with exit_layer=0 this
               is a function of the current token, its position and the count features only (no matrix product)

  P(w | context) = P_exit(g(context))(w),   g = gate, a deterministic function of cheap, context-only features

Both exits are proper distributions over the vocabulary (two-level head: candidates + ESC, tail = softmax over
the rest), so any deterministic gate gives a proper distribution.

Keys/values that later positions attend to (the "attention cache" problem), option `kv`:
  "std"    layer l reads keys/values W_kv LN1_l(stream_{l-1}) as tiny_lm.Block does. A position that skipped the
           core still owes these to later positions: for layer 1 they depend on the embedding only (2 d^2
           multiply-adds); for layer 2 they need layer 1's output (exit_layer=1: layer 1 always runs).
  "static" layer l reads keys/values  W_kv LNkv_l(E[token]) + PKV_l[position]: a function of the token and the
           position only, at EVERY position (so one table row per token at decoding time, nothing owed by a
           skipped position, and the full exit does not depend on which earlier positions were skipped).
  "mix"    (2 layers) layer 1 static; layer 2 reads standard keys/values from positions that ran the core and
           static ones from positions that skipped it. The full exit then depends on the gate pattern of the
           earlier positions; forward() takes that pattern.

Cached summary of the last full state (summ=1): the cheap exit additionally reads  U hf(t') + AGE[t - t' - 1],  hf(t') the
final hidden state of the most recent earlier position t' that ran the core (nothing before the first one). The
cheap exit, and therefore the gate, then depend on the gate decisions of earlier positions: the gate is evaluated
left to right (scan_gate; still a deterministic function of the context).
summ=2 is the same model with the summary read-only in training (no gradient from the cheap exit into the full state).

Trigger features (cema=K): the cheap exit's input also gets K exponential averages over the context,
ema_k(t) = decay_k ema_k(t-1) + B_k[token_t] (decays 0.7, 0.9, 0.98; B_k a table, zero at start): rows and adds only.

fema=K puts the same kind of averages (own tables) into the input of the core, where every exit sees them.
cmlp=H adds a small residual MLP (d -> H -> d, 2 d H multiply-adds) to the cheap exit before its LayerNorm.

Combined head (comb_alpha < 1, set after training): at a full position the candidate and ESC scores of the full exit
are replaced by  alpha * full + (1 - alpha) * cheap  (the cheap head is evaluated there anyway, for the gate); the tail
is the full exit's. The result is again one two-level distribution, so exact greedy decoding is unchanged.

Training loss: both exits get the exact log-likelihood at every position. Implementation is the same function
as escape_lm.Head.logp (tested equal), but computed without the [B,T,V] logit tensor: candidate scores come from
a compiled gather-dot kernel and the tail softmax is evaluated only where it is needed.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit, prange
from tiny_lm import LM
from escape_lm import batch_shortlists
from tiny_infer_fast import _mv_acc, _dot, _ln, _gelu_inplace
from tiny_infer_gated import _head, _top_logp, _head_stats, _gate_net, NF, NO_GATE_NET


# ------------------------------------------------------------------ candidate scores without the V-wide product
@njit(parallel=True, cache=True, fastmath=True)
def _cl_fwd(E, h, cand, out):
    """out[n, k, i] = E[cand[n, i]] . h[n, k]"""
    N, K, d = h.shape
    m = cand.shape[1]
    for n in prange(N):
        for i in range(m):
            row = E[cand[n, i]]
            for k in range(K):
                s = np.float32(0.0)
                for j in range(d):
                    s += row[j] * h[n, k, j]
                out[n, k, i] = s


@njit(parallel=True, cache=True, fastmath=True)
def _cl_bwd(E, h, cand, g, dh, buf):
    """dh[n, k] = sum_i g[n,k,i] E[cand[n,i]];  buf[c] accumulates dE for chunk c (summed by the caller)."""
    N, K, d = h.shape
    m = cand.shape[1]
    nc = buf.shape[0]
    for c in prange(nc):
        lo = (c * N) // nc
        hi = ((c + 1) * N) // nc
        b = buf[c]
        for n in range(lo, hi):
            for i in range(m):
                w = cand[n, i]
                row = E[w]
                brow = b[w]
                for k in range(K):
                    gg = g[n, k, i]
                    if gg != 0.0:
                        hk = h[n, k]
                        dk = dh[n, k]
                        for j in range(d):
                            dk[j] += gg * row[j]
                            brow[j] += gg * hk[j]


class _CandLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, E, h, cand):
        En, hn, cn = E.detach().numpy(), np.ascontiguousarray(h.detach().numpy()), cand.numpy()
        out = np.empty((hn.shape[0], hn.shape[1], cn.shape[1]), dtype=np.float32)
        _cl_fwd(En, hn, cn, out)
        ctx.save_for_backward(E, h, cand)
        return torch.from_numpy(out)

    @staticmethod
    def backward(ctx, g):
        E, h, cand = ctx.saved_tensors
        En, hn, cn = E.detach().numpy(), np.ascontiguousarray(h.detach().numpy()), cand.numpy()
        gn = np.ascontiguousarray(g.numpy())
        dh = np.zeros_like(hn)
        buf = np.zeros((min(4, max(1, hn.shape[0] // 64)),) + En.shape, dtype=np.float32)
        _cl_bwd(En, hn, cn, gn, dh, buf)
        return torch.from_numpy(buf.sum(0)), torch.from_numpy(dh), None


def cand_logits(E, h, cand):
    """E [V,d] float32, h [N,K,d], cand [N,m] int64  ->  [N,K,m] with out[n,k,i] = E[cand[n,i]] . h[n,k]
    (differentiable in E and h; same values as (h @ E.T).gather(...))."""
    return _CandLogits.apply(E, h, cand)


AGE = 16                                            # distinct "tokens since the last full position" values (then clipped)
EMA_DECAYS = (0.7, 0.9, 0.98)                       # decays of the exponential-average context features (cema)


@njit(parallel=True, cache=True)
def _scan(base, hf, Ut, age, cnw, cnb, mnw, mnb, m1T, mb1, m2T, mb2, emb, cand, feat, lev, ca, coff, cew, ceb, gate_mode, thr,
          gW1, gb1, gw2, gb2, gmu, gsd, gtok, toks, out, score):
    """left-to-right gate of a summ=1 model, one sequence per thread. base [B,T,d]: the cheap exit's input without
    the summary terms; hf [B,T,d]: final hidden state of every position (used only where the gate says full).
    gate_mode as in tiny_infer_gated.generate_gated; thr [B]. out [B,T] uint8, score [B,T] float64."""
    B, T, d = base.shape
    m = cand.shape[2]
    A = age.shape[0] - 1
    for b in prange(B):
        c = np.zeros(d, dtype=np.float32); hc = np.zeros(d, dtype=np.float32); us = np.zeros(d, dtype=np.float32)
        sc = np.zeros(m, dtype=np.float32); fv = np.zeros(NF, dtype=np.float64)
        Hm = mb1.shape[0] if m1T.shape[0] == d else 0                  # hidden units of the cheap exit's MLP (0: none)
        um = np.zeros(max(Hm, 1), dtype=np.float32)
        last = -1
        for t in range(T):
            if last >= 0:
                ai = min(t - last - 1, A - 1)
                for i in range(d):
                    c[i] = base[b, t, i] + us[i] + age[ai, i]
            else:
                for i in range(d):
                    c[i] = base[b, t, i] + age[A, i]
            if Hm > 0:
                _ln(c, mnw, mnb, hc)
                for i in range(Hm):
                    um[i] = mb1[i]
                _mv_acc(m1T, hc, um)
                _gelu_inplace(um)
                for i in range(d):
                    c[i] += mb2[i]
                _mv_acc(m2T, um, c)
            _ln(c, cnw, cnb, hc)
            bi, bv = _head(emb, cand[b, t], feat[b, t], lev[b, t], m, hc, ca, coff, sc)
            e = _dot(cew, hc) + ceb
            full = False
            if gate_mode == 0:
                v = _top_logp(sc, m, e, bv)
                score[b, t] = -v
                full = v < thr[b]
            elif gate_mode == 3:
                _head_stats(sc, m, e, bi, bv, lev[b, t], feat[b, t], fv)
                v = _gate_net(fv, toks[b, t], gW1, gb1, gw2, gb2, gmu, gsd, gtok)
                score[b, t] = v
                full = v > thr[b]
            elif gate_mode == 1:
                full = True
            out[b, t] = 1 if full else 0
            if full:
                last = t
                for i in range(d):
                    us[i] = np.float32(0.0)
                _mv_acc(Ut, hf[b, t], us)


# ------------------------------------------------------------------------------------------------- model
KV_MODES = ("std", "static", "mix")


class GatedHead(nn.Module):
    """exits=1: the plain two-level model, parameter names, shapes and initialisation identical to
    escape_lm.Head(V, d, L, T, m, IDX, 0, prior) for the same torch seed (so its checkpoints load into the existing
    engines). exits=2 adds the cheap exit (parameters prefixed c_), created after the base parameters."""

    def __init__(self, V, d, L, T, m, IDX, prior=True, exits=2, exit_layer=0, kv="std", cemb=1, cctx=0, clev=1, summ=0, cema=0, fema=0,
                 cmlp=0):
        super().__init__()
        assert kv in KV_MODES and exits in (1, 2) and 0 <= exit_layer <= L
        assert kv != "mix" or (L == 2 and exit_layer == 0 and exits == 2)
        assert not summ or (exits == 2 and exit_layer == 0 and kv in ("std", "static"))   # full exit must not depend on the pattern
        self.V, self.d, self.L, self.T, self.m, self.IDX = V, d, L, T, m, IDX
        self.exits, self.exit_layer, self.kv, self.summ, self.cema = exits, exit_layer, kv, int(summ), int(cema)
        self.comb_alpha = 1.0                                # < 1: combined head at full positions (set after training; see head_logprobs)
        assert not cema or (exits == 2 and cema <= len(EMA_DECAYS))
        assert fema <= len(EMA_DECAYS)
        self.cmlp = int(cmlp)
        assert not cmlp or (exits == 2 and exit_layer == 0)
        self.lm = LM(V, d, L, T, 0, 0)
        nn.init.normal_(self.lm.emb.weight, std=0.02); nn.init.normal_(self.lm.pos.weight, std=0.02)
        self.esc = nn.Linear(d, 1)
        self.a = nn.Parameter(torch.ones(1) if prior else torch.zeros(1), requires_grad=bool(prior))
        self.off = nn.Parameter(torch.zeros(4), requires_grad=bool(prior))
        # ---- everything below is new; created after the base parameters so the base initialisation is unchanged
        if kv in ("static", "mix"):
            self.kvn = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)])
            self.pkv = nn.Parameter(torch.randn(L, T, 2 * d) * 0.02)
        if exits == 2:
            self.c_nf = nn.LayerNorm(d)
            self.c_esc = nn.Linear(d, 1)
            self.c_a = nn.Parameter(torch.ones(1) if prior else torch.zeros(1), requires_grad=bool(prior))
            self.c_off = nn.Parameter(torch.zeros(4), requires_grad=bool(prior))
            self.c_emb = nn.Embedding(V, d) if cemb else None            # per-token correction of the cheap exit's input
            self.c_prev = nn.ModuleList([nn.Embedding(V, d) for _ in range(cctx)])   # same for the previous tokens
            self.c_lev = nn.Embedding(4, d) if clev else None            # longest matched context order (count feature)
            for e in ([self.c_emb] if cemb else []) + list(self.c_prev) + ([self.c_lev] if clev else []):
                nn.init.zeros_(e.weight)
            # exponential averages of per-token vectors over the context (trigger features): table rows and adds only
            self.c_ema = nn.ModuleList([nn.Embedding(V, d) for _ in range(cema)])
            for e in self.c_ema:
                nn.init.zeros_(e.weight)
            if summ:                                                     # cached summary of the last full state
                self.c_U = nn.Linear(d, d, bias=False)
                self.c_age = nn.Embedding(AGE + 1, d)
                nn.init.zeros_(self.c_U.weight); nn.init.zeros_(self.c_age.weight)

        if cmlp:                                                         # small residual MLP in the cheap exit (2 d cmlp multiply-adds)
            self.c_mn = nn.LayerNorm(d)
            self.c_m1 = nn.Linear(d, cmlp)
            self.c_m2 = nn.Linear(cmlp, d)
            nn.init.zeros_(self.c_m2.weight); nn.init.zeros_(self.c_m2.bias)
        # trigger features in the INPUT of the core (seen by every exit): same exponential averages, own tables
        self.f_ema = nn.ModuleList([nn.Embedding(V, d) for _ in range(fema)])
        for e in self.f_ema:
            nn.init.zeros_(e.weight)

    # ---------------------------------------------------------------------------------------------- core
    def static_kv(self, l, x):
        """keys/values of layer l for tokens x [B,T] in static form: [B,T,2d] (keys first)."""
        d = self.d
        W = self.lm.blocks[l].qkv.weight
        return F.linear(self.kvn[l](self.lm.emb(x)), W[d:]) + self.pkv[l][None, :x.shape[1]]

    def _block(self, l, h, kv=None, kv_diag=None):
        """tiny_lm.Block.forward for layer l; kv [B,T,2d]: keys/values read by every query (None: the standard ones
        from h). kv_diag [B,T,2d]: keys/values each position reads AT ITS OWN position (used by "mix": a position
        that runs the core sees its own standard key/value whatever later positions will be given)."""
        blk = self.lm.blocks[l]
        B, T_, D = h.shape
        H = blk.h
        if kv is None:
            q, k, v = blk.qkv(blk.n1(h)).view(B, T_, 3, H, D // H).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            q = F.linear(blk.n1(h), blk.qkv.weight[:D]).view(B, T_, H, D // H).transpose(1, 2)
            k, v = kv.view(B, T_, 2, H, D // H).permute(2, 0, 3, 1, 4)
            if kv_diag is None:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                kd, vd = kv_diag.view(B, T_, 2, H, D // H).permute(2, 0, 3, 1, 4)
                sc = (q @ k.transpose(-1, -2)) / math.sqrt(D // H)                       # [B,H,T,T]
                sd = (q * kd).sum(-1) / math.sqrt(D // H)                                # [B,H,T] own position
                eye = torch.eye(T_, dtype=torch.bool)
                sc = torch.where(eye, sd[..., None], sc)
                sc = sc.masked_fill(torch.ones(T_, T_, dtype=torch.bool).triu(1), float("-inf"))
                p = torch.softmax(sc, -1)
                a = p @ v + torch.diagonal(p, dim1=-2, dim2=-1)[..., None] * (vd - v)
        h = h + blk.o(a.transpose(1, 2).reshape(B, T_, D))
        return h + blk.f2(F.gelu(blk.f1(blk.n2(h))))

    def streams(self, x, full_mask=None):
        """residual stream after the exit layer and after the last layer: (h_e [B,T,d], h_L [B,T,d]).
        full_mask [B,T] bool (only kv="mix"): True where the position runs the core."""
        h = self.lm.emb(x) + self.lm.pos(torch.arange(x.shape[1]))[None]
        for k, e in enumerate(self.f_ema):
            h = h + torch.einsum("ts,bsd->btd", self.ema_weights(k, x.shape[1]), e(x))
        he = h
        for l in range(self.L):
            if self.kv == "std":
                h = self._block(l, h)
            elif self.kv == "static" or l == 0:
                h = self._block(l, h, self.static_kv(l, x))
            else:                                                       # "mix", layer 2
                blk = self.lm.blocks[l]
                std = F.linear(blk.n1(h), blk.qkv.weight[self.d:])
                sta = self.static_kv(l, x)
                assert full_mask is not None, 'kv="mix" needs the gate pattern'
                h = self._block(l, h, torch.where(full_mask[..., None], std, sta), std)
            if l + 1 == self.exit_layer:
                he = h
        return he, h

    def hidden(self, x, lev0=None, full_mask=None, scan=None, sl=None):
        """hidden states fed to the head: [B,T,K,d]; K = exits, the cheap exit first when exits == 2.
        summ=1: full_mask [B,T] is the gate pattern, or scan = (gate_mode, thr [B], net tuple) to compute it here
        (left to right, without gradient); the pattern used is kept in self.last_pattern."""
        he, h = self.streams(x, full_mask)
        hf = self.lm.nf(h)
        if self.exits == 1:
            return hf[:, :, None]
        base = self.cheap_base(x, he, lev0)
        if not self.summ:
            return torch.stack([self.cheap_out(base), hf], 2)
        if full_mask is None:
            assert scan is not None, "summ=1 needs the gate pattern (full_mask) or a gate to scan with"
            full_mask = self.scan_gate(x, sl, scan[0], scan[1], scan[2], base=base, hf=hf)[0]
        self.last_pattern = full_mask
        return torch.stack([self.cheap_out(base + self.summary_terms(hf, full_mask)), hf], 2)

    def cheap_out(self, c):
        """the cheap exit's hidden state from its summed inputs: optional small residual MLP, then LayerNorm."""
        if self.cmlp:
            c = c + self.c_m2(F.gelu(self.c_m1(self.c_mn(c))))
        return self.c_nf(c)

    def cheap_base(self, x, he, lev0):
        """input of the cheap exit before the summary terms and the LayerNorm."""
        c = he
        if self.c_emb is not None:
            c = c + self.c_emb(x)
        for j, e in enumerate(self.c_prev):
            s = j + 1
            c = c + F.pad(e(x[:, :-s]), (0, 0, s, 0)) if s < x.shape[1] else c
        if self.c_lev is not None:
            c = c + self.c_lev(lev0)
        for k, e in enumerate(self.c_ema):                               # ema_k(t) = sum_{s <= t} decay_k^(t-s) B_k[x_s]
            c = c + torch.einsum("ts,bsd->btd", self.ema_weights(k, x.shape[1]), e(x))
        return c

    @staticmethod
    def ema_weights(k, T_):
        t = torch.arange(T_)
        return torch.tril(torch.tensor(EMA_DECAYS[k], dtype=torch.float64) ** (t[:, None] - t[None, :]).clamp(min=0)).float()

    @staticmethod
    def last_full(full_mask):
        """index of the most recent position strictly before t that ran the core, or -1: [B,T] long."""
        B, T_ = full_mask.shape
        idx = torch.where(full_mask, torch.arange(T_)[None].expand(B, T_), torch.full((B, T_), -1))
        return F.pad(torch.cummax(idx, dim=1).values[:, :-1], (1, 0), value=-1)

    def summary_terms(self, hf, full_mask):
        """U hf(last full position) + AGE[tokens since it]  (AGE[last row] and no summary before the first one)."""
        B, T_, D = hf.shape
        if self.summ == 2:                                   # read-only: the cheap exit's loss does not train the full state
            hf = hf.detach()
        last = self.last_full(full_mask)
        has = last >= 0
        s = hf.gather(1, last.clamp(min=0)[..., None].expand(-1, -1, D)) * has[..., None]
        age = torch.where(has, (torch.arange(T_)[None] - last - 1).clamp(max=AGE - 1), torch.full_like(last, AGE))
        return self.c_U(s) + self.c_age(age)

    @torch.no_grad()
    def scan_gate(self, x, sl, gate_mode, thr, net=NO_GATE_NET, base=None, hf=None):
        """gate pattern of a summ=1 model, evaluated left to right with the compiled kernel:
        (full_mask [B,T] bool, score [B,T] float64). thr: [B] (or a float) threshold per sequence."""
        cand, feat, lev = sl
        if base is None:
            he, h = self.streams(x)
            hf = self.lm.nf(h)
            base = self.cheap_base(x, he, lev[..., 0])
        B, T_ = x.shape
        thr = np.full(B, float(thr)) if np.isscalar(thr) else np.asarray(thr, dtype=np.float64)
        f32 = lambda t: np.ascontiguousarray(t.detach().numpy().astype(np.float32))
        out = np.zeros((B, T_), dtype=np.uint8); score = np.zeros((B, T_), dtype=np.float64)
        if self.cmlp:
            mlp = (f32(self.c_mn.weight), f32(self.c_mn.bias), f32(self.c_m1.weight.t()), f32(self.c_m1.bias), f32(self.c_m2.weight.t()), f32(self.c_m2.bias))
        else:
            z1 = np.zeros(1, dtype=np.float32)
            mlp = (z1, z1, np.zeros((1, 1), dtype=np.float32), z1, np.zeros((1, 1), dtype=np.float32), z1)
        _scan(f32(base), f32(hf), f32(self.c_U.weight.t()), f32(self.c_age.weight), f32(self.c_nf.weight), f32(self.c_nf.bias), *mlp,
              f32(self.lm.emb.weight), cand.numpy(), feat.numpy(), lev.numpy(), np.float32(self.c_a.item()), f32(self.c_off),
              f32(self.c_esc.weight[0]), np.float32(self.c_esc.bias.item()), int(gate_mode), thr, *net, x.numpy(), out, score)
        return torch.from_numpy(out.astype(bool)), score

    # ---------------------------------------------------------------------------------------------- head
    def _head_params(self):
        if self.exits == 1:
            return self.a.view(1, 1), self.off.view(1, 4), [self.esc]
        return torch.stack([self.c_a, self.a]), torch.stack([self.c_off, self.off]), [self.c_esc, self.esc]

    def shortlists(self, x):
        cand, feat, lev = batch_shortlists(x.numpy(), self.m, self.V, *self.IDX)
        return torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)

    def head_logprobs(self, hs, cand, feat, lev):
        """log-probabilities of the m candidates and of ESC for every exit: [N,K,m+1]  (hs [N,K,d], cand [N,m])."""
        a, off, escs = self._head_params()
        K = hs.shape[1]
        zc = cand_logits(self.lm.emb.weight, hs, cand)
        # off[k, lev[n, i]] as a one-hot product (its backward is a small matrix product, not a 1M-element scatter)
        zc = zc + a.view(1, K, 1) * feat[:, None, :] + (F.one_hot(lev, 4).to(zc.dtype) @ off.t()).permute(0, 2, 1)
        e = torch.stack([escs[k](hs[:, k]) for k in range(K)], 1)
        z = torch.cat([zc, e], -1)
        if K == 2 and self.comb_alpha < 1.0:
            # combined head at full positions: the cheap head was evaluated there anyway (for the gate), so the full
            # exit's head scores are averaged with it; the tail stays the full exit's. Still one proper distribution.
            z = torch.stack([z[:, 0], self.comb_alpha * z[:, 1] + (1.0 - self.comb_alpha) * z[:, 0]], 1)
        return torch.log_softmax(z, -1)

    def tail_logprobs(self, hs, cand):
        """log-softmax over the vocabulary outside the candidate list: [n,K,V] (candidates = -inf)."""
        zt = hs @ self.lm.emb.weight.t()
        zt = zt.scatter(2, cand[:, None, :].expand(-1, hs.shape[1], -1), float("-inf"))
        return torch.log_softmax(zt, -1)

    def forward(self, x, y, full_mask=None, diag=False, sl=None, scan=None):
        """exact log P(y) under every exit: lp [B,T,K].  With diag=True also a dict of per-position diagnostics
        and gate features (all detached). full_mask / scan: the gate pattern or the gate (kv="mix", summ=1)."""
        B, T_ = x.shape
        m, N = self.m, B * T_
        cand, feat, lev = sl if sl is not None else self.shortlists(x)
        hs = self.hidden(x, lev[..., 0], full_mask, scan, (cand, feat, lev)).reshape(N, -1, self.d)
        K = hs.shape[1]
        cand, feat, lev = cand.reshape(N, m), feat.reshape(N, m), lev.reshape(N, m)
        head = self.head_logprobs(hs, cand, feat, lev)
        yv = y.reshape(N)
        hit = cand == yv[:, None]
        in_sl = hit.any(-1)
        lp = (head[..., :m] * hit[:, None, :]).sum(-1)                                   # [N,K]; 0 where y is not listed
        if not diag:
            sel = (~in_sl).nonzero()[:, 0]
            if len(sel):
                lt = self.tail_logprobs(hs[sel], cand[sel])
                lpt = head[sel][..., m] + lt.gather(2, yv[sel][:, None, None].expand(-1, K, 1))[..., 0]
                lp = lp.index_put((sel,), lpt)
            return lp.view(B, T_, K)
        with torch.no_grad():
            bh, bi = head[..., :m].max(-1)                                               # [N,K]
            head_tok = cand.gather(1, bi)
            need = head[..., m] > bh                                                     # a tail token could win
            rows = ((~in_sl) | need.any(1)).nonzero()[:, 0]
            exact_tok = head_tok.clone()
            tail_wins = torch.zeros_like(need)
            if len(rows):
                lt = self.tail_logprobs(hs[rows], cand[rows])
                lpt = head[rows][..., m] + lt.gather(2, yv[rows][:, None, None].expand(-1, K, 1))[..., 0]
                lp[rows] = torch.where(in_sl[rows][:, None], lp[rows], lpt)
                tb, tt = lt.max(-1)
                win = need[rows] & (head[rows][..., m] + tb > bh[rows])
                exact_tok[rows] = torch.where(win, tt, head_tok[rows])
                tail_wins[rows] = win
            p = head.exp()
            top2 = head[..., :m].topk(2, -1).values
            D = {"in_sl": in_sl.view(B, T_), "head_tok": head_tok.view(B, T_, K), "exact_tok": exact_tok.view(B, T_, K),
                 "need_tail": need.view(B, T_, K), "tail_wins": tail_wins.view(B, T_, K),
                 "lp1": top2[..., 0].view(B, T_, K), "lp2": top2[..., 1].view(B, T_, K),
                 "lpesc": head[..., m].view(B, T_, K), "ent": (-(p * head).sum(-1)).view(B, T_, K),
                 "feat": feat.view(B, T_, m), "lev": lev.view(B, T_, m), "cand": cand.view(B, T_, m),
                 "hidden": hs.view(B, T_, K, self.d), "head": head.view(B, T_, K, m + 1)}
        return lp.view(B, T_, K), D

    @torch.no_grad()
    def full_distribution(self, x, full_mask=None, scan=None):
        """log P(w) for every vocabulary entry and every exit: [B,T,K,V] (tests: sums to 1, causality)."""
        B, T_ = x.shape
        m, N = self.m, B * T_
        cand, feat, lev = self.shortlists(x)
        hs = self.hidden(x, lev[..., 0], full_mask, scan, (cand, feat, lev)).reshape(N, -1, self.d)
        K = hs.shape[1]
        cand, feat, lev = cand.reshape(N, m), feat.reshape(N, m), lev.reshape(N, m)
        head = self.head_logprobs(hs, cand, feat, lev)
        lt = self.tail_logprobs(hs, cand) + head[..., m:]
        lt = lt.scatter(2, cand[:, None, :].expand(-1, K, -1), head[..., :m])
        return lt.view(B, T_, K, self.V)
