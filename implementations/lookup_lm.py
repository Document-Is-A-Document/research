"""Lookup-table layers for the tiny transformer core (worker b1; IDEAS_ROUND3 N9 / graph node C2).

A dense product y = W x + b (d_in -> d_out) is replaced by product quantisation of the INPUT:
    x is cut into C sub-vectors of s = d_in / C numbers; sub-vector c is replaced by the index k_c (0..K-1, K = 16:
    4 bits) of its nearest prototype P[c, k];   y = b + sum_c T[c, k_c],   T[c, k] = W[:, block c] P[c, k].
At decoding time this is an encoding (K*d_in multiply-adds, or a comparison tree) plus the sum of C table rows of
d_out numbers (int8/int16): C*d_out additions instead of d_in*d_out multiply-adds (implementations/lookup_infer.py).

Classes
  PQ(d_in, C, K, est)          the quantiser: prototypes P [C, K, s], hard assignment in the forward value;
                               est="soft": the gradient is that of the soft assignment softmax(beta * score) with a
                                           learned inverse temperature (straight-through, as LUT-NN's centroid learning);
                               est="ste" : identity straight-through for x; the chosen prototypes get the task
                                           gradient plus a k-means pull, the inputs a commitment term (VQ-VAE).
  AddTable(d_in, d_out, C, K, pairs, qbits)
                               FREE tables: y = b + sum_c T[c, k_c] with T an arbitrary learned [C*K, d_out] array (the
                               non-linearity is in the table; no hidden layer). pairs=True: C/2 tables of K*K rows
                               indexed by PAIRS of codes (interactions inside a pair, half the additions).
                               qbits=8: quantisation-aware int8 tables with a learned per-output scale (LSQ).
  LookupBlock(d, heads, cfg)   tiny_lm.Block with any of its four products (qkv, o, f1, f2) in lookup form, or the
                               whole feed-forward block replaced by one AddTable. Dense parameter names are those of
                               tiny_lm.Block, so a dense checkpoint loads with strict=False.
Functions
  parse_spec("ff+att", C, Ch, ...) -> cfg ; convert(lm, cfg) replaces lm.blocks ; quantisers(model) lists the PQ modules
  fit_prototypes(model, batches, ...)   k-means prototypes from the actual layer inputs (post-hoc route)
  deploy(model, bits) / undeploy(model) evaluation exactly as the compiled engine computes it: codes, then the sum
                               of rows of the exported tables (bits = 8 / 16: integer tables with one scale per
                               output; bits = 0: float32 tables), see export_tables().
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _StraightThrough(torch.autograd.Function):
    """forward: the chosen prototypes `hard` (exactly); backward: the identity for the inputs xs (straight-through)
    and for the chosen prototypes, plus the gradients of the auxiliary loss
        w_code * mean((sg[xs] - hard)^2) + w_commit * mean((xs - sg[hard])^2)
    (k-means pull on the prototypes, commitment of the inputs), computed here in one pass instead of building
    the loss in the graph (the inputs of f2 are 4d wide: every avoided pass over them counts)."""
    @staticmethod
    def forward(ctx, hard, xs, w_code, w_commit):
        ctx.save_for_backward(hard, xs)
        ctx.w = (w_code, w_commit)
        return hard.clone()

    @staticmethod
    def backward(ctx, g):
        hard, xs = ctx.saved_tensors
        diff = (xs - hard) * (2.0 / hard.numel())
        return g - ctx.w[0] * diff, g + ctx.w[1] * diff, None, None


class PQ(nn.Module):
    def __init__(self, d_in, C, K=16, est="soft"):
        super().__init__()
        assert d_in % C == 0, (d_in, C)
        self.d_in, self.C, self.K, self.s, self.est = d_in, C, K, d_in // C, est
        self.P = nn.Parameter(torch.randn(C, K, self.s))
        self.log_beta = nn.Parameter(torch.zeros(()))
        self.register_buffer("beta0", torch.ones(()))                   # inverse temperature at initialisation
        self.register_buffer("usage", torch.full((C, K), 1.0 / K))      # running share of each code
        self.register_buffer("ready", torch.zeros((), dtype=torch.bool))
        self.bypass = False        # True: pass x through unchanged (calibration of a dense model)
        self.collect = None        # list: gather a sample of the inputs (calibration)
        self.sample = None         # a few recent inputs, for re-seeding unused prototypes
        self.aux = None            # auxiliary loss of est="ste"
        self.learn_beta = True
        self.last_err = None       # relative quantisation error of the last forward (diagnostics)

    # ---------------------------------------------------------------------------------------- encoding
    def enc_arrays(self):
        """(D [C, K, s], hb [C, K]) with score_k = x_c . D_k + hb_k. D_k = P_k - mean_k P_k and
        hb_k = -mean . D_k - |D_k|^2 / 2: this is x_c . P_k - |P_k|^2 / 2 minus a term that does not depend on k, so
        the argmax (the nearest prototype) and the soft assignment are unchanged, while the scores stay small when the
        prototypes of a codebook lie close together (less float32 rounding at near-ties; the engine uses the very
        same two arrays)."""
        mu = self.P.mean(1, keepdim=True)
        D = self.P - mu
        return D, -(mu * D).sum(-1) - 0.5 * (D * D).sum(-1)

    def _scores_cnk(self, x):
        """([C, N, K] scores, [C, N, s] view of the inputs), codebook-major: every later step of the training
        forward is a batched product or an element-wise pass in this layout, without copying [N, C, K] tensors
        (their memory traffic, not the arithmetic, is what the quantiser costs in training)."""
        D, hb = self.enc_arrays()
        xs = x.reshape(-1, self.C, self.s).transpose(0, 1)                       # [C, N, s]
        return torch.baddbmm(hb[:, None, :], xs, D.transpose(1, 2)), xs

    def scores(self, x):
        """[..., C, K]; its argmax is the nearest prototype."""
        return self._scores_cnk(x)[0].transpose(0, 1).reshape(*x.shape[:-1], self.C, self.K)

    def codes(self, x):
        return self.scores(x).argmax(-1)

    def lookup(self, k):
        """prototypes of codes k [..., C] -> [..., C, s]."""
        return self.P[torch.arange(self.C, device=k.device), k]

    # ----------------------------------------------------------------------------------- initialisation
    @torch.no_grad()
    def kmeans(self, x, iters=10, gen=None):
        """Lloyd's algorithm per codebook on inputs x [N, d_in]; sets P, beta0, ready."""
        xs = x.reshape(-1, self.C, self.s).transpose(0, 1).contiguous()          # [C, N, s]
        N = xs.shape[1]
        pick = torch.stack([torch.randperm(N, generator=gen)[:self.K] for _ in range(self.C)])    # [C, K]
        P = torch.gather(xs, 1, pick[..., None].expand(-1, -1, self.s)).clone()
        ar = torch.arange(self.C)[:, None]
        for _ in range(iters):
            a = torch.cdist(xs, P).argmin(-1)                                    # [C, N]
            oh = F.one_hot(a, self.K).to(xs.dtype)                               # [C, N, K]
            cnt = oh.sum(1)                                                      # [C, K]
            newP = torch.einsum("cnk,cns->cks", oh, xs) / cnt.clamp(min=1)[..., None]
            empty = cnt == 0
            if empty.any():                                                      # empty cluster: a random point
                r = torch.randint(0, N, (self.C, self.K), generator=gen)
                newP = torch.where(empty[..., None], xs[ar, r], newP)
            P = newP
        self.P.copy_(P)
        d2 = torch.cdist(xs, P) ** 2
        top = torch.topk(d2, 2, dim=-1, largest=False).values                   # nearest and second nearest
        gap = (top[..., 1] - top[..., 0]).mean().clamp(min=1e-6)
        self.beta0.fill_(float(2.0 / gap))            # softmax(beta * score) = softmax(-beta/2 * dist^2)
        self.log_beta.fill_(0.0)
        self.ready.fill_(True)
        rel = (top[..., 0].sum() / (xs * xs).sum().clamp(min=1e-12)).item()      # |x - q(x)|^2 / |x|^2 on the sample
        return rel

    @torch.no_grad()
    def reseed(self, thresh=0.1, gen=None):
        """move prototypes used less than thresh/K of the time onto recent inputs; returns how many."""
        if self.sample is None:
            return 0
        dead = self.usage < thresh / self.K
        n = int(dead.sum())
        if n:
            c, k = dead.nonzero(as_tuple=True)
            r = torch.randint(0, self.sample.shape[0], (n,), generator=gen)
            self.P.data[c, k] = self.sample[r, c]
            self.usage[c, k] = 1.0 / self.K
        return n

    # ------------------------------------------------------------------------------------------ forward
    def _prep(self, x):
        """bypass / calibration / first-use handling; returns True if x must be passed through unchanged."""
        if self.collect is not None:
            flat = x.detach().reshape(-1, self.d_in)
            n = min(self.collect_n, flat.shape[0])
            self.collect.append(flat[torch.randperm(flat.shape[0])[:n]].clone())
        if self.bypass:
            return True
        if not bool(self.ready):
            assert self.training, "quantiser used before its prototypes were set"
            flat = x.detach().reshape(-1, self.d_in)
            self.kmeans(flat[torch.randperm(flat.shape[0])[:20000]], iters=8)
        return False

    def _track(self, xs, flat):
        """xs [C, N, s] inputs, flat [C*N] table-row indices c*K + k (codebook-major)."""
        with torch.no_grad():
            cnt = torch.bincount(flat, minlength=self.C * self.K)
            self.usage.mul_(0.99).add_(0.01 * cnt.reshape(self.C, self.K).to(self.usage.dtype) / max(1, xs.shape[1]))
            pick = torch.randperm(xs.shape[1])[:256]
            self.sample = xs[:, pick].transpose(0, 1).clone()                    # [<=256, C, s]

    def beta(self):
        lb = self.log_beta.clamp(-4.0, 4.0) if self.learn_beta else self.log_beta.detach() * 0.0
        return self.beta0 * lb.exp()

    def _assign(self, x, need_scores=False):
        """training-time assignment: (scores [C, N, K], inputs [C, N, s], flat row indices [C*N])."""
        if self.est == "ste" and not need_scores:        # the identity estimator needs no gradient through the scores:
            with torch.no_grad():                         # no graph for the [C, N, K] tensors (4-5x cheaper per step)
                sc, _ = self._scores_cnk(x)
            xs = x.reshape(-1, self.C, self.s).transpose(0, 1)
        else:
            sc, xs = self._scores_cnk(x)
        k = sc.argmax(-1)                                                        # [C, N]
        flat = (k + torch.arange(self.C, device=k.device)[:, None] * self.K).reshape(-1)
        self._track(xs, flat)
        return sc, xs, flat

    def forward(self, x):
        """x quantised (hard assignment in the forward value)."""
        if self._prep(x):
            return x
        if not self.training:
            return self.lookup(self.codes(x)).reshape(x.shape)
        sc, xs, flat = self._assign(x)
        # = P[c, k] exactly; the chosen prototypes get the exact gradient (index_select: its backward is one index_add)
        hard = self.P.reshape(self.C * self.K, self.s).index_select(0, flat).reshape(self.C, -1, self.s)
        with torch.no_grad():                                                    # diagnostics on a few hundred positions
            n = min(256, xs.shape[1])
            self.last_err = (((xs[:, :n] - hard[:, :n]) ** 2).sum() / (xs[:, :n] ** 2).sum().clamp(min=1e-12)).item()
        if self.est == "soft":
            a = torch.softmax(sc * self.beta(), -1)                              # [C, N, K]
            soft = torch.bmm(a, self.P.detach())  # the assignment gets the gradient of the soft assignment
            q = hard + (soft - soft.detach())
        elif self.est == "ste":
            q = _StraightThrough.apply(hard, xs, 0.25, 0.0625)
        else:
            raise ValueError(self.est)
        return q.transpose(0, 1).reshape(x.shape)

    def coef(self, x):
        """[N, C*K] (N = all leading dimensions flattened): one-hot of the nearest prototype in the forward value;
        the gradient of the soft assignment in training. Column c*K + k belongs to prototype k of codebook c."""
        assert not self._prep(x), "free tables cannot be bypassed"
        if not self.training:
            k = self.codes(x).reshape(-1, self.C)
            rows = k + torch.arange(self.C, device=k.device) * self.K
            return torch.zeros(k.shape[0], self.C * self.K, dtype=x.dtype, device=x.device).scatter_(1, rows, 1.0)
        sc, xs, flat = self._assign(x, need_scores=True)
        N = xs.shape[1]
        rows = flat.reshape(self.C, N).t()                                       # [N, C]
        oh = torch.zeros(N, self.C * self.K, dtype=x.dtype, device=x.device).scatter_(1, rows, 1.0)
        a = torch.softmax(sc * self.beta(), -1).transpose(0, 1).reshape(N, self.C * self.K)
        return oh + (a - a.detach())


def _lsq(T, s, Q):
    """learned-step-size fake quantisation: round(clamp(T/s, -Q, Q)) * s with straight-through gradients."""
    v = (T / s).clamp(-Q, Q)
    return (v + (torch.round(v) - v).detach()) * s


class AddTable(nn.Module):
    def __init__(self, d_in, d_out, C, K=16, pairs=False, qbits=0, est="soft"):
        super().__init__()
        assert est == "soft", "free tables need the soft-assignment gradient"
        assert not pairs or C % 2 == 0
        self.C, self.K, self.pairs, self.qbits, self.d_out = C, K, pairs, qbits, d_out
        self.pq = PQ(d_in, C, K, "soft")
        rows = (C // 2) * K * K if pairs else C * K
        nt = C // 2 if pairs else C
        self.T = nn.Parameter(torch.randn(rows, d_out) * (0.1 / math.sqrt(nt)))
        self.b = nn.Parameter(torch.zeros(d_out))
        if qbits:
            self.qs = nn.Parameter(torch.ones(d_out))
            self.register_buffer("qready", torch.zeros((), dtype=torch.bool))
        self.dep = None

    def table(self):
        if not self.qbits:
            return self.T
        Q = 2 ** (self.qbits - 1) - 1
        if not bool(self.qready):
            with torch.no_grad():
                self.qs.copy_(self.T.abs().amax(0).clamp(min=1e-8) / Q)
                self.qready.fill_(True)
        return _lsq(self.T, self.qs.abs().clamp(min=1e-10), Q)

    def rows(self, k):
        """row index of every table for codes k [..., C]."""
        if self.pairs:
            j = torch.arange(self.C // 2, device=k.device)
            return j * (self.K * self.K) + k[..., 0::2] * self.K + k[..., 1::2]
        return torch.arange(self.C, device=k.device) * self.K + k

    def forward(self, x):
        if self.dep is not None:
            return self.dep(self.rows(self.pq.codes(x)))
        cf = self.pq.coef(x)                                                     # [N, C*K]
        if self.pairs:
            cf = cf.reshape(-1, self.C, self.K)
            cf = (cf[:, 0::2, :, None] * cf[:, 1::2, None, :]).reshape(cf.shape[0], -1)
        return (cf @ self.table() + self.b).reshape(*x.shape[:-1], self.d_out)


class _Dep:
    """sum of exported table rows, as the engine: float32(sum of integer rows) * scale + bias. (A plain object, not
    a Module: it must not appear in the state_dict.)"""
    def __init__(self, Tq, scale, bias):
        self.Tq, self.scale, self.bias = Tq.detach(), scale.detach(), None if bias is None else bias.detach()

    def __call__(self, rows):
        acc = F.embedding_bag(rows.reshape(-1, rows.shape[-1]), self.Tq, mode="sum")
        y = acc * self.scale
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*rows.shape[:-1], -1)


def quantise_table(T, bits):
    """float table [rows, d_out] -> (integer-valued float32 table, scale [d_out]); bits = 0: (T, ones)."""
    if not bits:
        return T.clone(), torch.ones(T.shape[1], dtype=T.dtype)
    Q = 2 ** (bits - 1) - 1
    s = (T.abs().amax(0).clamp(min=1e-12) / Q).to(torch.float32)
    return torch.round(T / s).clamp(-Q, Q), s


class LookupBlock(nn.Module):
    def __init__(self, d, heads, cfg):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.h, self.d, self.cfg = heads, d, dict(cfg)
        K, est = cfg.get("K", 16), cfg.get("est", "soft")
        self.pq_qkv = PQ(d, cfg["qkv"], K, est) if cfg.get("qkv") else None
        self.pq_o = PQ(d, cfg["o"], K, est) if cfg.get("o") else None
        self.pq_f1 = self.pq_f2 = None
        if cfg.get("ffadd"):
            self.ff = AddTable(d, d, cfg["ffadd"], K, bool(cfg.get("pairs")), int(cfg.get("qbits", 0)))
        else:
            self.f1, self.f2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
            self.pq_f1 = PQ(d, cfg["f1"], K, est) if cfg.get("f1") else None
            self.pq_f2 = PQ(4 * d, cfg["f2"], K, est) if cfg.get("f2") else None
        self.dep = {}                                  # product name -> _Dep when deployed

    def _lin(self, name, x):
        lin, pq = getattr(self, name), getattr(self, "pq_" + name)
        if pq is None:
            return lin(x)
        if name in self.dep:
            k = pq.codes(x)
            return self.dep[name](torch.arange(pq.C, device=k.device) * pq.K + k)
        return lin(pq(x))

    def forward(self, x):
        B, T_, D = x.shape
        q, k, v = self._lin("qkv", self.n1(x)).view(B, T_, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T_, D)
        x = x + self._lin("o", a)
        if self.cfg.get("ffadd"):
            return x + self.ff(self.n2(x))
        return x + self._lin("f2", F.gelu(self._lin("f1", self.n2(x))))

    # ------------------------------------------------------------------------------------------ export
    @torch.no_grad()
    def float_table(self, name):
        """[C*K, d_out] float32: T[c*K + k] = W[:, block c] P[c, k]."""
        lin, pq = getattr(self, name), getattr(self, "pq_" + name)
        W = lin.weight.reshape(lin.weight.shape[0], pq.C, pq.s)                  # [d_out, C, s]
        return torch.einsum("cks,ocs->cko", pq.P, W).reshape(pq.C * pq.K, -1).contiguous()

    @torch.no_grad()
    def deploy(self, bits):
        self.dep = {}
        for name in ("qkv", "o", "f1", "f2"):
            if getattr(self, "pq_" + name, None) is not None:
                Tq, s = quantise_table(self.float_table(name), bits)
                self.dep[name] = _Dep(Tq, s, getattr(self, name).bias)
        if self.cfg.get("ffadd"):
            if self.ff.qbits and bits == self.ff.qbits:                          # the table the model was trained with
                Q = 2 ** (bits - 1) - 1
                s = self.ff.qs.abs().clamp(min=1e-10).detach().clone()
                Tq = torch.round((self.ff.T / s).clamp(-Q, Q))
            else:
                Tq, s = quantise_table(self.ff.table().detach(), bits)
            self.ff.dep = _Dep(Tq, s, self.ff.b)

    def undeploy(self):
        self.dep = {}
        if self.cfg.get("ffadd"):
            self.ff.dep = None


# ---------------------------------------------------------------------------------------------- helpers
def parse_spec(spec, C=32, Ch=0, K=16, est="soft", qbits=0, Catt=0):
    """spec: '+'-joined items of  ff (f1 and f2) | f1 | f2 | att (qkv and o) | qkv | o | ffadd | ffpair.
    C: codebooks of a d-wide input (feed-forward); Ch: codebooks of the 4d-wide hidden input of f2 (default C);
    Catt: codebooks of the attention projections' inputs (default C)."""
    cfg = {"K": K, "est": est, "qbits": qbits}
    Ch, Catt = Ch or C, Catt or C
    for it in [s for s in spec.split("+") if s]:
        if it == "ff":
            cfg["f1"], cfg["f2"] = C, Ch
        elif it == "f1":
            cfg["f1"] = C
        elif it == "f2":
            cfg["f2"] = Ch
        elif it == "att":
            cfg["qkv"], cfg["o"] = Catt, Catt
        elif it == "qkv":
            cfg["qkv"] = Catt
        elif it == "o":
            cfg["o"] = Catt
        elif it == "ffadd":
            cfg["ffadd"] = C
        elif it == "ffpair":
            cfg["ffadd"], cfg["pairs"] = C, True
        else:
            raise ValueError(f"unknown lookup item {it!r}")
    assert not (cfg.get("ffadd") and (cfg.get("f1") or cfg.get("f2")))
    return cfg


def convert(lm, cfg):
    """replace the blocks of a tiny_lm.LM by LookupBlocks (fresh parameters; load a checkpoint afterwards if wanted)."""
    d = lm.emb.weight.shape[1]
    lm.blocks = nn.ModuleList([LookupBlock(d, b.h, cfg) for b in lm.blocks])
    return lm


def quantisers(model):
    """[(name, PQ)] in forward order."""
    out = []
    for n, m in model.named_modules():
        if isinstance(m, PQ):
            out.append((n, m))
    order = {"pq_qkv": 0, "pq_o": 1, "pq_f1": 2, "ff.pq": 2, "pq_f2": 3}
    key = lambda nm: (int(nm[0].split("blocks.")[1].split(".")[0]), order[nm[0].split("blocks.")[1].split(".", 1)[1]])
    return sorted(out, key=key)


def lookup_blocks(model):
    return [m for m in model.modules() if isinstance(m, LookupBlock)]


def deploy(model, bits):
    for b in lookup_blocks(model):
        b.deploy(bits)


def undeploy(model):
    for b in lookup_blocks(model):
        b.undeploy()


@torch.no_grad()
def fit_prototypes(model, hidden_fn, batches, n_keep=60000, iters=25, sequential=False, seed=0):
    """k-means prototypes of the actual layer inputs. hidden_fn(x) runs the core on a token batch.
    sequential=False: every quantiser sees the inputs of the DENSE model (all quantisers bypassed while collecting).
    sequential=True : quantisers are fitted in forward order, each on the inputs produced with the earlier ones
                      already quantising (later ones bypassed).
    Returns {name: relative squared quantisation error |x - q(x)|^2 / |x|^2 on the calibration sample}."""
    Q = [(n, m) for n, m in quantisers(model) if not n.endswith("ff.pq")]      # free tables initialise themselves
    was = model.training
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    per = max(1, n_keep // max(1, len(batches)))
    out = {}

    def run(targets):
        for _, m in targets:
            m.collect, m.collect_n = [], per
        for x in batches:
            hidden_fn(x)
        for n, m in targets:
            xs = torch.cat(m.collect)
            m.collect = None
            out[n] = m.kmeans(xs, iters=iters, gen=gen)

    if sequential:
        for _, m in Q:
            m.bypass = True
        for n, m in Q:
            run([(n, m)])
            m.bypass = False
    else:
        for _, m in Q:
            m.bypass = True
        run(Q)
        for _, m in Q:
            m.bypass = False
    model.train(was)
    return out


@torch.no_grad()
def forward_rows(model, x):
    """(final hidden states [T, d], table rows [T, L, 4, Cmax]) of the PyTorch forward on ONE sequence x [1, T]:
    the row index of every lookup, per layer and product slot (0 qkv, 1 o, 2 f1 or the additive table, 3 f2), -1
    where a slot has no lookup. For comparison with lookup_infer.hidden_states_lut (tests, timing script).
    Works in deployed mode (the mode the engine reproduces) and in plain evaluation mode."""
    import numpy as np
    Q = quantisers(model)
    rec, orig, orig_f = {}, {}, {}
    for n, q in Q:
        orig[n], orig_f[n] = q.codes, q.scores
        q.scores = (lambda xx, _n=n, _o=q.scores: rec.setdefault(_n, _o(xx)))     # one scoring per quantiser per pass
    H = model.lm.hidden(x)
    for n, q in Q:
        q.scores = orig_f[n]
    L = len(model.lm.blocks)
    Cmax = max(q.C for _, q in Q)
    R = np.full((x.shape[1], L, 4, Cmax), -1, dtype=np.int64)
    slot = {"pq_qkv": 0, "pq_o": 1, "pq_f1": 2, "ff.pq": 2, "pq_f2": 3}
    gaps = {}
    for n, q in Q:
        sc = rec[n][0]                                                   # [T, C, K]
        k = sc.argmax(-1).numpy()
        top = torch.topk(sc, 2, dim=-1).values
        gaps[n] = (top[..., 0] - top[..., 1]).numpy()                    # score gap between the two best prototypes
        l = int(n.split("blocks.")[1].split(".")[0]); key = n.split("blocks.")[1].split(".", 1)[1]
        if key == "ff.pq" and model.lm.blocks[l].cfg.get("pairs"):
            r = np.arange(q.C // 2) * q.K * q.K + k[:, 0::2] * q.K + k[:, 1::2]
        else:
            r = np.arange(q.C) * q.K + k
        R[:, l, slot[key], :r.shape[1]] = r
    return H[0].numpy(), R, gaps


def table_stats(model):
    """per quantiser: codebooks, prototypes, sub-vector size, share of unused codes, usage entropy (bits), beta."""
    R = {}
    for n, m in quantisers(model):
        u = m.usage.clamp(min=1e-12)
        ent = float(-(u * u.log2()).sum(-1).mean())
        R[n] = {"C": m.C, "K": m.K, "s": m.s, "unused_share": float((m.usage < 0.1 / m.K).float().mean()),
                "usage_entropy_bits": ent, "beta": float(m.beta().detach()), "beta0": float(m.beta0),
                "last_rel_sq_err": m.last_err}
    return R
