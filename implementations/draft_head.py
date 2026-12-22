"""Draft head that reads the target model's own hidden state (worker p10).

Prior art, not claimed: EAGLE / EAGLE-2 / EAGLE-3 (arXiv 2401.15077, 2406.16858, 2503.01840), Medusa, Hydra.
This file is a small re-implementation of the EAGLE idea for a 135M-parameter target, trained on a CPU:

  input at a position  : [hidden state of the target at that position (true, or the head's own prediction),
                          embedding of the NEXT token (the token read off that state)]
  output               : the predicted hidden state of the target at the next position; the target's FROZEN
                         output projection turns it into the next drafted token.

Kinds
  "tf"  : one pre-norm transformer decoder block (rotary positions, causal, optional window) over the
          positions seen so far (true states of the context, then the head's own predictions)
  "mlp" : the same block without attention (an MLP on [feature, token embedding])
d_model < d_feat gives the bottleneck variants. `n_true` > 1 lets TRUE positions carry extra layers of the target
(e.g. the penultimate block's output); predicted positions always carry one feature (the predicted final state).

Two ways to run it, which must agree (tests/test_draft_head.py):
  tf_rollout  : batched, teacher-forced tokens, the head's own predicted features after depth 1.  This is the
                training-time distribution of a draft chain or tree along the path that is still correct, and it
                is what the offline replay needs (a drafted token only matters while all earlier ones were right).
  HeadRunner  : single stream, incremental, free-running; used by the real speculative loop and the timings.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d)); self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g


def rope(x, pos, inv_freq):
    """x [B,H,n,hd] (hd even), pos [B,n] or [n] integer positions; rotates pairs (x[..., :hd/2], x[..., hd/2:])."""
    ang = pos.to(x.dtype).unsqueeze(-1) * inv_freq                    # [B,n,hd/2] or [n,hd/2]
    if ang.dim() == 3:
        ang = ang.unsqueeze(1)                                        # [B,1,n,hd/2]
    c, s = ang.cos(), ang.sin()
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


class DraftHead(nn.Module):
    def __init__(self, emb, feat_mean, feat_std, d_model=576, n_heads=9, mlp_hidden=1536, kind="tf",
                 share_in=True, window=0, rope_theta=10000.0, true_rows=(0,)):
        """emb [V, d_feat]: the target's tied embedding / output projection (frozen, not saved with the head).
        feat_mean, feat_std [n_stats, d_feat]: standardisation statistics; row 0 is the FINAL state (the space the
        head predicts in), further rows are other layers of the target.  true_rows: which rows the TRUE positions
        carry, in the order they are passed to u_true (default: the final state only)."""
        super().__init__()
        assert kind in ("tf", "mlp")
        self.kind, self.d_model, self.n_heads, self.window = kind, d_model, n_heads, window
        self.d_feat = feat_mean.shape[1]
        self.true_rows = [int(r) for r in true_rows]
        self.n_true = len(self.true_rows)
        self.register_buffer("emb", emb, persistent=False)
        self.register_buffer("mean", feat_mean.clone().float())
        self.register_buffer("std", feat_std.clone().float())
        self.register_buffer("emb_scale", 1.0 / emb.float().pow(2).mean().sqrt())
        d = self.d_feat
        self.in_true = nn.Linear(d * (self.n_true + 1), d_model)
        self.share_in = bool(share_in and self.true_rows == [0])
        if not self.share_in:
            self.in_pred = nn.Linear(2 * d, d_model)
        if kind == "tf":
            assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
            hd = d_model // n_heads
            self.n1 = RMSNorm(d_model)
            self.q = nn.Linear(d_model, d_model, bias=False); self.k = nn.Linear(d_model, d_model, bias=False)
            self.v = nn.Linear(d_model, d_model, bias=False); self.o = nn.Linear(d_model, d_model, bias=False)
            self.register_buffer("inv_freq", 1.0 / (rope_theta ** (torch.arange(0, hd, 2).float() / hd)), persistent=False)
        self.n2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, mlp_hidden); self.fc2 = nn.Linear(mlp_hidden, d_model)
        self.out = nn.Linear(d_model, d)
        # the residual branches start at zero, so a head whose in/out maps are set by ridge_init() starts as the
        # best linear predictor of the next state and learns a correction to it
        nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)
        if kind == "tf":
            nn.init.zeros_(self.o.weight)

    @torch.no_grad()
    def ridge_init(self, B_true, B_pred=None):
        """B_true [(n_true + 1) * d_feat + 1, d_feat]: ridge solution mapping [standardised true states, scaled token
        embedding, 1] to the standardised next final state.  B_pred: the same for predicted positions (input
        [final state, embedding, 1]); needed only when in_pred is a separate map.  d_model < d_feat keeps the top
        d_model singular directions (reduced-rank regression)."""
        dm, d = self.d_model, self.d_feat
        if dm == d:
            Vr = torch.eye(d)
            A = B_true
        else:
            U, S, Vt = torch.linalg.svd(B_true[:-1], full_matrices=False)
            Vr = Vt[:dm].T                                             # [d, dm]
            A = B_true @ Vr
        self.in_true.weight.copy_(A[:-1].T); self.in_true.bias.copy_(A[-1])
        self.out.weight.copy_(Vr); self.out.bias.zero_()
        if not self.share_in:
            A2 = (B_pred if B_pred is not None else B_true) @ Vr
            self.in_pred.weight.copy_(A2[:-1].T); self.in_pred.bias.copy_(A2[-1])

    # ---- pieces -------------------------------------------------------------------------------------------
    def config(self):
        return {"d_model": self.d_model, "n_heads": self.n_heads, "mlp_hidden": self.fc1.out_features, "kind": self.kind,
                "share_in": self.share_in, "window": self.window, "true_rows": self.true_rows, "d_feat": self.d_feat}

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def mult_adds_per_drafted_token(self, vocab=None):
        """multiply-adds of one free-running draft step (body; the output projection is reported separately)."""
        d, dm, mh = self.d_feat, self.d_model, self.fc1.out_features
        body = 2 * d * dm + 2 * dm * mh + dm * d                      # in_pred, MLP, out
        if self.kind == "tf":
            body += 4 * dm * dm                                         # q, k, v, o (attention itself is O(context * d_model))
        v = self.emb.shape[0] if vocab is None else vocab
        return {"body": body, "output_projection": d * v, "output_projection_folded": dm * v}

    def std_true(self, feats):
        """feats [..., n_true, d_feat] raw -> [..., n_true * d_feat] standardised"""
        return ((feats - self.mean[self.true_rows]) / self.std[self.true_rows]).flatten(-2)

    def u_true(self, feats, tok):
        return self.in_true(torch.cat([self.std_true(feats), self.emb[tok].float() * self.emb_scale], -1))

    def u_pred(self, g, tok):
        lin = self.in_true if self.share_in else self.in_pred
        return lin(torch.cat([g, self.emb[tok].float() * self.emb_scale], -1))

    def raw(self, g):
        """standardised predicted feature -> the target's feature space"""
        return g * self.std[0] + self.mean[0]

    def logits(self, g, vocab_idx=None):
        W = self.emb if vocab_idx is None else self.emb[vocab_idx]
        return self.raw(g) @ W.float().T

    def _split(self, x):
        B, n, _ = x.shape
        return x.view(B, n, self.n_heads, -1).transpose(1, 2)

    def keys_values(self, u, pos):
        """u [B,n,d_model], pos [B,n] or [n] -> rotary keys and values [B,H,n,hd]"""
        if self.kind != "tf":
            return None, None
        x = self.n1(u)
        return rope(self._split(self.k(x)), pos, self.inv_freq), self._split(self.v(x))

    def block(self, u, pos, K, V, mask, Kx=None, Vx=None, xmask=None):
        """u [B,n,d_model]: queries at positions pos; K, V [B,H,S,hd]: shared context with mask [B,n,S] (True =
        visible); Kx, Vx [B,H,n,E,hd]: per-query extra context (the query's own rollout history, itself included),
        xmask [E] bool or None.  Returns the standardised predicted feature [B,n,d_feat]."""
        if self.kind == "tf":
            B, n, dm = u.shape
            q = rope(self._split(self.q(self.n1(u))), pos, self.inv_freq)
            sc = 1.0 / math.sqrt(q.shape[-1])
            s = (q @ K.transpose(-1, -2)) * sc
            s = s.masked_fill(~mask[:, None], float("-inf"))
            S = s.shape[-1]
            if Kx is not None:
                sx = (q.unsqueeze(-2) * Kx).sum(-1) * sc
                if xmask is not None:
                    sx = sx.masked_fill(~xmask, float("-inf"))
                s = torch.cat([s, sx], -1)
            w = F.softmax(s, -1)
            a = w[..., :S] @ V
            if Kx is not None:
                a = a + (w[..., S:].unsqueeze(-1) * Vx).sum(-2)
            h = u + self.o(a.transpose(1, 2).reshape(B, n, dm))
        else:
            h = u
        h = h + self.fc2(F.silu(self.fc1(self.n2(h))))
        return self.out(h)

    def _ctx_mask(self, qpos, limit, S):
        """qpos, limit [B,n]: context position p is visible iff p <= limit and (no window or p > qpos - window)"""
        p = torch.arange(S, device=qpos.device)
        m = p[None, None, :] <= limit[:, :, None]
        if self.window:
            m = m & (p[None, None, :] > (qpos[:, :, None] - self.window))
        return m

    # ---- batched teacher-forced rollout (training, offline replay) ----------------------------------------
    def tf_rollout(self, feats, tok_next, bases, depth, detach=True, dense=True, free=False, allow=None):
        """feats [B,S,n_true,d_feat] raw true states; tok_next [B,S] the token that follows each position;
        bases [B,nq] positions the rollouts start from; depth >= 1.
        Returns (g1, G): g1 [B,S,d_feat] depth-1 predictions for every position (None if dense=False),
        G [B,nq,depth,d_feat] with G[:, :, j-1] = prediction of the state at position base + j, made from true states
        up to `base`, the true tokens, and the head's own predictions for positions base+1 .. base+j-1.
        free=True: instead of the true tokens the head is fed its OWN argmax tokens (a real draft chain); then
        (g1, G, tokens [B,nq,depth], top-1 probability [B,nq,depth]) is returned; allow [B,V] bool optionally
        restricts the free-running choices to a token shortlist per sequence."""
        B, S = tok_next.shape
        pos = torch.arange(S, device=tok_next.device)
        U1 = self.u_true(feats, tok_next)
        K1, V1 = self.keys_values(U1, pos)
        g1 = None
        if dense:
            pp = pos[None].expand(B, S)
            g1 = self.block(U1, pos, K1, V1, self._ctx_mask(pp, pp, S))
            g = torch.gather(g1, 1, bases[:, :, None].expand(-1, -1, g1.shape[-1]))
        else:
            ub = torch.gather(U1, 1, bases[:, :, None].expand(-1, -1, U1.shape[-1]))
            g = self.block(ub, bases, K1, V1, self._ctx_mask(bases, bases, S))
        outs, Kx, Vx = [g], [], []
        ftok, fp = [], []

        def pick(gg):
            lg = self.logits(gg)
            if allow is not None:
                lg = lg.masked_fill(~allow[:, None, :], float("-inf"))
            pr = F.softmax(lg, -1).max(-1)
            ftok.append(pr.indices); fp.append(pr.values)
            return pr.indices

        for j in range(2, depth + 1):
            qpos = bases + (j - 1)
            tok = pick(g) if free else torch.gather(tok_next, 1, qpos.clamp(max=S - 1))
            u = self.u_pred(g.detach() if detach else g, tok)
            k, v = self.keys_values(u, qpos)
            xm = None
            if self.kind == "tf":
                Kx.append(k); Vx.append(v)
                if self.window:                                     # extra entry m (0-based) sits j-2-m positions back
                    xm = torch.tensor([(j - 2 - m) < self.window for m in range(j - 1)], device=u.device)
            g = self.block(u, qpos, K1, V1, self._ctx_mask(qpos, bases, S),
                           torch.stack(Kx, -2) if Kx else None, torch.stack(Vx, -2) if Vx else None, xm)
            outs.append(g)
        if free:
            pick(g)
            return g1, torch.stack(outs, 2), torch.stack(ftok, 2), torch.stack(fp, 2)
        return g1, torch.stack(outs, 2)


class HeadRunner:
    """Single-stream incremental use of a DraftHead (real loop, timings).  All tensors float32, no grad.

    add_true(feats [n, n_true, d_feat], next_tokens [n]) appends true target states (consecutive positions) with
    the tokens that follow them; draft(k) rolls the head forward from the last true state and returns k tokens.
    """

    def __init__(self, head, vocab_idx=None):
        self.h = head.eval()
        W = head.emb.float()
        self.Wd_full = (W * head.std[0]).contiguous()      # logits = g @ Wd.T + b
        self.bd_full = W @ head.mean[0]
        self.set_shortlist(vocab_idx)
        self.reset()

    def set_shortlist(self, vocab_idx=None):
        """restrict the head's own choices to a token shortlist (LongTensor of ids; None = the full vocabulary).
        Index candidates passed through `prior` are always scored exactly, shortlisted or not."""
        self.vocab_idx = vocab_idx
        if vocab_idx is None:
            self.Wd, self.bd = self.Wd_full, self.bd_full
        else:
            self.Wd, self.bd = self.Wd_full[vocab_idx].contiguous(), self.bd_full[vocab_idx]

    def reset(self):
        self.K = self.V = None
        self.n = 0
        self.u_last = None

    @torch.no_grad()
    def add_true(self, feats, next_tokens):
        h = self.h
        u = h.u_true(feats[None], next_tokens[None])                      # [1,n,dm]
        pos = torch.arange(self.n, self.n + u.shape[1])
        if h.kind == "tf":
            k, v = h.keys_values(u, pos)
            self.K = k if self.K is None else torch.cat([self.K, k], 2)
            self.V = v if self.V is None else torch.cat([self.V, v], 2)
        self.n += u.shape[1]
        self.u_last = u[:, -1:]

    def _scores(self, g, cands=None):
        """(scores, token ids): the head's logits over its (short)list; index candidates get their logit bias, and
        candidates outside the shortlist are appended with their exact logit + bias."""
        gv = g.view(-1)
        lg = gv @ self.Wd.T + self.bd
        ids = self.vocab_idx
        if cands:
            agg = {}
            for t, b in cands:
                agg[t] = agg.get(t, 0.0) + b
            if ids is None:
                for t, b in agg.items():
                    lg[t] += b
            else:
                ct = torch.tensor(list(agg))
                ex = self.Wd_full[ct] @ gv + self.bd_full[ct] + torch.tensor(list(agg.values()))
                # a candidate that is also in the shortlist appears twice; its boosted copy scores at least as high
                lg = torch.cat([lg, ex]); ids = torch.cat([ids, ct])
        return lg, ids

    def _token(self, g, cands=None):
        lg, ids = self._scores(g, cands)
        j = int(lg.argmax())
        return j if ids is None else int(ids[j])

    @torch.no_grad()
    def draft(self, k, prior=None):
        """k drafted tokens (list of int).  prior: optional callable (step j >= 1, tokens drafted so far) ->
        list of (token, logit bias); used to fuse index candidates into the head's choice (the head keeps rolling
        on whatever token is chosen)."""
        h = self.h
        S = self.n
        last = torch.full((1, 1), S - 1, dtype=torch.long)
        mask = h._ctx_mask(last, last, S) if h.kind == "tf" else None
        g = h.block(self.u_last, last, self.K, self.V, mask)
        out, Kx, Vx = [], [], []
        for j in range(1, k + 1):
            t = self._token(g, prior(j, out) if prior is not None else None)
            out.append(t)
            if j == k:
                break
            qpos = torch.full((1, 1), S - 1 + j, dtype=torch.long)
            u = h.u_pred(g, torch.tensor([[t]]))
            xm = None
            if h.kind == "tf":
                kk, vv = h.keys_values(u, qpos)
                Kx.append(kk); Vx.append(vv)
                if h.window:
                    xm = torch.tensor([(j - 1 - m) < h.window for m in range(j)])
                mask = h._ctx_mask(qpos, last, S)
            g = h.block(u, qpos, self.K, self.V, mask, torch.stack(Kx, -2) if Kx else None,
                        torch.stack(Vx, -2) if Vx else None, xm)
        return out


    @torch.no_grad()
    def draft_tree(self, shape, prior=None, max_depth=None):
        """Static draft tree.  shape: prefix-closed collection of rank tuples; node (r1, .., rd) is the token of rank rd
        (0 = best) of the head at the node reached by (r1, .., r(d-1)).  prior(path tokens) -> [(token, logit bias)]
        fuses index candidates into the ranking.  Returns (tokens, parents): parents[i] is the index of node i's
        parent (-1 = child of the last true position); parents precede children.  The head is evaluated once per
        node that has children, not once per node."""
        h = self.h
        S = self.n
        nodes = sorted((tuple(p) for p in shape), key=lambda p: (len(p), p))
        if max_depth is not None:
            nodes = [p for p in nodes if len(p) <= max_depth]
        index = {p: i for i, p in enumerate(nodes)}
        kids = {}
        for p in nodes:
            kids.setdefault(p[:-1], []).append(p[-1])
        tokens = [0] * len(nodes)
        parents = [index[p[:-1]] if len(p) > 1 else -1 for p in nodes]
        last = torch.full((1, 1), S - 1, dtype=torch.long)
        mask = h._ctx_mask(last, last, S) if h.kind == "tf" else None
        state = {(): (h.block(self.u_last, last, self.K, self.V, mask), [], [], [])}
        self.tree_head_evals = 0
        for p in [()] + nodes:
            if p not in kids:
                continue
            if p:
                gp, Kx, Vx, path = state[p[:-1]]
                t = tokens[index[p]]
                j = len(p)
                qpos = torch.full((1, 1), S - 1 + j, dtype=torch.long)
                u = h.u_pred(gp, torch.tensor([[t]]))
                xm = None
                if h.kind == "tf":
                    kk, vv = h.keys_values(u, qpos)
                    Kx, Vx = Kx + [kk], Vx + [vv]
                    if h.window:
                        xm = torch.tensor([(j - 1 - m) < h.window for m in range(j)])
                    mask = h._ctx_mask(qpos, last, S)
                g = h.block(u, qpos, self.K, self.V, mask, torch.stack(Kx, -2) if Kx else None,
                            torch.stack(Vx, -2) if Vx else None, xm)
                state[p] = (g, Kx, Vx, path + [t])
            g, _, _, path = state[p]
            self.tree_head_evals += 1
            lg, ids = self._scores(g, prior(path) if prior is not None else None)
            need = max(kids[p]) + 1
            if ids is not None and len(ids) > len(self.vocab_idx):
                # boosted candidates were appended: drop the unboosted copy of a candidate that is in the shortlist
                extra = ids[len(self.vocab_idx):]
                dup = torch.isin(ids[:len(self.vocab_idx)], extra)
                lg = lg.clone(); lg[:len(self.vocab_idx)][dup] = float("-inf")
            top = lg.topk(min(need, len(lg))).indices
            for r in kids[p]:
                j = int(top[min(r, len(top) - 1)])
                tokens[index[p + (r,)]] = j if ids is None else int(ids[j])
        return tokens, parents


def build_head(emb, feat_mean, feat_std, cfg):
    return DraftHead(emb, feat_mean, feat_std, d_model=cfg["d_model"], n_heads=cfg["n_heads"], mlp_hidden=cfg["mlp_hidden"],
                     kind=cfg["kind"], share_in=cfg.get("share_in", True), window=cfg.get("window", 0),
                     true_rows=cfg.get("true_rows", (0,)))


def save_head(head, path, extra=None):
    sd = {k: v for k, v in head.state_dict().items()}
    torch.save({"config": head.config(), "state": sd, "extra": extra or {}}, path)


def load_head(path, emb):
    ck = torch.load(path, map_location="cpu")
    st = ck["state"]
    head = build_head(emb, st["mean"], st["std"], ck["config"])
    head.load_state_dict(st, strict=False)
    return head.eval(), ck
