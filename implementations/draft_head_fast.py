"""numpy / BLAS path of a trained DraftHead for single-stream drafting (worker p10).

The head is folded so that one drafted token costs, for the "tf" kind,
    u  = AO @ h_prev + TE[token] + b_u         (AO = in_pred[:, :d] @ out : d_model x d_model; TE = token-embedding table
                                            already pushed through in_pred, one row lookup)
    q,k,v = QKV @ n1(u)                    (3 d_model x d_model, one matvec), rotary on q and k
    h  = u + O @ attention(q; context keys/values, own drafted keys/values)
    h  = h + F2 @ silu(F1 @ n2(h) + b1) + b2
    token = argmax(WO @ h + b_w)           (WO = (W * std) @ out : vocabulary x d_model; the predicted state
                                            out @ h + b_o is never formed; z below is this h)
i.e. 5 d_model^2 + 2 d_model * mlp_hidden multiply-adds for the body and vocabulary * d_model for the output.
The "mlp" kind skips the q,k,v / attention lines.  It must draft exactly the tokens of HeadRunner
(tests/test_draft_head.py).
"""
import numpy as np


def _rms(x, g, eps=np.float32(1e-5)):
    return x * (g / np.sqrt(np.mean(x * x) + eps))


class FastHead:
    def __init__(self, head, vocab_idx=None):
        f = lambda t: np.ascontiguousarray(t.detach().float().numpy())
        self.kind, self.dm, self.H = head.kind, head.d_model, head.n_heads
        d = head.d_feat
        self.d = d
        lin_p = head.in_true if head.share_in else head.in_pred
        Ap, bp = f(lin_p.weight), f(lin_p.bias)
        O, bo = f(head.out.weight), f(head.out.bias)
        emb = f(head.emb); es = float(head.emb_scale)
        self.AO = np.ascontiguousarray(Ap[:, :d] @ O)
        self.b_u = Ap[:, :d] @ bo + bp
        self.TE_pred = np.ascontiguousarray((emb * es) @ Ap[:, d:].T)           # [V, dm]
        At, bt = f(head.in_true.weight), f(head.in_true.bias)
        nt = head.n_true
        self.At_feat, self.bt = np.ascontiguousarray(At[:, :nt * d]), bt
        self.TE_true = self.TE_pred if head.share_in else np.ascontiguousarray((emb * es) @ At[:, nt * d:].T)
        self.mean_t = f(head.mean[head.true_rows]).reshape(-1); self.std_t = f(head.std[head.true_rows]).reshape(-1)
        if self.kind == "tf":
            self.QKV = np.ascontiguousarray(np.concatenate([f(head.q.weight), f(head.k.weight), f(head.v.weight)], 0))
            self.Oa = f(head.o.weight)
            self.g1 = f(head.n1.g)
            self.inv_freq = f(head.inv_freq)
            self.hd = self.dm // self.H
            self.att_scale = np.float32(1.0 / np.sqrt(self.hd))
        self.window = head.window
        self.g2 = f(head.n2.g)
        self.F1, self.b1, self.F2, self.b2 = f(head.fc1.weight), f(head.fc1.bias), f(head.fc2.weight), f(head.fc2.bias)
        Wd = emb * f(head.std[0])
        self.WO_full = np.ascontiguousarray(Wd @ O)                             # [V, dm]
        self.b_w_full = Wd @ bo + emb @ f(head.mean[0])
        self.set_shortlist(vocab_idx)
        self.reset()

    def set_shortlist(self, vocab_idx=None):
        """restrict the head's own choices to a token shortlist (ids; None = full vocabulary); index candidates given
        through `prior` are always scored exactly."""
        if vocab_idx is None:
            self.vocab_idx, self.WO, self.b_w = None, self.WO_full, self.b_w_full
        else:
            self.vocab_idx = np.asarray(vocab_idx)
            self.WO = np.ascontiguousarray(self.WO_full[self.vocab_idx]); self.b_w = self.b_w_full[self.vocab_idx]

    def reset(self):
        self.n = 0
        self.Kc = np.zeros((0, self.dm), np.float32); self.Vc = np.zeros((0, self.dm), np.float32)
        self.u_last = None

    def _rope(self, x, pos):
        """x [..., H*hd] (heads concatenated), rotate each head's (first half, second half) by pos * inv_freq"""
        h = self.hd // 2
        xs = x.reshape(-1, self.H, self.hd)
        ang = np.asarray(pos, np.float32).reshape(-1, 1, 1) * self.inv_freq
        c, s = np.cos(ang), np.sin(ang)
        x1, x2 = xs[..., :h], xs[..., h:]
        return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], -1).reshape(x.shape)

    def add_true(self, feats, next_tokens):
        """feats [n, n_true, d] raw states, next_tokens [n] (numpy arrays or torch tensors)"""
        if hasattr(feats, "numpy"):
            feats = feats.numpy()
        if hasattr(next_tokens, "numpy"):
            next_tokens = next_tokens.numpy()
        n = len(next_tokens)
        x = (feats.reshape(n, -1).astype(np.float32) - self.mean_t) / self.std_t
        U = x @ self.At_feat.T + self.TE_true[np.asarray(next_tokens)] + self.bt
        if self.kind == "tf":
            X = U * (self.g1 / np.sqrt((U * U).mean(-1, keepdims=True) + np.float32(1e-5)))
            KV = X @ self.QKV[self.dm:].T
            self.Kc = np.concatenate([self.Kc, self._rope(KV[:, :self.dm], np.arange(self.n, self.n + n))], 0)
            self.Vc = np.concatenate([self.Vc, KV[:, self.dm:]], 0)
        self.n += n
        self.u_last = U[-1]

    set_context = add_true

    def _block(self, u, qpos, Kx, Vx):
        """returns z = h (block output before `out`) for a query u at position qpos; Kx, Vx: lists of the draft's own keys / values so far
        (for a predicted query, its own key / value is appended by the caller before the call)."""
        if self.kind == "tf":
            x = _rms(u, self.g1)
            S = self.n
            lo = 0
            if qpos is None:                                   # depth 1: the query is the last true position
                q = self._rope(self.QKV[:self.dm] @ x, [S - 1])
                qp = S - 1
            else:
                qkv = self.QKV @ x
                q = self._rope(qkv[:self.dm], [qpos])
                Kx.append(self._rope(qkv[self.dm:2 * self.dm], [qpos])); Vx.append(qkv[2 * self.dm:])
                qp = qpos
            if self.window:
                lo = max(0, qp - self.window + 1)
            Kc, Vc = self.Kc[lo:], self.Vc[lo:]
            if Kx:
                first = max(0, len(Kx) - self.window) if self.window else 0
                Kc = np.concatenate([Kc, np.stack(Kx[first:])], 0); Vc = np.concatenate([Vc, np.stack(Vx[first:])], 0)
            n = Kc.shape[0]
            s = np.einsum("nhd,hd->nh", Kc.reshape(n, self.H, self.hd), q.reshape(self.H, self.hd)) * self.att_scale
            s = s - s.max(0, keepdims=True)
            w = np.exp(s); w /= w.sum(0, keepdims=True)
            a = np.einsum("nh,nhd->hd", w, Vc.reshape(n, self.H, self.hd)).reshape(-1)
            h = u + self.Oa @ a
        else:
            h = u
        y = self.F1 @ _rms(h, self.g2) + self.b1
        h = h + self.F2 @ (y / (np.float32(1.0) + np.exp(-y))) + self.b2
        assert h.dtype == np.float32
        return h

    def _token(self, z, cands=None):
        lg = self.WO @ z + self.b_w
        j = int(np.argmax(lg))
        best, tok = lg[j], (j if self.vocab_idx is None else int(self.vocab_idx[j]))
        if cands:
            agg = {}
            for t, b in cands:
                agg[t] = agg.get(t, 0.0) + b
            for t, b in agg.items():                         # exact logit of the candidate + its bias
                v = np.float32(self.WO_full[t] @ z + self.b_w_full[t]) + np.float32(b)
                if v > best:
                    best, tok = v, int(t)
        return tok

    def draft(self, k, tokens=None, prior=None):
        """k drafted tokens.  tokens: if given, these are fed instead of the head's own choices and the output
        projection is skipped (times the body alone); the given tokens are returned.  prior(step, drafted) ->
        [(token, logit bias)] as in HeadRunner.draft."""
        Kx, Vx, out = [], [], []
        z = self._block(self.u_last, None, Kx, Vx)
        for j in range(1, k + 1):
            t = int(tokens[j - 1]) if tokens is not None else self._token(z, prior(j, out) if prior is not None else None)
            out.append(t)
            if j == k:
                break
            u = self.AO @ z + self.TE_pred[t] + self.b_u
            z = self._block(u, self.n - 1 + j, Kx, Vx)
        return out
