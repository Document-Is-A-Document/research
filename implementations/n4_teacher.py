"""Teacher-forced scoring of a published TinyStories GPT-Neo model in the STUDENT's token stream (task n4).

Why a separate forward pass instead of the HF module: (1) the output product is restricted to the compact
vocabulary of experiments/06h (the tokens that occur in the train file; the teacher's distribution is renormalised
over them and the dropped mass is measured), (2) the key/value tensors of every layer are kept, so that one extra
token ("\\n") can be evaluated cheaply after any prefix: the "end-of-story probe" below. The forward pass is checked
against the HF module in tests/test_n4_teacher.py (random small GPT-Neo, sequences longer than the local window).

Layouts (worker w7 measured that the published models expect the raw file layout):
    teacher input per story :  EOT NL s_1 ... s_n NL            (EOT = <|endoftext|> = 50256, NL = "\\n" = 198)
    student stream (06h)    :  s_1 ... s_n SEP s'_1 ...          (compact ids, SEP = 0; no NL around the separator)
The student token SEP stands for the raw sequence "NL EOT NL", the student token NL for a newline that is NOT followed
by EOT (TinyStories has 4.4 such newlines per story). Mapping of the teacher's next-token distribution p to student
tokens, for the student position "after s_i", with r = P_teacher(EOT | s_1..s_i NL) (the story ends after a newline):
  s_i is not a newline:   p'(w) = p(w) for w other than SEP, NL;   p'(SEP) = p(EOT) + r p(NL);   p'(NL) = (1 - r) p(NL)
  s_i is a newline:       the student saw NL, so the story did not end at it: the teacher's direct p(EOT) is conditioned
                          away:   p'(w) = p(w) / (1 - p(EOT));   p'(SEP) = r p(NL) / (1 - p(EOT));   p'(NL) = (1 - r) p(NL) / (1 - p(EOT))
r is exact where the teacher-forced input itself continues with NL (story end, or a newline inside the story: read
from the next position), exact by a probe (one extra token evaluated on the cached keys/values) where p(NL) > probe_min,
and taken as 1 elsewhere (at most probe_min of mass is then mis-assigned between SEP and NL).
The student position "after SEP" (first token of the next story) gets P_teacher(. | EOT NL), one fixed distribution.
"""
import numpy as np
import torch
import torch.nn.functional as F

EOT, NL = 50256, 198


class NeoTeacher:
    def __init__(self, hf_model, cmap):
        """hf_model: transformers GPTNeoForCausalLM; cmap: compact id -> GPT-2 id (cmap[0] = EOT, cmap[1] = -1 = UNK)."""
        cfg = hf_model.config
        sd = {k: v.detach().float() for k, v in hf_model.state_dict().items()}
        self.d, self.L, self.H = cfg.hidden_size, cfg.num_layers, cfg.num_heads
        self.dh = self.d // self.H
        self.window, self.eps = int(cfg.window_size), float(cfg.layer_norm_epsilon)
        self.types = list(cfg.attention_layers)
        assert len(self.types) == self.L and cfg.activation_function == "gelu_new"
        self.wte, self.wpe = sd["transformer.wte.weight"], sd["transformer.wpe.weight"]
        g = lambda l, n: sd[f"transformer.h.{l}.{n}"]
        self.layers = []
        for l in range(self.L):
            self.layers.append(dict(
                n1w=g(l, "ln_1.weight"), n1b=g(l, "ln_1.bias"),
                q=g(l, "attn.attention.q_proj.weight"), k=g(l, "attn.attention.k_proj.weight"),
                v=g(l, "attn.attention.v_proj.weight"),
                ow=g(l, "attn.attention.out_proj.weight"), ob=g(l, "attn.attention.out_proj.bias"),
                n2w=g(l, "ln_2.weight"), n2b=g(l, "ln_2.bias"),
                f1w=g(l, "mlp.c_fc.weight"), f1b=g(l, "mlp.c_fc.bias"),
                f2w=g(l, "mlp.c_proj.weight"), f2b=g(l, "mlp.c_proj.bias")))
        self.nfw, self.nfb = sd["transformer.ln_f.weight"], sd["transformer.ln_f.bias"]
        cmap = np.asarray(cmap, dtype=np.int64)
        assert cmap[0] == EOT and cmap[1] == -1
        self.Vc = len(cmap)
        rows = torch.from_numpy(np.where(cmap < 0, 0, cmap))
        self.Wc = self.wte[rows].contiguous()                       # [Vc, d]; row 1 (UNK) is masked in compact_logits
        self.c_nl = int(np.flatnonzero(cmap == NL)[0])              # compact id of "\n"
        inv = np.full(self.wte.shape[0], 1, dtype=np.int64)
        inv[cmap[2:]] = np.arange(2, len(cmap)); inv[EOT] = 0
        self.inv = inv                                              # GPT-2 id -> compact id (unseen -> 1)
        self._first = None

    # ---- the network ---------------------------------------------------------------------------------------
    def _ln(self, x, w, b):
        return F.layer_norm(x, (self.d,), w, b, self.eps)

    def _mlp(self, h, p):
        x = self._ln(h, p["n2w"], p["n2b"])
        return h + F.gelu(x @ p["f1w"].t() + p["f1b"], approximate="tanh") @ p["f2w"].t() + p["f2b"]

    @torch.no_grad()
    def forward(self, ids, keep_cache=False):
        """ids [B,T] (GPT-2 ids) -> final hidden states [B,T,d] (after ln_f) and, if asked, per-layer (K, V) [B,H,T,dh]."""
        B, T = ids.shape
        h = self.wte[ids] + self.wpe[:T]
        caches = []
        local = None
        if T > self.window:
            ar = torch.arange(T)
            diff = ar[:, None] - ar[None, :]
            local = (diff >= 0) & (diff < self.window)
        for l, p in enumerate(self.layers):
            x = self._ln(h, p["n1w"], p["n1b"])
            sp = lambda W: (x @ W.t()).view(B, T, self.H, self.dh).transpose(1, 2)
            q, k, v = sp(p["q"]), sp(p["k"]), sp(p["v"])
            if self.types[l] == "local" and local is not None:
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=local, scale=1.0)
            else:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0)   # GPT-Neo does not scale
            h = h + a.transpose(1, 2).reshape(B, T, self.d) @ p["ow"].t() + p["ob"]
            h = self._mlp(h, p)
            if keep_cache:
                caches.append((k, v))
        return self._ln(h, self.nfw, self.nfb), caches

    @torch.no_grad()
    def probe(self, caches, rows, pos, tok=NL):
        """Final hidden state [P,d] of one extra token `tok` placed at index pos[i]+1 of batch row rows[i], attending to
        the cached positions <= pos[i] (the teacher-forced tokens after pos[i] are not seen). Probes of the same
        batch row share that row's cached keys/values (no copies): rows are processed in groups."""
        P = len(rows)
        order = torch.argsort(rows, stable=True)
        rows, pos = rows[order], pos[order]
        cut = torch.nonzero(rows[1:] != rows[:-1]).flatten() + 1
        segs = list(zip([0] + cut.tolist(), cut.tolist() + [P]))
        x = self.wte[tok] + self.wpe[pos + 1]
        for l, p in enumerate(self.layers):
            y = self._ln(x, p["n1w"], p["n1b"])
            sp = lambda W: (y @ W.t()).view(P, self.H, self.dh)
            q, kn, vn = sp(p["q"]), sp(p["k"]), sp(p["v"])
            self_s = (q * kn).sum(-1, keepdim=True)
            a = torch.empty(P, self.H, self.dh)
            for s0, s1 in segs:
                b = int(rows[s0]); ps = pos[s0:s1]
                tm = int(ps.max()) + 1
                K, V = caches[l][0][b, :, :tm], caches[l][1][b, :, :tm]          # [H,tm,dh] views
                sc = torch.einsum("phd,htd->pht", q[s0:s1], K)
                ar = torch.arange(tm)
                ok = ar[None, :] <= ps[:, None]
                if self.types[l] == "local":
                    ok = ok & (ar[None, :] > ps[:, None] + 1 - self.window)
                sc = sc.masked_fill(~ok[:, None, :], float("-inf"))
                w = torch.softmax(torch.cat([sc, self_s[s0:s1]], -1), -1)
                a[s0:s1] = torch.einsum("pht,htd->phd", w[..., :tm], V) + w[..., tm:] * vn[s0:s1]
            x = x + a.reshape(P, self.d) @ p["ow"].t() + p["ob"]
            x = self._mlp(x, p)
        out = torch.empty_like(x)
        out[order] = self._ln(x, self.nfw, self.nfb)
        return out

    def compact_logits(self, h):
        z = h @ self.Wc.t()
        z[:, 1] = float("-inf")
        return z

    def compact_probs(self, h):
        """[N,d] -> probabilities over the compact vocabulary (renormalised over it; UNK gets 0)."""
        return torch.softmax(self.compact_logits(h), -1)

    def dropped_mass(self, h):
        """teacher probability on GPT-2 tokens outside the compact vocabulary, per row (diagnostic)."""
        zf = torch.logsumexp(h @ self.wte.t(), -1)
        zc = torch.logsumexp(self.compact_logits(h), -1)
        return 1.0 - torch.exp(zc - zf)

    @torch.no_grad()
    def first_token_dist(self, ws_gpt_ids=None, max_depth=5, min_path=1e-6):
        """The student's distribution after SEP (the same for every story), over compact ids.
        ws_gpt_ids=None: P_teacher(. | EOT NL).
        ws_gpt_ids = GPT-2 ids of whitespace-only tokens: the student stream holds STRIPPED stories, so its first
        token is the first non-whitespace token of the raw text. The teacher puts a quarter of its mass after
        "EOT NL" on further whitespace ("\n" 0.21, " " 0.06) and gives e.g. names almost no direct probability, so
        the distribution is marginalised over leading whitespace tokens:
            D(w) = sum over whitespace paths u_1..u_j of P(u_1..u_j | EOT NL) * P(w | EOT NL u_1..u_j),  w not whitespace
        (paths expanded while their probability exceeds min_path, to max_depth; the unexpanded rest is renormalised away)."""
        key = None if ws_gpt_ids is None else tuple(sorted(int(x) for x in ws_gpt_ids))
        if self._first is None or self._first[0] != key:
            if key is None:
                h, _ = self.forward(torch.tensor([[EOT, NL]]))
                d = self.compact_probs(h[0, 1:2])[0]
            else:
                wc = torch.tensor([int(self.inv[g]) for g in key if self.inv[g] > 1])     # compact ids of the whitespace tokens
                gp = {int(self.inv[g]): g for g in key if self.inv[g] > 1}
                d = torch.zeros(self.Vc, dtype=torch.float64)
                frontier = [([EOT, NL], 1.0)]
                for _ in range(max_depth):
                    nxt = []
                    for ctx, w in frontier:
                        h, _ = self.forward(torch.tensor([ctx]))
                        p = self.compact_probs(h[0, -1:])[0].double()
                        for c in wc.tolist():
                            if float(p[c]) * w > min_path:
                                nxt.append((ctx + [gp[c]], w * float(p[c])))
                        p[wc] = 0.0
                        d += w * p
                    frontier = nxt
                d = (d / d.sum()).float()
            self._first = (key, d)
        return self._first[1]

    # ---- stories -> student-token distributions ---------------------------------------------------------------
    def _out_chunk(self, h, nxt, K2):
        """[n,d] hidden -> raw (unmapped) quantities of the compact softmax, computed in a cache-sized block:
        top-K2 probabilities and ids, p(EOT), p(NL), p(nxt)."""
        z = h @ self.Wc.t()
        z[:, 1] = float("-inf")
        z.sub_(z.amax(-1, keepdim=True)).exp_()
        s = z.sum(-1, keepdim=True)
        v, i = torch.topk(z, K2, dim=-1)
        return v / s, i, z[:, 0] / s[:, 0], z[:, self.c_nl] / s[:, 0], z.gather(1, nxt[:, None])[:, 0] / s[:, 0]

    @torch.no_grad()
    def score_stories(self, stories, K=32, probe_min=0.01, prefix=True, return_full=False, out_chunk=256):
        """stories: list of 1-D arrays of GPT-2 ids (each a stripped story, n >= 1 tokens).
        Returns a list (one entry per story) of dicts with, for the n student positions "after s_1" .. "after s_n":
            ids [n,K] uint16, p [n,K] float32   the K most probable student tokens and their probabilities
            p_true [n] float32                  probability of the token that actually follows in the student stream
                                                (s_{i+1}; SEP after s_n)
        and a stats dict (probes made, mass of p(NL) left unprobed, ...).
        prefix=False feeds the story without "EOT NL" (the convention of 06b; used only for the cross-check).
        return_full=True adds the whole mapped distribution [n,Vc] per story (tests; slow)."""
        B = len(stories)
        lens = [len(s) for s in stories]
        off = 2 if prefix else 0
        T = max(lens) + off + 1
        ids = torch.full((B, T), EOT, dtype=torch.long)
        for b, s in enumerate(stories):
            if prefix:
                ids[b, 1] = NL
            ids[b, off:off + lens[b]] = torch.from_numpy(np.asarray(s, dtype=np.int64))
            ids[b, off + lens[b]] = NL
        h, caches = self.forward(ids, keep_cache=True)
        # rows of the flat output: for story b, input indices off .. off+n-1 (after s_1..s_n), then off+n (after the final NL)
        rb = torch.cat([torch.full((n + 1,), b, dtype=torch.long) for b, n in enumerate(lens)])
        rj = torch.cat([torch.arange(off, off + n + 1) for n in lens])
        N = len(rb)
        is_aux = torch.zeros(N, dtype=torch.bool)                             # the "after the final NL" rows
        ends = torch.cumsum(torch.tensor([n + 1 for n in lens]), 0) - 1
        is_aux[ends] = True
        nxt_gpt = ids[rb, torch.clamp(rj + 1, max=T - 1)]
        nxt_is_nl = (nxt_gpt == NL) & ~is_aux                                 # the teacher-forced input continues with NL
        nxt = torch.from_numpy(self.inv)[nxt_gpt]                             # next student token (compact id)
        last = torch.zeros(N, dtype=torch.bool); last[ends - 1] = True        # "after s_n": the student token is SEP
        nxt[last] = 0
        hN = h[rb, rj]
        K2 = K + 2
        tv = torch.empty(N, K2 + 2); ti = torch.empty(N, K2 + 2, dtype=torch.long)
        pe = torch.empty(N); pnl = torch.empty(N); pnx = torch.empty(N)
        for c in range(0, N, out_chunk):
            e = min(N, c + out_chunk)
            tv[c:e, :K2], ti[c:e, :K2], pe[c:e], pnl[c:e], pnx[c:e] = self._out_chunk(hN[c:e], nxt[c:e], K2)
        r = torch.ones(N)
        w = torch.nonzero(nxt_is_nl).flatten()
        r[w] = pe[w + 1]                                                      # exact, free: P(EOT | prefix NL)
        need = torch.nonzero(~nxt_is_nl & ~is_aux & (pnl > probe_min)).flatten()
        if len(need):
            hp = self.probe(caches, rb[need], rj[need])
            zz = hp @ self.Wc.t()
            zz[:, 1] = float("-inf")
            r[need] = torch.softmax(zz, -1)[:, 0]
        # rows whose own input token is a newline INSIDE the story: the student stream shows NL there only because the
        # story did not end (otherwise it would show SEP), so the teacher's direct P(EOT) is conditioned away
        in_nl = (ids[rb, rj] == NL) & ~is_aux
        new_sep = torch.where(in_nl, r * pnl, pe + r * pnl)
        new_nl = (1.0 - r) * pnl
        scale = torch.where(in_nl, 1.0 / (1.0 - pe), torch.ones(N))
        stats = {"positions": int((~is_aux).sum()), "probes": int(len(need)), "free_exact": int(len(w)),
                 "sum_pnl_unprobed": float(pnl[~nxt_is_nl & ~is_aux & (pnl <= probe_min)].sum()),
                 "sum_pnl": float(pnl[~is_aux].sum()), "sum_r_pnl": float((r * pnl)[~is_aux].sum()),
                 "after_inner_newline": int(in_nl.sum())}
        # exact top-K of the mapped distribution from the raw top-(K+2): the two special tokens are replaced by their
        # mapped values (appended as two extra columns when they were not in the raw list)
        is_sep, is_nl_ = ti[:, :K2] == 0, ti[:, :K2] == self.c_nl
        tv[:, :K2] = torch.where(is_sep, new_sep[:, None], torch.where(is_nl_, new_nl[:, None], tv[:, :K2]))
        tv[:, K2] = torch.where(is_sep.any(-1), torch.full((N,), -1.0), new_sep); ti[:, K2] = 0
        tv[:, K2 + 1] = torch.where(is_nl_.any(-1), torch.full((N,), -1.0), new_nl); ti[:, K2 + 1] = self.c_nl
        fv, fo = torch.topk(tv, K, dim=-1)
        fi = ti.gather(1, fo)
        fv = fv * scale[:, None]
        p_true = torch.where(nxt == 0, new_sep, torch.where(nxt == self.c_nl, new_nl, pnx)) * scale
        full = None
        if return_full:
            full = self.compact_probs(hN)
            full[:, 0] = new_sep; full[:, self.c_nl] = new_nl
            full = full * scale[:, None]
        keep = ~is_aux
        fi_np, fv_np, pt_np = fi[keep].numpy().astype(np.uint16), fv[keep].numpy(), p_true[keep].numpy()
        if full is not None:
            full = full[keep]
        out, a = [], 0
        for n in lens:
            d = {"ids": fi_np[a:a + n], "p": fv_np[a:a + n], "p_true": pt_np[a:a + n]}
            if full is not None:
                d["full"] = full[a:a + n].clone()
            out.append(d); a += n
        return out, stats


def load_teacher(name, root):
    """name: 1M | 3M | 8M | 28M | 33M -> NeoTeacher with the compact map of experiments/06h."""
    import os
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{name}", cache_dir=os.path.join(root, "models", "hf")).eval()
    cmap = np.load(os.path.join(root, "data", "tok", "ts_gpt2c_map.npy"))
    return NeoTeacher(hf, cmap), hf
