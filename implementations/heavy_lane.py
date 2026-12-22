"""Heavy lane for task n1: a frozen published GPT-Neo model (roneneldan/TinyStories-*) used only for its final
hidden state, i.e. the input of its output projection (ln_f output).

NeoTrunk re-implements the forward pass of transformers' GPTNeoModel on the model's own weights (checked against
the HF module in tests/test_lagged.py and at the start of every extraction run):
  - batched teacher-forced pass over right-padded stories (causal, so padding cannot influence real positions);
  - incremental pass over a block of K new tokens with a key/value cache (one heavy pass per block, the unit of
    work of the lagged design).
GPT-Neo details kept: no 1/sqrt(d_head) scaling of the attention scores; layers alternate "global" (all earlier
tokens) and "local" (the previous `window_size` tokens, itself included); gelu_new = tanh approximation.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F


class NeoTrunk:
    def __init__(self, hf_model):
        cfg = hf_model.config
        t = hf_model.transformer
        self.d, self.H, self.window, self.eps = cfg.hidden_size, cfg.num_heads, cfg.window_size, cfg.layer_norm_epsilon
        self.dh = self.d // self.H
        self.max_pos = cfg.max_position_embeddings
        self.wte, self.wpe = t.wte.weight.detach(), t.wpe.weight.detach()
        self.layers = []
        for blk, kind in zip(t.h, cfg.attention_layers):
            a = blk.attn.attention
            g = lambda p: p.detach()
            self.layers.append(dict(local=(kind == "local"), ln1=(g(blk.ln_1.weight), g(blk.ln_1.bias)),
                                    q=g(a.q_proj.weight) * math.sqrt(self.dh),      # cancels SDPA's 1/sqrt(dh): GPT-Neo has none
                                    k=g(a.k_proj.weight), v=g(a.v_proj.weight), o=(g(a.out_proj.weight), g(a.out_proj.bias)),
                                    ln2=(g(blk.ln_2.weight), g(blk.ln_2.bias)), fc=(g(blk.mlp.c_fc.weight), g(blk.mlp.c_fc.bias)),
                                    pr=(g(blk.mlp.c_proj.weight), g(blk.mlp.c_proj.bias))))
        self.lnf = (t.ln_f.weight.detach(), t.ln_f.bias.detach())
        self.L = len(self.layers)

    def _split(self, x):
        B, T_, _ = x.shape
        return x.view(B, T_, self.H, self.dh).transpose(1, 2)

    def _mlp(self, h, l):
        a = F.layer_norm(h, (self.d,), l["ln2"][0], l["ln2"][1], self.eps)
        return h + F.linear(F.gelu(F.linear(a, *l["fc"]), approximate="tanh"), *l["pr"])

    @torch.no_grad()
    def hidden(self, x, taps=()):
        """x [B, T] GPT-2 ids (right-padded) -> ln_f output [B, T, d]: the state after reading x[:, :t+1].
        taps: block numbers (1-based); with taps the result is (ln_f output, [residual stream after each tapped
        block, not normalised])."""
        B, T_ = x.shape
        tapped = {}
        assert T_ <= self.max_pos
        h = self.wte[x] + self.wpe[:T_]
        band = None
        if T_ > self.window:
            i = torch.arange(T_)
            band = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < self.window)
        for li, l in enumerate(self.layers):
            a = F.layer_norm(h, (self.d,), l["ln1"][0], l["ln1"][1], self.eps)
            q, k, v = self._split(F.linear(a, l["q"])), self._split(F.linear(a, l["k"])), self._split(F.linear(a, l["v"]))
            if l["local"] and band is not None:
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=band)
            else:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + F.linear(o.transpose(1, 2).reshape(B, T_, self.d), *l["o"])
            h = self._mlp(h, l)
            if li + 1 in taps:
                tapped[li + 1] = h
        out = F.layer_norm(h, (self.d,), self.lnf[0], self.lnf[1], self.eps)
        return (out, [tapped[i] for i in taps]) if taps else out

    def new_cache(self):
        return {"n": 0, "k": [None] * self.L, "v": [None] * self.L}

    @torch.no_grad()
    def extend(self, x_new, cache):
        """One heavy pass over a block: x_new [K] GPT-2 ids appended to the cached sequence (one stream).
        Returns ln_f output [K, d] for the new positions and updates the cache in place."""
        K_, n0 = len(x_new), cache["n"]
        assert n0 + K_ <= self.max_pos
        h = (self.wte[x_new] + self.wpe[n0:n0 + K_])[None]
        i = torch.arange(n0, n0 + K_)[:, None]
        jx = torch.arange(n0 + K_)[None, :]
        causal = jx <= i
        local = causal & (i - jx < self.window)
        for li, l in enumerate(self.layers):
            a = F.layer_norm(h, (self.d,), l["ln1"][0], l["ln1"][1], self.eps)
            q, k, v = self._split(F.linear(a, l["q"])), self._split(F.linear(a, l["k"])), self._split(F.linear(a, l["v"]))
            if cache["k"][li] is not None:
                k = torch.cat([cache["k"][li], k], 2); v = torch.cat([cache["v"][li], v], 2)
            cache["k"][li], cache["v"][li] = k, v
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=local if l["local"] else causal)
            h = h + F.linear(o.transpose(1, 2).reshape(1, K_, self.d), *l["o"])
            h = self._mlp(h, l)
        cache["n"] = n0 + K_
        return F.layer_norm(h, (self.d,), self.lnf[0], self.lnf[1], self.eps)[0]

    def madds_per_token(self):
        """multiply-adds per position of the trunk (attention over the cache ignored, as elsewhere in the repository)."""
        return self.L * (4 * self.d * self.d + 2 * self.d * 4 * self.d)


def load_published(name, root, threads=None):
    """HF model roneneldan/TinyStories-<name> (cached under models/hf) and its NeoTrunk."""
    import os
    from transformers import AutoModelForCausalLM
    if threads:
        torch.set_num_threads(int(threads))
    model = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{name}", cache_dir=os.path.join(root, "models", "hf")).eval()
    return model, NeoTrunk(model)


def batches_by_length(lengths, max_positions):
    """index batches, sorted by length, each with at most max_positions padded positions."""
    order = np.argsort(lengths, kind="stable")
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * int(lengths[i]) > max_positions:
            out.append(cur); cur = []
        cur.append(int(i))
    if cur:
        out.append(cur)
    return out


def stream_states(trunk, stream, cmap, sep=0, max_positions=8192):
    """Heavy states of a token stream `story SEP story SEP ...` (compact ids; cmap: compact id -> the heavy model's
    id), every story fed on its own from its first token. Returns float32 [len(stream), d]; rows at separator
    positions and beyond the heavy model's context are zero. Row t depends only on the tokens of its story up to t."""
    stream = np.asarray(stream).astype(np.int64)
    n = len(stream)
    G = np.zeros((n, trunk.d), dtype=np.float32)
    seps = np.flatnonzero(stream == sep)
    starts = np.r_[0, seps + 1]
    ends = np.r_[seps, n]
    lens = np.minimum(ends - starts, trunk.max_pos)
    nz = np.flatnonzero(lens > 0)
    if len(nz) == 0:
        return G
    for b in batches_by_length(lens[nz], max_positions):
        b = nz[b]
        x = torch.zeros((len(b), int(lens[b].max())), dtype=torch.long)
        for r, i in enumerate(b):
            x[r, :lens[i]] = torch.as_tensor(np.asarray(cmap)[stream[starts[i]:starts[i] + lens[i]]], dtype=torch.long)
        h = trunk.hidden(x).numpy()
        for r, i in enumerate(b):
            G[starts[i]:starts[i] + lens[i]] = h[r, :lens[i]]
    return G
