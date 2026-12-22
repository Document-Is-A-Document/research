"""Compiled single-thread engine for the published TinyStories GPT-Neo models (worker p0).

The step is worker w7's (experiments/06f_tinystories_dense_engine.py, which cannot be imported because it runs at
import time), with ONE addition: GPT-Neo alternates global and LOCAL attention layers (config.attention_layers); a
local layer attends only to the last `window` positions (config.window_size, 256). 06f only decoded 116 tokens, where
local = global; whole evaluation stories can be longer than 256 tokens, so the window is implemented here.
GPT-Neo block (HF GPTNeoModel): pre-LN; q/k/v projections without bias; attention logits NOT scaled; output
projection with bias; MLP with gelu_new; final LN; output layer tied to the token embedding (V x d product).

  W, heads, local, window = load(model)          # HF AutoModelForCausalLM
  generate(prompt, n_new, *W, heads, local, window)            greedy continuation (06f protocol)
  teacher_forced(seq, *W, heads, local, window)                argmax next token after every position of seq
  logits_tf(seq, *W, heads, local, window)                     all logits (for checks against PyTorch)
"""
import math
import numpy as np
from numba import njit
from tiny_infer import _ln


@njit(cache=True)
def _gelu_new(x):
    out = np.empty_like(x)
    c = np.float32(0.7978845608028654)
    for i in range(x.shape[0]):
        v = x[i]
        out[i] = np.float32(0.5) * v * (np.float32(1.0) + np.float32(math.tanh(c * (v + np.float32(0.044715) * v * v * v))))
    return out


@njit(cache=True)
def step(tok, t, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, Kc, Vc, heads, local, window):
    L, d = qkv.shape[0], wte.shape[1]
    h = wte[tok] + wpe[t]
    dh = d // heads
    for l in range(L):
        x = _ln(h, n1w[l], n1b[l])
        y = np.dot(qkv[l], x)
        q = y[:d]
        a = np.zeros(d, dtype=np.float32)
        lo_t = max(0, t + 1 - window) if local[l] else 0     # local layer: positions t-window+1 .. t
        for hd in range(heads):
            lo = hd * dh
            Kc[l, hd, t] = y[d + lo:d + lo + dh]
            Vc[l, hd, t] = y[2 * d + lo:2 * d + lo + dh]
            sc = np.dot(Kc[l, hd, lo_t:t + 1], np.ascontiguousarray(q[lo:lo + dh]))
            sc = np.exp(sc - sc.max())
            sc = sc / sc.sum()
            a[lo:lo + dh] = np.dot(sc, Vc[l, hd, lo_t:t + 1])
        h = h + np.dot(ow[l], a) + ob[l]
        x = _ln(h, n2w[l], n2b[l])
        h = h + np.dot(f2w[l], _gelu_new(np.dot(f1w[l], x) + f1b[l])) + f2b[l]
    return _ln(h, nfw, nfb)


@njit(cache=True)
def generate(prompt, n_new, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, heads, local, window):
    L, d = qkv.shape[0], wte.shape[1]
    T = len(prompt) + n_new
    toks = np.zeros(T, dtype=np.int64)
    toks[:len(prompt)] = prompt
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    for t in range(T - 1):
        h = step(toks[t], t, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, Kc, Vc, heads, local, window)
        if t >= len(prompt) - 1:
            toks[t + 1] = np.argmax(np.dot(wte, h))
    return toks


@njit(cache=True)
def teacher_forced(seq, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, heads, local, window):
    """pred[t] = greedy next token after seq[:t+1], for t = 0 .. len(seq)-2 (the last token is not fed)."""
    L, d = qkv.shape[0], wte.shape[1]
    T = len(seq) - 1
    Kc = np.zeros((L, heads, max(T, 1), d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, max(T, 1), d // heads), dtype=np.float32)
    pred = np.zeros(max(T, 0), dtype=np.int64)
    for t in range(T):
        h = step(seq[t], t, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, Kc, Vc, heads, local, window)
        pred[t] = np.argmax(np.dot(wte, h))
    return pred


@njit(cache=True)
def logits_tf(seq, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, heads, local, window):
    L, d = qkv.shape[0], wte.shape[1]
    T = len(seq)
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    out = np.zeros((T, wte.shape[0]), dtype=np.float32)
    for t in range(T):
        out[t] = np.dot(wte, step(seq[t], t, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, Kc, Vc, heads, local, window))
    return out


def load(model):
    """HF GPT-Neo causal LM -> (weights tuple, heads, local-layer flags, window)."""
    cfg = model.config
    assert cfg.activation_function == "gelu_new", cfg.activation_function
    sd = model.state_dict()
    g = lambda k: np.ascontiguousarray(sd[k].detach().numpy().astype(np.float32))
    L = cfg.num_layers
    st = lambda f: np.ascontiguousarray(np.stack([g(f"transformer.h.{l}.{f}") for l in range(L)]))
    qkv = np.ascontiguousarray(np.stack([np.concatenate([g(f"transformer.h.{l}.attn.attention.{p}_proj.weight") for p in "qkv"]) for l in range(L)]))
    W = (g("transformer.wte.weight"), g("transformer.wpe.weight"), st("ln_1.weight"), st("ln_1.bias"), qkv,
         st("attn.attention.out_proj.weight"), st("attn.attention.out_proj.bias"), st("ln_2.weight"), st("ln_2.bias"),
         st("mlp.c_fc.weight"), st("mlp.c_fc.bias"), st("mlp.c_proj.weight"), st("mlp.c_proj.bias"),
         g("transformer.ln_f.weight"), g("transformer.ln_f.bias"))
    local = np.array([1 if a == "local" else 0 for a in cfg.attention_layers], dtype=np.int64)
    assert len(local) == L
    return W, int(cfg.num_heads), local, int(cfg.window_size)
