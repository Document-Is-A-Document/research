"""The compiled single-thread GPT-Neo engine of experiments/06f_tinystories_dense_engine.py (worker w7) as an importable
module, so that the published TinyStories models and our tiny models can be timed in ONE process
(laptop/ts_same_session.py). Worker r2: the three compiled functions below are copied verbatim from 06f (that script
runs its whole experiment at import time, so it cannot be imported); load_weights() is 06f's weight extraction.
tests/test_laptop_gptneo_engine.py checks the engine against PyTorch on a randomly initialised GPT-Neo.

GPT-Neo block (HF GPTNeoModel): pre-LN; q/k/v projections without bias; attention logits NOT scaled; output
projection with bias; MLP with gelu_new; final LN; output layer tied to the token embedding.
Valid while the sequence is shorter than the local-attention window (256), where local = global attention.
"""
import math, os, sys
import numpy as np
from numba import njit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from tiny_infer import _ln  # noqa: E402


@njit(cache=True)
def _gelu_new(x):
    out = np.empty_like(x)
    c = np.float32(0.7978845608028654)
    for i in range(x.shape[0]):
        v = x[i]
        out[i] = np.float32(0.5) * v * (np.float32(1.0) + np.float32(math.tanh(c * (v + np.float32(0.044715) * v * v * v))))
    return out


@njit(cache=True)
def step(tok, t, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, Kc, Vc, heads):
    L, d = qkv.shape[0], wte.shape[1]
    h = wte[tok] + wpe[t]
    dh = d // heads
    for l in range(L):
        x = _ln(h, n1w[l], n1b[l])
        y = np.dot(qkv[l], x)
        q = y[:d]
        a = np.zeros(d, dtype=np.float32)
        for hd in range(heads):
            lo = hd * dh
            Kc[l, hd, t] = y[d + lo:d + lo + dh]
            Vc[l, hd, t] = y[2 * d + lo:2 * d + lo + dh]
            sc = np.dot(Kc[l, hd, :t + 1], np.ascontiguousarray(q[lo:lo + dh]))
            sc = np.exp(sc - sc.max())
            sc = sc / sc.sum()
            a[lo:lo + dh] = np.dot(sc, Vc[l, hd, :t + 1])
        h = h + np.dot(ow[l], a) + ob[l]
        x = _ln(h, n2w[l], n2b[l])
        h = h + np.dot(f2w[l], _gelu_new(np.dot(f1w[l], x) + f1b[l])) + f2b[l]
    return _ln(h, nfw, nfb)


@njit(cache=True)
def generate(prompt, n_new, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, heads):
    L, d = qkv.shape[0], wte.shape[1]
    T = len(prompt) + n_new
    toks = np.zeros(T, dtype=np.int64)
    toks[:len(prompt)] = prompt
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32)
    for t in range(T - 1):
        h = step(toks[t], t, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, Kc, Vc, heads)
        if t >= len(prompt) - 1:
            toks[t + 1] = np.argmax(np.dot(wte, h))
    return toks


@njit(cache=True)
def logits_tf(seq, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, heads):
    L, d = qkv.shape[0], wte.shape[1]
    T = len(seq)
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    out = np.zeros((T, wte.shape[0]), dtype=np.float32)
    for t in range(T):
        out[t] = np.dot(wte, step(seq[t], t, wte, wpe, n1w, n1b, qkv, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, Kc, Vc, heads))
    return out


def load_weights(model):
    """HF GPTNeoForCausalLM -> (tuple of contiguous float32 arrays in the order step() takes them, heads)."""
    cfg = model.config
    assert cfg.activation_function == "gelu_new", cfg.activation_function
    sd = model.state_dict()
    g = lambda k: np.ascontiguousarray(sd[k].detach().cpu().numpy().astype(np.float32))
    L = cfg.num_layers
    st = lambda f: np.ascontiguousarray(np.stack([g(f"transformer.h.{l}.{f}") for l in range(L)]))
    qkv = np.ascontiguousarray(np.stack([np.concatenate([g(f"transformer.h.{l}.attn.attention.{p}_proj.weight") for p in "qkv"]) for l in range(L)]))
    W = (g("transformer.wte.weight"), g("transformer.wpe.weight"), st("ln_1.weight"), st("ln_1.bias"), qkv,
         st("attn.attention.out_proj.weight"), st("attn.attention.out_proj.bias"), st("ln_2.weight"), st("ln_2.bias"),
         st("mlp.c_fc.weight"), st("mlp.c_fc.bias"), st("mlp.c_proj.weight"), st("mlp.c_proj.bias"),
         g("transformer.ln_f.weight"), g("transformer.ln_f.bias"))
    return W, int(cfg.num_heads)
