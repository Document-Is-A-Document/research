"""Task p5: the published TinyStories GPT-Neo models decoded with the kernels of implementations/tiny_infer_fast.py
(column-form products without allocation, int8-screened exact argmax over the 50,257-token output layer), next to the
reference-style engine of experiments/06f (worker w7), in one session and interleaved.

Why: our trunk models are timed in two engines (tiny_infer and tiny_infer_fast). The published dense models were only
ever timed in the 06f engine, which is of the first kind. A ratio "ours in the fast engine / dense in the 06f engine"
would credit our model with the engine. This script measures what the dense models gain from the same kernels.

  python experiments/p5_dense_fast_engine.py MODEL TAG [machine_label]        MODEL: 1M | 3M | 8M
Out: results/p5_dense_fast_engine_<MODEL>_<TAG>.json
Protocol of 06f / 06e: one thread, greedy, KV cache, 100 new tokens after a 16-token prompt, the first 50 evaluation
stories with >= 16 GPT-2 tokens, best of 3; bytes/s from the decoded new tokens.
Checks: the fast engine (with and without the int8 screen) emits the same tokens as the 06f engine on all 50 prompts
(06f itself is checked against PyTorch in results/exp06_dense_engine_*.json).
"""
import json, math, os, sys, time
import numpy as np
import torch
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from tiny_infer import _ln as _ln_ref  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
from tiny_infer_fast import _mv_acc, _ln, _scores, _exp_shift, _max, _sum32, _wsum4, _full_logits, _argmax, _full_argmax_screened  # noqa: E402

MODEL, TAG = sys.argv[1], sys.argv[2]
machine = sys.argv[3] if len(sys.argv) > 3 else "unlabelled"
torch.set_num_threads(1)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


# ---- reference: the step and generate functions of experiments/06f_tinystories_dense_engine.py, copied verbatim ----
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
        x = _ln_ref(h, n1w[l], n1b[l])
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
        x = _ln_ref(h, n2w[l], n2b[l])
        h = h + np.dot(f2w[l], _gelu_new(np.dot(f1w[l], x) + f1b[l])) + f2b[l]
    return _ln_ref(h, nfw, nfb)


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


# ---- the same model with the kernels of tiny_infer_fast -------------------------------------------------------------
@njit(cache=True)
def _gelu_new_inplace(u):
    c = np.float32(0.7978845608028654)
    for i in range(u.shape[0]):
        v = u[i]
        u[i] = np.float32(0.5) * v * (np.float32(1.0) + np.float32(math.tanh(c * (v + np.float32(0.044715) * v * v * v))))


@njit(cache=True)
def step_fast(tok, t, wte, wpe, n1w, n1b, qkvT, owT, ob, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, Kt, Vc, heads, h, x, y, a, u, sc, hf):
    L, d = qkvT.shape[0], wte.shape[1]
    di = f1b.shape[1]
    for i in range(d):
        h[i] = wte[tok, i] + wpe[t, i]
    dh = d // heads
    n = t + 1
    one = np.float32(1.0)                                   # GPT-Neo does not scale the attention logits
    for l in range(L):
        _ln(h, n1w[l], n1b[l], x)
        for i in range(3 * d):
            y[i] = np.float32(0.0)
        _mv_acc(qkvT[l], x, y)
        for hd in range(heads):
            lo = hd * dh
            for k in range(dh):
                Kt[l, hd, k, t] = y[d + lo + k]
                Vc[l, hd, t, k] = y[2 * d + lo + k]
            _scores(Kt[l, hd], y[lo:lo + dh], n, one, sc)
            _exp_shift(sc, n, _max(sc, n))
            s = _sum32(sc, n)
            ah = a[lo:lo + dh]
            _wsum4(Vc[l, hd], sc, n, ah)
            for k in range(dh):
                ah[k] /= s
        for i in range(d):
            h[i] += ob[l, i]
        _mv_acc(owT[l], a, h)
        _ln(h, n2w[l], n2b[l], x)
        for i in range(di):
            u[i] = f1b[l, i]
        _mv_acc(f1T[l], x, u)
        _gelu_new_inplace(u)
        for i in range(d):
            h[i] += f2b[l, i]
        _mv_acc(f2T[l], u, h)
    _ln(h, nfw, nfb, hf)


@njit(cache=True)
def generate_fast(prompt, n_new, wte, wteT, wpe, n1w, n1b, qkvT, owT, ob, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, heads, Qt, sw, cw):
    L, d = qkvT.shape[0], wte.shape[1]
    V = wte.shape[0]
    di = f1b.shape[1]
    dh = d // heads
    T = len(prompt) + n_new
    toks = np.zeros(T, dtype=np.int64)
    toks[:len(prompt)] = prompt
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(di, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    hf = np.zeros(d, dtype=np.float32)
    z = np.zeros(V, dtype=np.float32); ep = np.zeros(V, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int64)
    screen = Qt.shape[1] == V
    for t in range(T - 1):
        step_fast(toks[t], t, wte, wpe, n1w, n1b, qkvT, owT, ob, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, Kt, Vc, heads, h, x, y, a, u, sc, hf)
        if t >= len(prompt) - 1:
            if screen:
                toks[t + 1] = _full_argmax_screened(wte, Qt, sw, cw, hf, z, ep, stats)
            else:
                _full_logits(wteT, hf, z)
                toks[t + 1] = _argmax(z)
    return toks, stats[2]


repo = f"roneneldan/TinyStories-{MODEL}"
cache = os.path.join(ROOT, "models", "hf")
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
model = AutoModelForCausalLM.from_pretrained(repo, cache_dir=cache).eval()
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
heads = cfg.num_heads
d, V = cfg.hidden_size, cfg.vocab_size
tr = lambda a: np.ascontiguousarray(np.transpose(a, (0, 2, 1)))
wte, wpe, n1w, n1b, qkv_, ow, ob, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb = W
FW = tf.pack((wte, np.ascontiguousarray(wte.T), wpe, n1w, n1b, tr(qkv_), tr(ow), ob, n2w, n2b, tr(f1w), f1b, tr(f2w), f2b, nfw, nfb),
             max_bytes=1 << 30)
SC = tf.prepare_screen(FW[0])
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
PROMPT, NEW, NSEQ = 16, 100, 50
_dup = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))["dup"]
prompts = []
for k, s in enumerate(stories):
    if _dup[k]:                         # prompts only from stories that are not verbatim in the train file (the first 50
        continue                        # qualifying stories are the same as 06f's: none of those is a duplicate)
    t = tok(s, add_special_tokens=False)["input_ids"]
    if len(t) >= PROMPT:
        prompts.append(np.asarray(t[:PROMPT], dtype=np.int64))
    if len(prompts) == NSEQ:
        break
fns = {"reference_engine_06f": lambda p: (generate(p, NEW, *W, heads), 0),
       "fast_kernels_int8_screened_output": lambda p: generate_fast(p, NEW, *FW, heads, *SC),
       "fast_kernels_float32_output": lambda p: generate_fast(p, NEW, *FW, heads, *tf.NO_SCREEN)}
for f in fns.values():
    f(prompts[0][:PROMPT])
R = {"model": repo, "machine": machine, "threads": 1, "d": d, "layers": L, "heads": heads, "prompt_tokens": PROMPT, "new_tokens": NEW,
     "sequences": NSEQ, "madds_per_token_core": int(L * (4 * d * d + 2 * d * (cfg.intermediate_size or 4 * d))),
     "madds_per_token_output_layer": int(V * d), "runs": {}}
best = {c: 1e9 for c in fns}; alls = {c: [] for c in fns}; outs = {}
for rep in range(3):
    for c, fn in fns.items():
        t0 = time.perf_counter()
        res = [fn(p) for p in prompts]
        dt = time.perf_counter() - t0
        alls[c].append(dt); best[c] = min(best[c], dt); outs[c] = res
for c in fns:
    nb = sum(len(tok.decode(r[0][PROMPT:]).encode("utf-8")) for r in outs[c])
    R["runs"][c] = {"seconds_best_of_3": best[c], "seconds_all_rounds": alls[c], "new_tokens_per_s": NSEQ * NEW / best[c],
                    "generated_utf8_bytes": nb, "generated_bytes_per_s": nb / best[c], "us_per_token": 1e6 * best[c] / (NSEQ * NEW),
                    "rows_evaluated_exactly_per_token_after_screen": sum(int(r[1]) for r in outs[c]) / (NSEQ * NEW)}
    print(c, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R["runs"][c].items() if k != "seconds_all_rounds"}, flush=True)
ref = [r[0] for r in outs["reference_engine_06f"]]
for c in ("fast_kernels_int8_screened_output", "fast_kernels_float32_output"):
    R[f"{c}_sequences_identical_to_06f_engine_of_{NSEQ}"] = int(sum(bool((r[0] == q).all()) for r, q in zip(outs[c], ref)))
    print(c, "identical to the 06f engine:", R[f"{c}_sequences_identical_to_06f_engine_of_{NSEQ}"], "of", NSEQ, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"p5_dense_fast_engine_{MODEL}_{TAG}.json"), "w"), indent=1)
