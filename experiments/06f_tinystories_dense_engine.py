"""EXP-06f: the published TinyStories GPT-Neo models decoded with the SAME kind of compiled single-thread engine as
our tiny models (numba, KV cache, BLAS matrix-vector products; modelled on implementations/tiny_infer.py::step), so
that the speed comparison does not rest on PyTorch's per-call overhead (worker w7).

  python experiments/06f_tinystories_dense_engine.py MODEL [machine_label]      MODEL: 1M | 3M | 8M | 28M | 33M
Out: results/exp06_dense_engine_<MODEL>.json
GPT-Neo block (HF GPTNeoModel): pre-LN; q/k/v projections without bias; attention logits NOT scaled; output
projection with bias; MLP with gelu_new; final LN; output layer tied to the token embedding (50,257 x d product).
Sequences here are <= 116 tokens, shorter than the local-attention window (256), so local = global attention.
Checks: (1) logits of the engine against PyTorch on one teacher-forced story (max abs difference);
        (2) greedy continuations against the PyTorch KV-cache loop of 06b on the 50 timing prompts.
Timing: as 06b / 06e: 100 new tokens after a 16-token prompt, 50 prompts, one thread, best of 3.
"""
import json, math, os, sys, time
import numpy as np
import torch
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from tiny_infer import _ln  # noqa: E402

MODEL = sys.argv[1]
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
torch.set_num_threads(1)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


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
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
# optional (worker p6, contamination notice): a third argument "clean" takes the prompts only from the evaluation
# stories that are NOT in the raw train file (results/tinystories_eval_v1_flags.json, dup = 0); a fourth argument
# names the output file (in results/). Without them the behaviour and the output file are unchanged.
CLEAN = len(sys.argv) > 3 and sys.argv[3] == "clean"
OUT_NAME = sys.argv[4] if len(sys.argv) > 4 else f"exp06_dense_engine_{MODEL}.json"
if CLEAN:
    _dup = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))["dup"]
    stories = [s for s, f in zip(stories, _dup) if not f]
PROMPT, NEW, NSEQ = 16, 100, 50
assert PROMPT + NEW <= cfg.window_size
prompts = []
for s in stories:
    t = tok(s, add_special_tokens=False)["input_ids"]
    if len(t) >= PROMPT:
        prompts.append(np.asarray(t[:PROMPT], dtype=np.int64))
    if len(prompts) == NSEQ:
        break
R = {"model": repo, "engine": "numba, single thread, KV cache (experiments/06f_tinystories_dense_engine.py)", "machine": machine,
     "threads": 1, "d": d, "layers": L, "heads": heads, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ,
     "madds_per_token_core": int(L * (4 * d * d + 2 * d * (cfg.intermediate_size or 4 * d))), "madds_per_token_output_layer": int(V * d)}
# ---- check 1: logits against PyTorch -----------------------------------------------------------------------
seq = np.asarray(tok(stories[0], add_special_tokens=False)["input_ids"][:120], dtype=np.int64)
mine = logits_tf(seq, *W, heads)
with torch.no_grad():
    ref = model(input_ids=torch.from_numpy(seq)[None]).logits[0].numpy()
R["check_logits_max_abs_diff"] = float(np.abs(mine - ref).max())
R["check_logits_argmax_agreement"] = float((mine.argmax(-1) == ref.argmax(-1)).mean())
R["check_logits_ref_abs_mean"] = float(np.abs(ref).mean())
print("logit check", R["check_logits_max_abs_diff"], R["check_logits_argmax_agreement"], flush=True)


# ---- check 2: greedy continuations against the PyTorch KV loop ---------------------------------------------
def gen_manual(p):
    out = model(input_ids=p, use_cache=True)
    pkv = out.past_key_values
    nxt = out.logits[0, -1].argmax()
    res = [int(nxt)]
    for _ in range(NEW - 1):
        out = model(input_ids=nxt.view(1, 1), past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        nxt = out.logits[0, -1].argmax()
        res.append(int(nxt))
    return np.asarray(res)


generate(prompts[0], 4, *W, heads)
best = 1e9
for rep in range(3):
    t0 = time.perf_counter()
    res = [generate(p, NEW, *W, heads) for p in prompts]
    best = min(best, time.perf_counter() - t0)
nb = sum(len(tok.decode(r[PROMPT:]).encode("utf-8")) for r in res)
R.update(seconds_best_of_3=best, new_tokens_per_s=NSEQ * NEW / best, generated_utf8_bytes=nb, generated_bytes_per_s=nb / best,
         madds_per_s_achieved=(R["madds_per_token_core"] + R["madds_per_token_output_layer"]) * NSEQ * NEW / best)
print({k: R[k] for k in ("seconds_best_of_3", "new_tokens_per_s", "generated_bytes_per_s", "madds_per_s_achieved")}, flush=True)
with torch.no_grad():
    ref = [gen_manual(torch.from_numpy(p)[None]) for p in prompts[:20]]
same = [bool((r[PROMPT:] == q).all()) for r, q in zip(res, ref)]
first_div = [int(np.argmax(r[PROMPT:] != q)) if not s else NEW for r, q, s in zip(res, ref, same)]
R["check_greedy_sequences_identical_to_pytorch_of_20"] = int(sum(same))
R["check_greedy_token_agreement_before_first_divergence"] = first_div
print("greedy check", sum(same), "of", len(same), flush=True)
if CLEAN:
    R["prompts"] = "the first 50 evaluation stories with >= 16 tokens that are not in the raw train file (dup = 0)"
json.dump(R, open(os.path.join(ROOT, "results", OUT_NAME), "w"), indent=1)
