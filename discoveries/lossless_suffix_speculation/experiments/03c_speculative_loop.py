"""EXP-03c: the real lossless speculative-decoding loop (not a replay), with suffix-store drafts.

For each test prompt: decode with a KV cache, at every pass feed [unfed token, d_1..d_k], accept the
longest draft prefix that equals the model's own argmax, keep one extra model token, crop the cache.
Checks: (1) output equals the plain greedy reference from 03a token for token (losslessness),
        (2) number of passes equals the offline replay's count,
        (3) wall-clock of speculative vs plain greedy ON THE MACHINE THIS RUNS ON (label passed in),
        (4) alpha = marginal cost of one extra verified position relative to a one-token pass.

  python experiments/03c_speculative_loop.py [model_dir] [n_test] [k] [machine_label]
Out: results/exp03c_loop_<model>.json
"""
import gzip, json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from suffix_store import SuffixStore, ContextStore  # noqa: E402

model_dir = sys.argv[1] if len(sys.argv) > 1 else "models/SmolLM2-135M-Instruct"
n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 100
K = int(sys.argv[3]) if len(sys.argv) > 3 else 16
machine = sys.argv[4] if len(sys.argv) > 4 else "unlabelled"
name = os.path.basename(model_dir.rstrip("/\\"))
G = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
SEP, TAIL, MAX_N, EOS, MAX_NEW = G["vocab"] + 7, 16, 16, G["eos"], G["max_new"]
seq = []
for d in G["store"]:
    seq += d["prompt"][-TAIL:] + d["gen"] + [SEP]
store = SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=MAX_N)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, model_dir), dtype=torch.float32).eval().to(dev)


@torch.no_grad()
def decode(prompt, k, use_store=True, use_ctx=True):
    """returns (generated tokens, passes, drafted positions, seconds in model, seconds in drafting)"""
    full = list(prompt)
    cs = ContextStore(max_n=MAX_N, min_n=2)
    if use_ctx:
        cs.extend(prompt)
    cache, c = None, 0                      # cache covers full[:c]
    gen, passes, drafted, tm, td = [], 0, 0, 0.0, 0.0
    while len(gen) < MAX_NEW and (not gen or gen[-1] != EOS):
        t0 = time.perf_counter()
        best, bn = [], 0
        if k > 0:
            if use_ctx:
                d, n = cs.draft(k)
                if n > bn and len(d):
                    best, bn = d, n
            if use_store:
                d, n, _, _ = store.draft(full[-MAX_N:], k)
                if n > bn and len(d):
                    best, bn = d, n
        best = [int(x) for x in best][:MAX_NEW - len(gen) - 1] if MAX_NEW - len(gen) - 1 > 0 else []
        t1 = time.perf_counter()
        tail = full[c:]
        inp = torch.tensor([tail + best], device=dev)
        out = model(inp, past_key_values=cache, use_cache=True)
        pred = out.logits[0, len(tail) - 1:].argmax(-1).tolist()      # pred[j] = model token after tail + best[:j]
        L = 0
        while L < len(best) and pred[L] == best[L]:
            L += 1
        new = best[:L] + [pred[L]]
        if EOS in new:
            new = new[:new.index(EOS) + 1]
        cache = out.past_key_values
        keep = c + len(tail) + min(L, len(new))     # accepted draft tokens are already in the cache
        if c + len(tail) + len(best) > keep:
            cache.crop(keep - (c + len(tail) + len(best)))   # negative = drop that many trailing positions
        c = keep
        full += new; gen += new
        if use_ctx:
            cs.extend(new)
        passes += 1; drafted += len(best)
        t2 = time.perf_counter()
        td += t1 - t0; tm += t2 - t1
    return gen, passes, drafted, tm, td


tests = G["test"][:n_test]
R = {"model": name, "machine": machine, "device": dev, "threads": torch.get_num_threads(), "k": K, "n_test": len(tests),
     "store_tokens": len(seq), "configs": {}}
for cname, kw in (("greedy", dict(k=0)), ("self+context", dict(k=K)), ("context", dict(k=K, use_store=False))):
    T = P = Dr = 0; tm = td = 0.0; mism = 0; tot_time = time.perf_counter()
    for it in tests:
        g, p, dr, a, b = decode(it["prompt"], **kw)
        T += len(g); P += p; Dr += dr; tm += a; td += b
        mism += int(g != it["gen"])
    wall = time.perf_counter() - tot_time
    R["configs"][cname] = {"tokens": T, "passes": P, "drafted_positions": Dr, "prompts_differing_from_reference": mism,
                           "tokens_per_pass": T / P, "model_seconds": tm, "draft_seconds": td, "wall_seconds": wall,
                           "tok_per_s": T / wall}
    print(cname, R["configs"][cname], flush=True)
g = R["configs"]["greedy"]
for c in ("self+context", "context"):
    R["configs"][c]["wall_clock_speedup_vs_greedy_same_machine"] = R["configs"][c]["tok_per_s"] / g["tok_per_s"]

# alpha: cost of a pass over 1+k positions with a ~150-token cache, relative to k = 0
it = tests[0]
with torch.no_grad():
    base = model(torch.tensor([it["prompt"] + it["gen"][:64]], device=dev), use_cache=True)
    al = {}
    for k in (0, 1, 2, 4, 8, 16, 32, 64):
        ts = []
        for _ in range(12):
            cache = base.past_key_values
            x = torch.tensor([[5] * (1 + k)], device=dev)
            t0 = time.perf_counter(); o = model(x, past_key_values=cache, use_cache=True); o.logits[0, -1].argmax().item()
            ts.append(time.perf_counter() - t0)
            cache.crop(-(1 + k))
        al[k] = float(np.median(ts))
    R["pass_seconds_by_k"] = {str(k): v for k, v in al.items()}
    R["alpha_by_k"] = {str(k): (al[k] / al[0] - 1) / k for k in al if k}
json.dump(R, open(os.path.join(ROOT, "results", f"exp03c_loop_{name}.json"), "w"), indent=1)
print(R["alpha_by_k"])
