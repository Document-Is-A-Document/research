"""The lossless speculative-decoding loop of EXP-03c as an importable function (moved out of
experiments/03c_speculative_loop.py by worker r2, logic unchanged, so that it can be unit-tested and run on both
transformers generations through implementations/hf_compat.py).

decode(model, prompt, k, ...)   greedy decoding with a KV cache; at every pass the model is fed
                                [tokens not yet in the cache, d_1..d_k] where d is a draft from the suffix stores,
                                the longest draft prefix equal to the model's own argmax is accepted, one extra model
                                token is kept, and the cache is cropped back to the accepted positions.
                                k = 0 is plain greedy decoding (one token per pass).
measure_alpha(model, ...)       wall time of a pass over 1 + k positions on top of a fixed cache, for several k;
                                alpha_k = (t_k / t_0 - 1) / k = marginal cost of one verified position.
"""
import time
import numpy as np
import torch
from hf_compat import crop_cache
from suffix_store import ContextStore


@torch.no_grad()
def decode(model, prompt, k, store=None, use_store=True, use_ctx=True, dev="cpu", eos=None, max_new=128, max_n=16):
    """returns (generated tokens, passes, drafted positions, seconds in model, seconds in drafting)"""
    full = list(prompt)
    cs = ContextStore(max_n=max_n, min_n=2)
    if use_ctx:
        cs.extend(prompt)
    cache, c = None, 0                      # cache covers full[:c]
    gen, passes, drafted, tm, td = [], 0, 0, 0.0, 0.0
    while len(gen) < max_new and (not gen or gen[-1] != eos):
        t0 = time.perf_counter()
        best, bn = [], 0
        if k > 0:
            if use_ctx:
                d, n = cs.draft(k)
                if n > bn and len(d):
                    best, bn = d, n
            if use_store and store is not None:
                d, n, _, _ = store.draft(full[-max_n:], k)
                if n > bn and len(d):
                    best, bn = d, n
        best = [int(x) for x in best][:max_new - len(gen) - 1] if max_new - len(gen) - 1 > 0 else []
        t1 = time.perf_counter()
        tail = full[c:]
        inp = torch.tensor([tail + best], device=dev)
        out = model(inp, past_key_values=cache, use_cache=True)
        pred = out.logits[0, len(tail) - 1:].argmax(-1).tolist()      # pred[j] = model token after tail + best[:j]
        L = 0
        while L < len(best) and pred[L] == best[L]:
            L += 1
        new = best[:L] + [pred[L]]
        if eos in new:
            new = new[:new.index(eos) + 1]
        keep = c + len(tail) + min(L, len(new))     # accepted draft tokens are already in the cache
        cache = crop_cache(out.past_key_values, c + len(tail) + len(best) - keep)
        c = keep
        full += new; gen += new
        if use_ctx:
            cs.extend(new)
        passes += 1; drafted += len(best)
        t2 = time.perf_counter()
        td += t1 - t0; tm += t2 - t1
    return gen, passes, drafted, tm, td


@torch.no_grad()
def measure_alpha(model, context_ids, dev="cpu", ks=(0, 1, 2, 4, 8, 16, 32, 64), reps=12, filler=5):
    """median seconds of a pass over 1 + k positions on top of the cache of context_ids, and alpha by k."""
    base = model(torch.tensor([list(context_ids)], device=dev), use_cache=True)
    cache = base.past_key_values
    al = {}
    for k in ks:
        ts = []
        for _ in range(reps):
            x = torch.tensor([[filler] * (1 + k)], device=dev)
            t0 = time.perf_counter()
            o = model(x, past_key_values=cache, use_cache=True)
            o.logits[0, -1].argmax().item()                         # forces the result (synchronises a GPU)
            ts.append(time.perf_counter() - t0)
            cache = crop_cache(o.past_key_values, 1 + k)
        al[k] = float(np.median(ts))
    return ({str(k): v for k, v in al.items()},
            {str(k): (al[k] / al[0] - 1) / k for k in al if k} if 0 in al else {})
