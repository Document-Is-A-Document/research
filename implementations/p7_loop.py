"""The real lossless speculative-decoding loop for a GPT-Neo target (port of experiments/03c_speculative_loop.py), task p7.

decode(): at every pass feed [tokens not yet in the KV cache, d_1..d_k] (d = the drafter's draft), take the target's own
argmax at every drafted position, accept the longest draft prefix that equals it, keep one more token of the target's
own, crop the cache to what was accepted. With k = 0 (or drafter None) this is plain greedy decoding with a KV cache,
in the same code path, and is the wall-clock baseline. The output layer is applied only to the positions whose argmax is
needed (the last context position and the drafted ones), for the baseline as well.
"""
import time
import torch
import p7_common as pc


@torch.no_grad()
def decode(model, prompt_g, drafter, k, max_new=pc.MAX_NEW, prefix=(pc.EOT, pc.NL), eot=pc.EOT):
    """returns (generated GPT-2 ids, passes, drafted positions, seconds in the target, seconds in drafting, accepted lengths)."""
    full = list(prefix) + [int(x) for x in prompt_g]
    use = drafter is not None and k > 0
    td = tm = 0.0
    if use:
        t0 = time.perf_counter()
        drafter.start([int(x) for x in prompt_g])
        td += time.perf_counter() - t0
    cache, c = None, 0                              # the cache covers full[:c]
    gen, passes, drafted, Ls = [], 0, 0, []
    while len(gen) < max_new and (not gen or gen[-1] != eot):
        t0 = time.perf_counter()
        best = []
        rem = max_new - len(gen)
        if use and rem > 1:
            best = drafter.draft(min(k, rem - 1))[0]
        t1 = time.perf_counter()
        tail = full[c:]
        inp = torch.tensor([tail + best])
        out = model.transformer(inp, past_key_values=cache, use_cache=True)
        pred = model.lm_head(out.last_hidden_state[0, len(tail) - 1:]).argmax(-1).tolist()   # pred[j]: token after tail + best[:j]
        L = 0
        while L < len(best) and pred[L] == best[L]:
            L += 1
        new = best[:L] + [pred[L]]
        if eot in new:
            new = new[:new.index(eot) + 1]
        cache = out.past_key_values
        keep = c + len(tail) + min(L, len(new))     # accepted draft tokens are already in the cache
        fed = c + len(tail) + len(best)
        if fed > keep:
            cache.crop(keep - fed)                  # negative: drop that many trailing positions
        c = keep
        full += new; gen += new
        passes += 1; drafted += len(best); Ls.append(L)
        t2 = time.perf_counter()
        if use:
            drafter.push(new)
        t3 = time.perf_counter()
        td += (t1 - t0) + (t3 - t2); tm += t2 - t1
    return gen, passes, drafted, tm, td, Ls


@torch.no_grad()
def decode_multi(model, prompt_g, pdrafter, k, max_new=pc.MAX_NEW, prefix=(pc.EOT, pc.NL), eot=pc.EOT):
    """the same loop with SEVERAL drafts per pass (p7_replay.ParallelDrafter): the drafts are the rows of one batch
    behind the same KV cache; the pass accepts the longest accepted prefix among the rows and keeps that row's cache.
    The prompt (all but its last token) is put into the cache by one single-row forward call first, which emits no
    token and is not counted as a pass. Returns (generated ids, passes, drafted positions summed over rows, seconds in
    the target, seconds in drafting, accepted lengths)."""
    full = list(prefix) + [int(x) for x in prompt_g]
    td = tm = 0.0
    t0 = time.perf_counter()
    pdrafter.start([int(x) for x in prompt_g])
    t1 = time.perf_counter()
    cache = model.transformer(torch.tensor([full[:-1]]), use_cache=True).past_key_values
    c = len(full) - 1
    td += t1 - t0; tm += time.perf_counter() - t1
    gen, passes, drafted, Ls = [], 0, 0, []
    while len(gen) < max_new and (not gen or gen[-1] != eot):
        t0 = time.perf_counter()
        rem = max_new - len(gen)
        rows = []
        if rem > 1:
            for d in pdrafter.drafts(min(k, rem - 1)):
                d = [int(x) for x in d]
                if d and d not in rows:
                    rows.append(d)
        if not rows:
            rows = [[]]
        t1 = time.perf_counter()
        B, ml = len(rows), max(len(r) for r in rows)
        tail = full[c:]
        inp = torch.tensor([tail + r + [r[-1] if r else 0] * (ml - len(r)) for r in rows])   # right padding: causal, harmless
        if B > 1:
            cache.batch_repeat_interleave(B)
        out = model.transformer(inp, past_key_values=cache, use_cache=True)
        pred = model.lm_head(out.last_hidden_state[:, len(tail) - 1:]).argmax(-1).tolist()   # [B][1 + ml]
        best, L = 0, -1
        for i, r in enumerate(rows):
            l = 0
            while l < len(r) and pred[i][l] == r[l]:
                l += 1
            if l > L:
                best, L = i, l
        new = rows[best][:L] + [pred[best][L]]
        if eot in new:
            new = new[:new.index(eot) + 1]
        cache = out.past_key_values
        if B > 1:
            cache.batch_select_indices(torch.tensor([best]))
        keep = c + len(tail) + min(L, len(new))
        fed = c + len(tail) + ml
        if fed > keep:
            cache.crop(keep - fed)
        c = keep
        full += new; gen += new
        passes += 1; drafted += sum(len(r) for r in rows); Ls.append(L)
        t2 = time.perf_counter()
        pdrafter.push(new)
        t3 = time.perf_counter()
        td += (t1 - t0) + (t3 - t2); tm += t2 - t1
    return gen, passes, drafted, tm, td, Ls


@torch.no_grad()
def pass_cost(model, ctx, ks=(0, 1, 2, 4, 8, 16, 32), reps=15, fill=262):
    """median seconds of one verification pass over 1 + k positions behind a cache of len(ctx) tokens; alpha(k) is the
    marginal cost of a verified position relative to the one-position pass."""
    import numpy as np
    base = model.transformer(torch.tensor([ctx]), use_cache=True)
    sec = {}
    for k in ks:
        ts = []
        for _ in range(reps):
            cache = base.past_key_values
            x = torch.tensor([[fill] * (1 + k)])
            t0 = time.perf_counter()
            o = model.transformer(x, past_key_values=cache, use_cache=True)
            model.lm_head(o.last_hidden_state[0]).argmax(-1).tolist()
            ts.append(time.perf_counter() - t0)
            o.past_key_values.crop(-(1 + k))
        sec[k] = float(np.median(ts))
    return sec, {k: (sec[k] / sec[0] - 1) / k for k in ks if k}
