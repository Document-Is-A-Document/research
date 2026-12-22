"""The real decoding loop for tree-shaped lossless speculation (task p9), for Hugging Face causal LMs with a
DynamicCache (checked with transformers 5.27, LlamaForCausalLM / SmolLM2).

One weight pass per step: the input is [tokens not yet in the cache] + [all tree nodes]; a node sits at
position (prefix length + depth - 1) and attends to the cached prefix, the uncached tail and its own ancestors
only (4-D boolean attention mask, True = may attend). The pass yields the model's own greedy token after the
prefix and after every node; the longest root path whose tokens equal those greedy tokens is accepted, plus the
model's token after it. The cache entries of the accepted path are kept (gathered out of the tree block), the
rest are dropped. The output is the greedy output by construction, up to floating-point ties between a tree pass
and a one-token pass.
"""
import time
import numpy as np
import torch


def tree_mask(c, nt, n, npar):
    """bool [nt + n, c + nt + n]: row = query (tail tokens, then tree nodes), column = key (cache, tail, nodes)."""
    q = nt + n
    allow = np.zeros((q, c + q), dtype=bool)
    allow[:, :c] = True
    allow[:nt, c:c + nt] = np.tril(np.ones((nt, nt), dtype=bool))
    for i in range(n):
        r = nt + i
        p = int(npar[i])
        if p < 0:
            allow[r, c:c + nt] = True
        else:
            allow[r, c:] = allow[nt + p, c:]
        allow[r, c + r] = True
    return allow


def tree_inputs(tail, c, n, npar, ntok, ndep, device="cpu"):
    """(input ids [1, nt+n], position ids [1, nt+n], attention mask [1, 1, nt+n, c+nt+n])."""
    nt = len(tail)
    ids = torch.tensor([list(tail) + [int(x) for x in ntok[:n]]], device=device)
    pos = torch.tensor([[c + i for i in range(nt)] + [c + nt + int(d) - 1 for d in ndep[:n]]], device=device)
    mask = torch.from_numpy(tree_mask(c, nt, n, npar))[None, None].to(device)
    return ids, pos, mask


def keep_cache(cache, keep_idx):
    """keep only the given sequence positions of every layer of a DynamicCache (in the given order)."""
    for layer in cache.layers:
        if getattr(layer, "keys", None) is None or layer.keys.numel() == 0:
            continue
        idx = keep_idx.to(layer.keys.device)
        layer.keys = layer.keys.index_select(-2, idx)
        layer.values = layer.values.index_select(-2, idx)


def walk(pred, n, npar, ntok):
    """pred[0] = model token after the prefix, pred[1 + i] = model token after node i. Returns the accepted node path
    and the model's own token after it."""
    cur, p, path = -1, pred[0], []
    while True:
        found = -1
        for i in range(cur + 1, n):
            if npar[i] == cur and ntok[i] == p:
                found = i
                break
        if found < 0:
            return path, p
        path.append(found)
        cur = found
        p = pred[1 + found]


@torch.no_grad()
def tree_decode(model, prompt, drafter, max_new, eos, device="cpu", recompute_path=False):
    """Greedy decoding with one tree-verification pass per step. drafter: tree_draft.TreeDrafter (policy 'none' gives
    plain greedy decoding through the same code path). Returns (generated tokens, stats).
    recompute_path=True drops all tree entries from the cache and feeds the accepted tokens again in the next pass
    (the fallback of the task brief; costs extra positions, counted in stats['refed'])."""
    drafter.start(np.asarray(prompt, dtype=np.int64))
    cache, c = None, 0                       # the cache covers the first c tokens of prompt + output
    tail = [int(x) for x in prompt]          # tokens not yet in the cache
    gen = []
    st = {"passes": 0, "nodes": 0, "refed": 0, "t_draft": 0.0, "t_prep": 0.0, "t_model": 0.0, "t_cache": 0.0,
          "t_prefill": 0.0, "gathers": 0, "nodes_per_pass": [], "accepted_per_pass": []}
    while len(gen) < max_new and (not gen or gen[-1] != eos):
        t0 = time.perf_counter()
        n = drafter.build(max_new - len(gen) - 1)
        npar, ntok, ndep = drafter.npar, drafter.ntok, drafter.ndep
        t1 = time.perf_counter()
        nt = len(tail)
        if n == 0:
            ids = torch.tensor([tail], device=device)
            t2 = time.perf_counter()
            out = model(ids, cache=cache, use_cache=True, logits_to_keep=1)
        else:
            ids, pos, mask = tree_inputs(tail, c, n, npar, ntok, ndep, device)
            t2 = time.perf_counter()
            out = model(ids, attention_mask=mask, position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1 + n)
        pred = out.logits[0].argmax(-1).tolist()
        t3 = time.perf_counter()
        path, p = walk(pred, n, npar, ntok)
        new = [int(ntok[i]) for i in path] + [int(p)]
        if eos in new:
            new = new[:new.index(eos) + 1]
        cache = out.cache
        kept = path[:len(new)]               # accepted nodes whose tokens are emitted
        base = c + nt
        if recompute_path:
            kept = []
        if n > 0:
            if kept == list(range(len(kept))):                       # a contiguous prefix of the tree block
                if n > len(kept):
                    cache.crop(-(n - len(kept)))
            else:
                keep_cache(cache, torch.cat([torch.arange(base), torch.tensor([base + i for i in kept], dtype=torch.long)]))
                st["gathers"] += 1
        c = base + len(kept)
        gen += new
        drafter.advance(np.asarray(new, dtype=np.int64))
        tail = new[len(kept):]               # normally just the model's own token
        st["refed"] += max(0, len(tail) - 1)
        t4 = time.perf_counter()
        st["passes"] += 1; st["nodes"] += n
        # accepted = accepted nodes whose tokens are emitted (a legacy chain can run on past an end-of-sequence token
        # that it copied from a prompt; those extra nodes are cut with the output and are not counted)
        st["nodes_per_pass"].append(n); st["accepted_per_pass"].append(min(len(path), len(new)))
        st["t_draft"] += t1 - t0; st["t_prep"] += t2 - t1; st["t_cache"] += t4 - t3
        if st["passes"] == 1:
            st["t_prefill"] = t3 - t2        # the pass that reads the whole prompt, reported separately
        else:
            st["t_model"] += t3 - t2
    return gen, st
