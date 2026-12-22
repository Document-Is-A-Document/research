"""The real lossless speculative loop with a draft head and / or index drafts (worker p10; port of 03c).

spec_decode feeds [unfed tokens, draft] to the target with a KV cache, accepts the longest draft prefix that
equals the target's own argmax, keeps one more target token, crops the cache, and hands the TRUE hidden states
of the accepted positions to the drafter, which uses them for the next draft.  The output is the target's plain
greedy output whatever the drafter proposes (tests/test_head_spec_loop.py).
"""
import time
import numpy as np
import torch

from suffix_store import ContextStore


class JournaledContextStore(ContextStore):
    """ContextStore whose tentative extensions (drafted tokens) can be undone."""

    def __init__(self, max_n=16, min_n=2):
        super().__init__(max_n=max_n, min_n=min_n)
        self._log = []

    def push(self, new):
        for x in new:
            self.toks.append(int(x))
            e = len(self.toks) - 2
            for n in range(self.min_n, self.max_n + 1):
                if e - n + 1 < 0:
                    break
                key = tuple(self.toks[e - n + 1:e + 1])
                self._log.append((n, key, self.idx[n].get(key)))
                self.idx[n][key] = e
            self._log.append(None)

    def pop_all(self):
        while self._log:
            it = self._log.pop()
            if it is None:
                self.toks.pop()
            else:
                n, key, old = it
                if old is None:
                    del self.idx[n][key]
                else:
                    self.idx[n][key] = old


class NullDrafter:
    def start(self, prompt): pass
    def draft(self, full, budget): return []
    def observe(self, states, next_tokens, new): pass


class IndexDrafter:
    """03c: context store first, then the suffix store; the longest match order wins."""

    def __init__(self, k, store=None, use_ctx=True, max_n=16):
        self.k, self.store, self.use_ctx, self.max_n = k, store, use_ctx, max_n

    def start(self, prompt):
        self.cs = ContextStore(max_n=self.max_n, min_n=2)
        if self.use_ctx:
            self.cs.extend(prompt)

    def best(self, full, k):
        best, bn = [], 0
        if self.use_ctx:
            d, n = self.cs.draft(k)
            if n > bn and len(d):
                best, bn = d, n
        if self.store is not None:
            d, n, _, _ = self.store.draft(full[-self.max_n:], k)
            if n > bn and len(d):
                best, bn = d, n
        return [int(x) for x in best], bn

    def draft(self, full, budget):
        return self.best(full, self.k)[0][:budget]

    def observe(self, states, next_tokens, new):
        if self.use_ctx:
            self.cs.extend(new)


class HeadDrafter(IndexDrafter):
    """mode 'head'  : the head's chain (no draft at the first pass: no state yet)
       mode 'switch': the index chain if its match order >= n_thr, else the head's chain
       mode 'fused' : the head's chain with logit biases Bc[order], Bs[order] on the context-store and suffix-store
                      candidates of every drafted position (index re-queried on context + drafted tokens); the
                      plain index chain at the first pass."""

    def __init__(self, runner, k, mode="head", store=None, use_ctx=False, Bc=None, Bs=None, n_thr=None, max_n=16):
        super().__init__(k, store, use_ctx, max_n)
        self.runner, self.mode, self.Bc, self.Bs, self.n_thr = runner, mode, Bc, Bs, n_thr
        self.head_steps = 0
        self.shortlist = None            # optional LongTensor: static token shortlist; the prompt's tokens are added

    def start(self, prompt):
        self.cs = JournaledContextStore(max_n=self.max_n, min_n=2)
        if self.use_ctx:
            self.cs.extend(prompt)
        self.runner.reset()
        if self.shortlist is not None:
            self.runner.set_shortlist(torch.unique(torch.cat([self.shortlist, torch.tensor(prompt, dtype=torch.long)])))

    def draft(self, full, budget):
        k = min(self.k, budget)
        if k <= 0:
            return []
        if self.runner.n == 0:
            return self.best(full, k)[0][:k] if self.mode in ("switch", "fused") else []
        if self.mode == "switch":
            d, n = self.best(full, k)
            if n >= self.n_thr:
                return d[:k]
        self.head_steps += k
        if self.mode != "fused":
            return self.runner.draft(k)

        def prior(j, drafted):
            c = []
            if self.use_ctx:
                if j > 1:
                    self.cs.push(drafted[-1:])
                d, n = self.cs.draft(1)
                if n > 0 and len(d) and self.Bc[n]:
                    c.append((int(d[0]), float(self.Bc[n])))
            if self.store is not None:
                d, n, _, _ = self.store.draft((full + drafted)[-self.max_n:], 1)
                if n > 0 and len(d) and self.Bs[n]:
                    c.append((int(d[0]), float(self.Bs[n])))
            return c
        out = self.runner.draft(k, prior=prior)
        self.cs.pop_all()
        return out

    def observe(self, states, next_tokens, new):
        self.runner.add_true(states, torch.as_tensor(next_tokens, dtype=torch.long))
        if self.use_ctx:
            self.cs.extend(new)


@torch.no_grad()
def spec_decode(model, prompt, drafter, eos, max_new, tail_ctx=16, extra_state=None):
    """Returns (generated tokens, passes, drafted positions, seconds in the target, seconds in the drafter).
    extra_state: optional callable returning the extra per-position state tensor [1, n, d] captured during the last
    target call (e.g. a hook on the last block's input); it is stacked after the final state for the drafter."""
    W = model.lm_head.weight
    full = list(prompt)
    drafter.start(prompt)
    cache, c = None, 0                               # cache covers full[:c]
    gen, passes, drafted, tm, td = [], 0, 0, 0.0, 0.0
    while len(gen) < max_new and (not gen or gen[-1] != eos):
        t0 = time.perf_counter()
        budget = max_new - len(gen) - 1
        best = drafter.draft(full, budget) if budget > 0 else []
        t1 = time.perf_counter()
        tail = full[c:]
        inp = torch.tensor([tail + best])
        out = model.model(input_ids=inp, past_key_values=cache, use_cache=True)
        h = out.last_hidden_state[0]
        a = len(tail) - 1                            # h[a + j] is the state after tail + best[:j]
        pred = (h[a:] @ W.T).argmax(-1).tolist()
        L = 0
        while L < len(best) and pred[L] == best[L]:
            L += 1
        new = best[:L] + [pred[L]]
        if eos in new:
            new = new[:new.index(eos) + 1]
        cache = out.past_key_values
        keep = c + len(tail) + min(L, len(new))
        if c + len(tail) + len(best) > keep:
            cache.crop(keep - (c + len(tail) + len(best)))
        t2 = time.perf_counter()
        # true states: h[a .. a + len(new) - 1] produced new[0 ..]; at the first pass also the prompt tail
        lo = max(0, a + 1 - tail_ctx) if passes == 0 else a      # the last tail_ctx prompt positions, as saved by 10a
        st = h[lo:a + len(new)]
        if extra_state is not None:
            st = torch.stack([st, extra_state()[0, lo:a + len(new)]], 1)
        else:
            st = st[:, None]
        drafter.observe(st, tail[lo + 1:] + new, new)
        c = keep
        full += new; gen += new
        passes += 1; drafted += len(best)
        t3 = time.perf_counter()
        tm += t2 - t1; td += (t1 - t0) + (t3 - t2)
    return gen, passes, drafted, tm, td


# ---------------------------------------------------------------------------------------------------------------
# tree drafts
# ---------------------------------------------------------------------------------------------------------------
def merge_chain(tokens, parents, chain):
    """add a token chain (e.g. an index draft) to a draft tree as one more root-to-leaf path, sharing equal prefixes."""
    tokens, parents = list(tokens), list(parents)
    cur = -1
    for t in chain:
        nxt = next((i for i in range(len(tokens)) if parents[i] == cur and tokens[i] == t), None)
        if nxt is None:
            tokens.append(int(t)); parents.append(cur); nxt = len(tokens) - 1
        cur = nxt
    return tokens, parents


class HeadTreeDrafter(HeadDrafter):
    """static tree of the head (shape = rank tuples).  mode 'head': head ranks; 'fused': ranks under the logit priors
    on the index candidates.  idx_k > 0 adds the 03c index chain as one more branch; at the first pass (no state)
    the draft is the index chain alone (if an index is given)."""

    def __init__(self, runner, shape, mode="head", store=None, use_ctx=False, Bc=None, Bs=None, idx_k=0, max_n=16):
        super().__init__(runner, 0, mode, store, use_ctx, Bc, Bs, None, max_n)
        self.shape, self.idx_k = shape, idx_k
        self.first_k = idx_k or 16

    def draft_tree(self, full, budget):
        if budget <= 0:
            return [], []
        if self.runner.n == 0:
            ch = self.best(full, self.first_k)[0][:budget] if (self.store is not None or self.use_ctx) else []
            return ch, list(range(-1, len(ch) - 1))
        prior = None
        if self.mode == "fused":
            def prior(path):
                c = []
                if self.use_ctx:
                    self.cs.push(path)
                    d, n = self.cs.draft(1)
                    self.cs.pop_all()
                    if n > 0 and len(d) and self.Bc[n]:
                        c.append((int(d[0]), float(self.Bc[n])))
                if self.store is not None:
                    d, n, _, _ = self.store.draft((full + path)[-self.max_n:], 1)
                    if n > 0 and len(d) and self.Bs[n]:
                        c.append((int(d[0]), float(self.Bs[n])))
                return c
        tokens, parents = self.runner.draft_tree(self.shape, prior=prior, max_depth=budget)
        self.head_steps += self.runner.tree_head_evals
        if self.idx_k:
            tokens, parents = merge_chain(tokens, parents, self.best(full, self.idx_k)[0][:budget])
        return tokens, parents


@torch.no_grad()
def spec_decode_tree(model, prompt, drafter, eos, max_new, tail_ctx=16):
    """Lossless speculative loop with tree drafts (tree attention mask, one target pass per tree).
    drafter.draft_tree(full, budget) -> (tokens, parents); parents[i] = -1 for children of the last emitted token.
    Returns (generated tokens, passes, drafted nodes, seconds in the target, seconds in the drafter)."""
    W = model.lm_head.weight
    full = list(prompt)
    drafter.start(prompt)
    cache, c = None, 0
    gen, passes, drafted, tm, td = [], 0, 0, 0.0, 0.0
    neg = torch.finfo(torch.float32).min
    while len(gen) < max_new and (not gen or gen[-1] != eos):
        t0 = time.perf_counter()
        budget = max_new - len(gen) - 1
        toks, par = drafter.draft_tree(full, budget) if budget > 0 else ([], [])
        t1 = time.perf_counter()
        tail = full[c:]
        nt, N = len(tail), len(toks)
        inp = torch.tensor([tail + list(toks)])
        if N:
            depth = [0] * N
            vis = torch.zeros(nt + N, c + nt + N, dtype=torch.bool)
            vis[:nt, :c + nt] = torch.tril(torch.ones(nt, c + nt, dtype=torch.bool), diagonal=c)
            vis[nt:, :c + nt] = True
            for i in range(N):
                depth[i] = 1 if par[i] < 0 else depth[par[i]] + 1
                if par[i] >= 0:
                    vis[nt + i, c + nt:] = vis[nt + par[i], c + nt:]
                vis[nt + i, c + nt + i] = True
            mask = torch.zeros(1, 1, nt + N, c + nt + N).masked_fill_(~vis[None, None], neg)
            pos = torch.tensor([list(range(c, c + nt)) + [c + nt - 1 + dd for dd in depth]])
            out = model.model(input_ids=inp, past_key_values=cache, attention_mask=mask, position_ids=pos, use_cache=True)
        else:
            out = model.model(input_ids=inp, past_key_values=cache, use_cache=True)
        h = out.last_hidden_state[0]
        pred = (h[nt - 1:] @ W.T).argmax(-1).tolist()          # pred[0]: after the tail; pred[1 + i]: after node i
        path, cur, tok = [], -1, pred[0]
        while True:
            nxt = next((i for i in range(N) if par[i] == cur and toks[i] == tok), None)
            if nxt is None:
                break
            path.append(nxt); cur = nxt; tok = pred[1 + nxt]
        new = [toks[i] for i in path] + [tok]
        if eos in new:
            new = new[:new.index(eos) + 1]
        cache = out.past_key_values
        keep_nodes = path[:min(len(path), len(new))]
        if N:
            if keep_nodes == list(range(len(keep_nodes))):      # accepted nodes are the first ones: plain crop
                if N > len(keep_nodes):
                    cache.crop(len(keep_nodes) - N)
            else:
                idx = torch.tensor(list(range(c + nt)) + [c + nt + i for i in keep_nodes])
                for layer in cache.layers:
                    layer.keys = layer.keys.index_select(2, idx); layer.values = layer.values.index_select(2, idx)
        t2 = time.perf_counter()
        lo = max(0, nt - tail_ctx) if passes == 0 else nt - 1
        rows = list(range(lo, nt)) + [nt + i for i in path[:len(new) - 1]]
        st = h[rows][:, None]
        drafter.observe(st, tail[lo + 1:] + new, new)
        c = c + nt + len(keep_nodes)
        full += new; gen += new
        passes += 1; drafted += N
        t3 = time.perf_counter()
        tm += t2 - t1; td += (t1 - t0) + (t3 - t2)
    return gen, passes, drafted, tm, td
