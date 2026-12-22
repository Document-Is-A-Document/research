"""Draft policies for lossless speculation on outputs that repeat their input (task x1: code edits, rewriting).

Every policy only PROPOSES tokens; the verification pass of the loop accepts the longest prefix that equals the
model's own greedy tokens, so the output is the plain greedy output whatever the policy does (tests/test_edit_drafts.py).

EditDrafter(prompt, k, store=None, mode=...)
  mode="longest"  the EXP-03 baseline: longest suffix match (order 16..2) in the running context, most recent
                  occurrence; the static store's draft wins if its match order is larger (ties go to the context).
                  Identical drafts to implementations/spec_decode.py::decode and experiments/03b_replay.py::replay.
  mode="sync"     copy-pointer policy for edits:
                  * while the model keeps copying, the draft is simply the next k tokens after the copy position
                    ("prefer the match that continues the current copy position": no n-gram lookup, so a repeated
                    block elsewhere in the file or in the output so far cannot hijack the draft);
                  * when the model's token differs from the source (an edit), the position is kept as an ANCHOR and
                    the policy re-synchronises: the longest suffix match is looked up with ALL occurrences known and
                    the occurrence nearest AFTER the anchor is preferred; matches of order < n_glob are only trusted
                    inside a forward window (order 1: w1 tokens, order 2..n_glob-1: w2 tokens);
                  * with no usable match it can draft from a hypothesis: on the first pass after the divergence
                    first="rep" drafts the source after the anchor ("one source token was replaced"), first="ins"
                    the source from the anchor; on later passes fallback="ins" keeps drafting the source from the
                    anchor ("the model is inserting something and will come back"), fallback="none" drafts nothing;
                  * adaptive draft length: drafts backed by weak evidence (order < n_glob, hypotheses) are kweak
                    tokens long, drafts that continue an established copy are k tokens long;
                  * chain=j: a draft taken from the static store is followed into the context: if the store's first
                    <= j tokens, appended to the context, form a suffix that occurs in the context (order >= n_glob),
                    the draft continues with the context tokens after that occurrence (an answer that starts with
                    "```python" + the file is drafted in one pass);
                  * ctx_bonus / fwd_bonus: the store's draft replaces the context's only if its match order
                    exceeds the context's order + ctx_bonus (+ fwd_bonus when the context match lies just after the
                    anchor); 0 / 0 is the EXP-03 rule "longer match wins";
                  * home=m: a copy of fewer than m tokens from somewhere else (a phrase borrowed from the
                    instruction) does not move the anchor; fallback="rep": on later passes draft the source after as
                    many tokens as the model has written since the divergence (equal-length replacement).

replay(prompt, y, drafter, max_new)        pass-by-pass replay against the known greedy output y (no model)
oracle_copy_replay(prompt, y, k, max_new)  bound: the best context position is chosen with knowledge of the future
decode(model, prompt, drafter, ...)        the real loop (same accept / crop logic as spec_decode.decode)
"""
import bisect
import time
import numpy as np
from suffix_store import ContextStore


class OccIndex:
    """n-gram index (n = 1..max_n) over a growing token list that keeps ALL end positions, ascending.
    As in ContextStore, an n-gram ending at e is registered once its continuation token e+1 exists."""

    def __init__(self, max_n=16):
        self.max_n = max_n
        self.toks = []
        self.idx = [dict() for _ in range(max_n + 1)]

    def extend(self, new):
        toks, idx = self.toks, self.idx
        for x in new:
            toks.append(int(x))
            e = len(toks) - 2
            if e < 0:
                continue
            for n in range(1, self.max_n + 1):
                if e - n + 1 < 0:
                    break
                idx[n].setdefault(tuple(toks[e - n + 1:e + 1]), []).append(e)

    def occurrences(self, n):
        L = len(self.toks)
        return self.idx[n].get(tuple(self.toks[L - n:]), ()) if 0 < n <= L else ()


class EditDrafter:
    def __init__(self, prompt, k=16, store=None, use_ctx=True, mode="longest", max_n=16, kweak=None, n_glob=3,
                 w1=8, w2=64, fallback="ins", first=None, glob2=True, store_min_n=1, expire=None, chain=0, home=0,
                 ctx_bonus=0, fwd_bonus=0):
        assert mode in ("longest", "sync") and fallback in ("ins", "rep", "none") and first in (None, "rep", "ins")
        self.chain, self.home, self.ctx_bonus, self.fwd_bonus = int(chain), int(home), int(ctx_bonus), int(fwd_bonus)
        self.picked_fwd = False
        self.chain_j, self.run, self.novel, self.last_anchor = 0, 0, 0, None
        self.k, self.kweak = int(k), (int(kweak) if kweak else None)
        self.store, self.use_ctx, self.mode, self.max_n = store, use_ctx, mode, max_n
        self.n_glob, self.w1, self.w2, self.fallback, self.first, self.glob2 = n_glob, w1, w2, fallback, first, glob2
        self.store_min_n, self.expire = store_min_n, expire
        self.ptr = self.anchor = None
        self.since = 0                    # passes since the anchor was set
        self.kind, self.pos, self.last_len = "none", None, 0
        self.kinds = {}                   # kind -> [drafts, drafted tokens, accepted tokens]
        if mode == "longest":
            self.cs = ContextStore(max_n=max_n, min_n=2)
            self.toks = self.cs.toks
            if use_ctx:
                self.cs.extend(prompt)
            else:
                self.toks.extend(int(x) for x in prompt)
        else:
            self.ix = OccIndex(max_n=max_n)
            self.toks = self.ix.toks
            self.ix.extend(prompt)

    # ---------------------------------------------------------------- proposing
    def _klen(self, strong):
        return self.k if (strong or self.kweak is None) else min(self.k, self.kweak)

    def _pick(self, occ, n):
        """which occurrence (end position) of the matched n-gram supplies the draft; None = do not use this order"""
        a = self.anchor
        self.picked_fwd = False
        if a is not None:
            i = bisect.bisect_left(occ, a)
            if i < len(occ):
                w = None if n >= self.n_glob else (self.w2 if n >= 2 else self.w1)
                if w is None or occ[i] - a < w:
                    self.picked_fwd = True
                    return occ[i]
        if n >= self.n_glob or (n >= 2 and self.glob2):
            return occ[-1]                                # as the baseline: most recent occurrence
        return None

    def propose(self, room=None):
        """the draft for the next pass, at most `room` tokens (room = tokens that may still be drafted)"""
        d, self.kind, self.pos = self._propose()
        if room is not None:
            d = d[:max(room, 0)]
        self.last_len = len(d)
        return d

    def _propose(self):
        toks, L = self.toks, len(self.toks)
        if self.mode == "longest":
            best, bn, kind, pos = [], 0, "none", None
            if self.use_ctx:
                for n in range(min(self.max_n, L), 1, -1):
                    e = self.cs.idx[n].get(tuple(toks[L - n:]))
                    if e is not None:
                        best, bn, kind, pos = toks[e + 1:e + 1 + self._klen(n >= self.n_glob)], n, "ngram", e + 1
                        break
            if self.store is not None:
                d, n, _, _ = self.store.draft(toks[-self.max_n:], self.k)
                if n > bn and len(d):
                    if self.kweak is not None and n < self.n_glob:
                        d = d[:self.kweak]
                    best, kind, pos = [int(x) for x in d], "store", None
            return best, kind, pos
        # ---- sync
        if self.ptr is not None:
            d = toks[self.ptr:self.ptr + self.k]
            if d:
                return d, "ptr", self.ptr
            self.ptr = None
        if self.expire is not None and self.anchor is not None and self.since > self.expire:
            self.anchor = None
        cn, cq, cfwd = 0, None, False
        for n in range(min(self.max_n, L), 0, -1):
            occ = self.ix.occurrences(n)
            if occ:
                q = self._pick(occ, n)
                if q is not None:
                    cn, cq, cfwd = n, q, self.picked_fwd
                    break
        sd, sn = [], 0
        if self.store is not None:
            sd, sn, _, _ = self.store.draft(toks[-self.max_n:], self.k)
            if sn < self.store_min_n or not len(sd):
                sd, sn = [], 0
        if cn and cn + self.ctx_bonus + (self.fwd_bonus if cfwd else 0) >= sn:
            return toks[cq + 1:cq + 1 + self._klen(cn >= self.n_glob)], "ngram", cq + 1
        if sn:
            d = [int(x) for x in sd[:self._klen(sn >= self.n_glob)]]
            if self.chain:                                       # store tokens that lead back into the context: keep copying
                tail = toks[-self.max_n:]
                for j in range(1, min(len(d), self.chain) + 1):
                    seq = tail + d[:j]
                    for n in range(min(self.max_n, len(seq)), self.n_glob - 1, -1):
                        occ = self.ix.idx[n].get(tuple(seq[-n:]))
                        if occ:
                            q = self._pick(occ, n)
                            if q is not None:
                                self.chain_j = j
                                return d[:j] + toks[q + 1:q + 1 + self.k - j], "chain", q + 1 - j
            return d, "store", None
        if self.anchor is not None:
            if self.since == 0 and self.first is not None:      # first pass after the divergence
                p = self.anchor + (1 if self.first == "rep" else 0)
                return toks[p:p + self._klen(False)], self.first, p
            if self.fallback == "ins":
                return toks[self.anchor:self.anchor + self._klen(False)], "ins", self.anchor
            if self.fallback == "rep":                          # as many source tokens replaced as the model has written
                p = self.anchor + self.novel
                return toks[p:p + self._klen(False)], "rep", p
        return [], "none", None

    # ---------------------------------------------------------------- feedback from the verification pass
    def accept(self, L, emitted):
        """L = accepted draft tokens of the last proposal; emitted = draft[:L] + [the model's own token] (possibly cut
        at EOS). Must be called once after every propose()."""
        st = self.kinds.setdefault(self.kind, [0, 0, 0])
        st[0] += 1; st[1] += self.last_len; st[2] += L
        if self.mode == "sync":
            n0 = len(self.toks)
            y = emitted[L] if len(emitted) > L else None
            p = self.pos
            if self.kind == "chain" and L <= self.chain_j:    # the store part was not passed: no copy position learned
                p = None
            copied = L - (self.chain_j if self.kind == "chain" else 0)
            self.novel += len(emitted)
            if p is not None and (L > 0 or self.kind == "ptr"):
                nxt = p + L                                   # source position that faces the model's own token
                self.run = (self.run if self.kind == "ptr" else 0) + copied
                if y is not None and nxt < n0 and self.toks[nxt] == y:
                    if self.anchor is not None:
                        self.last_anchor = self.anchor
                    self.ptr, self.anchor = nxt + 1, None     # still copying
                    self.run += 1
                elif self.home and self.run < self.home and (self.anchor if self.anchor is not None else self.last_anchor) is not None:
                    # a short borrowed phrase (e.g. from the instruction) ended: go back to the anchor in the source
                    self.ptr = None
                    self.anchor = self.anchor if self.anchor is not None else self.last_anchor
                    self.since += 1
                else:
                    self.ptr, self.anchor, self.since, self.novel = None, nxt, 0, 1
            elif self.anchor is not None:
                self.since += 1
            self.ix.extend(emitted)
        elif self.use_ctx:
            self.cs.extend(emitted)
        else:
            self.toks.extend(int(x) for x in emitted)


def replay(prompt, y, drafter, max_new=None):
    """Replay of the real loop against the known greedy output y. Returns (passes, drafted positions, [L per pass]).
    Emits exactly what decode() would: a pass with L accepted draft tokens emits min(L + 1, remaining) tokens."""
    T = len(y)
    max_new = T if max_new is None else max_new
    t, passes, drafted, Ls = 0, 0, 0, []
    while t < T:
        d = drafter.propose(max_new - t - 1)
        L = 0
        while L < len(d) and t + L < T and d[L] == y[t + L]:
            L += 1
        adv = min(L + 1, T - t)
        drafter.accept(L, y[t:t + adv])
        t += adv; passes += 1; drafted += len(d); Ls.append(L)
    return passes, drafted, Ls


def oracle_copy_replay(prompt, y, k, max_new=None):
    """Upper bound for ANY single-draft policy that copies from the running context: at every pass the draft is the
    k tokens after the context position whose continuation agrees longest with the true future output (the choice
    uses the future, so this is a bound, not a policy). Returns (passes, drafted positions, [L per pass])."""
    T = len(y)
    max_new = T if max_new is None else max_new
    toks = np.asarray(list(prompt) + list(y), dtype=np.int64)
    n0 = len(prompt)
    t, passes, drafted, Ls = 0, 0, 0, []
    while t < T:
        room = min(k, max_new - t - 1, T - t)
        best = 0
        if room > 0:
            cand = np.nonzero(toks[:n0 + t] == y[t])[0]              # copy sources: positions before the current end
            cur = n0 + t
            L = np.ones(len(cand), dtype=np.int64)
            alive = np.arange(len(cand))
            j = 1
            while len(alive) and j < room:
                src = cand[alive] + j
                ok = (src < cur) & (toks[np.minimum(src, cur - 1)] == toks[cur + j])   # only tokens that exist before the pass can be drafted
                alive = alive[ok]
                L[alive] += 1
                j += 1
            best = int(L.max()) if len(cand) else 0
        adv = min(best + 1, T - t)
        t += adv; passes += 1; drafted += room if room > 0 else 0; Ls.append(best)
    return passes, drafted, Ls


class NullDrafter:
    """proposes nothing: decode() with it is plain greedy decoding (one token per pass)"""
    kind, kinds = "none", {}

    def propose(self, room=None):
        return []

    def accept(self, L, emitted):
        pass


def decode(model, prompt, drafter, dev="cpu", eos=None, max_new=128, stats=None):
    """The real lossless loop with a drafter object (KV cache, one verification pass per step).
    Returns (generated tokens, passes, drafted positions, seconds in the model, seconds in drafting, [L per pass]).
    If `stats` is a dict it receives "pass_seconds" (model seconds of every pass; the first one reads the prompt)
    and "drafted" (draft length of every pass)."""
    import torch
    from hf_compat import crop_cache
    with torch.no_grad():
        full = list(prompt)
        cache, c = None, 0
        gen, passes, drafted, tm, td, Ls = [], 0, 0, 0.0, 0.0, []
        while len(gen) < max_new and (not gen or gen[-1] != eos):
            t0 = time.perf_counter()
            best = [int(x) for x in drafter.propose(max_new - len(gen) - 1)]
            t1 = time.perf_counter()
            tail = full[c:]
            out = model(torch.tensor([tail + best], device=dev), past_key_values=cache, use_cache=True)
            pred = out.logits[0, len(tail) - 1:].argmax(-1).tolist()
            L = 0
            while L < len(best) and pred[L] == best[L]:
                L += 1
            new = best[:L] + [pred[L]]
            if eos in new:
                new = new[:new.index(eos) + 1]
            keep = c + len(tail) + min(L, len(new))
            cache = crop_cache(out.past_key_values, c + len(tail) + len(best) - keep)
            c = keep
            full += new; gen += new
            t2 = time.perf_counter()
            drafter.accept(min(L, len(new)), new)
            passes += 1; drafted += len(best); Ls.append(L)
            t3 = time.perf_counter()
            td += (t1 - t0) + (t3 - t2); tm += t2 - t1
            if stats is not None:
                stats.setdefault("pass_seconds", []).append(t2 - t1); stats.setdefault("drafted", []).append(len(best))
    return gen, passes, drafted, tm, td, Ls
