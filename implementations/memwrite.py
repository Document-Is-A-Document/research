"""Learning by writing to memory (task q6): update the n-gram index of the two-level short-list model with new text
WITHOUT rebuilding it and without any gradient step, and undo the update exactly.

  build_index_counts(train, V)       -> IDX (bit-identical to escape_lm.build_index), CNT (the counts behind it)
  DeltaIndex(IDX, CNT, V, m_max)     .add(tokens, left_context)  .remove(tokens, left_context)  .overlay()
  batch_shortlists_ov(x, m, V, *IDX_with_merged_unigrams, *OV)    same outputs as escape_lm.batch_shortlists
  HeadMW(Head)                       the PyTorch model with a replaceable memory: .set_memory(IDX, OV=None)

Design.  The index of escape_lm.build_index holds, for every context of 1, 2 and 3 tokens, its successor tokens sorted by
count with log(count / context total).  The counts are those of ngram.KneserNey: raw 4-gram counts under 3-token
contexts; under shorter contexts the number of distinct left extensions (continuation counts), all derived from the
SET of 4-gram types.  So the whole index is a function of the multiset of 4-grams, and that is what the delta keeps:

  state   = sorted unique 4-grams of all added text (packed in one uint64 each) with their counts.
            add = merge counts, remove = subtract counts (exact inverse; removing everything leaves the main index).
  overlay = for every context whose successor list changes, the merged list (main + delta), cut to the m_max best
            successors, in the same layout as the main index.  A lookup searches the overlay first and falls through to
            the main index when the context is not there: one extra binary search in a small array per context length.
            Shorter contexts change only when the added text brings a 4-gram / 3-gram / 2-gram TYPE the main index did
            not have, so their overlays are small.

The merged lookup returns exactly what an index rebuilt from scratch on (old text + new text) returns for any m <= m_max
(tests/test_memwrite.py), up to 64-bit hash collisions of the n-gram keys, as everywhere in ngram.py.
"""
import numpy as np
import torch
from numba import njit, prange
from ngram import KneserNey, keys_at
from escape_lm import Head, batch_shortlists, _one
from tiny_infer import _key

_PU = np.uint64(0x9E3779B97F4A7C15)
_MU = np.uint64(0xBF58476D1CE4E5B9)


# ------------------------------------------------------------------------------------------------ main index + counts
def build_index_counts(train, V):
    """escape_lm.build_index (same arrays, same order) plus the counts it was computed from.
    CNT = {cn2, cn3, cn4: uint32 count of every successor entry; c1: int64[V] number of distinct 2-gram types ending
    in each token (orders the unigram fill); cbt: float64[V] sum of the level-2 counts by next token (the unigram
    log-share numerators)}."""
    kn = KneserNey(train, 4, V, keep_successors=True)
    IDX, CNT = [], {}
    for n in (2, 3, 4):
        ck, nt, cn = kn.succ[n]
        new = np.r_[True, ck[1:] != ck[:-1]]
        tot = np.add.reduceat(cn.astype(np.float64), np.flatnonzero(new))
        IDX += [ck, nt, np.log(cn / tot[np.cumsum(new) - 1]).astype(np.float32)]
        CNT[f"cn{n}"] = cn
    order_u = np.asarray(kn.top_unigrams, dtype=np.int32)
    cnt_by_tok = np.zeros(V)
    np.add.at(cnt_by_tok, kn.succ[2][1], kn.succ[2][2])
    IDX += [order_u, np.log(np.maximum(cnt_by_tok[order_u], 0.5) / cnt_by_tok.sum()).astype(np.float32)]
    k1 = keys_at(np.arange(V, dtype=np.int64), np.arange(V), 1)
    i = np.searchsorted(kn.G[1], k1)
    i[i == len(kn.G[1])] = 0
    CNT["c1"] = np.where(kn.G[1][i] == k1, kn.Cnt[1][i], 0).astype(np.int64)
    CNT["cbt"] = cnt_by_tok
    return IDX, CNT


# ------------------------------------------------------------------------------------------------------- delta index
@njit(cache=True)
def _hash_seq(buf, n):
    """ngram.keys_at for the n tokens in buf[:n] (oldest first)."""
    h = np.uint64(0)
    for j in range(n):
        h = h * _PU + (np.uint64(buf[j]) + np.uint64(1))
    h = h + np.uint64(n)
    h = h ^ (h >> np.uint64(31))
    h = h * _MU
    return h ^ (h >> np.uint64(29))


@njit(cache=True)
def _merge_level(toks, add, ck, nt, cn, m_max, V):
    """toks [G, n+1] (rows unique, sorted lexicographically): n context tokens and a next token; add[G] > 0: count to add.
    For every context in toks: main successors (ck, nt, cn) merged with the additions, the m_max best by merged count
    (ties: ascending key of the (n+1)-gram, the order ngram.KneserNey produces).  Returns overlay context key / token /
    count / context total per kept entry, is_new[G] (the gram was not in the main index), and the number of main
    entries read."""
    G, n1 = toks.shape
    n = n1 - 1
    # pass 1: contexts, their ranges in the main index, output size
    ng = 0
    for g in range(G):
        same = g > 0
        if same:
            for j in range(n):
                if toks[g, j] != toks[g - 1, j]:
                    same = False
                    break
        if not same:
            ng += 1
    gstart = np.empty(ng + 1, dtype=np.int64)
    glo = np.empty(ng, dtype=np.int64)
    ghi = np.empty(ng, dtype=np.int64)
    gkey = np.empty(ng, dtype=np.uint64)
    buf = np.zeros(n1, dtype=np.int64)
    k = 0
    size = 0
    read = 0
    for g in range(G):
        same = g > 0
        if same:
            for j in range(n):
                if toks[g, j] != toks[g - 1, j]:
                    same = False
                    break
        if not same:
            gstart[k] = g
            for j in range(n):
                buf[j] = toks[g, j]
            q = _hash_seq(buf, n)
            lo = np.searchsorted(ck, q)
            hi = lo
            while hi < ck.shape[0] and ck[hi] == q:
                hi += 1
            glo[k] = lo; ghi[k] = hi; gkey[k] = q
            read += hi - lo
            k += 1
    gstart[ng] = G
    for k in range(ng):
        size += min(m_max, (ghi[k] - glo[k]) + (gstart[k + 1] - gstart[k]))
    ock = np.empty(size, dtype=np.uint64)
    ont = np.empty(size, dtype=np.int32)
    ocn = np.empty(size, dtype=np.int64)
    otot = np.empty(size, dtype=np.float64)
    is_new = np.zeros(G, dtype=np.bool_)
    stamp = np.full(V, -1, dtype=np.int64)
    where = np.zeros(V, dtype=np.int64)
    mt = np.zeros(V, dtype=np.int64)
    mc = np.zeros(V, dtype=np.int64)
    mk = np.zeros(V, dtype=np.uint64)
    out = 0
    for k in range(ng):
        L = 0
        for i in range(glo[k], ghi[k]):
            w = nt[i]
            stamp[w] = k; where[w] = L; mt[L] = w; mc[L] = cn[i]
            L += 1
        for g in range(gstart[k], gstart[k + 1]):
            w = toks[g, n]
            if stamp[w] == k:
                mc[where[w]] += add[g]
            else:
                stamp[w] = k; where[w] = L; mt[L] = w; mc[L] = add[g]
                is_new[g] = True
                L += 1
        total = 0.0
        for j in range(n):
            buf[j] = toks[gstart[k], j]
        for i in range(L):
            total += mc[i]
            buf[n] = mt[i]
            mk[i] = _hash_seq(buf, n1)
        o1 = np.argsort(mk[:L])
        o2 = np.argsort(-mc[:L][o1], kind="mergesort")
        for r in range(min(L, m_max)):
            i = o1[o2[r]]
            ock[out] = gkey[k]; ont[out] = mt[i]; ocn[out] = mc[i]; otot[out] = total
            out += 1
    return ock[:out], ont[:out], ocn[:out], otot[:out], is_new, read


def _sort_overlay(ock, ont, ocn, otot):
    """contexts into ascending key order (entries of one context stay in their order, best first)."""
    o = np.argsort(ock, kind="stable")
    return ock[o], ont[o], np.log(ocn[o] / otot[o]).astype(np.float32)


class DeltaIndex:
    """Text written on top of a main index.  IDX, CNT from build_index_counts (the main index is never modified)."""

    def __init__(self, IDX, CNT, V, m_max=64):
        assert V <= 65536
        self.IDX, self.CNT, self.V, self.m_max = IDX, CNT, V, m_max
        self.g = np.zeros(0, dtype=np.uint64)             # packed 4-grams of the added text, sorted, unique
        self.c = np.zeros(0, dtype=np.int64)              # their counts
        self.tokens = 0
        self.stats = {}

    @staticmethod
    def _grams(tokens, left_context):
        t = np.asarray(tokens)
        if left_context is not None and len(left_context):
            t = np.concatenate([np.asarray(left_context)[-3:].astype(t.dtype), t])
        t = t.astype(np.uint64)
        if len(t) < 4:
            return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64)
        p = (t[:-3] << np.uint64(48)) | (t[1:-2] << np.uint64(32)) | (t[2:-1] << np.uint64(16)) | t[3:]
        u, c = np.unique(p, return_counts=True)
        return u, c.astype(np.int64)

    def _merge(self, u, c):
        if len(self.g) == 0 and (c > 0).all():
            self.g, self.c = u, c
            return
        ug, inv = np.unique(np.concatenate([self.g, u]), return_inverse=True)
        cc = np.zeros(len(ug), dtype=np.int64)
        np.add.at(cc, inv, np.concatenate([self.c, c]))
        assert cc.min() >= 0, "removing text that was not added"
        keep = cc > 0
        self.g, self.c = ug[keep], cc[keep]

    def add(self, tokens, left_context=None):
        """Write `tokens` to the memory.  left_context: the (up to 3) tokens that precede them in the stream; with the
        tail of the old text there, main + delta equals the index of the concatenated stream.  Without it the first
        three tokens are context only (as at the start of any stream in ngram.KneserNey)."""
        self._merge(*self._grams(tokens, left_context))
        self.tokens += len(tokens)

    def remove(self, tokens, left_context=None):
        """Exact inverse of add(tokens, left_context)."""
        u, c = self._grams(tokens, left_context)
        self._merge(u, -c)
        self.tokens -= len(tokens)

    def overlay(self, weight=1):
        """-> (uni, uls, OV): merged unigram fill (replaces IDX[9], IDX[10]) and OV = [ck2, nt2, ls2, ck3, nt3, ls3,
        ck4, nt4, ls4] of the contexts whose successor lists differ from the main index.
        weight (integer >= 1, default 1 = the index of old + new text): every count the written text contributes is
        multiplied by it, so that a small text is not outvoted by a large main index (weight 1 is the exact merge;
        other weights are a trade-off between the new text and the old one, still undone exactly by remove())."""
        ck2, nt2, _, ck3, nt3, _, ck4, nt4, _, _, _ = self.IDX
        C, V, mm = self.CNT, self.V, self.m_max
        w = int(weight)
        assert w >= 1
        m16 = np.uint64(0xFFFF)
        g4 = self.g
        t4 = np.stack([(g4 >> np.uint64(s)) & m16 for s in (48, 32, 16, 0)], 1).astype(np.int64).reshape(-1, 4)
        k4, n4, c4, T4, new4, r4 = _merge_level(t4, self.c * w, ck4, nt4, C["cn4"], mm, V)
        u3, a3 = np.unique(g4[new4] & np.uint64(0xFFFFFFFFFFFF), return_counts=True)
        t3 = np.stack([(u3 >> np.uint64(s)) & m16 for s in (32, 16, 0)], 1).astype(np.int64).reshape(-1, 3)
        k3, n3, c3, T3, new3, r3 = _merge_level(t3, a3.astype(np.int64) * w, ck3, nt3, C["cn3"], mm, V)
        u2, a2 = np.unique(u3[new3] & np.uint64(0xFFFFFFFF), return_counts=True)
        t2 = np.stack([(u2 >> np.uint64(s)) & m16 for s in (16, 0)], 1).astype(np.int64).reshape(-1, 2)
        k2, n2, c2, T2, new2, r2 = _merge_level(t2, a2.astype(np.int64) * w, ck2, nt2, C["cn2"], mm, V)
        c1 = C["c1"] + w * np.bincount((u2[new2] & m16).astype(np.int64), minlength=V)
        cbt = C["cbt"] + w * np.bincount((u2 & m16).astype(np.int64), weights=a2.astype(np.float64), minlength=V)
        k1 = keys_at(np.arange(V, dtype=np.int64), np.arange(V), 1)
        o = np.lexsort((k1, -c1))
        uni = o[c1[o] > 0].astype(np.int32)
        uls = np.log(np.maximum(cbt[uni], 0.5) / cbt.sum()).astype(np.float32)
        OV = [*_sort_overlay(k2, n2, c2, T2), *_sort_overlay(k3, n3, c3, T3), *_sort_overlay(k4, n4, c4, T4)]
        self.stats = {"added_tokens": int(self.tokens), "delta_4gram_types": int(len(g4)),
                      "new_4gram_types": int(new4.sum()), "new_3gram_types": int(new3.sum()), "new_2gram_types": int(new2.sum()),
                      "overlay_contexts_by_context_length_1_2_3": [int(len(np.unique(k))) for k in (k2, k3, k4)],
                      "overlay_entries_by_context_length_1_2_3": [int(len(k2)), int(len(k3)), int(len(k4))],
                      "main_entries_read_by_context_length_1_2_3": [int(r2), int(r3), int(r4)],
                      "overlay_bytes": int(sum(a.nbytes for a in OV) + uni.nbytes + uls.nbytes),
                      "delta_state_bytes": int(self.g.nbytes + self.c.nbytes)}
        return uni, uls, OV


def materialize(IDX, overlay):
    """Main index + overlay as ONE plain index (the 11 arrays of escape_lm.build_index), for code that only knows the
    plain layout (other model classes, the compiled decoding engines).  Contexts of the overlay keep at most m_max
    successors, so lookups agree with the overlay path for m <= m_max.  Costs a copy of the main index."""
    uni, uls, OV = overlay
    out = []
    for lev in range(3):
        ck, nt, ls = IDX[3 * lev:3 * lev + 3]
        ok, ot, ol = OV[3 * lev:3 * lev + 3]
        if len(ok) == 0:
            out += [ck, nt, ls]
            continue
        i = np.searchsorted(ok, ck)
        i[i == len(ok)] = 0
        keep = ok[i] != ck                                     # main entries of contexts the overlay does not replace
        k = np.concatenate([ck[keep], ok])
        o = np.argsort(k, kind="stable")                       # contexts ascending; entries of a context stay in order
        out += [k[o], np.concatenate([nt[keep], ot])[o], np.concatenate([ls[keep], ol])[o]]
    return out + [uni, uls]


def empty_overlay():
    z = lambda dt: np.zeros(0, dtype=dt)
    return [z(np.uint64), z(np.int32), z(np.float32)] * 3


# ------------------------------------------------------------------------------------------------------------ lookup
@njit(cache=True)
def _one_ov(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
            ok2, ot2, ol2, ok3, ot3, ol3, ok4, ot4, ol4, stamp, sid, cand, feat, lev):
    """escape_lm._one with an overlay: a context found in the overlay is read there, otherwise in the main index.
    Returns the number of context lengths answered by the overlay."""
    c = 0
    hits = 0
    for n in (3, 2, 1):
        if t - n + 1 < 0:
            continue
        if n == 3:
            ck, nt, ls, ok = ck4, nt4, ls4, ok4
        elif n == 2:
            ck, nt, ls, ok = ck3, nt3, ls3, ok3
        else:
            ck, nt, ls, ok = ck2, nt2, ls2, ok2
        q = _key(toks, t, n)
        i = np.searchsorted(ok, q)
        if i < ok.shape[0] and ok[i] == q:
            hits += 1
            if n == 3:
                ck, nt, ls = ok4, ot4, ol4
            elif n == 2:
                ck, nt, ls = ok3, ot3, ol3
            else:
                ck, nt, ls = ok2, ot2, ol2
        else:
            i = np.searchsorted(ck, q)
        lo = i
        while i < ck.shape[0] and ck[i] == q and i < lo + m:
            w = nt[i]
            if stamp[w] != sid:
                stamp[w] = sid
                cand[c] = w; feat[c] = ls[i]; lev[c] = n
                c += 1
                if c >= m:
                    return hits
            i += 1
    for i in range(uni.shape[0]):
        w = uni[i]
        if stamp[w] != sid:
            stamp[w] = sid
            cand[c] = w; feat[c] = uls[i]; lev[c] = 0
            c += 1
            if c >= m:
                return hits
    return hits


@njit(parallel=True, cache=True)
def batch_shortlists_ov(x, m, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
                        ok2, ot2, ol2, ok3, ot3, ol3, ok4, ot4, ol4):
    """escape_lm.batch_shortlists over main index + overlay (uni, uls: the MERGED unigram fill)."""
    B, T_ = x.shape
    cand = np.zeros((B, T_, m), dtype=np.int64); feat = np.zeros((B, T_, m), dtype=np.float32)
    lev = np.zeros((B, T_, m), dtype=np.int64)
    for b in prange(B):
        stamp = np.full(V, -1, dtype=np.int64)
        for t in range(T_):
            _one_ov(x[b], t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
                    ok2, ot2, ol2, ok3, ot3, ol3, ok4, ot4, ol4, stamp, t, cand[b, t], feat[b, t], lev[b, t])
    return cand, feat, lev


@njit(cache=True)
def stream_shortlists(x, m, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """single-thread lookup of every position of a 1-D stream with the unchanged escape_lm._one (timing reference)."""
    n = x.shape[0]
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    stamp = np.full(V, -1, dtype=np.int64)
    acc = 0
    for t in range(3, n):
        _one(x, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand, feat, lev)
        acc += cand[0]
    return acc


@njit(cache=True)
def stream_shortlists_ov(x, m, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
                         ok2, ot2, ol2, ok3, ot3, ol3, ok4, ot4, ol4):
    """single-thread lookup of every position of a 1-D stream through main index + overlay; returns a checksum and the
    number of context lookups answered by the overlay."""
    n = x.shape[0]
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    stamp = np.full(V, -1, dtype=np.int64)
    acc = 0
    hits = 0
    for t in range(3, n):
        hits += _one_ov(x, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
                        ok2, ot2, ol2, ok3, ot3, ol3, ok4, ot4, ol4, stamp, t, cand, feat, lev)
        acc += cand[0]
    return acc, hits


# ------------------------------------------------------------------------------------------------------------- model
class HeadMW(Head):
    """escape_lm.Head whose memory can be swapped without touching a weight.  set_memory(IDX) replaces the index;
    set_memory(IDX, (uni, uls, OV)) reads IDX through an overlay.  logp() is Head.logp with that lookup."""

    def set_memory(self, IDX, overlay=None):
        self.IDX = IDX
        self.OVL = overlay

    def shortlists(self, x):
        ovl = getattr(self, "OVL", None)
        if ovl is None:
            return batch_shortlists(x, self.m, self.V, *self.IDX)
        uni, uls, OV = ovl
        return batch_shortlists_ov(x, self.m, self.V, *self.IDX[:9], uni, uls, *OV)

    def logp(self, x, y):
        cand, feat, lev = self.shortlists(x.numpy())
        cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
        h = self.lm.hidden(x)
        z = h @ self.lm.emb.weight.t()
        zc = z.gather(2, cand) + self.a * feat + self.off[lev]
        e = self.esc(h)
        head = torch.log_softmax(torch.cat([zc, e], -1), -1)
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        lp_in = (head[..., :self.m] * hit).sum(-1)
        zt = z.scatter(2, cand, float("-inf"))
        lt = torch.log_softmax(zt, -1)
        lp_tail = head[..., self.m] + lt.gather(2, y[..., None])[..., 0]
        lp = torch.where(in_sl, lp_in, lp_tail)
        with torch.no_grad():
            bh, bi = head[..., :self.m].max(-1)
            head_tok = cand.gather(2, bi[..., None])[..., 0]
            need_tail = head[..., self.m] > bh
            tail_best_lp, tail_tok = lt.max(-1)
            exact_tok = torch.where(need_tail & (head[..., self.m] + tail_best_lp > bh), tail_tok, head_tok)
        return lp, in_sl, head[..., self.m].exp(), head_tok, exact_tok, need_tail

    @torch.no_grad()
    def full_logprobs(self, x):
        """log P(w | context) for every token w at every position, [B, T, V] (for tests: sums to 1)."""
        cand, feat, lev = self.shortlists(x.numpy())
        cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
        h = self.lm.hidden(x)
        z = h @ self.lm.emb.weight.t()
        zc = z.gather(2, cand) + self.a * feat + self.off[lev]
        head = torch.log_softmax(torch.cat([zc, self.esc(h)], -1), -1)
        lt = torch.log_softmax(z.scatter(2, cand, float("-inf")), -1)
        out = head[..., self.m:] + lt
        return out.scatter(2, cand, head[..., :self.m])


# ------------------------------------------------------------------ count tail that is written too ("memory-ready" model)
# escape_tail_lm.TailHead replaces the network's own softmax over the tokens outside the short list by a Kneser-Ney
# bigram distribution computed from the index text.  Then EVERY part of the output that is not the ranking of the m
# candidates is a function of counts, and writing text updates all of it: successor lists (overlay above) and the tail
# table (below).  The tail table is a function of the V x V matrix of bigram counts, which is additive over texts.

def bigram_pairs(tokens, V, left_context=None):
    """V x V matrix of raw bigram counts [context, word] of a token stream (int64).  left_context: the token before the
    stream, so that pairs(old) + pairs(new, left_context=old) == pairs(old + new)."""
    t = np.asarray(tokens)
    if left_context is not None and len(left_context):
        t = np.concatenate([np.asarray(left_context)[-1:].astype(t.dtype), t])
    out = np.zeros(V * V, dtype=np.int64)
    for i in range(0, len(t) - 1, 20_000_000):                # chunks: no multi-GB temporaries for 2e8 tokens
        c = t[i:i + 20_000_001].astype(np.int64)
        out += np.bincount(c[:-1] * V + c[1:], minlength=V * V)
    return out.reshape(V, V)


def tail_table_from_pairs(pair, K):
    """escape_tail_lm.build_tail_table(tok, V, 'bigram', K) from the bigram count matrix instead of the tokens
    (same arithmetic, same arrays; tested)."""
    V = pair.shape[0]
    K = min(int(K), V)
    n1, n2 = int((pair == 1).sum()), int((pair == 2).sum())
    D2 = n1 / (n1 + 2 * n2) if n1 + n2 > 0 else 0.5
    c1 = (pair > 0).sum(0).astype(np.int64)
    m1, m2 = int((c1 == 1).sum()), int((c1 == 2).sum())
    D1 = m1 / (m1 + 2 * m2) if m1 + m2 > 0 else 0.5
    T1, U1 = float(c1.sum()), float((c1 > 0).sum())
    p1 = (np.maximum(c1 - D1, 0) + D1 * U1 / V) / T1
    T2 = pair.sum(1).astype(np.float64); U2 = (pair > 0).sum(1).astype(np.float64)
    seen = T2 > 0
    bow = np.where(seen, D2 * U2 / np.maximum(T2, 1.0), 1.0)
    rowptr = np.zeros(V + 1, dtype=np.int64); rowptr[1:] = np.cumsum(U2.astype(np.int64))
    col = np.zeros(int(rowptr[-1]), dtype=np.int32); val = np.zeros(int(rowptr[-1]), dtype=np.float64)
    top = np.zeros((V, K), dtype=np.int32)
    for c in range(V):
        row = pair[c]
        nz = np.flatnonzero(row)
        v = (row[nz] - D2) / T2[c] if len(nz) else np.zeros(0)
        col[rowptr[c]:rowptr[c + 1]] = nz; val[rowptr[c]:rowptr[c + 1]] = v
        q = bow[c] * p1
        q[nz] += v
        if K < V:
            part = np.argpartition(-q, K - 1)[:K]
        else:
            part = np.arange(V)
        top[c] = part[np.argsort(-q[part], kind="stable")]
    return rowptr, col, val, bow, p1, top


from escape_tail_lm import TailHead, batch_tail  # noqa: E402


class TailHeadMW(TailHead):
    """escape_tail_lm.TailHead (count tail, learned escape) with a replaceable memory:
    set_memory(IDX, overlay=None, TAB=None).  logp() is TailHead.logp with that lookup."""

    def set_memory(self, IDX, overlay=None, TAB=None):
        self.IDX, self.OVL = IDX, overlay
        if TAB is not None:
            assert TAB[5].shape[1] >= min(self.m + 1, self.V)
            self.TAB = TAB

    def shortlists(self, x):
        ovl = getattr(self, "OVL", None)
        if ovl is None:
            return batch_shortlists(x, self.m, self.V, *self.IDX)
        uni, uls, OV = ovl
        return batch_shortlists_ov(x, self.m, self.V, *self.IDX[:9], uni, uls, *OV)

    def logp(self, x, y):
        assert not self.fixed_mass
        m = self.m
        xn = x.numpy()
        cand, feat, lev = self.shortlists(xn)
        lqy, mass, ttok, lqt = batch_tail(xn, y.numpy(), cand, *self.TAB)
        cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
        lqy, mass, ttok, lqt = (torch.from_numpy(v) for v in (lqy, mass, ttok, lqt))
        tailmass = (1.0 - mass).clamp_min(1e-300)
        h = self.lm.hidden(x)
        zc = (self.lm.emb(cand) * h[:, :, None, :]).sum(-1) + self.a * feat + self.off[lev]
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        head = torch.log_softmax(torch.cat([zc, self.esc(h)], -1), -1)
        lc, lesc = head[..., :m], head[..., m]
        ltm = tailmass.log()
        lp_tail = lesc + (lqy - ltm).float()
        tail_best = lesc + (lqt - ltm).float()
        lp_in = (lc * hit).sum(-1)
        lp = torch.where(in_sl, lp_in, lp_tail)
        with torch.no_grad():
            bh, bi = lc.max(-1)
            head_tok = cand.gather(2, bi[..., None])[..., 0]
            tail_wins = tail_best > bh
            exact_tok = torch.where(tail_wins, ttok, head_tok)
        return {"lp": lp, "in_sl": in_sl, "pesc": lesc.exp(), "head_tok": head_tok, "exact_tok": exact_tok,
                "tail_wins": tail_wins, "lc": lc, "cand": cand, "lesc": lesc, "lp_tail_y": lp_tail}


# ------------------------------------------------------------------------ several memories read by one network, mixed
@njit(cache=True)
def _mix(L, g, hard):
    K, T = L.shape
    S = np.zeros(K)
    out = np.empty(T)
    for t in range(T):
        if hard:
            out[t] = L[np.argmax(S), t]
        else:
            smax = S.max(); mx = L[:, t].max()
            num = 0.0; den = 0.0
            for k in range(K):
                w = np.exp(S[k] - smax)
                den += w; num += w * np.exp(L[k, t] - mx)
            out[t] = mx + np.log(num / den)
        for k in range(K):
            S[k] = g * S[k] + L[k, t]
    return out


def mix_memories(lps, W, hard=False):
    """lps: per-token log-probabilities of the SAME token stream under K memories (the same network reading K different
    indexes).  Returns the log-probabilities of the mixture  P(x_t) = sum_k w_k(t) P_k(x_t),
    w_k(t) ~ exp(sum_{s<t} g^(t-1-s) log P_k(x_s)),  g = 1 - 1/W  (hard=True: the single best memory so far instead).
    The weights at t depend on tokens before t only, so the mixture is causal and a proper distribution."""
    return _mix(np.ascontiguousarray(np.stack(lps), dtype=np.float64), 1.0 - 1.0 / W, hard)
