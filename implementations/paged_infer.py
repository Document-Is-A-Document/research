"""Single-stream compiled decoding of the two-level model with a PAGED successor index (worker n6).

generate_escape_paged() is tiny_infer.generate_escape with two changes:
  * the candidate list comes from paged_index.paged_one over the groups that are loaded now;
  * every `block` tokens the working set is re-selected from the tokens before the block (the online, one-block
    versions of topic_shards.window_vectors and topic_shards.select_blocks: same arithmetic in the same order, so the
    sets are identical to the precomputed ones; tests/test_paged_infer.py).
Loading a shard from disk is NOT simulated: every shard table is in memory here and "loaded" only means "consulted".
The time of the selection itself (K x r multiply-adds and a sort, once per block) is inside the measured loop.
"""
import numpy as np
from numba import njit
from tiny_infer import step
from paged_index import paged_one


@njit(cache=True)
def window_vector(buf, lo, hi, idf, P, cnt, q):
    """q[:] = unit LSA vector of the tokens buf[lo:hi] (zeros if the window is empty); cnt is an all-zero scratch
    array of length V and is all-zero again on return. Same accumulation order as topic_shards.window_vectors."""
    for p in range(lo, hi):
        cnt[buf[p]] += 1
    q[:] = 0.0
    for p in range(lo, hi):
        w = buf[p]
        if cnt[w] > 0:
            q += np.log1p(float(cnt[w])) * idf[w] * P[w]
            cnt[w] = -cnt[w]
    for p in range(lo, hi):
        cnt[buf[p]] = 0
    nrm = np.sqrt((q * q).sum())
    if nrm > 0:
        q /= nrm


@njit(cache=True)
def select_step(q32, C, shard_tokens, budget, keep, cur, wide, first):
    """one step of topic_shards.select_blocks: updates the loaded flags `cur` in place."""
    K = C.shape[0]
    order = np.argsort(-np.dot(C, q32), kind="mergesort")
    if keep > 1.0 and not first:
        wide[:] = False
        used = 0
        for k in order:
            t = shard_tokens[k]
            if used + t <= keep * budget:
                wide[k] = True; used += t
                if used >= 0.98 * keep * budget:
                    break
        used = 0
        for k in range(K):
            if cur[k]:
                if wide[k]:
                    used += shard_tokens[k]
                else:
                    cur[k] = False
        for k in order:
            if used >= 0.98 * budget:
                break
            if (not cur[k]) and used + shard_tokens[k] <= budget:
                cur[k] = True; used += shard_tokens[k]
    else:
        cur[:] = False
        used = 0
        for k in order:
            t = shard_tokens[k]
            if used + t <= budget:
                cur[k] = True; used += t
                if used >= 0.98 * budget:
                    break


@njit(cache=True)
def generate_escape_paged(buf, base, hp, n_prompt, n_new, m, tail_mode,
                          emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, heads,
                          esc_w, esc_b, a, off,
                          block, W, reset_abs, idf, P, C, shard_tokens, budget, keep, cur, first, fixed,
                          CK1, NW1, CN1, OFF1, CK2, NW2, CN2, OFF2, CK3, NW3, CN3, OFF3, uni, uls):
    """Greedy decoding of n_new tokens after the prompt buf[hp : hp + n_prompt].
    buf       history + prompt + room for the new tokens; buf[i] is stream position base + i. The network sees the
              prompt and the generated tokens only (as tiny_infer.generate_escape); the pager sees the history too.
    cur       bool[K], the shards loaded for the block that holds the first predicted position (updated in place);
              first = True if no selection has been made yet for this stream (the next one is then not sticky).
    budget    token budget of the selected shards; budget < 0 = never re-select (fixed set: cur and `fixed`).
    reset_abs stream position at which the selection window restarts (the last article heading), or 0.
    tail_mode as in generate_escape: 0 exact greedy, 1 always the tail, 2 never the tail.
    Returns (tokens of prompt + continuation, tail evaluations, re-selections, table rows read)."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    K = C.shape[0]
    toks = np.zeros(n_prompt + n_new, dtype=np.int64)
    toks[:n_prompt] = buf[hp:hp + n_prompt]
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    acc = np.zeros(V, dtype=np.int64); touched = np.zeros(V, dtype=np.int64); comp = np.zeros(V, dtype=np.int64)
    cnt = np.zeros(V, dtype=np.int64)
    q = np.zeros(P.shape[1], dtype=np.float64)
    wide = np.zeros(K, dtype=np.bool_)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    groups = np.zeros(K + fixed.shape[0], dtype=np.int64)
    nfix = fixed.shape[0]
    groups[:nfix] = fixed
    ng = nfix
    for k in range(K):
        if cur[k]:
            groups[ng] = k; ng += 1
    h = np.zeros(d, dtype=np.float32)
    tails = 0; resel = 0; rows = 0
    last_block = (base + hp + n_prompt) // block           # block of the first predicted position: set given by the caller
    for t in range(n_prompt):
        h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
    for t in range(n_prompt - 1, n_prompt + n_new - 1):
        if t >= n_prompt:
            h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        p_abs = base + hp + t + 1                           # stream position of the token to predict
        j = p_abs // block
        if j != last_block and budget >= 0:
            end = j * block
            start = max(end - W, reset_abs, base)
            window_vector(buf, start - base, end - base, idf, P, cnt, q)
            select_step(q.astype(np.float32), C, shard_tokens, budget, keep, cur, wide, first)
            first = False
            ng = nfix
            for k in range(K):
                if cur[k]:
                    groups[ng] = k; ng += 1
            resel += 1
        last_block = j
        rows += paged_one(toks, t, m, V, groups, ng, CK1, NW1, CN1, OFF1, CK2, NW2, CN2, OFF2, CK3, NW3, CN3, OFF3,
                          uni, uls, acc, touched, comp, stamp, t, cand, feat, lev)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = np.dot(emb[cand[i]], h) + a * feat[i] + off[lev[i]]
            if v > bv:
                bv, best = v, cand[i]
        e = np.dot(esc_w, h) + esc_b
        if (e > bv and tail_mode == 0) or tail_mode == 1:
            tails += 1
            z = np.dot(emb, h)
            for i in range(m):
                z[cand[i]] = np.float32(-1e30)
            tb = np.argmax(z)
            zmax = z[tb]
            lse = zmax + np.log(np.exp(z - zmax).sum())
            if e > bv and e + zmax - lse > bv:
                best = tb
        toks[t + 1] = best
        buf[hp + t + 1] = best
    return toks, tails, resel, rows
