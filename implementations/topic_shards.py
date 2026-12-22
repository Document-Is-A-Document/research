"""Topic shards for a paged n-gram index (worker n6): cluster the articles of the index portion of a token stream,
and rank the shards causally from the tokens that precede a position.

Representation (all of it is "selector state" that must stay in RAM and is charged to the RAM budget):
  idf[V]          log(N_articles / document frequency) of every token
  P[V, r]         LSA projection (right singular vectors of the tf-idf article-term matrix, tf = log(1 + count))
  C[K, r]         unit-length shard centroids in the projected space
A context window with token counts c gets the vector q = normalise( sum_w log(1 + c_w) * idf_w * P[w] ) and the shard
scores are C @ q (cosine). Nothing here looks at the token being predicted or at later tokens.
"""
import numpy as np
from numba import njit


def article_term_counts(tok, bounds, V):
    """dense [n_articles, V] float32 matrix of token counts per article; bounds = n_articles + 1 offsets."""
    A = np.zeros((len(bounds) - 1, V), dtype=np.float32)
    for i in range(len(bounds) - 1):
        A[i] = np.bincount(tok[bounds[i]:bounds[i + 1]], minlength=V)
    return A


def lsa(A, r, seed=0, n_iter=4):
    """tf-idf + randomized truncated SVD. Returns idf[V], P[V, r], X[n, r] (unit rows)."""
    n, V = A.shape
    df = (A > 0).sum(0)
    idf = np.log(n / np.maximum(df, 1.0)).astype(np.float32)
    M = np.log1p(A) * idf
    M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(M.T @ (M @ rng.standard_normal((V, r + 16)).astype(np.float32)))[0]
    for _ in range(n_iter):
        Q = np.linalg.qr(M.T @ (M @ Q))[0]
    B = M @ Q                                           # [n, r+16]
    _, _, Vt = np.linalg.svd(B, full_matrices=False)
    P = (Q @ Vt.T)[:, :r].astype(np.float32)            # [V, r]
    X = M @ P
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    return idf, P, X.astype(np.float32)


def spherical_kmeans(X, K, seed=0, iters=25):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), size=K, replace=False)].copy()
    for _ in range(iters):
        a = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 4096):
            a[i:i + 4096] = (X[i:i + 4096] @ C.T).argmax(1)
        S = np.zeros_like(C)
        np.add.at(S, a, X)
        nrm = np.linalg.norm(S, axis=1)
        dead = nrm < 1e-9
        S[dead] = X[rng.choice(len(X), size=int(dead.sum()), replace=False)]
        C = S / np.linalg.norm(S, axis=1, keepdims=True)
    for i in range(0, len(X), 4096):
        a[i:i + 4096] = (X[i:i + 4096] @ C.T).argmax(1)
    return a


def split_oversize(X, tokens, assign, cap, seed=0):
    """bisect (2-means) every cluster whose token total exceeds cap until none does (single articles are left alone)."""
    rng = np.random.default_rng(seed)
    assign = assign.copy()
    nxt = int(assign.max()) + 1
    todo = [k for k in range(nxt) if tokens[assign == k].sum() > cap]
    while todo:
        k = todo.pop()
        idx = np.flatnonzero(assign == k)
        if len(idx) < 2 or tokens[idx].sum() <= cap:
            continue
        sub = spherical_kmeans(X[idx], 2, seed=int(rng.integers(1 << 30)), iters=8)
        if sub.min() == sub.max():                      # degenerate: split by order
            sub = (np.arange(len(idx)) % 2)
        assign[idx[sub == 1]] = nxt
        todo += [k, nxt]
        nxt += 1
    # renumber densely
    _, assign = np.unique(assign, return_inverse=True)
    return assign


def centroids(X, assign):
    K = int(assign.max()) + 1
    S = np.zeros((K, X.shape[1]), dtype=np.float64)
    np.add.at(S, assign, X)
    return (S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)).astype(np.float32)


@njit(cache=True)
def window_vectors(stream, block, W, idf, P, reset_at):
    """Q[j] = unit LSA vector of the tokens stream[max(64j - W, r_j) : 64j], where r_j is the last position in
    reset_at that is <= 64j (pass an empty array for no resets). Block j = predicted positions [block*j, block*(j+1)).
    Strictly causal: Q[j] depends only on tokens before position block*j."""
    V, r = P.shape
    nb = (len(stream) + block - 1) // block
    Q = np.zeros((nb, r), dtype=np.float32)
    cnt = np.zeros(V, dtype=np.int64)
    lo = 0; hi = 0                                       # current window [lo, hi)
    ri = 0
    for j in range(nb):
        end = j * block
        start = max(0, end - W)
        while ri < len(reset_at) and reset_at[ri] <= end:
            ri += 1
        if ri > 0 and reset_at[ri - 1] > start:
            start = reset_at[ri - 1]
        while hi < end:
            cnt[stream[hi]] += 1; hi += 1
        while lo < start:
            cnt[stream[lo]] -= 1; lo += 1
        q = np.zeros(r, dtype=np.float64)
        for p in range(lo, hi):                          # every distinct token once: handle on first occurrence
            w = stream[p]
            if cnt[w] > 0:
                q += np.log1p(float(cnt[w])) * idf[w] * P[w]
                cnt[w] = -cnt[w]                         # mark as used
        for p in range(lo, hi):
            w = stream[p]
            if cnt[w] < 0:
                cnt[w] = -cnt[w]
        nrm = np.sqrt((q * q).sum())
        if nrm > 0:
            Q[j] = (q / nrm).astype(np.float32)
    return Q


def greedy_fill(order, shard_tokens, budget):
    """shards in the given order, each added if it still fits in the token budget (so a large shard is skipped and
    the next ones are tried); stops once the budget is 98% used or after scanning 4x the expected number."""
    out, used = [], 0
    for k in order:
        t = shard_tokens[k]
        if used + t <= budget:
            out.append(int(k)); used += int(t)
            if used >= 0.98 * budget:
                break
    return out, used


def max_shards_in_budget(shard_tokens, budget):
    """upper bound on how many shards a token budget can hold (the smallest ones first)."""
    return int(np.searchsorted(np.cumsum(np.sort(shard_tokens)), budget, "right")) + 1


@njit(cache=True)
def select_blocks(Q, C, shard_tokens, budget, keep, smax):
    """Working set for every block, in stream order. Shards are ranked by cosine score C @ Q[j] (ties: lower shard id).
    keep <= 1: stateless. The set is the ranking's prefix, each shard added if it still fits in the token budget,
               stopping once 98% of the budget is used.
    keep > 1:  sticky (a cache with hysteresis). A loaded shard stays while it is inside the set that the same rule
               would give for keep * budget; the freed space is filled from the ranking as above.
    Returns sel[nb, smax] (shard ids in increasing order, padded with -1) and the count per block.
    Causal as long as Q[j] is (window_vectors): block j's set depends on Q[0..j] only."""
    nb, K = Q.shape[0], C.shape[0]
    sel = np.full((nb, smax), -1, dtype=np.int32)
    nsel = np.zeros(nb, dtype=np.int32)
    cur = np.zeros(K, dtype=np.bool_)
    wide = np.zeros(K, dtype=np.bool_)
    for j in range(nb):
        order = np.argsort(-np.dot(C, Q[j]), kind="mergesort")
        if keep > 1.0 and j > 0:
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
        n = 0
        for k in range(K):
            if cur[k]:
                sel[j, n] = k; n += 1
        nsel[j] = n
    return sel, nsel


def random_articles(art_tokens, frac_tokens, total_tokens, seed):
    """a fixed random set of articles holding about frac_tokens * total_tokens tokens (the 'backbone')."""
    rng = np.random.default_rng(int(seed) + 1000)
    out, used, want = [], 0, frac_tokens * total_tokens
    if want <= 0:
        return out
    for a in rng.permutation(len(art_tokens)):
        if used + art_tokens[a] <= want:
            out.append(int(a)); used += int(art_tokens[a])
            if used >= 0.98 * want:
                break
    return out


def shard_groups(art_lo, art_hi, assign):
    """position ranges of every shard, adjacent articles merged: list of int64 arrays [k, 2]."""
    K = int(assign.max()) + 1
    order = np.argsort(assign, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(assign, minlength=K))])
    out = []
    for k in range(K):
        a = np.sort(order[start[k]:start[k + 1]])
        rs = []
        for i in a:
            if rs and rs[-1][1] == art_lo[i]:
                rs[-1][1] = int(art_hi[i])
            else:
                rs.append([int(art_lo[i]), int(art_hi[i])])
        out.append(np.asarray(rs, dtype=np.int64).reshape(-1, 2))
    return out


@njit(cache=True)
def select_blocks_hold(Q, C, shard_tokens, budget, keep, smax):
    """select_blocks, except that a block whose context vector is empty (no token since the last reset: the first
    block of a new document) keeps the working set of the previous block instead of falling back to the arbitrary
    order of an all-zero score. Used for streams of short documents (TinyStories)."""
    nb, K = Q.shape[0], C.shape[0]
    sel = np.full((nb, smax), -1, dtype=np.int32)
    nsel = np.zeros(nb, dtype=np.int32)
    cur = np.zeros(K, dtype=np.bool_)
    wide = np.zeros(K, dtype=np.bool_)
    for j in range(nb):
        empty = True
        for i in range(Q.shape[1]):
            if Q[j, i] != 0:
                empty = False
                break
        if not (empty and j > 0):
            order = np.argsort(-np.dot(C, Q[j]), kind="mergesort")
            if keep > 1.0 and j > 0:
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
        n = 0
        for k in range(K):
            if cur[k]:
                sel[j, n] = k; n += 1
        nsel[j] = n
    return sel, nsel
