"""Neural keys (worker n3, EXP-N3): a discrete code of a frozen network's hidden state, used as the key of successor
lists (implementations/keyed_index.py).

  h_t   final hidden state of a frozen key model at position t (reads tokens <= t of the window only)
  q_t   = clip(round((h_t - mu) * 24 / sigma), -127, 127)   int8 per dimension (mu, sigma: per-dimension statistics
          of gradient-split states). The same rounding is applied wherever a code is computed, so the stored index
          states and the states of a running model are quantised by one function.
  code  product quantiser: q_t is cut into n_sub groups of dimensions; each group is assigned to the nearest of K
          centroids (k-means fitted on gradient-split states only). Optional tree form (K = K1 * K2: nearest of K1
          top centroids, then nearest of that centroid's K2 children) costs (K1 + K2) * d_sub multiply-adds instead
          of K * d_sub.

kmeans(x, K, iters, seed)        -> centroids (Lloyd, empty clusters re-seeded)
PQ.fit / PQ.assign               -> codes [N, n_sub] int32
KeyModel                         -> frozen core + normaliser; .states(x) int8, .hidden(x)
code_keys(codes, tok, variant)   -> uint64 [N, n_lev] keys for keyed_index (small integers, no hashing)
"""
import numpy as np
import torch

from keyed_index import NOKEY
from tiny_lm import LM

Q8_SCALE = 24.0


def to_q8(h, mu, sig):
    """float [.., d] -> int8 [.., d]"""
    q = torch.round((h - mu) * (Q8_SCALE / sig)).clamp_(-127, 127)
    return q.to(torch.int8)


@torch.no_grad()
def _nearest(x, c, chunk=16384):
    """x [N, d] float32, c [K, d] -> index of the nearest centroid [N] (int64) and squared distance."""
    cn = (c * c).sum(1)
    out = torch.empty(x.shape[0], dtype=torch.int64); dist = torch.empty(x.shape[0])
    for i in range(0, x.shape[0], chunk):
        xi = x[i:i + chunk]
        d2 = cn[None, :] - 2.0 * (xi @ c.t())
        v, j = d2.min(1)
        out[i:i + chunk] = j; dist[i:i + chunk] = v + (xi * xi).sum(1)
    return out, dist


@torch.no_grad()
def kmeans(x, K, iters=15, seed=0, verbose=False):
    """Lloyd's k-means on x [N, d] float32 (torch). Returns centroids [K, d]. Deterministic for a given seed."""
    g = torch.Generator().manual_seed(seed)
    N = x.shape[0]
    assert N >= K
    c = x[torch.randperm(N, generator=g)[:K]].clone()
    for it in range(iters):
        a, dist = _nearest(x, c)
        cnt = torch.bincount(a, minlength=K).float()
        s = torch.zeros_like(c).index_add_(0, a, x)
        nz = cnt > 0
        c[nz] = s[nz] / cnt[nz, None]
        empty = (~nz).nonzero()[:, 0]
        if len(empty):                                    # re-seed empty clusters with the worst-fitted points
            far = torch.topk(dist, len(empty)).indices
            c[empty] = x[far]
        if verbose:
            print(f"  kmeans K={K} iter {it + 1}: mean sq dist {dist.mean().item():.4f}, empty {len(empty)}", flush=True)
    return c


class PQ:
    """Product quantiser over int8 states. groups: list of index arrays (dimensions of each sub-quantiser)."""

    def __init__(self, groups, cents, tree=None, tq=None):
        self.tq = None if tq is None else torch.as_tensor(tq, dtype=torch.float32)        # [V, d] per-token mean state (residual codes)
        self.groups = [np.asarray(g, dtype=np.int64) for g in groups]
        self.cents = [torch.as_tensor(c, dtype=torch.float32) for c in cents]      # flat: [K, dsub]; tree: [K1, dsub]
        self.tree = None if tree is None else [torch.as_tensor(c, dtype=torch.float32) for c in tree]   # [K1, K2, dsub]
        self.n_sub = len(self.groups)
        self.K = [c.shape[0] if self.tree is None else c.shape[0] * t.shape[1]
                  for c, t in zip(self.cents, self.tree or self.cents)]

    @staticmethod
    def token_means(q8, tok, V, shrink=5.0):
        """per-token mean of the int8 states, shrunk towards 0 for rare tokens: sum / (count + shrink). [V, d] float32."""
        tq = torch.zeros(V, q8.shape[1])
        t = torch.as_tensor(np.asarray(tok).astype(np.int64))
        tq.index_add_(0, t, torch.as_tensor(q8).float())
        return tq / (torch.bincount(t, minlength=V).float()[:, None] + shrink)

    @staticmethod
    def fit(q8, n_sub=2, K=4096, iters=15, seed=0, tree=0, verbose=False, groups=None, tok=None, V=0):
        """q8 [N, d] int8 (gradient-split states). tree = K1 > 0: two-level tree with K1 top centroids and K // K1
        children each; 0: flat k-means with K centroids. tok [N] (the current token of each state) and V given:
        RESIDUAL codes: the per-token mean state is subtracted before quantising, so the code describes what the
        state says beyond the identity of the current token."""
        d = q8.shape[1]
        groups = groups if groups is not None else np.array_split(np.arange(d), n_sub)
        cents, trees = [], []
        tq = PQ.token_means(q8, tok, V) if tok is not None else None
        xall = torch.as_tensor(q8).float()
        if tq is not None:
            xall = xall - tq[torch.as_tensor(np.asarray(tok).astype(np.int64))]
        for j, gidx in enumerate(groups):
            x = xall[:, torch.from_numpy(np.asarray(gidx))].contiguous()
            if not tree:
                cents.append(kmeans(x, K, iters, seed + j, verbose))
            else:
                K1, K2 = tree, K // tree
                top = kmeans(x, K1, iters, seed + j, verbose)
                a, _ = _nearest(x, top)
                ch = torch.zeros(K1, K2, x.shape[1])
                for k in range(K1):
                    xk = x[a == k]
                    if xk.shape[0] >= K2:
                        ch[k] = kmeans(xk, K2, iters, seed + 1000 * (j + 1) + k, False)
                    else:                                  # tiny top cluster: repeat its points (duplicates are harmless)
                        ch[k] = (xk if xk.shape[0] else top[k:k + 1])[torch.arange(K2) % max(1, xk.shape[0])]
                cents.append(top); trees.append(ch)
        return PQ(groups, cents, trees if tree else None, tq)

    @torch.no_grad()
    def assign(self, q8, tok=None, chunk=65536):
        """q8 [N, d] int8 tensor or array (tok [N]: current tokens, needed by residual codes) -> codes [N, n_sub] int32."""
        q8 = torch.as_tensor(q8)
        out = np.empty((q8.shape[0], self.n_sub), dtype=np.int32)
        if self.tq is not None:
            assert tok is not None, "residual codes need the current token of every state"
            tok = torch.as_tensor(np.asarray(tok).astype(np.int64))
        for j, gidx in enumerate(self.groups):
            gi = torch.from_numpy(gidx)
            for i in range(0, q8.shape[0], chunk):
                x = q8[i:i + chunk][:, gi].float()
                if self.tq is not None:
                    x = x - self.tq[tok[i:i + chunk]][:, gi]
                a, _ = _nearest(x, self.cents[j])
                if self.tree is not None:                                        # rows grouped by their top centroid
                    K2 = self.tree[j].shape[1]
                    order = torch.argsort(a, stable=True)
                    cnt = torch.bincount(a, minlength=self.tree[j].shape[0]).tolist()
                    loc = torch.empty_like(a)
                    p0 = 0
                    for k, nk in enumerate(cnt):
                        if nk:
                            sel = order[p0:p0 + nk]; p0 += nk
                            ch = self.tree[j][k]                                 # [K2, dsub]
                            loc[sel] = ((ch * ch).sum(1)[None, :] - 2.0 * (x[sel] @ ch.t())).argmin(1)
                    a = a * K2 + loc
                out[i:i + chunk, j] = a.numpy()
        return out

    def madds(self):
        """multiply-adds of one assignment (all sub-quantisers)."""
        if self.tree is None:
            return int(sum(c.shape[0] * c.shape[1] for c in self.cents))
        return int(sum((c.shape[0] + t.shape[1]) * c.shape[1] for c, t in zip(self.cents, self.tree)))

    def state(self):
        s = {"n_sub": self.n_sub, "tree": self.tree is not None, "resid": self.tq is not None}
        if self.tq is not None:
            s["tq"] = self.tq.numpy()
        for j in range(self.n_sub):
            s[f"g{j}"] = self.groups[j]; s[f"c{j}"] = self.cents[j].numpy()
            if self.tree is not None:
                s[f"t{j}"] = self.tree[j].numpy()
        return s

    @staticmethod
    def from_state(s):
        n = int(s["n_sub"]); tree = bool(s["tree"])
        return PQ([s[f"g{j}"] for j in range(n)], [s[f"c{j}"] for j in range(n)], [s[f"t{j}"] for j in range(n)] if tree else None,
                  s["tq"] if ("resid" in s and bool(s["resid"])) else None)


class KeyModel:
    """Frozen core of a trained model (escape_lm.Head checkpoint or the dense 04e model) + state normaliser."""

    def __init__(self, state_dict, V, T):
        sd = {k[3:]: v for k, v in state_dict.items() if k.startswith("lm.")} if any(k.startswith("lm.") for k in state_dict) else dict(state_dict)
        d = sd["emb.weight"].shape[1]
        L = 1 + max([int(k.split(".")[1]) for k in sd if k.startswith("blocks.")] + [-1])
        self.lm = LM(V, d, L, T, 0, 0)
        self.lm.load_state_dict(sd)
        self.lm.eval()
        for p in self.lm.parameters():
            p.requires_grad_(False)
        self.d, self.L, self.T = d, L, T
        self.mu = torch.zeros(d); self.sig = torch.ones(d)

    @torch.no_grad()
    def hidden(self, x):
        return self.lm.hidden(x)

    @torch.no_grad()
    def states(self, x):
        """x [B, T] int64 tensor -> int8 [B, T, d]"""
        return to_q8(self.lm.hidden(x), self.mu, self.sig)

    def set_norm(self, mu, sig):
        self.mu = torch.as_tensor(mu, dtype=torch.float32); self.sig = torch.as_tensor(sig, dtype=torch.float32)


def code_keys(codes, tok, levels, K, prev=None):
    """Key templates built from the sub-codes and literal tokens. codes [N, n_sub] int, tok [N] the current token of
    each position, prev [N] the token before it (-1 = none; only needed by 'p' parts), levels: list of tuples of parts:
    'J' = all sub-codes jointly, 'c<j>' = sub-code j, 't' = the current token x[t], 'p' = the previous token x[t-1];
    e.g. [('J',), ('c0',), ('c1',)] is the plain product code with its sub-codes as back-off levels and [('t', 'J')]
    files the counts under (current token, code). K: list of codebook sizes.
    Returns uint64 [N, n_lev]; all keys < 2**50 (small integers, no hashing); NOKEY where a 'p' part has no token."""
    codes = np.asarray(codes)
    N, n_sub = codes.shape
    out = np.empty((N, len(levels)), dtype=np.uint64)
    joint = np.zeros(N, dtype=np.uint64)
    for j in range(n_sub):
        joint = joint * np.uint64(K[j]) + codes[:, j].astype(np.uint64)
    jbits = int(np.ceil(np.log2(float(np.prod([float(k) for k in K])))))
    for l, parts in enumerate(levels):
        key = np.zeros(N, dtype=np.uint64); bits = 0
        bad = None
        for p in parts:
            if p == "J":
                key = (key << np.uint64(jbits)) | joint; bits += jbits
            elif p == "t":
                key = (key << np.uint64(14)) | np.asarray(tok).astype(np.uint64); bits += 14
            elif p == "p":
                pv = np.asarray(prev).astype(np.int64)
                bad = pv < 0
                key = (key << np.uint64(14)) | np.where(bad, 0, pv).astype(np.uint64); bits += 14
            else:
                j = int(p[1:]); b = int(np.ceil(np.log2(K[j])))
                key = (key << np.uint64(b)) | codes[:, j].astype(np.uint64); bits += b
        assert bits <= 50
        if bad is not None:
            key[bad] = NOKEY
        out[:, l] = key
    return out


def parse_levels(text):
    """'J;c0;c1' or 't,J;J;t,c0' -> list of tuples."""
    return [tuple(lv.split(",")) for lv in text.split(";")]
