"""Verbatim train/test overlap mask (audit finding 5, M20 item 5).

A test position is "covered" when it lies inside a window of n consecutive test tokens that occurs verbatim
somewhere in the train token stream. Headline numbers are to be reported on all scored tokens AND on the
tokens outside such spans.

    from overlap_mask import overlap_mask
    mask = overlap_mask(train, test, n=32)          # bool array, len(test); True = inside a copied span
    clean = ~mask                                   # the tokens to report "outside the overlap spans"

Alignment with the evaluation code of this repository: 04e/04g score lp[i] = log P(test[i+1]), so the flag of
the token scored at lp[i] is mask[i+1], i.e. `mask[1:1 + len(lp)]`.

How it works. Every n-token window is hashed to 64 bits (each token id is first replaced by a fixed random
64-bit word, then a polynomial in an odd multiplier mod 2^64 is taken over the window; computed with prefix
sums, so the cost is O(tokens) whatever n is). Two interchangeable ways to match, same answers:
  * overlap_mask()      streaming, the default: the DISTINCT TEST window hashes are held as a sorted uint64 array
                        and train is hashed chunk by chunk and looked up in it with searchsorted. Memory is
                        O(test + chunk), nothing of size len(train) is kept (WikiText-103, one thread: 15 s, peak
                        resident memory 0.45 GB of which 0.29 GB are the token arrays).
                        With verify=True (default) every matched test window is compared token by token with the
                        train window that matched, so the mask has no false positives.
  * TrainWindowIndex    all train window hashes as ONE sorted uint64 array (8 bytes per train token, 1.08 GB for
                        WikiText-103, sorted in place: 6 s to build, 0.1 s per query, peak 1.45 GB) and
                        searchsorted per query; use it to mask many token streams against the same train stream
                        (it is also the faster of the two when memory allows). Hash-only (no positions are kept): a false
                        positive needs a 64-bit collision, about len(test) * len(train) / 2^64 (2e-6 for
                        WikiText-103).
Only numpy is needed. Tests: tests/test_overlap_mask.py (brute-force comparison).

Command line (WikiText-103 report, uses data/tok from experiments/04d_bpe8k.py):
    python implementations/overlap_mask.py [n=16,32,64] [tok=bpe8k]
"""
import numpy as np

_Q = 0x9E3779B97F4A7C15                      # odd, hence invertible mod 2^64
_QINV = pow(_Q, -1, 1 << 64)
_MASK64 = (1 << 64) - 1
_SEED = 0x5EED0A1


def _table(vocab):
    """Fixed pseudo-random 64-bit word per token id (the same for every call, so hashes are comparable)."""
    return np.random.Generator(np.random.PCG64(_SEED)).integers(0, 1 << 64, size=int(vocab), dtype=np.uint64)


def _powers(base, start, count):
    """base^(start), base^(start+1), ... (count values) mod 2^64 as uint64."""
    out = np.empty(count, dtype=np.uint64)
    if count == 0:
        return out
    out[0] = pow(base, int(start), 1 << 64)
    if count > 1:
        out[1:] = np.uint64(base)
    with np.errstate(over="ignore"):
        np.multiply.accumulate(out, out=out)
    return out


def window_hashes(tok, n, table, lo=0, hi=None):
    """uint64 hash of every window tok[s:s+n] for s in [lo, hi) (hi defaults to the number of windows).
    The value depends only on the n tokens of the window (not on s), so equal windows have equal hashes."""
    n = int(n)
    nw = len(tok) - n + 1
    hi = nw if hi is None else min(int(hi), nw)
    lo = int(lo)
    if hi <= lo:
        return np.empty(0, dtype=np.uint64)
    seg = table[np.asarray(tok[lo:hi + n - 1]).astype(np.int64)]          # random word per token
    with np.errstate(over="ignore"):
        seg *= _powers(_Q, lo, len(seg))                                 # r_j * Q^j  (j = absolute position)
        g = np.empty(len(seg) + 1, dtype=np.uint64)
        g[0] = 0
        np.cumsum(seg, out=g[1:])                                        # prefix sums mod 2^64
        h = g[n:] - g[:-n]                                               # Q^s * sum_j r_{s+j} Q^j
        h *= _powers(_QINV, lo, len(h))                                  # remove the position factor Q^s
    return h


def _vocab_of(*arrays):
    v = 1
    for a in arrays:
        if len(a):
            if int(np.min(a)) < 0:
                raise ValueError("token ids must be non-negative")
            v = max(v, int(np.max(a)) + 1)
    return v


def _cover(starts_matched, n, length):
    """bool mask of positions covered by a window [s, s+n) for some matched start s."""
    diff = np.zeros(length + 1, dtype=np.int32)
    np.add.at(diff, starts_matched, 1)
    np.add.at(diff, starts_matched + n, -1)
    return np.cumsum(diff[:-1]) > 0


def overlap_mask(train, test, n=32, verify=True, chunk=1 << 22, return_info=False):
    """Boolean mask over `test`: True where the token lies inside an n-token window of `test` that occurs
    verbatim in `train`. Streaming (memory O(len(test) + chunk)). verify=True compares every matched test window
    with the matching train window token by token (no false positives; a missed match would need a 64-bit hash
    collision between different windows and is counted in info['hash_collisions']).
    return_info=True -> (mask, info) with counts and, for each matched test window start, one train position."""
    train = np.asarray(train); test = np.asarray(test)
    n = int(n)
    if n < 1:
        raise ValueError("n must be >= 1")
    N = len(test)
    info = {"n": n, "test_tokens": int(N), "train_tokens": int(len(train)), "matched_windows": 0, "hash_collisions": 0}
    nw_test, nw_train = N - n + 1, len(train) - n + 1
    if nw_test <= 0 or nw_train <= 0:
        mask = np.zeros(N, dtype=bool)
        info.update(covered_tokens=0, covered_fraction=0.0, match_starts=np.empty(0, np.int64), train_pos=np.empty(0, np.int64))
        return (mask, info) if return_info else mask
    table = _table(_vocab_of(train, test))
    ht = window_hashes(test, n, table)
    uniq, inv = np.unique(ht, return_inverse=True)                      # sorted distinct test window hashes
    del ht
    first_pos = np.full(len(uniq), -1, dtype=np.int64)                  # a train window start per distinct hash
    for lo in range(0, nw_train, int(chunk)):
        h = window_hashes(train, n, table, lo, lo + int(chunk))
        i = np.searchsorted(uniq, h)
        i[i == len(uniq)] = 0
        hit = np.flatnonzero(uniq[i] == h)
        if len(hit):
            ih = i[hit]
            new = first_pos[ih] < 0
            # several hits on the same hash inside one chunk: keep the first (np.minimum.at on a fresh array)
            cand = np.full(len(uniq), np.iinfo(np.int64).max, dtype=np.int64)
            np.minimum.at(cand, ih[new], hit[new] + lo)
            upd = cand != np.iinfo(np.int64).max
            first_pos[upd] = cand[upd]
        del h, i
    tp = first_pos[inv]                                                 # per test window: train start or -1
    starts = np.flatnonzero(tp >= 0)
    tpos = tp[starts]
    if verify and len(starts):
        ok = np.ones(len(starts), dtype=bool)
        for a in range(0, len(starts), 65536):                          # token-by-token comparison, in blocks
            s, p = starts[a:a + 65536], tpos[a:a + 65536]
            off = np.arange(n)
            ok[a:a + 65536] = (test[s[:, None] + off] == train[p[:, None] + off]).all(1)
        info["hash_collisions"] = int((~ok).sum())
        starts, tpos = starts[ok], tpos[ok]
    mask = _cover(starts, n, N)
    info.update(matched_windows=int(len(starts)), covered_tokens=int(mask.sum()), covered_fraction=float(mask.mean()),
                match_starts=starts, train_pos=tpos)
    return (mask, info) if return_info else mask


class TrainWindowIndex:
    """All n-token window hashes of a train stream as one sorted uint64 array (8 bytes per token), for masking
    several streams against the same train data:  idx = TrainWindowIndex(train, 32); m = idx.mask(test).
    Pass `vocab` (an upper bound on token id + 1) if later queries may contain ids larger than any in train."""

    def __init__(self, train, n=32, vocab=None, chunk=1 << 22):
        train = np.asarray(train)
        self.n = int(n)
        self.vocab = int(vocab) if vocab else _vocab_of(train)
        self.table = _table(self.vocab)
        nw = max(0, len(train) - self.n + 1)
        self.hashes = np.empty(nw, dtype=np.uint64)
        for lo in range(0, nw, int(chunk)):
            self.hashes[lo:lo + int(chunk)] = window_hashes(train, self.n, self.table, lo, lo + int(chunk))
        self.hashes.sort()

    def window_matches(self, tok):
        """bool per window start of `tok`: does tok[s:s+n] occur in train?"""
        tok = np.asarray(tok)
        if len(tok) - self.n + 1 <= 0 or len(self.hashes) == 0:
            return np.zeros(max(0, len(tok) - self.n + 1), dtype=bool)
        known = np.asarray(tok) < self.vocab                             # ids never seen in train cannot match
        safe = np.where(known, tok, 0)
        h = window_hashes(safe, self.n, self.table)
        i = np.searchsorted(self.hashes, h)
        i[i == len(self.hashes)] = 0
        m = self.hashes[i] == h
        if not known.all():                                              # a window containing an unknown id never matches
            bad = np.cumsum(np.r_[0, (~known).astype(np.int64)])
            m &= (bad[self.n:] - bad[:-self.n]) == 0
        return m

    def mask(self, tok):
        tok = np.asarray(tok)
        return _cover(np.flatnonzero(self.window_matches(tok)), self.n, len(tok))


def spans(mask):
    """Maximal runs of True in a bool mask as an array of (start, end) pairs, end exclusive."""
    m = np.asarray(mask, dtype=bool)
    d = np.diff(np.r_[False, m, False].astype(np.int8))
    return np.stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)], 1)


def save_masks(path, masks):
    """Store a dict name -> bool mask compactly (np.packbits) in one .npz file."""
    out = {}
    for k, m in masks.items():
        m = np.asarray(m, dtype=bool)
        out[k] = np.packbits(m)
        out[k + "__len"] = np.int64(len(m))
    np.savez_compressed(path, **out)


def load_masks(path):
    """Inverse of save_masks: dict name -> bool mask.
    The repository ships results/a1_overlap_masks_wt103_bpe8k.npz with keys test_n16, test_n32, test_n64,
    validation_n16, validation_n32, validation_n64 (WikiText-103, 8k BPE of experiments/04d_bpe8k.py, against the
    whole train split)."""
    z = np.load(path)
    return {k: np.unpackbits(z[k])[:int(z[k + "__len"])].astype(bool) for k in z.files if not k.endswith("__len")}


if __name__ == "__main__":
    import json, os, sys, time
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    A = dict(n="16,32,64", tok="bpe8k")
    for kv in sys.argv[1:]:
        k, v = kv.split("=", 1)
        A[k] = v
    ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_{A['tok']}_{s}.npy"))
    train = ld("train")
    for n in [int(x) for x in A["n"].split(",")]:
        for split in ("test", "validation"):
            t0 = time.time()
            arr = ld(split)
            m, info = overlap_mask(train, arr, n, return_info=True)
            sp = spans(m)
            print(json.dumps({"split": split, "n": n, "tokens": int(len(arr)), "covered_tokens": int(m.sum()),
                              "covered_fraction": round(float(m.mean()), 5), "spans": int(len(sp)),
                              "hash_collisions": info["hash_collisions"], "seconds": round(time.time() - t0, 1)}), flush=True)
