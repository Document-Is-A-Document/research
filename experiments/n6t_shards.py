"""N6 on TinyStories (worker n6): topic shards over the STORIES of the index portion (the first n_index tokens of
the clean 8k-BPE train stream; a story = the tokens up to and including its separator, token 0).

Same representation as n6b_shards.py (tf-idf, LSA rank r, spherical k-means, oversize clusters bisected), made to
scale to ~10^6 short documents: the LSA is fitted on a random sample of stories, all stories are then projected in
chunks, k-means is fitted on a sample and every story is assigned to its nearest centroid.

  python experiments/n6t_shards.py [n_index=2e8 K=1024 r=128 seed=0 lsa_sample=30000 km_sample=200000]
Out: data/n6/shards_ts_K<K>.npz (same fields as the WikiText files), results/n6t_shards.json
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from topic_shards import lsa, spherical_kmeans, split_oversize, centroids  # noqa: E402

A = dict(n_index=2e8, K=1024, r=128, seed=0, lsa_sample=30000, km_sample=200000, cap_mult=2.5)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v))
n_index, K, r, seed = int(A["n_index"]), int(A["K"]), int(A["r"]), int(A["seed"])
V = json.load(open(os.path.join(ROOT, "results", "exp06_tinystories_data.json")))["vocab"]
train = np.ascontiguousarray(np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")[:n_index])
sep = np.flatnonzero(train == 0)
hi = np.concatenate([sep + 1, [n_index]]) if sep[-1] + 1 < n_index else sep + 1
lo = np.concatenate([[0], hi[:-1]])
tokens = hi - lo
n = len(lo)
rng = np.random.default_rng(seed)
t0 = time.time()


def counts(idx):
    M = np.zeros((len(idx), V), dtype=np.float32)
    for i, a in enumerate(idx):
        M[i] = np.bincount(train[lo[a]:hi[a]], minlength=V)
    return M


idf, P, _ = lsa(counts(rng.choice(n, size=min(n, int(A["lsa_sample"])), replace=False)), r, seed)
print("lsa on a sample", round(time.time() - t0), "s", flush=True)
X = np.zeros((n, r), dtype=np.float32)
for a in range(0, n, 20000):
    M = np.log1p(counts(np.arange(a, min(a + 20000, n)))) * idf
    M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    x = M @ P
    X[a:a + 20000] = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
print("projected", n, "stories", round(time.time() - t0), "s", flush=True)
samp = rng.choice(n, size=min(n, int(A["km_sample"])), replace=False)
C0 = centroids(X[samp], spherical_kmeans(X[samp], K, seed, iters=15))
assign = np.empty(n, dtype=np.int64)
for a in range(0, n, 65536):
    assign[a:a + 65536] = (X[a:a + 65536] @ C0.T).argmax(1)
_, assign = np.unique(assign, return_inverse=True)
print("assigned", round(time.time() - t0), "s", flush=True)
assign = split_oversize(X, tokens, assign, float(A["cap_mult"]) * n_index / K, seed)
C = centroids(X, assign)
st = np.bincount(assign, weights=tokens).astype(np.int64)
os.makedirs(os.path.join(ROOT, "data", "n6"), exist_ok=True)
np.savez(os.path.join(ROOT, "data", "n6", f"shards_ts_K{K}.npz"), art_lo=lo, art_hi=hi, assign=assign, shard_tokens=st, C=C, P=P, idf=idf, n_index=n_index)
na = np.bincount(assign)
R = {"corpus": "TinyStories (clean), 8k BPE", "index_tokens": n_index, "stories_in_index": int(n), "lsa_rank": r, "seed": seed,
     "shards": int(len(st)), "requested": K, "shard_tokens_min_median_mean_max": [int(st.min()), float(np.median(st)), float(st.mean()), int(st.max())],
     "stories_per_shard_min_median_max": [int(na.min()), float(np.median(na)), int(na.max())],
     "selector_bytes": int(4 * V + 4 * V * r + 4 * len(st) * r), "seconds": round(time.time() - t0, 1)}
print(R, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "n6t_shards.json"), "w"), indent=1)
