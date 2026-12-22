"""N6 step b (worker n6): cluster the articles of the index portion (first 80% of WikiText-103 train, bpe8k) into
topic shards.

  python experiments/n6b_shards.py [r=128] [Ks=256,1024,4096] [index_frac=0.8] [seed=0] [corpus=wt103]
Out: data/n6/shards_<corpus>_K<K>.npz  (article ranges, article -> shard, shard token totals, centroids, LSA projection, idf)
     data/n6/shards_<corpus>_Kart.npz  (every article its own shard)
     results/n6b_shards_<corpus>.json
The LSA and the k-means see only the index portion of the train stream.
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from topic_shards import article_term_counts, lsa, spherical_kmeans, split_oversize, centroids  # noqa: E402

A = dict(r=128, Ks="256,1024,4096", index_frac=0.8, seed=0, corpus="wt103", cap_mult=2.5)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
r, seed = int(A["r"]), int(A["seed"])
if A["corpus"] == "wt103":
    V = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))["vocab"]
    train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
    bounds = np.load(os.path.join(ROOT, "data", "n6", "articles_train.npy"))
    n_index = int(len(train) * float(A["index_frac"]))
else:                                                    # TinyStories: stories as articles, index = first 200M tokens
    sys.path.insert(0, os.path.join(ROOT, "implementations"))
    V = json.load(open(os.path.join(ROOT, "results", "exp06_tinystories_data.json")))["vocab"]
    train = np.load(os.path.join(ROOT, "data", "tinystories", "tok", "train.npy"), mmap_mode="r")
    n_index = int(float(A["index_frac"]))                # here index_frac is a token count
    train = np.asarray(train[:n_index])
    sep = np.flatnonzero(train == 0)
    bounds = np.concatenate([sep, [n_index]]) if sep[0] == 0 else np.concatenate([[0], sep, [n_index]])
b = bounds[bounds < n_index]
b = np.concatenate([b, [n_index]]).astype(np.int64)      # the article straddling the cut is truncated
tokens = np.diff(b)
t0 = time.time()
X_counts = article_term_counts(train, b, V)
idf, P, X = lsa(X_counts, r, seed)
del X_counts
print("lsa", round(time.time() - t0, 1), "s", X.shape, flush=True)
R = {"corpus": A["corpus"], "index_tokens": int(n_index), "articles_in_index": int(len(tokens)), "lsa_rank": r, "seed": seed,
     "selector_bytes_note": "idf (4V) + P (4Vr) + centroids (4Kr) bytes of float32", "K": {}}
out = os.path.join(ROOT, "data", "n6")
for K in [int(x) for x in A["Ks"].split(",")] + [0]:
    t1 = time.time()
    if K == 0:
        assign = np.arange(len(tokens)); name = "art"
    else:
        assign = spherical_kmeans(X, K, seed)
        assign = split_oversize(X, tokens, assign, float(A["cap_mult"]) * n_index / K, seed)
        name = str(K)
    C = centroids(X, assign)
    st = np.bincount(assign, weights=tokens).astype(np.int64)
    np.savez(os.path.join(out, f"shards_{A['corpus']}_K{name}.npz"), art_lo=b[:-1], art_hi=b[1:], assign=assign, shard_tokens=st,
             C=C, P=P, idf=idf, n_index=n_index)
    na = np.bincount(assign)
    R["K"][name] = {"shards": int(len(st)), "requested": K, "shard_tokens_min_median_mean_max": [int(st.min()), float(np.median(st)), float(st.mean()), int(st.max())],
                    "articles_per_shard_min_median_max": [int(na.min()), float(np.median(na)), int(na.max())],
                    "selector_bytes": int(4 * V + 4 * V * r + 4 * len(st) * r), "seconds": round(time.time() - t1, 1)}
    print(name, R["K"][name], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"n6b_shards_{A['corpus']}.json"), "w"), indent=1)
