"""n7j (IDEAS_ROUND3 N7, form B): token codes for the bitwise model from distributional similarity.

  python experiments/n7j_code_tree.py data=wt103 N=5 kind=sem|fsem [rank=64 bands=8 refine=0 stat=log part=both topic=0 name=<kind>]
The code tree of implementations/cm_bit.py is the balanced binary tree over the codes 0..V-1. Here the codes are chosen
so that tokens that share a subtree are distributionally similar: every token gets an embedding from a truncated SVD of
log(1 + level-2 counts of the INDEX part of the train stream) (rows: how it continues; columns: what precedes it), and
the token set is split recursively into two halves of equal size along its first principal direction.
  kind=sem   bisection of the whole vocabulary
  kind=fsem  the vocabulary is first cut into `bands` equal bands by decreasing unigram probability (the top bits of
             the code then say how frequent the token is), each band is bisected
  refine=K   after the principal-direction split, K rounds of balanced 2-means (tokens sorted by the difference of
             their distances to the two centroids, cut at the median)
  stat=log   embedding from log(1 + count); stat=ppmi: from positive pointwise mutual information
  part=both  both halves of the embedding; part=u: only "how it continues"; part=v: only "what precedes it"
  topic=a    append, with weight a, a second embedding from co-occurrence inside blocks of `window` tokens (`blocks`
             blocks sampled from the index part; positive pointwise mutual information, truncated SVD): tokens of
             one subject end up near each other
Only index statistics are used (nothing from the gradient or evaluation data).
Out: data/n7_code_<tag>_<kind>.npy (code_of[token]); then  python experiments/n7h_bit_index.py data=... code=<kind>
"""
import os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import cm_data  # noqa: E402
import cm_index as ci  # noqa: E402

A = dict(data="wt103", N=5, kind="sem", rank=64, bands=8, refine=0, stat="log", part="both", topic=0.0, window=128, blocks=80000, name="", index_frac=0.8, n_index=2e8, n_grad=6e7, seed=0)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
D = cm_data.load(A["data"], index_frac=float(A["index_frac"]), n_index=int(A["n_index"]), n_grad=int(A["n_grad"]), need_index=False)
idx = ci.load_cm_index(cm_data.index_dir(D["tag"], int(A["N"])), mmap=True)
V = idx["V"]
t0 = time.time()
rng = np.random.default_rng(int(A["seed"]))
X = np.asarray(idx["C2"]).astype(np.float32)
if A["stat"] == "ppmi":
    tot = X.sum()
    X = np.maximum(np.log(np.maximum(X * tot, 1e-30) / np.maximum(X.sum(1, keepdims=True) * X.sum(0, keepdims=True), 1e-30)), 0).astype(np.float32)
else:
    X = np.log1p(X)
k = int(A["rank"])
Q = rng.standard_normal((V, k + 16)).astype(np.float32)        # randomized range finder with two power iterations
for _ in range(3):
    Q, _r = np.linalg.qr(X @ Q)
    Q, _r = np.linalg.qr(X.T @ Q)
Q, _r = np.linalg.qr(X @ Q)
Bm = Q.T @ X
Ub, S, Vt = np.linalg.svd(Bm, full_matrices=False)
U = (Q @ Ub)[:, :k]; S = S[:k]; Vt = Vt[:k]
parts = {"both": [U * np.sqrt(S), Vt.T * np.sqrt(S)], "u": [U * np.sqrt(S)], "v": [Vt.T * np.sqrt(S)]}[A["part"]]
E = np.concatenate(parts, 1).astype(np.float64)
E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
if float(A["topic"]) > 0:
    import scipy.sparse as sp
    fn = "wt103_bpe8k_train.npy" if A["data"] == "wt103" else "ts_bpe8k_train.npy"
    stream = np.load(os.path.join(ROOT, "data", "tok", fn), mmap_mode="r")
    Wn, nb = int(A["window"]), int(A["blocks"])
    st = np.sort(rng.integers(0, D["n_index"] - Wn, nb))               # blocks of the INDEX part only
    cols = np.concatenate([np.asarray(stream[a:a + Wn]) for a in st]).astype(np.int64)
    Bk = sp.csr_matrix((np.ones(len(cols), dtype=np.float32), (np.repeat(np.arange(nb), Wn), cols)), shape=(nb, V))
    Bk.data[:] = 1.0                                                    # presence of a token in a block
    Bk.sum_duplicates(); Bk.data[:] = 1.0
    Cc = np.asarray((Bk.T @ Bk).todense(), dtype=np.float32)
    df = np.maximum(np.diag(Cc).copy(), 1.0)
    Xt = np.maximum(np.log(np.maximum(Cc * nb, 1e-30) / (df[:, None] * df[None, :])), 0).astype(np.float32)
    np.fill_diagonal(Xt, 0.0)
    Q = rng.standard_normal((V, k + 16)).astype(np.float32)
    for _ in range(4):
        Q, _r = np.linalg.qr(Xt @ Q)
    Ub, St, _v = np.linalg.svd(Q.T @ Xt, full_matrices=False)
    Et = ((Q @ Ub)[:, :k] * np.sqrt(St[:k])).astype(np.float64)
    Et /= np.maximum(np.linalg.norm(Et, axis=1, keepdims=True), 1e-9)
    E = np.concatenate([E, float(A["topic"]) * Et], 1)
print("embedding", E.shape, round(time.time() - t0, 1), "s", flush=True)


def bisect(ids):
    """ids ordered so that every aligned block of 2^j of them is one side of a principal-direction split."""
    n = len(ids)
    if n <= 2:
        return ids
    Z = E[ids] - E[ids].mean(0)
    v = rng.standard_normal(Z.shape[1])
    for _ in range(12):
        v = Z.T @ (Z @ v)
        v /= max(np.linalg.norm(v), 1e-12)
    o = np.argsort(Z @ v, kind="stable")
    h = n // 2
    for _ in range(int(A["refine"])):                      # balanced 2-means
        ca, cb_ = Z[o[:h]].mean(0), Z[o[h:]].mean(0)
        o2 = np.argsort(((Z - ca) ** 2).sum(1) - ((Z - cb_) ** 2).sum(1), kind="stable")
        if np.array_equal(np.sort(o2[:h]), np.sort(o[:h])):
            break
        o = o2
    return np.concatenate([bisect(ids[o[:h]]), bisect(ids[o[h:]])])


by_freq = np.argsort(-np.asarray(idx["p1"]), kind="stable")
if A["kind"] == "sem":
    order = bisect(by_freq)
else:
    nb = int(A["bands"])
    assert V % nb == 0
    order = np.concatenate([bisect(by_freq[i * (V // nb):(i + 1) * (V // nb)]) for i in range(nb)])
assert len(set(order.tolist())) == V
code_of = np.empty(V, dtype=np.int64)
code_of[order] = np.arange(V)
out = os.path.join(ROOT, "data", f"n7_code_{D['tag']}_{A['name'] or A['kind']}.npy")
np.save(out, code_of)
print("saved", out, round(time.time() - t0, 1), "s", flush=True)
