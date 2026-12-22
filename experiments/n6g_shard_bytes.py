"""N6 (worker n6): bytes of a Kneser-Ney order-5 table stored PER SHARD (no sharing of n-grams between shards), so that
the RAM of a working set can be given in bytes and not only in tokens.

For a set S of positions the model of paged_kn.py holds, at level n, one entry per distinct n-gram ending at a position
of S and one context entry per distinct (n-1)-gram ending just before a position of S. Bytes use the layout of
ngram.KneserNey.nbytes(): 12 per n-gram (8 key + 4 count) and 24 per context (8 key + 8 total + 8 distinct), the
layout behind the "table bytes" of every earlier count baseline.

  python experiments/n6g_shard_bytes.py [Ks=256,1024,4096,art]
Out: data/n6/shard_kn_entries_K<K>.npy ([shards, 9]: n-grams of level 1..5, contexts of level 2..5),
     results/n6g_shard_bytes.json (totals, and the same count for the whole index as one table)
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from ngram import keys_all  # noqa: E402
from paged_kn import PagedKN  # noqa: E402

A = dict(Ks="256,1024,4096,art")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = v
V = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))["vocab"]
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
Ks = A["Ks"].split(",")
SH = {K: np.load(os.path.join(ROOT, "data", "n6", f"shards_wt103_K{K}.npz")) for K in Ks}
n_index = int(SH[Ks[0]]["n_index"])
train = np.ascontiguousarray(train[:n_index])
ENT = {K: np.zeros((len(SH[K]["shard_tokens"]), 9), dtype=np.int64) for K in Ks}
POS = {}
for K in Ks:                                             # positions of every shard, grouped
    S = SH[K]
    order = np.argsort(S["assign"], kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(S["assign"], minlength=len(S["shard_tokens"])))])
    POS[K] = [np.concatenate([np.arange(max(S["art_lo"][a], 4), S["art_hi"][a]) for a in order[start[k]:start[k + 1]]]) for k in range(len(start) - 1)]
t0 = time.time()
whole = np.zeros(9, dtype=np.int64)
for n in range(1, 6):
    keys = keys_all(train, n)                            # keys[i] = n-gram ending at position i + n - 1
    whole[n - 1] = len(np.unique(keys[4 - (n - 1):]))    # n-grams ending at positions >= 4
    if n <= 4:
        whole[5 + n - 1] = len(np.unique(keys[4 - n:len(keys) - 1]))   # contexts: n-grams ending at p - 1, p >= 4
    for K in Ks:
        for k, pos in enumerate(POS[K]):
            ENT[K][k, n - 1] = len(np.unique(keys[pos - (n - 1)]))
            if n <= 4:
                ENT[K][k, 5 + n - 1] = len(np.unique(keys[pos - 1 - (n - 1)]))
    del keys
    print("level", n, round(time.time() - t0), "s", flush=True)
bytes_of = lambda e: 12 * e[..., :5].sum(-1) + 24 * e[..., 5:].sum(-1)
# check one shard against the engine's own count of live entries
K0 = Ks[0]; S = SH[K0]
k0 = int(np.argmin(np.abs(S["shard_tokens"] - np.median(S["shard_tokens"]))))
m = PagedKN(train, V, int(S["shard_tokens"][k0]) + 1000)
m.set_ranges({int(a): (int(S["art_lo"][a]), int(S["art_hi"][a])) for a in np.flatnonzero(S["assign"] == k0)})
te = m.table_entries()
eng = [te["g1"], te["g2"], te["g3"], te["g4"], te["g5"], te["ctx2"], te["ctx3"], te["ctx4"], te["ctx5"]]
assert eng == ENT[K0][k0].tolist(), (eng, ENT[K0][k0].tolist())
R = {"index_tokens": n_index, "layout": "12 bytes per n-gram, 24 per context (ngram.KneserNey.nbytes)",
     "whole_index_entries_g1_to_g5_ctx2_to_ctx5": whole.tolist(), "whole_index_bytes": int(bytes_of(whole)),
     "check": f"shard {k0} of K={K0}: entry counts equal the dynamic engine's live entries", "K": {}}
for K in Ks:
    np.save(os.path.join(ROOT, "data", "n6", f"shard_kn_entries_K{K}.npy"), ENT[K])
    b = bytes_of(ENT[K])
    R["K"][K] = {"shards": int(len(b)), "sum_of_shard_bytes": int(b.sum()), "ratio_to_whole_index": float(b.sum() / bytes_of(whole)),
                 "bytes_per_token_mean": float(b.sum() / n_index), "shard_bytes_min_median_max": [int(b.min()), float(np.median(b)), int(b.max())]}
    print(K, R["K"][K], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "n6g_shard_bytes.json"), "w"), indent=1)
