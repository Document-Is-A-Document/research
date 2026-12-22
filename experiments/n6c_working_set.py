"""N6 phase 1 (worker n6): working-set curve of the count tier. Kneser-Ney order 5 estimated on the n-grams of the
shards that are "in RAM", where the loaded set is re-selected every `block` tokens from the tokens BEFORE the block.

  python experiments/n6c_working_set.py NAME split=validation K=1024 f=0.05 sel=lsa W=256 bb=0 seed=0 [reset=0 block=64 corpus=wt103]
     K      shard file data/n6/shards_<corpus>_K<K>.npz (256, 1024, 4096, art)
     f      RAM budget as a fraction of the index tokens (backbone included)
     sel    lsa    = shards ranked by cosine between the LSA vector of the previous W tokens and the shard centroids
            random = one fixed random set of shards (seed) of the same token budget, never changed
            prefix = the first f of the index stream (a small unpaged index of documents in file order)
            hold=1 : a block whose context window is empty (first block of a document) keeps the previous set
            lag=n  : model I/O latency: block j is scored with the set selected for block j - n
            sticky = like lsa, but a loaded shard is kept while it stays inside the top `keep`x budget of the ranking
     bb     backbone: fraction of the index tokens taken by a fixed random set of articles that is always loaded
     reset  1 = the selection window restarts at article headings of the scored stream (a causal signal: the heading
            is in the text before the position). Default 0: plain sliding window over the stream.
Scored: positions 5..end of the split, as in 04i_count_baselines.py. Selection for block j (positions 64j..64j+63) uses
stream tokens < 64j only.
Out: results/n6c_<NAME>.json, data/n6/lp/<NAME>.npz (per-position ln P, hit level, loaded tokens per block)
Bits are hardware-independent; seconds are of a cloud CPU child container, not target hardware.
"""
import json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from paged_kn import PagedKN  # noqa: E402
from topic_shards import window_vectors, greedy_fill, select_blocks, select_blocks_hold, max_shards_in_budget, random_articles  # noqa: E402

NAME = sys.argv[1]
A = dict(split="validation", K="1024", f=0.05, sel="lsa", W=256, bb=0.0, seed=0, reset=0, block=64, corpus="wt103", keep=2.0, limit=0, hold=0, lag=0)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
block, W, f, bbf = int(A["block"]), int(A["W"]), float(A["f"]), float(A["bb"])
LAG = int(A["lag"])
if A["corpus"] == "wt103":
    V = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))["vocab"]
    train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
    q = np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{A['split']}.npy"))
    q_art = np.load(os.path.join(ROOT, "data", "n6", f"articles_{A['split']}.npy"))[:-1]
else:
    V = json.load(open(os.path.join(ROOT, "results", "exp06_tinystories_data.json")))["vocab"]
    train = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")
    q = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_eval.npy"))   # SEP story SEP story ... (SEP = token 0)
    q_art = np.flatnonzero(q == 0) + 1                   # a story starts after every separator
if int(A["limit"]):
    q = q[:int(A["limit"])]
S = np.load(os.path.join(ROOT, "data", "n6", f"shards_{A['corpus']}_K{A['K']}.npz"))
n_index = int(S["n_index"])
train = np.ascontiguousarray(train[:n_index])
art_lo, art_hi, assign, shard_tokens, C = S["art_lo"], S["art_hi"], S["assign"], S["shard_tokens"], S["C"]
n_art, n_sh = len(art_lo), len(shard_tokens)
order_by_shard = np.argsort(assign, kind="stable")
sh_start = np.concatenate([[0], np.cumsum(np.bincount(assign, minlength=n_sh))])
arts_of = lambda k: order_by_shard[sh_start[k]:sh_start[k + 1]]

budget = f * n_index
# backbone: a fixed random set of articles, about bbf * n_index tokens, always loaded
bb_arts = random_articles(art_hi - art_lo, bbf, n_index, int(A["seed"]))
bb_tokens = int(sum(art_hi[a] - art_lo[a] for a in bb_arts))
bb_set = set(bb_arts)
sel_budget = budget - bb_tokens
assert sel_budget >= 0

nb = (len(q) + block - 1) // block
t0 = time.time()
if A["sel"] in ("lsa", "sticky"):
    resets = q_art.astype(np.int64) if int(A["reset"]) else np.zeros(0, dtype=np.int64)
    Q = window_vectors(q.astype(np.int64), block, W, S["idf"], S["P"], resets)
    keep = float(A["keep"]) if A["sel"] == "sticky" else 1.0
    sel, nsel = (select_blocks_hold if int(A["hold"]) else select_blocks)(Q, C, shard_tokens.astype(np.int64), float(sel_budget), keep, max_shards_in_budget(shard_tokens, sel_budget))
elif A["sel"] == "prefix":                               # the first f of the index stream (documents in file order): no shards
    sel = np.zeros((1, 0), dtype=np.int32); nsel = np.zeros(1, dtype=np.int32)
else:                                                    # one fixed random set of shards
    static, _ = greedy_fill(np.random.default_rng(int(A["seed"])).permutation(n_sh), shard_tokens, sel_budget)
    sel = np.array([sorted(static)], dtype=np.int32); nsel = np.array([len(static)], dtype=np.int32)
print("selection done", round(time.time() - t0, 1), "s", flush=True)

m = PagedKN(train, V, int(1.08 * budget) + 100000)
lp = np.zeros(len(q), dtype=np.float64); hit = np.zeros(len(q), dtype=np.int8)
loaded = np.zeros(nb, dtype=np.int64); n_shards = np.zeros(nb, dtype=np.int32)
sh_added = np.zeros(nb, dtype=np.int32); tok_added = np.zeros(nb, dtype=np.int64); tok_removed = np.zeros(nb, dtype=np.int64)
cur_sh = None
t0 = time.time()
for j in range(nb):
    jj = max(0, min(j, len(sel) - 1) - LAG)                # LAG > 0: the set chosen for block j is in RAM only LAG blocks later
    new_sh = sel[jj, :nsel[jj]]
    if cur_sh is None or not np.array_equal(new_sh, cur_sh):
        old = set(cur_sh.tolist()) if cur_sh is not None else set()
        sh_added[j] = len([k for k in new_sh.tolist() if k not in old])
        ranges = {int(a): (int(art_lo[a]), int(art_hi[a])) for a in bb_arts}
        if A["sel"] == "prefix":
            ranges[-1] = (0, int(budget))
        for k in new_sh:
            for a in arts_of(k):
                ranges[int(a)] = (int(art_lo[a]), int(art_hi[a]))
        tok_added[j], tok_removed[j] = m.set_ranges(ranges)
        cur_sh = new_sh
    loaded[j] = m.loaded_tokens; n_shards[j] = len(cur_sh)
    lo, hi = max(j * block, 5), min((j + 1) * block, len(q))
    if hi > lo:
        lp[lo:hi], hit[lo:hi] = m.logprob(q, lo, hi)
    if j % 500 == 0:
        print(j, nb, round(time.time() - t0), "s", "loaded", int(loaded[j]), "bits so far", round(float(-lp[5:hi].mean() / math.log(2)), 4), flush=True)
sec = time.time() - t0
pos = np.arange(5, len(q))
ent = m.table_entries()
R = {"name": NAME, "args": A, "machine": "cloud CPU child container, not target hardware (seconds only; bits are hardware-independent)",
     "index_tokens": n_index, "shards": n_sh, "positions_scored": int(len(pos)),
     "bits_per_token": float(-lp[pos].mean() / math.log(2)),
     "frac_hit_level": {str(n): float((hit[pos] == n).mean()) for n in range(6)},
     "budget_tokens": float(budget), "backbone_tokens": bb_tokens,
     "mean_loaded_tokens": float(loaded.mean()), "mean_loaded_fraction": float(loaded.mean() / n_index),
     "mean_shards_loaded": float(n_shards.mean()),
     "mean_shards_loaded_new_per_block_after_first": float(sh_added[1:].mean()) if nb > 1 else 0.0,
     "mean_tokens_loaded_new_per_block_after_first": float(tok_added[1:].mean()) if nb > 1 else 0.0,
     "frac_blocks_with_any_load_after_first": float((tok_added[1:] > 0).mean()) if nb > 1 else 0.0,
     "engine_stats": m.stats, "final_table_entries": ent, "engine_table_bytes": int(m.nbytes()), "seconds": round(sec, 1)}
os.makedirs(os.path.join(ROOT, "data", "n6", "lp"), exist_ok=True)
np.savez(os.path.join(ROOT, "data", "n6", "lp", NAME + ".npz"), lp=lp.astype(np.float32), hit=hit, loaded=loaded, sh_added=sh_added,
         tok_added=tok_added, tok_removed=tok_removed, n_shards=n_shards, sel=sel, nsel=nsel, bb_arts=np.asarray(bb_arts, dtype=np.int64))
json.dump(R, open(os.path.join(ROOT, "results", f"n6c_{NAME}.json"), "w"), indent=1)
print(json.dumps({k: R[k] for k in ("name", "bits_per_token", "mean_loaded_fraction", "mean_shards_loaded", "mean_tokens_loaded_new_per_block_after_first", "seconds")}), flush=True)
