"""N6 phase 1, head coverage (worker n6): how often is the true next token inside the 64-candidate list when the list
is read from the shards "in RAM" only? Same shards, same causal selection (every 64 tokens, from the tokens before the
block) and same budgets as the count-tier curve of n6c_working_set.py; the lists are those of paged_index.py
(raw-count successor lists of the union of the loaded groups; with every shard loaded = one table on the whole index).

  python experiments/n6f_head_coverage.py NAME split=test K=1024 W=1024 reset=1 keep=2 fs=0.01,0.02,0.05,0.1,0.2 bbs=0,0.01 seeds=0,1,2 [m=64 threads=4]
For every f: selected shards without backbone, selected shards with each backbone bb < f (random articles, always
loaded, inside the budget), and fixed random shard sets (one per seed). Plus all shards (= the full index).
Out: results/n6f_<NAME>.json. Counts are hardware-independent; seconds are of a cloud CPU child container.
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
A = dict(split="test", K="1024", W=1024, reset=1, keep=2.0, fs="0.01,0.02,0.05,0.1,0.2", bbs="0,0.01", seeds="0,1,2", m=64, threads=4, block=64, limit=0)
NAME = sys.argv[1]
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
os.environ["NUMBA_NUM_THREADS"] = str(int(A["threads"]))
from paged_index import build_group_tables, paged_batch_shortlists, unigram_fill  # noqa: E402
from topic_shards import window_vectors, select_blocks, max_shards_in_budget, greedy_fill, random_articles, shard_groups  # noqa: E402

V = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))["vocab"]
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
q = np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{A['split']}.npy"))
if int(A["limit"]):
    q = q[:int(A["limit"])]
q_art = np.load(os.path.join(ROOT, "data", "n6", f"articles_{A['split']}.npy"))[:-1]
S = np.load(os.path.join(ROOT, "data", "n6", f"shards_wt103_K{A['K']}.npz"))
n_index = int(S["n_index"])
train = np.ascontiguousarray(train[:n_index])
art_lo, art_hi, assign, shard_tokens, C = S["art_lo"], S["art_hi"], S["assign"], S["shard_tokens"].astype(np.int64), S["C"]
K = len(shard_tokens)
M_, block = int(A["m"]), int(A["block"])
fs = [float(x) for x in A["fs"].split(",")]
bbs = [float(x) for x in A["bbs"].split(",") if float(x) > 0]
seeds = [int(x) for x in A["seeds"].split(",")]

t0 = time.time()
groups = shard_groups(art_lo, art_hi, assign)
bb_tokens = {}
for bb in bbs:                                           # backbone groups get ids K, K+1, ...
    arts = sorted(random_articles(art_hi - art_lo, bb, n_index, 0))
    groups.append(np.array([[art_lo[a], art_hi[a]] for a in arts], dtype=np.int64))
    bb_tokens[bb] = int(sum(art_hi[a] - art_lo[a] for a in arts))
TAB = build_group_tables(train, V, groups, log=lambda s: print(s, round(time.time() - t0), "s", flush=True))
uni, uls = unigram_fill(train, V)
gbytes = np.zeros(len(groups), dtype=np.int64)
for L in range(3):
    gbytes += 14 * np.diff(TAB[4 * L + 3])
print("tables built", round(time.time() - t0), "s; rows", [int(TAB[4 * L + 3][-1]) for L in range(3)], "bytes", int(gbytes.sum()), flush=True)

resets = q_art.astype(np.int64) if int(A["reset"]) else np.zeros(0, dtype=np.int64)
Q = window_vectors(q.astype(np.int64), block, int(A["W"]), S["idf"], S["P"], resets)
N = len(q)
Tc, RB = 2048, 16
starts = np.arange(0, N, Tc)


def run(sel, nsel, fixed):
    """coverage of the true token for every predicted position 5..N-1."""
    sel = np.ascontiguousarray(sel, dtype=np.int32); nsel = np.ascontiguousarray(nsel, dtype=np.int32)
    fixed = np.asarray(fixed, dtype=np.int64)
    tot = dict(n=0, in64=0, in16=0, top1=0, rows=0)
    t1 = time.time()
    for b0 in range(0, len(starts), RB):
        st = starts[b0:b0 + RB]
        x = np.zeros((len(st), Tc + 4), dtype=np.int64)
        for i, s in enumerate(st):
            seg = q[s:s + Tc + 4]
            x[i, :len(seg)] = seg
        cand, _, _, rows = paged_batch_shortlists(x, st.astype(np.int64), M_, V, block, sel, nsel, fixed, *TAB, uni, uls)
        for i, s in enumerate(st):
            p = s + 1 + np.arange(Tc + 4)                # predicted stream position of list index t
            ok = (p >= 5) & (p < N) & ((np.arange(Tc + 4) >= 3) | (s == 0)) & (p < s + Tc + 4)
            ok &= (p >= s + 4) | (s == 0)
            y = q[np.minimum(p, N - 1)]
            hit = cand[i] == y[:, None]
            tot["n"] += int(ok.sum()); tot["in64"] += int((hit.any(1) & ok).sum()); tot["in16"] += int((hit[:, :16].any(1) & ok).sum())
            tot["top1"] += int((hit[:, 0] & ok).sum()); tot["rows"] += int(rows[i][ok].sum())
    n = tot["n"]
    nb = len(nsel)
    lb = np.array([gbytes[sel[j, :nsel[j]]].sum() for j in range(nb)]) + gbytes[fixed].sum()
    return {"positions": n, "true_token_in_64": tot["in64"] / n, "true_token_in_16": tot["in16"] / n, "first_candidate_is_true": tot["top1"] / n,
            "table_rows_read_per_position": tot["rows"] / n, "mean_groups_loaded": float(nsel.mean() + len(fixed)),
            "mean_loaded_table_bytes": float(lb.mean()), "seconds": round(time.time() - t1, 1)}


R = {"name": NAME, "args": A, "machine": "cloud CPU child container, not target hardware (seconds only)", "index_tokens": n_index, "shards": K,
     "all_shard_table_bytes": int(gbytes[:K].sum()), "backbone_tokens": bb_tokens, "rows": []}
out = os.path.join(ROOT, "results", f"n6f_{NAME}.json")


def add(kind, f, bb, seed, r, loaded_tokens):
    r.update({"kind": kind, "f": f, "bb": bb, "seed": seed, "mean_loaded_tokens": float(loaded_tokens), "mean_loaded_fraction": float(loaded_tokens) / n_index})
    R["rows"].append(r)
    print(json.dumps(r), flush=True)
    json.dump(R, open(out, "w"), indent=1)


for f in fs:
    for bb in [0.0] + [b for b in bbs if b < f]:
        budget = f * n_index - (bb_tokens[bb] if bb else 0)
        sel, nsel = select_blocks(Q, C, shard_tokens, float(budget), float(A["keep"]), max_shards_in_budget(shard_tokens, budget))
        lt = np.mean([shard_tokens[sel[j, :nsel[j]]].sum() for j in range(len(nsel))]) + (bb_tokens[bb] if bb else 0)
        add("selected", f, bb, -1, run(sel, nsel, [K + bbs.index(bb)] if bb else []), lt)
    for seed in seeds:
        static, used = greedy_fill(np.random.default_rng(seed).permutation(K), shard_tokens, f * n_index)
        add("random", f, 0.0, seed, run(np.array([sorted(static)]), np.array([len(static)]), []), used)
add("full", 1.0, 0.0, -1, run(np.arange(K)[None], np.array([K]), []), n_index)
