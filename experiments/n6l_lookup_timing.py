"""N6 (worker n6): cost of the candidate-list lookup as a function of the shard size. A working set of the same
token budget is made of fewer, larger shards when K is small, so the lookup consults fewer tables per token.

  python experiments/n6l_lookup_timing.py [Ks=256,1024,4096] [fs=0.02,0.05,0.2] [out=n6l_lookup_timing]
For each K: per-shard successor tables are built, the working set is selected on the test split exactly as in phase 1
(W=1024, restart at headings, keep=2, every 64 tokens), and paged_index.paged_batch_shortlists is timed on the same
8,192 teacher-forced test positions (64 windows of 128), ONE thread, best of 3, whole loop repeated. The unpaged
reference (one table, escape_lm.batch_shortlists on the whole index) is timed in the same loop.
Timings: cloud CPU child container, not target hardware. Out: results/n6l_lookup_timing.json
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
os.environ["NUMBA_NUM_THREADS"] = "1"
from escape_lm import batch_shortlists  # noqa: E402
from paged_index import build_group_tables, paged_batch_shortlists, unigram_fill  # noqa: E402
from topic_shards import window_vectors, select_blocks, max_shards_in_budget, shard_groups  # noqa: E402

A = dict(Ks="256,1024,4096", fs="0.02,0.05,0.2", out="n6l_lookup_timing")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = v
V = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))["vocab"]
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
t_art = np.load(os.path.join(ROOT, "data", "n6", "articles_test.npy"))[:-1].astype(np.int64)
n_index = int(len(train) * 0.8)
index = np.ascontiguousarray(train[:n_index]); del train
uni, uls = unigram_fill(index, V)
x = np.stack([test[s:s + 128] for s in range(0, 64 * 128, 128)])
pos0 = np.arange(0, 64 * 128, 128).astype(np.int64)
y = np.stack([test[s + 1:s + 129] for s in range(0, 64 * 128, 128)])
R = {"machine": "cloud CPU child container, not target hardware", "threads": 1, "positions_timed": int(x.size), "rows": []}
out = os.path.join(ROOT, "results", A["out"] + ".json")

# unpaged reference: the whole index as one table, successors pre-sorted by count (the format of escape_lm / tiny_infer)
ONE = build_group_tables(index, V, [np.array([[0, n_index]], dtype=np.int64)])
IDX = []
for lv in range(3):
    ck, nw, cn = ONE[4 * lv], ONE[4 * lv + 1], ONE[4 * lv + 2].astype(np.int64)
    o = np.lexsort((nw, -cn, ck))
    ck, nw, cn = ck[o], nw[o], cn[o]
    new = np.r_[True, ck[1:] != ck[:-1]]
    tot = np.add.reduceat(cn.astype(np.float64), np.flatnonzero(new))
    IDX += [np.ascontiguousarray(ck), nw.astype(np.int32), np.log(cn / tot[np.cumsum(new) - 1]).astype(np.float32)]
IDX += [uni, uls]
one_bytes = int(sum(14 * ONE[4 * lv + 3][-1] for lv in range(3)))
CFG = {"one table, unpaged (escape_lm.batch_shortlists)": lambda: batch_shortlists(x, 64, V, *IDX),
       "one table through the paged code (1 group)": lambda: paged_batch_shortlists(x, pos0, 64, V, 64, np.zeros((1, 0), dtype=np.int32), np.zeros(1, dtype=np.int32), np.array([0], dtype=np.int64), *ONE, uni, uls)}
META = {k: {"K": None, "f": 1.0, "groups": 1, "table_bytes_loaded": one_bytes} for k in CFG}
TABS = {}
for K in A["Ks"].split(","):
    S = np.load(os.path.join(ROOT, "data", "n6", f"shards_wt103_K{K}.npz"))
    st = S["shard_tokens"].astype(np.int64)
    t0 = time.time()
    TAB = build_group_tables(index, V, shard_groups(S["art_lo"], S["art_hi"], S["assign"]))
    TABS[K] = TAB
    gb = np.zeros(len(st), dtype=np.int64)
    for lv in range(3):
        gb += 14 * np.diff(TAB[4 * lv + 3])
    print("K", K, "tables", round(time.time() - t0), "s", round(gb.sum() / 1e9, 3), "GB", flush=True)
    Q = window_vectors(test, 64, 1024, S["idf"], S["P"], t_art)
    for f in [float(v) for v in A["fs"].split(",")]:
        sel, nsel = select_blocks(Q, S["C"], st, f * n_index, 2.0, max_shards_in_budget(st, f * n_index))
        nb = 64 * 128 // 64 + 2
        name = f"K={K} ({len(st)} shards), f={100 * f:g}%"
        CFG[name] = (lambda sel=sel, nsel=nsel, TAB=TAB: paged_batch_shortlists(x, pos0, 64, V, 64, sel, nsel, np.zeros(0, dtype=np.int64), *TAB, uni, uls))
        META[name] = {"K": K, "shards": int(len(st)), "f": f, "groups": float(nsel[:nb].mean()),
                      "table_bytes_loaded": float(np.mean([gb[sel[j, :nsel[j]]].sum() for j in range(nb)])), "all_shard_table_bytes": int(gb.sum())}
del index
res = {k: fn() for k, fn in CFG.items()}                    # compile and warm up
for k in CFG:
    cand = res[k][0]
    META[k]["true_token_in_64_on_these_positions"] = float((cand == y[..., None]).any(-1).mean())
    if len(res[k]) > 3:
        META[k]["table_rows_read_per_list"] = float(res[k][3].mean())
for pname in ("first", "repeat"):
    best = {k: 1e9 for k in CFG}
    for rep in range(3):
        for k, fn in CFG.items():
            t1 = time.perf_counter(); fn(); best[k] = min(best[k], time.perf_counter() - t1)
    for k in CFG:
        row = dict(META[k]); row.update({"config": k, "pass": pname, "microseconds_per_list": 1e6 * best[k] / x.size})
        R["rows"].append(row)
        print(pname, k, round(row["microseconds_per_list"], 2), "us/list", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in META[k].items()}, flush=True)
    json.dump(R, open(out, "w"), indent=1)
