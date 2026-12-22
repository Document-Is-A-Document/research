"""N6 (worker n6): choose the boost weight of the "whole index + boosted topic shards" lists on the VALIDATION split.
count(w) = count_full(w) + boost * count_selected_shards(w); selection as in phase 1 (K=1024, f, W=1024, restart at
headings, sticky, every 64 tokens). Reports coverage of the true token and how often the first candidate is the token.
  python experiments/n6m_boost_scan.py [f=0.05] [boosts=0,1,5,20,50,200] [split=validation] [threads=4]
Out: results/n6m_boost_scan_<split>.json
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
A = dict(f=0.05, boosts="0,1,5,20,50,200", split="validation", threads=4, K="1024")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
os.environ["NUMBA_NUM_THREADS"] = str(int(A["threads"]))
from paged_index import build_group_tables, unigram_fill  # noqa: E402
from paged_index_boost import paged_batch_shortlists_w, build_tables_with_whole  # noqa: E402
from topic_shards import window_vectors, select_blocks, max_shards_in_budget, shard_groups  # noqa: E402

V = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))["vocab"]
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
q = np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{A['split']}.npy")).astype(np.int64)
q_art = np.load(os.path.join(ROOT, "data", "n6", f"articles_{A['split']}.npy"))[:-1].astype(np.int64)
S = np.load(os.path.join(ROOT, "data", "n6", f"shards_wt103_K{A['K']}.npz"))
n_index = int(S["n_index"])
index = np.ascontiguousarray(train[:n_index]); del train
st = S["shard_tokens"].astype(np.int64)
K = len(st)
t0 = time.time()
TAB = build_tables_with_whole(index, V, shard_groups(S["art_lo"], S["art_hi"], S["assign"]), np.array([[0, n_index]], dtype=np.int64))
uni, uls = unigram_fill(index, V)
del index
print("tables", round(time.time() - t0), "s", flush=True)
f = float(A["f"])
Q = window_vectors(q, 64, 1024, S["idf"], S["P"], q_art)
sel, nsel = select_blocks(Q, S["C"], st, f * n_index, 2.0, max_shards_in_budget(st, f * n_index))
sel = np.ascontiguousarray(sel[:, :int(nsel.max())])
N, Tc = len(q), 2048
starts = np.arange(0, N, Tc)
R = {"split": A["split"], "f": f, "K": K, "rows": []}
for boost in [int(b) for b in A["boosts"].split(",")]:
    tot = dict(n=0, in64=0, in16=0, top1=0)
    for b0 in range(0, len(starts), 16):
        stt = starts[b0:b0 + 16]
        x = np.zeros((len(stt), Tc + 4), dtype=np.int64)
        for i, s in enumerate(stt):
            seg = q[s:s + Tc + 4]; x[i, :len(seg)] = seg
        if boost == 0:                                    # the whole index alone
            cand = paged_batch_shortlists_w(x, stt.astype(np.int64), 64, V, 64, np.zeros((1, 0), dtype=np.int32), np.zeros(1, dtype=np.int32),
                                            np.array([K], dtype=np.int64), 1, 1, *TAB, uni, uls)[0]
        else:
            cand = paged_batch_shortlists_w(x, stt.astype(np.int64), 64, V, 64, sel, nsel, np.array([K], dtype=np.int64), boost, 1, *TAB, uni, uls)[0]
        for i, s in enumerate(stt):
            p = s + 1 + np.arange(Tc + 4)
            ok = (p >= 5) & (p < N) & ((p >= s + 4) | (s == 0)) & (p < s + Tc + 4)
            hit = cand[i] == q[np.minimum(p, N - 1)][:, None]
            tot["n"] += int(ok.sum()); tot["in64"] += int((hit.any(1) & ok).sum()); tot["in16"] += int((hit[:, :16].any(1) & ok).sum()); tot["top1"] += int((hit[:, 0] & ok).sum())
    row = {"boost": boost, "positions": tot["n"], "true_token_in_64": tot["in64"] / tot["n"], "true_token_in_16": tot["in16"] / tot["n"], "first_candidate_is_true": tot["top1"] / tot["n"]}
    R["rows"].append(row)
    print(row, flush=True)
    json.dump(R, open(os.path.join(ROOT, "results", f"n6m_boost_scan_{A['split']}.json"), "w"), indent=1)
