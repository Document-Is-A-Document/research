"""EXP-04i (worker w4): count-only baselines on exactly the index portions used by the index-size sweep of EXP-04g.

For each index fraction F and each order N, an interpolated Kneser-Ney model (implementations/ngram.py) is built on
the first int(len(train) * F) tokens of data/tok/wt103_bpe8k_train.npy (the same slice 04g_escape_softmax.py gives
to build_index) and scored on positions 5..end of the test split.

  python experiments/04i_count_baselines.py [fracs=0.8,0.4,0.2,0.1,0.05,0.025] [orders=4,5] [out=w4_count_baselines]
Out: results/<out>.json (rewritten after every (F, order) pair; pairs already present are skipped).
One model in memory at a time (order 5 on 108 M tokens needs ~6 GB). Numbers are probabilities, not timings;
the seconds recorded are of the machine it ran on (cloud CPU child container, not target hardware).
"""
import gc, json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from ngram import KneserNey  # noqa: E402

A = dict(fracs="0.8,0.4,0.2,0.1,0.05,0.025", orders="4,5", out="w4_count_baselines")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = v
V = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))["vocab"]
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy"))
pos = np.arange(5, len(test))
out_path = os.path.join(ROOT, "results", A["out"] + ".json")
R = json.load(open(out_path)) if os.path.exists(out_path) else {
    "note": "interpolated Kneser-Ney built on the first index_frac of WikiText-103 train (bpe8k), exactly the slice "
            "EXP-04g uses for its successor index; test bits/token on positions 5..end of the test split",
    "machine": "cloud CPU child container, not target hardware (seconds only; bits are hardware-independent)",
    "vocab": V, "train_tokens_total": int(len(train)), "test_positions_scored": int(len(pos)), "rows": []}
done = {(r["index_frac"], r["order"]) for r in R["rows"]}
for F in [float(x) for x in A["fracs"].split(",")]:
    n = int(len(train) * F)
    for order in [int(x) for x in A["orders"].split(",")]:
        if (F, order) in done:
            continue
        t0 = time.time()
        kn = KneserNey(train[:n], order, V)
        t1 = time.time()
        lp, hit = kn.logprob(test, pos)
        row = {"index_frac": F, "index_tokens": n, "order": order,
               "test_bits_per_token": float(-lp.mean() / math.log(2)),
               "frac_test_ngrams_seen_at_full_order": float((hit == order).mean()),
               "table_bytes": int(kn.nbytes()), "build_seconds": round(t1 - t0, 1), "score_seconds": round(time.time() - t1, 1)}
        print(row, flush=True)
        R["rows"].append(row)
        json.dump(R, open(out_path, "w"), indent=1)
        del kn, lp, hit
        gc.collect()
