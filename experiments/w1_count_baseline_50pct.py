"""Worker w1, run C: count-only baselines on exactly the index data of the 60M two-level run
(first 50% of WikiText-103 train, bpe8k). Kneser-Ney order 4 and order 5, test bits/token on positions 5..end.
One order at a time (memory). Same format as results/exp04g_count_baseline.json.

  python experiments/w1_count_baseline_50pct.py [frac=0.5]
Out: results/w1_count_baseline_50pct.json
"""
import gc, json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from ngram import KneserNey  # noqa: E402

frac = float(sys.argv[1].split("=")[1]) if len(sys.argv) > 1 else 0.5
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy"))
n = int(len(train) * frac)                      # same expression as 04g_escape_softmax.py (n_index)
pos = np.arange(5, len(test))
tag = f"first{int(round(frac * 100))}pct"
R = {"train_tokens": n, "test_positions_scored": int(len(pos)),
     "note": f"count tier built on exactly the index portion used by the w1 60M two-level run (first {frac:.0%} of "
             "WikiText-103 train, bpe8k); test positions 5..end", "build_and_score_seconds": {}}
out = os.path.join(ROOT, "results", f"w1_count_baseline_{int(round(frac * 100))}pct.json")
for order in (4, 5):
    t0 = time.time()
    kn = KneserNey(train[:n], order, 8192)
    lk = kn.logprob(test, pos)
    lk = lk[0] if isinstance(lk, tuple) else lk
    R[f"kn{order}_{tag}_test_bits_per_token"] = float(-np.asarray(lk).mean() / math.log(2))
    R["build_and_score_seconds"][f"kn{order}"] = time.time() - t0
    print(order, R[f"kn{order}_{tag}_test_bits_per_token"], round(time.time() - t0), "s", flush=True)
    json.dump(R, open(out, "w"), indent=1)
    del kn, lk
    gc.collect()
