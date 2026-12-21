"""Worker w2, run B: count-only Kneser-Ney baselines on exactly the index portion of run A.

  python experiments/w2_count_baseline.py [frac=0.5]
Kneser-Ney order 4 and order 5 (one at a time) on the first `frac` of data/tok/wt103_bpe8k_train.npy,
test bits/token on positions 5..end of the test split. Out: results/w2_count_baseline_50pct.json
(same format as results/exp04g_count_baseline.json).
"""
import gc, json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from ngram import KneserNey  # noqa: E402

frac = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy"))
n = int(len(train) * frac)
pct = int(round(frac * 100))
pos = np.arange(5, len(test))
R = {}
out = os.path.join(ROOT, "results", f"w2_count_baseline_{pct}pct.json")
for order in (4, 5):
    t0 = time.time()
    kn = KneserNey(train[:n], order, 8192)
    lp, _hit = kn.logprob(test, pos)
    R[f"kn{order}_first{pct}pct_test_bits_per_token"] = float(-np.mean(lp) / math.log(2))
    R[f"kn{order}_build_and_score_seconds"] = time.time() - t0
    print(order, R, flush=True)
    del kn, lp, _hit; gc.collect()
R["train_tokens"] = n
R["test_positions_scored"] = int(len(pos))
R["note"] = (f"count tier built on exactly the index portion used by w2_esc64_d256L2 (first {pct}% of WikiText-103 "
             "train, bpe8k); test positions 5..end; timing: cloud CPU child container, not target hardware")
json.dump(R, open(out, "w"), indent=1)
