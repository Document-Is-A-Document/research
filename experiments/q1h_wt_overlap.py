"""Q1h (worker q1): WikiText-103 test tokens that lie inside spans of 32 or more tokens occurring verbatim in the train
split (data contamination notice of experiments/tasks/COMMON.md: a property of the standard split).

  python experiments/q1h_wt_overlap.py [n=32]
Every n-token window of the train stream is hashed (64-bit polynomial hash, as implementations/ngram.py); a test
position is "inside" if some n-token window of the test stream that covers it has a hash that occurs in train.
Out: data/q1/wt103_test_outside_overlap.npy   bool per TARGET of the scored test stream (target i = test token i+1):
                                              True = outside every such span
     results/q1_wt_overlap.json               shares
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from ngram import keys_all  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 32
t0 = time.time()
ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{s}.npy"))
train, test = ld("train"), ld("test")
kt = np.unique(keys_all(train, n))
ks = keys_all(test, n)                                     # window starting at test position s covers s .. s+n-1
i = np.searchsorted(kt, ks); i[i == len(kt)] = 0
hit = kt[i] == ks
cov = np.zeros(len(test) + 1, dtype=np.int64)              # difference array over covered positions
np.add.at(cov, np.flatnonzero(hit), 1); np.add.at(cov, np.flatnonzero(hit) + n, -1)
inside = np.cumsum(cov)[:len(test)] > 0
outside_tgt = ~inside[1:]
os.makedirs(os.path.join(ROOT, "data", "q1"), exist_ok=True)
np.save(os.path.join(ROOT, "data", "q1", "wt103_test_outside_overlap.npy"), outside_tgt)
R = {"n": n, "train_tokens": int(len(train)), "test_tokens": int(len(test)), "distinct_train_windows": int(len(kt)),
     "test_windows_found_in_train": float(hit.mean()), "share_of_test_tokens_inside_such_spans": float(inside.mean()),
     "share_of_test_targets_outside": float(outside_tgt.mean()), "seconds": time.time() - t0}
json.dump(R, open(os.path.join(ROOT, "results", "q1_wt_overlap.json"), "w"), indent=1)
print(R)
