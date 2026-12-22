"""N6 (worker n6): the full-index reference for the working-set curve. Kneser-Ney order 5 on the whole index portion
(first 80% of WikiText-103 train, bpe8k; ngram.KneserNey, the class every earlier count baseline used), scored on
positions 5..end of validation and test, with per-position log-probabilities saved for paired comparisons.

  python experiments/n6d_full_baseline.py
Out: results/n6d_full_baseline.json, data/n6/lp/full_<split>.npz
One build of ~6 GB: run it alone. Bits are hardware-independent; seconds are of a cloud CPU child container.
"""
import json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from ngram import KneserNey  # noqa: E402

V = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))["vocab"]
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
n_index = int(len(train) * 0.8)
t0 = time.time()
kn = KneserNey(train[:n_index], 5, V)
R = {"index_tokens": n_index, "order": 5, "build_seconds": round(time.time() - t0, 1), "table_bytes": int(kn.nbytes()),
     "n_grams": {str(k): int(v) for k, v in kn.n_grams().items()}, "discounts": {str(k): float(v) for k, v in kn.D.items()},
     "contexts": {str(k): int(len(v)) for k, v in kn.C.items()},
     "machine": "cloud CPU child container, not target hardware (seconds only)", "splits": {}}
os.makedirs(os.path.join(ROOT, "data", "n6", "lp"), exist_ok=True)
for split in ("validation", "test"):
    q = np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{split}.npy"))
    pos = np.arange(5, len(q))
    lp = np.zeros(len(q)); hit = np.zeros(len(q), dtype=np.int8)
    lp[pos], hit[pos] = kn.logprob(q, pos)
    np.savez(os.path.join(ROOT, "data", "n6", "lp", f"full_{split}.npz"), lp=lp.astype(np.float32), hit=hit)
    R["splits"][split] = {"positions_scored": int(len(pos)), "bits_per_token": float(-lp[pos].mean() / math.log(2)),
                          "frac_hit_level": {str(n): float((hit[pos] == n).mean()) for n in range(6)}}
    print(split, R["splits"][split], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "n6d_full_baseline.json"), "w"), indent=1)
