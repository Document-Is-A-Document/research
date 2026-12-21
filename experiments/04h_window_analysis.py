"""EXP-04h side analysis (no model): where is the true next token when the m=64 index shortlist misses it?
Validation set, windows of 128, stride 64, second half scored (as in 04g/04h). Uses the cached index of 04h.
  python experiments/04h_window_analysis.py        -> results/exp04h_window_analysis.json
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from escape_lm import batch_shortlists  # noqa: E402
T, M_, V = 128, 64, 8192
with np.load(os.path.join(ROOT, "data", "idx_cache_bpe8k_0.8.npz")) as zf:
    IDX = [zf[f"a{i}"] for i in range(11)]
arr = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_validation.npy")).astype(np.int64)
half = T // 2
st = list(range(0, len(arr) - T - 1, half))
X = np.stack([arr[s:s + T] for s in st]); Y = np.stack([arr[s + 1:s + T + 1] for s in st])
cand = batch_shortlists(X, M_, V, *IDX)[0]
in_base = (cand == Y[..., None]).any(-1)[:, half:]
B = X.shape[0]
n0 = np.zeros((B, T - half), dtype=np.int64); dist = np.zeros_like(n0); foll1 = np.zeros_like(n0, dtype=bool); foll2 = np.zeros_like(n0, dtype=bool)
for j, t in enumerate(range(half, T)):
    eq = X[:, :t + 1] == Y[:, t:t + 1]                       # occurrences of the true next token at positions <= t
    n0[:, j] = eq.sum(1)
    last = np.where(eq.any(1), t - np.argmax(eq[:, ::-1], axis=1), -1)
    dist[:, j] = np.where(last >= 0, t - last, -1)
    m1 = (X[:, :t] == X[:, t:t + 1]) & (X[:, 1:t + 1] == Y[:, t:t + 1])          # earlier x[t] followed by the true token
    foll1[:, j] = m1.any(1)
    m2 = m1[:, 1:] & (X[:, :t - 1] == X[:, t - 1:t])
    foll2[:, j] = m2.any(1)
miss = ~in_base
R = {"what": "validation, m=64 index shortlist (80% index), windows of 128, stride 64, second half scored; all fractions are of scored positions",
     "tokens_scored": int(miss.size), "index_shortlist_miss": float(miss.mean()),
     "true_token_occurred_in_window": float((n0 > 0).mean()),
     "miss_and_true_token_occurred_in_window": float((miss & (n0 > 0)).mean()),
     "miss_and_followed_current_token_before": float((miss & foll1).mean()),
     "miss_and_followed_current_2gram_before": float((miss & foll2).mean()),
     "miss_and_in_window_by_count_in_window": {str(k): float((miss & (n0 == k)).mean()) for k in (1, 2, 3)} | {">=4": float((miss & (n0 >= 4)).mean())},
     "miss_and_in_window_by_distance": {f"<={k}": float((miss & (n0 > 0) & (dist <= k)).mean()) for k in (4, 8, 16, 32, 64, 127)}}
print(json.dumps(R, indent=1))
json.dump(R, open(os.path.join(ROOT, "results", "exp04h_window_analysis.json"), "w"), indent=1)
