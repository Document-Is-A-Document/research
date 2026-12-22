"""EXP-06l (worker p2): leak check of a trained 06j model. Bits/token of the same checkpoint on four token streams:
  eval_all_contaminated   the fixed evaluation set (validation file; 602 of its 1,891 stories are verbatim in train)
  eval_clean  the same stream without those 602 stories (the remaining stories concatenated, separators kept)
  fresh       train stream [n_index+n_grad+10M, +360k): never in the index, never used for gradients
  gradient    train stream [n_index+1M, +360k): gradient-training region (windows were sampled from it)
  index       train stream [1M, +360k): inside the successor index (the model's count features include these
              very positions: this is the leak M17 describes, shown on purpose as the positive control)
No leak <=> fresh ~ eval (same distribution up to file differences) and gradient not far below fresh.
Scoring as in 06j: windows of T, stride T/2, second half scored, all tokens (separators included).

  python experiments/06l_tinystories_leak_check.py NAME [threads]      Out: results/exp06l_leak_check_NAME.json
"""
import json, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
NAME = sys.argv[1]
TH = sys.argv[2] if len(sys.argv) > 2 else "1"
os.environ.setdefault("NUMBA_NUM_THREADS", TH)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402
from escape_cache_lm import CacheHead  # noqa: E402

torch.set_num_threads(int(TH))
meta = json.load(open(os.path.join(ROOT, "results", f"exp06j_{NAME}.json")))
A = meta["args"]
m, c, recent, feats, T, d, L = int(A["m"]), int(A["c"]), int(A["recent"]), int(A["feats"]), int(A["T"]), int(A["d"]), int(A["L"])
n_index, n_grad = int(A["n_index"]), int(A["n_grad"])
V = tc.info()["vocab"]
if int(A["prior"]) == 2:
    z = np.load(os.path.join(ROOT, "data", "idx", f"ts_bpe8k_succ4kn_{n_index}.npz"))
    IDX = [z[f"a{i}"] for i in range(len(z.files))]
else:
    IDX = tc.cached_index(n_index, V)
CACHE = c > 0 or feats > 0
model = CacheHead(V, d, L, T, m, IDX, c=c, feats=bool(feats), recent=bool(recent), prior=bool(int(A["prior"]))) if CACHE \
    else Head(V, d, L, T, m, IDX, 0, bool(int(A["prior"])))
model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts06j_{NAME}.pt"), map_location="cpu")); model.eval()
tr = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")
N = 360_000
ev = tc.load_eval().astype(np.int64)
SEP = tc.info()["sep_id"]
_dup = np.array(json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))["dup"])
_story = np.cumsum(ev == SEP) - 1                         # the separator that opens story k carries k
_keep = np.r_[_dup, 1][_story] == 0                       # drop the tokens (and opening separator) of stories verbatim in train
streams = {"eval_all_contaminated": ev, "eval_clean": ev[_keep],
           "fresh": np.asarray(tr[n_index + n_grad + 10_000_000:][:N]).astype(np.int64),
           "gradient": np.asarray(tr[n_index + 1_000_000:][:N]).astype(np.int64),
           "index": np.asarray(tr[1_000_000:][:N]).astype(np.int64)}
R = {"name": NAME, "scoring": "windows of T, stride T/2, second half scored; all tokens", "streams": {}}
half = T // 2
with torch.no_grad():
    for sname, arr in streams.items():
        arr = torch.from_numpy(arr)
        starts = list(range(0, len(arr) - T - 1, half))
        tot, n, inl = 0.0, 0, 0.0
        for b in range(0, len(starts), max(1, 4096 // T)):
            st = starts[b:b + max(1, 4096 // T)]
            x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
            out = model.logp(x, y)
            tot += float(-out[0][:, half:].double().sum()); n += out[0][:, half:].numel(); inl += float(out[1][:, half:].float().sum())
        R["streams"][sname] = {"tokens_scored": n, "bits_per_token": tot / n / math.log(2), "true_token_in_shortlist": inl / n}
        print(sname, R["streams"][sname], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"exp06l_leak_check_{NAME}.json"), "w"), indent=1)
