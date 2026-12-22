"""P0 leak check (M17) on the clean stream, like for like: the two-level model BEFORE any gradient step (random
network, count prior from the index over train[:n_index]) scored with the SAME windowing on
  (a) the gradient slice train[n_index : n_index+n_grad]  (three chunks: start, middle, end; each begins after a separator)
  (b) the held-out clean evaluation stream.
If the index contained the gradient-training text, (a) would be much easier than (b) (that was the M17 leak, and in
part the state before de-duplication: 11% of gradient-slice stories had a copy in the index slice).
06d prints a step-0 pair too, but its train number is one batch of windows starting anywhere (0-127 tokens of context)
and its held-out number is the first 40,000 evaluation tokens only, so the two are not measured alike.

  python experiments/p0_leak_check.py [seed=0] [chunk=120000]
Out: results/exp06clean_leak_check.json
"""
import json, math, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402

A = dict(seed=0, chunk=120000, n_index=2e8, n_grad=6e7, threads=1)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v))
torch.set_num_threads(int(A["threads"]))
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
n_index, n_grad, T = int(A["n_index"]), int(A["n_grad"]), 128
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
IDX = tc.cached_index(n_index, V)
model = Head(V, 128, 2, T, 64, IDX, 0, True).eval()         # the model of 06d at step 0 (same seed, same construction order)
_, grad = tc.load_train(n_index, n_grad)
ev = tc.load_eval().astype(np.int64)


@torch.no_grad()
def score(arr):                                             # 06d.evaluate: windows of T, stride T/2, second half scored
    arr = torch.from_numpy(np.ascontiguousarray(arr).astype(np.int64))
    n = len(arr) - 1
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    lp, insl = np.zeros(n), np.zeros(n)
    for b in range(0, len(starts), 64):
        st = starts[b:b + 64]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        r = model.logp(x, y)
        for i, s in enumerate(st):
            lo = lo_of[s]
            lp[s + lo:s + T] = r[0][i, lo:].double().numpy(); insl[s + lo:s + T] = r[1][i, lo:].double().numpy()
    return {"tokens": int(n), "bits_per_token": float(-lp.mean() / math.log(2)), "true_token_in_shortlist": float(insl.mean())}


C = int(A["chunk"])
R = {"args": A, "model": "two-level d=128 L=2 m=64 prior=1 at initialisation (no gradient step)", "held_out": {}, "gradient_slice": {}}
R["held_out"]["clean_eval_all"] = score(ev)
R["held_out"]["clean_eval_first_chunk"] = score(ev[:C + 1])
R["held_out"]["clean_eval_first_40000_tokens_the_slice_06d_prints_during_training"] = score(ev[:40000])
sep = np.flatnonzero(grad == SEP)
for name, at in (("start", 0), ("middle", len(grad) // 2), ("end", len(grad) - C - 2000)):
    s = int(sep[np.searchsorted(sep, at)])                  # begin at a separator, like the evaluation stream
    R["gradient_slice"][name] = dict(score(grad[s:s + C + 1]), first_token=n_index + s)
g = np.mean([v["bits_per_token"] for v in R["gradient_slice"].values()])
R["gradient_slice_mean_bits_per_token"] = float(g)
R["held_out_minus_gradient_slice_bits_per_token"] = R["held_out"]["clean_eval_all"]["bits_per_token"] - float(g)
print(json.dumps(R, indent=1), flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "exp06clean_leak_check.json"), "w"), indent=1)
