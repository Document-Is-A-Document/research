"""P0: is the published models' decoding speed bound by memory traffic? (worker p0, cloud CPU, one thread)

The compiled engine evaluates the output layer as np.dot(wte, h): the whole V x d matrix is read once per token
(1M model: 50,257 x 64 float32 = 12.9 MB; 3M: 25.7 MB; ours: 8,192 x 128 = 4.2 MB). This times that product alone, and
the same number of multiply-adds on a matrix small enough to stay in the first-level caches, in interleaved rounds.
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python experiments/p0_membw.py [rounds=9]
Out: results/exp06clean_membw.json
"""
import json, os, sys, time
import numpy as np
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROUNDS = int(sys.argv[1].split("=")[1]) if len(sys.argv) > 1 else 9


@njit(cache=True)
def many(W, h, n):
    s = np.float32(0.0)
    for _ in range(n):
        z = np.dot(W, h)
        s += z[0]
        h[0] += np.float32(1e-9)                             # keep the loop from being hoisted
    return s


rng = np.random.default_rng(0)
CASES = {"published 1M output (50,257 x 64)": (50257, 64), "published 3M output (50,257 x 128)": (50257, 128),
         "ours full softmax output (8,192 x 128)": (8192, 128), "ours two-level head (65 x 128)": (65, 128),
         "cache-resident reference (512 x 64)": (512, 64), "cache-resident reference (512 x 128)": (512, 128)}
M = {k: (rng.standard_normal(s, dtype=np.float32), rng.standard_normal(s[1], dtype=np.float32)) for k, s in CASES.items()}
reps = {k: max(20, int(4e8 / (s[0] * s[1]))) for k, s in CASES.items()}      # ~4e8 multiply-adds per measurement
for k in CASES:
    many(*M[k], 3)
secs = {k: [] for k in CASES}
names = list(CASES)
for r in range(ROUNDS):
    for k in (names[r % len(names):] + names[:r % len(names)]):
        t0 = time.perf_counter(); many(*M[k], reps[k]); secs[k].append(time.perf_counter() - t0)
R = {"machine": "cloud CPU child container, not target hardware; one thread", "rounds": ROUNDS, "cases": {}}
for k, (V, d) in CASES.items():
    s = np.array(secs[k]) / reps[k]
    R["cases"][k] = {"rows": V, "d": d, "matrix_bytes": V * d * 4, "seconds_per_product_best": float(s.min()), "seconds_per_product_median": float(np.median(s)),
                     "madds_per_s_best": V * d / float(s.min()), "madds_per_s_median": V * d / float(np.median(s)),
                     "matrix_bytes_read_per_s_best": V * d * 4 / float(s.min()), "matrix_bytes_read_per_s_median": V * d * 4 / float(np.median(s))}
    print(f"{k:42s} {V * d * 4 / 1e6:6.2f} MB  {1e6 * s.min():8.1f} us best {1e6 * np.median(s):8.1f} us median   {V * d / s.min() / 1e9:5.2f} G madds/s   {V * d * 4 / s.min() / 1e9:5.2f} GB/s", flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "exp06clean_membw.json"), "w"), indent=1)
