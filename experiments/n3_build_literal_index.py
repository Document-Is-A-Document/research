"""Worker n3: build the literal successor index (escape_lm.build_index) for one index fraction and cache it under the
name experiments/04h_escape_cache.py uses (data/idx_cache_<tok>_<index_frac>.npz), so 04h and the n3 scripts load the
same arrays.   python experiments/n3_build_literal_index.py 0.8 [0.4 0.2 0.1]   (one build at a time: ~5 GB peak)"""
import os, sys, time, resource
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from escape_lm import build_index  # noqa: E402

train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
for a in sys.argv[1:]:
    frac = float(a)
    f = os.path.join(ROOT, "data", f"idx_cache_bpe8k_{frac}.npz")
    if os.path.exists(f):
        print("exists", f); continue
    t0 = time.time()
    IDX = build_index(train[:int(len(train) * frac)], 8192)
    np.savez(f, **{f"a{i}": x for i, x in enumerate(IDX)})
    print(frac, "index tokens", int(len(train) * frac), "bytes", sum(x.nbytes for x in IDX), "seconds", round(time.time() - t0),
          "peak RSS GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), flush=True)
    del IDX
