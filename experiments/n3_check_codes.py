"""Worker n3: consistency check of the neural keys. The code a running model computes for a position (key model
forward on an evaluation-style window, int8 rounding, tree assignment: escape_keyed_lm.NeuralKeyFn) must equal the
code under which that position's successor was filed during the index pass (data/n3/codes_<key>_<pq>.npy).
  python experiments/n3_check_codes.py   -> results/n3_check_codes.json
"""
import json, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from escape_keyed_lm import NeuralKeyFn  # noqa: E402
from n3_common import DN3, load_key_model, load_pq, load_tokens  # noqa: E402
from neural_key import parse_levels  # noqa: E402

torch.set_num_threads(1)
train = load_tokens()[0]
rows = []
for key in ("kd", "k2"):
    pq = load_pq(key, "t64"); km = load_key_model(key)
    fn = NeuralKeyFn(km, pq, parse_levels("J;c0;c1"))
    codes = np.load(os.path.join(DN3, f"codes_{key}_t64.npy"), mmap_mode="r")
    for s0 in (64 * 20000, 64 * 800000, 64 * 1600000):
        st = np.arange(s0, s0 + 64 * 40, 64)
        x = np.stack([train[s:s + 128].astype(np.int64) for s in st])
        c = fn.codes(x).reshape(len(st), 128, 2)
        same = np.concatenate([(c[i, 64:] == np.asarray(codes[s + 64:s + 128]).astype(np.int64)).all(1) for i, s in enumerate(st)])
        rows.append({"key_model": key, "first_position": int(s0 + 64), "positions": int(same.size), "identical_codes": float(same.mean())})
        print(rows[-1], flush=True)
json.dump({"what": "codes computed on the fly for windows of index text vs the codes filed by the index pass", "rows": rows},
          open(os.path.join(ROOT, "results", "n3_check_codes.json"), "w"), indent=1)
