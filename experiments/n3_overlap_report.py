"""Worker n3: verbatim overlap between the WikiText-103 evaluation splits and the train split (audit finding 5, M20).
For n in 16, 32, 64: the fraction of test / validation tokens that lie inside a span of n or more tokens occurring
verbatim in train (whole train split, and separately in the index part / gradient part of the M17 split).
Writes data/n3/overlap_n<n>.npz (masks over all tokens and over the scored targets) and results/n3_overlap.json.
  python experiments/n3_overlap_report.py
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from n3_common import DN3, T, load_tokens, n_scored  # noqa: E402
from n3_overlap import overlap_mask  # noqa: E402

os.makedirs(DN3, exist_ok=True)
train, valid, test = load_tokens()
n_index = int(len(train) * 0.8)
R = {"what": "fraction of evaluation tokens inside a span of >= n tokens that occurs verbatim in train (8k BPE)", "rows": []}
t0 = time.time()
for n in (16, 32, 64):
    out = {}
    for sname, arr in (("test", test), ("valid", valid)):
        m = overlap_mask(train, arr, n)
        ns = n_scored(len(arr), T)
        sc = m[1:1 + ns]                                    # scored target k is arr[k + 1]
        half = len(arr) // 2
        row = {"n": n, "split": sname, "tokens": int(len(arr)), "covered_all_train": float(m.mean()),
               "covered_first_half": float(m[:half].mean()), "covered_second_half": float(m[half:].mean()),
               "scored_targets": int(ns), "covered_scored_targets": float(sc.mean()),
               "covered_index_part_only": float(overlap_mask(train[:n_index], arr, n).mean()),
               "covered_gradient_part_only": float(overlap_mask(train[n_index:], arr, n).mean())}
        R["rows"].append(row); print(row, round(time.time() - t0), "s", flush=True)
        out[sname] = m; out[sname + "_scored"] = sc
    np.savez(os.path.join(DN3, f"overlap_n{n}.npz"), **out)
json.dump(R, open(os.path.join(ROOT, "results", "n3_overlap.json"), "w"), indent=1)
