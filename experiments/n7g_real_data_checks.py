"""n7g: properness check of the context-mixing head on the REAL WikiText-103 index (the unit tests use a 60-token toy
vocabulary). For sampled test positions the tail mass Z used by the fast path is compared with the sum of the dense
reference tail distribution over all tokens outside the candidate set, and the dense reference with its own sum:
  P(vocabulary) = sum_S P_head + P(ESC) * (sum_{w not in S} q(w)) / Z   = 1  iff  sum_{w not in S} q(w) = Z.
Also: the tail term of tail targets against the dense reference.

  python experiments/n7g_real_data_checks.py [run=w_c8s] [n=600]
Out: results/n7_real_data_checks.json
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import cm_data, cm_index as ci, cm_head as ch, cm_skip  # noqa: E402

A = dict(run="w_c8s", n=600)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
meta = json.load(open(os.path.join(ROOT, "results", f"n7_cm_{A['run']}.json")))["args"]
D = cm_data.load(meta["data"], index_frac=float(meta["index_frac"]), n_index=int(meta["n_index"]), n_grad=0, need_index=False)
idx = ci.load_cm_index(cm_data.index_dir(D["tag"], int(meta["N"])), mmap=True)
cfg = np.load(os.path.join(ROOT, "data", "ckpt", f"n7_cm_{A['run']}.npz"))["cfg"]
feat = ch.Features(idx, cfg, cm_skip.load_skip(cm_skip.skip_dir(D["tag"])) if cfg[ch.C_SKIP] else None)
arr = D["evals"]["test" if meta["data"] == "wt103" else "eval"]
T = 128
rng = np.random.default_rng(0)
starts = np.sort(rng.integers(0, len(arr) - T - 2, 40)).astype(np.int64)
b = feat.batch(arr, starts, T, 0)
worst_z = worst_sum = worst_tgt = 0.0
n = n_tail = 0
types = [0, 0]
for bi, s in enumerate(starts):
    for p in rng.choice(T, size=int(A["n"]) // len(starts), replace=False):
        t = int(s + p)
        ttype = int(b["aux"][bi, p, 3])
        types[ttype] += 1
        q = feat.dense_tail(arr, t, int(s), ttype)
        cand = b["cand"][bi, p]
        Zd = q.sum() - q[cand].sum()
        Z = b["aux"][bi, p, 0]
        worst_sum = max(worst_sum, abs(q.sum() - 1))
        worst_z = max(worst_z, abs(Z - Zd) / Zd)
        if b["tgt"][bi, p] == len(cand):
            n_tail += 1
            worst_tgt = max(worst_tgt, abs(b["aux"][bi, p, 2] - np.log(q[arr[t + 1]] / Zd)))
        n += 1
R = {"run": A["run"], "positions": n, "positions_by_tail_type_level2_orderN": types, "tail_targets": n_tail,
     "max_abs_dense_tail_sum_minus_1": worst_sum, "max_relative_error_of_tail_mass": worst_z,
     "max_abs_error_of_tail_target_log_term_nat": worst_tgt,
     "meaning": "total probability over the vocabulary deviates from 1 by at most P(ESC) * max_relative_error_of_tail_mass"}
print(R)
out = os.path.join(ROOT, "results", "n7_real_data_checks.json")
allr = json.load(open(out)) if os.path.exists(out) else {}
allr[A["run"]] = R
json.dump(allr, open(out, "w"), indent=1)
