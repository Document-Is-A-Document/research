"""EXP-N4f: where does a soft index help? Bits/token of the finished n4 runs by how often the 3-token context of the
scored position occurs in the index corpus (task n4; the idea's mechanism: "for contexts seen one to three times a
single teacher distribution carries the information of many samples").

  python experiments/n4f_by_context_count.py N_INDEX RUN [RUN ...]       e.g. 5e7 H50 S50m S50L H200
For every evaluation position (story tokens 2.., as everywhere) the number of occurrences of its 3-token context in
train[:N_INDEX] is counted (hash keys as in the index), positions are grouped (0, 1, 2-3, 4-15, 16-255, 256+), and
the mean bits/token of each run in each group is reported with its share of the total difference to the first run.
Out: results/n4_by_context_count_<N_INDEX>.json (and a markdown table on stdout).
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import n4_common as nc  # noqa: E402
from ngram import keys_all, keys_at  # noqa: E402

N = int(float(sys.argv[1]))
runs = sys.argv[2:]
tok = nc.load_slice(0, N)
K = np.sort(keys_all(tok[:N - 1], 3))                         # 3-token contexts that have a successor inside the region
uk, cnt = np.unique(K, return_counts=True)
del K
ev = nc.load_eval().astype(np.int64)
sid, nbytes, flags = nc.eval_story_info()
tg, prev = ev[1:], ev[:-1]
scored = (tg != 0) & (prev != 0)
pos = np.arange(len(ev) - 1)                                  # target i+1 has the context ending at i
occ = np.zeros(len(pos), dtype=np.int64)
ok = pos >= 2
q = keys_at(ev, pos[ok], 3)
j = np.minimum(np.searchsorted(uk, q), len(uk) - 1)
occ[ok] = np.where(uk[j] == q, cnt[j], 0)
bounds = [(0, 0), (1, 1), (2, 3), (4, 15), (16, 255), (256, 10 ** 12)]
LP = {r: -np.load(os.path.join(nc.D4, f"eval_{r}.npz"))["lp"].astype(np.float64) / math.log(2) for r in runs}
INL = {r: np.load(os.path.join(nc.D4, f"eval_{r}.npz"))["in_sl"].astype(np.float64) for r in runs}
R = {"index_tokens": N, "runs": runs, "groups": [], "note": "story tokens 2.. of all evaluation stories; occurrences of the 3-token context in train[:N]"}
tot = {r: float(LP[r][scored].mean()) for r in runs}
print("| occurrences of the 3-token context | share of positions | " + " | ".join(f"{r} bits/token" for r in runs) + " | "
      + " | ".join(f"{r} - {runs[0]}, contribution to the total" for r in runs[1:]) + " | " + " | ".join(f"{r} in list" for r in runs) + " |")
print("|" + "---|" * (2 + len(runs) + len(runs) - 1 + len(runs)))
for lo, hi in bounds:
    g = scored & (occ >= lo) & (occ <= hi)
    share = float(g.sum() / scored.sum())
    row = {"occurrences": [lo, hi], "share_of_positions": share, "bits_per_token": {r: float(LP[r][g].mean()) for r in runs},
           "in_list": {r: float(INL[r][g].mean()) for r in runs},
           "contribution_to_total_difference_vs_first": {r: float((LP[r][g] - LP[runs[0]][g]).sum() / scored.sum()) for r in runs[1:]}}
    R["groups"].append(row)
    name = str(lo) if lo == hi else (f"{lo}+" if hi > 10 ** 9 else f"{lo}-{hi}")
    print(f"| {name} | {100 * share:.1f}% | " + " | ".join(f"{row['bits_per_token'][r]:.3f}" for r in runs) + " | "
          + " | ".join(f"{row['contribution_to_total_difference_vs_first'][r]:+.4f}" for r in runs[1:]) + " | "
          + " | ".join(f"{100 * row['in_list'][r]:.1f}%" for r in runs) + " |")
R["total_bits_per_token"] = tot
print("| all | 100% | " + " | ".join(f"{tot[r]:.3f}" for r in runs) + " | " + " | ".join(f"{tot[r] - tot[runs[0]]:+.4f}" for r in runs[1:]) + " | "
      + " | ".join(f"{100 * INL[r][scored].mean():.1f}%" for r in runs) + " |")
json.dump(R, open(os.path.join(ROOT, "results", f"n4_by_context_count_{N}.json"), "w"), indent=1)
