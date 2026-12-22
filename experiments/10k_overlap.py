"""EXP-10k (worker p10): how the head's drafts and the index drafts overlap (test prompts without an identical
store prompt, de-duplicated store, k = 16).  Position statistics over all starts t >= 1 (not pass-weighted: a long
copy run counts at every position inside it), from the replay material of 10c.

  python experiments/10k_overlap.py <head tag> [model]
Out: results/exp10k_overlap_<model>_<tag>.json
"""
import importlib.util, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "SmolLM2-135M-Instruct"
spec = importlib.util.spec_from_file_location("pol", os.path.join(ROOT, "experiments", "10d_policies.py"))
sys.argv = ["10d", tag, name]
pol = importlib.util.module_from_spec(spec); spec.loader.exec_module(pol)
R = pol.Rep("test")
PJ = json.load(open(os.path.join(ROOT, "results", f"exp10d_policies_{name}_{tag}.json")))
Bc, Bs = pol.table(PJ["fused"]["bias_context"]), pol.table(PJ["fused"]["bias_store"])
Li = pol.index_policy(R, 16)[0]; Lh = pol.head_policy(R, 16)[0]; Lf = pol.fused_policy(R, 16, Bc, Bs)[0]
m = R.t >= 1
out = {"tag": tag, "model": name, "note": "all start positions t>=1 (position-averaged, not pass-weighted), k=16",
       "positions": int(m.sum()),
       "frac_index_accepts_something": float((Li[m] > 0).mean()), "frac_head_accepts_something": float((Lh[m] > 0).mean()),
       "frac_either": float(((Li > 0) | (Lh > 0))[m].mean()), "frac_both": float(((Li > 0) & (Lh > 0))[m].mean()),
       "frac_fused_accepts_something": float((Lf[m] > 0).mean()),
       "mean_L_index": float(Li[m].mean()), "mean_L_head": float(Lh[m].mean()), "mean_L_fused": float(Lf[m].mean()),
       "mean_max_of_index_and_head_oracle_switch": float(np.maximum(Li, Lh)[m].mean()),
       "frac_fused_longer_than_both": float((Lf > np.maximum(Li, Lh))[m].mean()),
       "frac_fused_shorter_than_the_better_one": float((Lf < np.maximum(Li, Lh))[m].mean()), "by_index_match_order": {}}
bn = np.maximum(R.ctx_n, R.st_n)
ok1 = R.rank[:, 0] == 0
for lo, hi in ((0, 0), (1, 1), (2, 3), (4, 7), (8, 16)):
    mm = m & (bn >= lo) & (bn <= hi)
    out["by_index_match_order"][f"{lo}-{hi}"] = {"share_of_positions": float(mm.sum() / m.sum()),
                                                 "head_first_drafted_token_right": float(ok1[mm].mean()),
                                                 "index_first_drafted_token_right": float((Li > 0)[mm].mean())}
json.dump(out, open(os.path.join(ROOT, "results", f"exp10k_overlap_{name}_{tag}.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
