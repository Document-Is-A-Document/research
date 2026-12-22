"""Worker v1, item 1: split the two-level model's test loss into the list-membership decision (the escape unit) and
the two softmaxes, on positions whose true token is / is not in the 64-candidate list, next to the full-softmax
model of the same core on the same positions.

  python experiments/v1_d256_escape_split.py [two=v1_esc64_prior_d256] [full=v1_d256L2_dense_g80] [out=v1_d256_escape_split]
In : data/dump/exp04g_<two>_test.npz (lp, in_shortlist, p_escape), data/dump/exp04e_<full>_test.npz   (dump=1 runs)
Out: results/<out>.json.  bits/token; hardware-independent.
  in-list position :  -log2 P(w) = -log2(1 - P(ESC)) - log2 P(w | in list)
  out-of-list      :  -log2 P(w) = -log2 P(ESC)      - log2 P(w | outside the list)
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = dict(two="v1_esc64_prior_d256", full="v1_d256L2_dense_g80", out="v1_d256_escape_split")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = v
LN2 = math.log(2)
z = np.load(os.path.join(ROOT, "data", "dump", f"exp04g_{A['two']}_test.npz"))
lp, il, pe = z["lp"].astype(np.float64), z["in_shortlist"], z["p_escape"].astype(np.float64)
d = np.load(os.path.join(ROOT, "data", "dump", f"exp04e_{A['full']}_test.npz"))["lp"].astype(np.float64)
assert len(d) == len(lp)
ol = ~il
p = float(ol.mean())
member = np.where(ol, -np.log2(pe), -np.log2(1 - pe))
R = {"two_level_run": A["two"], "full_softmax_run": A["full"], "test_tokens": int(len(lp)), "share_out_of_list": p,
     "out_of_list": {"two_level_bits": float(-lp[ol].mean() / LN2), "minus_log2_p_escape": float(-np.log2(pe[ol]).mean()),
                     "tail_softmax_bits": float((-lp[ol] / LN2 + np.log2(pe[ol])).mean()), "full_softmax_bits": float(-d[ol].mean() / LN2),
                     "mean_p_escape": float(pe[ol].mean())},
     "in_list": {"two_level_bits": float(-lp[il].mean() / LN2), "minus_log2_one_minus_p_escape": float(-np.log2(1 - pe[il]).mean()),
                 "within_list_softmax_bits": float((-lp[il] / LN2 + np.log2(1 - pe[il])).mean()), "full_softmax_bits": float(-d[il].mean() / LN2),
                 "mean_p_escape": float(pe[il].mean())},
     "list_membership_cross_entropy_bits_per_token": float(member.mean()),
     "list_membership_entropy_at_base_rate_bits": float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p))),
     "two_level_bits_per_token": float(-lp.mean() / LN2),
     "of_which_membership_decision": float(member.mean()),
     "of_which_within_list_softmax": float(((-lp / LN2 - member) * il).mean()),
     "of_which_tail_softmax": float(((-lp / LN2 - member) * ol).mean())}
json.dump(R, open(os.path.join(ROOT, "results", A["out"] + ".json"), "w"), indent=1)
print(json.dumps(R, indent=1))
