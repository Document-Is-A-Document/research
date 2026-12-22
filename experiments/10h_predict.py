"""EXP-10h (worker p10): PREDICTED wall-clock ratio of lossless speculation with the draft head (formula of M7).

Not a measurement.  For a policy with T tokens, P passes, Dr verified draft positions and Hs head evaluations
(replay counts of 10d, hardware-independent) the predicted speed ratio over plain greedy decoding is

    S = T / ( P + alpha * Dr + (c_h * Hs + c_t * T) / c_0 )

alpha : cost of one extra verified position relative to a one-token pass (assumed: 0.01, 0.02, 0.05)
c_h   : cost of one head evaluation (one drafted token of a chain), MEASURED on one thread of this cloud CPU (10e)
c_t   : cost of handing one true state to the head (per emitted token), measured likewise
c_0   : duration of a one-token pass of the target on the hypothetical machine.  It is not measured for any
        machine on which alpha is 0.01-0.05, so it is a parameter: the table is given for several values, among
        them this cloud CPU's own measured pass (where the measured alpha is much larger, see 10f).
For every (alpha, c_0, head cost) the policy is CHOSEN on the 300 held-out store prompts and its ratio on the
test prompts is reported; the best index-only policy (no head) is chosen and reported the same way.

  python experiments/10h_predict.py <head tag> [model]
Out: results/exp10h_predict_<model>_<tag>.json
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "SmolLM2-135M-Instruct"
PJ = json.load(open(os.path.join(ROOT, "results", f"exp10d_policies_{name}_{tag}.json")))
CJ = json.load(open(os.path.join(ROOT, "results", f"exp10e_head_cost_{name}.json")))
H = CJ["heads"][tag]
POL = PJ["policies"]


def S(d, alpha, ch, ct, c0):
    return d["tokens"] / (d["passes"] + alpha * d["drafted_positions"] + (ch * d["head_steps"] + ct * d["tokens"]) / c0)


head_costs = {"free head (upper bound)": (0.0, 0.0)}
if "fast_1thread_us" in H:
    ct_ = H["fast_1thread_us"]["per_true_position_added"] * 1e-6
    head_costs["numpy path, exact 49,152-way argmax, 1 CPU thread (measured)"] = (H["fast_1thread_us"]["per_drafted_token_total"] * 1e-6, ct_)
    head_costs["numpy path, body only (output stage free; e.g. done on the GPU)"] = (H["fast_1thread_us"]["body_only_tokens_given"] * 1e-6, ct_)
    if "shortlist4096_1thread_us" in H:
        head_costs["numpy path, 4,096-token shortlist argmax, 1 CPU thread (measured; counts are those of the exact argmax)"] = (
            H["shortlist4096_1thread_us"]["fast_per_drafted_token_total"] * 1e-6, ct_)
head_costs["PyTorch path, exact argmax, 1 CPU thread (measured)"] = (
    H["pytorch_1thread_us"]["per_drafted_token_total"] * 1e-6, H["pytorch_1thread_us"]["per_true_position_added"] * 1e-6)
c0s = {"c_0 = 5 ms": 0.005, "c_0 = 10 ms": 0.010, "c_0 = 20 ms": 0.020,
       "c_0 = this cloud CPU, 4 threads (measured %.1f ms)" % (1e3 * CJ["target_pass_seconds"]["4_threads"]["0"]): CJ["target_pass_seconds"]["4_threads"]["0"]}
is_index = lambda n: n.startswith("index") or n.startswith("context")
R = {"tag": tag, "model": name, "label": "PREDICTION from replay counts and measured head cost; not a wall-clock measurement",
     "head_cost_seconds": {k: {"per_head_evaluation": v[0], "per_emitted_token": v[1]} for k, v in head_costs.items()}, "table": []}
for alpha in (0.0, 0.01, 0.02, 0.05, 0.1):
    for c0n, c0 in c0s.items():
        # index-only reference (no head cost)
        bi = max((n for n in POL if is_index(n)), key=lambda n: S(POL[n]["val"], alpha, 0, 0, c0))
        row0 = {"alpha": alpha, "c0": c0n, "index_only_policy": bi, "index_only_S_test": S(POL[bi]["test"], alpha, 0, 0, c0)}
        for hn, (ch, ct) in head_costs.items():
            best = max(POL, key=lambda n: S(POL[n]["val"], alpha, 0 if is_index(n) else ch, 0 if is_index(n) else ct, c0))
            bh = max((n for n in POL if n.startswith("head") and "index" not in n), key=lambda n: S(POL[n]["val"], alpha, ch, ct, c0))
            row = dict(row0)
            row.update({"head_cost": hn, "best_policy": best,
                        "best_S_test": S(POL[best]["test"], alpha, 0 if is_index(best) else ch, 0 if is_index(best) else ct, c0),
                        "best_tokens_per_pass_test": POL[best]["test"]["tokens_per_pass"],
                        "head_alone_policy": bh, "head_alone_S_test": S(POL[bh]["test"], alpha, ch, ct, c0)})
            R["table"].append(row)
# break-even: the largest cost of one head evaluation, as a fraction of a target pass, at which the policy chosen on
# held-out still uses the head (per-emitted-token cost taken as the measured ratio to the per-evaluation cost)
ratio_t = (H["fast_1thread_us"]["per_true_position_added"] / H["fast_1thread_us"]["per_drafted_token_total"]) if "fast_1thread_us" in H else 0.0
if "shortlist4096_1thread_us" in H:
    ratio_t = H["fast_1thread_us"]["per_true_position_added"] / H["shortlist4096_1thread_us"]["fast_per_drafted_token_total"]
R["break_even"] = {"per_emitted_token_cost_as_fraction_of_head_evaluation": ratio_t, "rows": []}
for alpha in (0.0, 0.01, 0.02, 0.05, 0.1):
    def chosen(r):
        return max(POL, key=lambda n: S(POL[n]["val"], alpha, 0 if is_index(n) else r, 0 if is_index(n) else r * ratio_t, 1.0))
    lo, hi = 0.0, 2.0
    if is_index(chosen(lo)):
        be = 0.0
    else:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if is_index(chosen(mid)):
                hi = mid
            else:
                lo = mid
        be = lo
    row = {"alpha": alpha, "break_even_head_evaluation_cost_fraction_of_pass": be, "points": []}
    for r in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1):
        n = chosen(r)
        bi = max((m for m in POL if is_index(m)), key=lambda m: S(POL[m]["val"], alpha, 0, 0, 1.0))
        row["points"].append({"head_evaluation_cost_fraction_of_pass": r, "policy": n,
                              "S_test": S(POL[n]["test"], alpha, 0 if is_index(n) else r, 0 if is_index(n) else r * ratio_t, 1.0),
                              "index_only_S_test": S(POL[bi]["test"], alpha, 0, 0, 1.0)})
    R["break_even"]["rows"].append(row)
json.dump(R, open(os.path.join(ROOT, "results", f"exp10h_predict_{name}_{tag}.json"), "w"), indent=1)
for row in R["break_even"]["rows"]:
    print("alpha", row["alpha"], "break-even head evaluation cost / pass:", round(row["break_even_head_evaluation_cost_fraction_of_pass"], 4),
          [(p_["head_evaluation_cost_fraction_of_pass"], p_["policy"], round(p_["S_test"], 2)) for p_ in row["points"]])
for r in R["table"]:
    if r["c0"].startswith("c_0 = 10") or "cloud" in r["c0"]:
        print(r["alpha"], r["c0"][:22], "|", r["head_cost"][:38], "|", r["best_policy"], round(r["best_S_test"], 3), "| head", r["head_alone_policy"],
              round(r["head_alone_S_test"], 3), "| index", r["index_only_policy"], round(r["index_only_S_test"], 3))
