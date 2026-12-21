"""EXP-04j (worker w4): collect the index-size sweep of the two-level shortlist model and fit bits/token against
log10(index tokens) for the two-level model and for the count-only Kneser-Ney tiers on the same index slices.

  python experiments/04j_index_scaling_fit.py
In : results/exp04g_w4_idx_*.json (index_frac 0.025..0.4, seed 0), results/exp04g_esc64_prior.json (parent, 0.8, seed 0),
     results/w4_count_baselines.json
Out: results/w4_index_scaling.json and a markdown table on stdout.
Only finished runs (with a "test" block) are used. Least-squares straight line; residuals are reported per point.
The index size "needed for 3.9 bits/token" is a naive extrapolation of that line far outside the measured range.
"""
import glob, json, math, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TARGET = 3.9

runs = {}
for p in sorted(glob.glob(os.path.join(RES, "exp04g_w4_idx_*.json"))) + [os.path.join(RES, "exp04g_esc64_prior.json")]:
    r = json.load(open(p))
    if "test" not in r:
        continue
    a = r["args"]
    key = (float(a["index_frac"]), int(a["seed"]), int(a["m"]))
    runs[key] = r
base = {(r["index_frac"], r["order"]): r["test_bits_per_token"] for r in json.load(open(os.path.join(RES, "w4_count_baselines.json")))["rows"]}

rows = []
for (F, seed, m), r in sorted(runs.items()):
    t = r["test"]
    rows.append({"name": r["name"], "index_frac": F, "seed": seed, "m": m, "index_tokens": r["index_tokens"],
                 "index_bytes": r["shortlist_index_bytes"], "threads": r["threads"],
                 "test_bits_per_token": t["bits_per_token"], "valid_bits_per_token": r["valid"]["bits_per_token"],
                 "top1_exact": t["top1_acc_exact_greedy"], "top1_head_only": t["top1_acc_head_only_greedy"],
                 "true_in_shortlist": t["true_token_in_shortlist"], "mean_p_escape": t["mean_p_escape"],
                 "greedy_needs_tail": t["frac_positions_greedy_needs_tail"],
                 "kn4": base.get((F, 4)), "kn5": base.get((F, 5)),
                 "minus_kn4": t["bits_per_token"] - base[(F, 4)] if (F, 4) in base else None,
                 "minus_kn5": t["bits_per_token"] - base[(F, 5)] if (F, 5) in base else None,
                 "prior_scale_a": r.get("prior_scale_a"), "train_seconds": r.get("train_seconds")})


def fit(xs, ys):
    x, y = np.log10(np.asarray(xs, float)), np.asarray(ys, float)
    slope, icpt = np.polyfit(x, y, 1)
    res = y - (slope * x + icpt)
    need = 10 ** ((TARGET - icpt) / slope)
    return {"slope_bits_per_decade": float(slope), "intercept": float(icpt), "residuals_bits": [float(v) for v in res],
            "rms_residual_bits": float(np.sqrt((res ** 2).mean())), "n_points": len(xs),
            "index_tokens": [int(v) for v in xs], "bits": [float(v) for v in ys],
            f"EXTRAPOLATED_index_tokens_for_{TARGET}_bits": float(need),
            "local_slopes_bits_per_decade_between_neighbours": [float((y[i + 1] - y[i]) / (x[i + 1] - x[i])) for i in range(len(x) - 1)]}


sweep = [r for r in rows if r["seed"] == 0 and r["m"] == 64]          # one point per index size, seed 0, m = 64
fits = {}
if len(sweep) >= 3:
    n = [r["index_tokens"] for r in sweep]
    fits["two_level_m64_seed0"] = fit(n, [r["test_bits_per_token"] for r in sweep])
    fits["kn4"] = fit(n, [r["kn4"] for r in sweep])
    fits["kn5"] = fit(n, [r["kn5"] for r in sweep])
    big = [r for r in sweep if r["index_frac"] >= 0.1]               # upper decade only, to show the curvature
    if len(big) >= 3:
        nb = [r["index_tokens"] for r in big]
        fits["two_level_m64_seed0_frac>=0.1"] = fit(nb, [r["test_bits_per_token"] for r in big])
        fits["kn4_frac>=0.1"] = fit(nb, [r["kn4"] for r in big])
        fits["kn5_frac>=0.1"] = fit(nb, [r["kn5"] for r in big])
rep = [r["test_bits_per_token"] for r in rows if r["index_frac"] == 0.8 and r["m"] == 64]
noise = {"n_seeds": len(rep), "bits": rep, "mean": float(np.mean(rep)), "max_minus_min": float(max(rep) - min(rep)),
         "sample_std": float(np.std(rep, ddof=1)) if len(rep) > 1 else None} if rep else None
json.dump({"note": "index-size sweep, d=128 L=2 m=64 prior=1 tokens=2e7 grad_from=0.8; fits are least-squares lines in "
                   "log10(index tokens); the 3.9-bit index size is a naive EXTRAPOLATION, not a measurement",
           "rows": rows, "fits": fits, "seed_noise_at_index_frac_0.8_m64": noise},
          open(os.path.join(RES, "w4_index_scaling.json"), "w"), indent=1)

print("| F | seed | m | index tokens | two-level bits/tok | top-1 exact | true in shortlist | mean P(esc) | greedy needs tail | KN4 | KN5 | 2L-KN4 | 2L-KN5 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['index_frac']} | {r['seed']} | {r['m']} | {r['index_tokens']:,} | {r['test_bits_per_token']:.3f} | {100 * r['top1_exact']:.2f}% | "
          f"{100 * r['true_in_shortlist']:.2f}% | {r['mean_p_escape']:.3f} | {100 * r['greedy_needs_tail']:.1f}% | {r['kn4']:.3f} | {r['kn5']:.3f} | "
          f"{r['minus_kn4']:+.3f} | {r['minus_kn5']:+.3f} |")
for k, f in fits.items():
    print(f"\n{k}: slope {f['slope_bits_per_decade']:.3f} bits/decade, rms residual {f['rms_residual_bits']:.3f}, residuals "
          f"{[round(v, 3) for v in f['residuals_bits']]}, local slopes {[round(v, 3) for v in f['local_slopes_bits_per_decade_between_neighbours']]}, "
          f"EXTRAPOLATED index tokens for {TARGET} bits: {f[f'EXTRAPOLATED_index_tokens_for_{TARGET}_bits']:.3g}")
print("\nseed noise at F=0.8:", noise)
