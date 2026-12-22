#!/usr/bin/env python3
"""Recomputes, from result files already in the repository, the fits quoted in research/SCALING_RESULTS.md
(worker c1, 2026-12-22). No model is run and nothing is measured: this is arithmetic on stored numbers, so that
every slope in SCALING_RESULTS.md has a range, a residual and a file behind it.

  python3 experiments/c1_scaling_checks.py        -> results/c1_scaling_checks.json
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda f: json.load(open(os.path.join(ROOT, "results", f), encoding="utf-8"))


def fit(xs, ys):
    """Least-squares line y = a + b * log10(x); returns slope per decade, intercept, rms residual, decades."""
    lx = [math.log10(x) for x in xs]
    n = len(lx)
    mx, my = sum(lx) / n, sum(ys) / n
    b = sum((u - mx) * (v - my) for u, v in zip(lx, ys)) / sum((u - mx) ** 2 for u in lx)
    a = my - b * mx
    res = [v - (a + b * u) for u, v in zip(lx, ys)]
    return {"slope_per_decade": round(b, 4), "intercept": round(a, 4), "rms_residual": round(math.sqrt(sum(r * r for r in res) / n), 4),
            "n_points": n, "x_min": min(xs), "x_max": max(xs), "decades": round(max(lx) - min(lx), 3),
            "end_to_end_slope_per_decade": round((ys[lx.index(max(lx))] - ys[lx.index(min(lx))]) / (max(lx) - min(lx)), 4),
            "neighbour_slopes_per_decade": [round((ys[i + 1] - ys[i]) / (lx[i + 1] - lx[i]), 3) for i in range(n - 1)] if lx == sorted(lx) else None}


out = {"note": "arithmetic on result files; nothing here is a new measurement"}

# M13: Kneser-Ney test bits/token against training tokens, per order (WikiText-103, GPT-2 BPE)
kn = R("exp04b_ngram_scaling_gpt2.json")
by = {}
for r in kn["runs"]:
    by.setdefault(r["order"], []).append((r["train_tokens"], r["test"]["bits_per_token"], r.get("table_bytes")))
out["M13_count_tier_vs_corpus"] = {"file": "results/exp04b_ngram_scaling_gpt2.json", "quantity": "test bits/token", "x": "training tokens"}
for o, pts in sorted(by.items()):
    pts.sort()
    out["M13_count_tier_vs_corpus"][f"order_{o}"] = dict(fit([p[0] for p in pts], [p[1] for p in pts]),
                                                        points=[[p[0], round(p[1], 3)] for p in pts])
o5 = sorted(by[5])
out["M13_count_tier_vs_corpus"]["order_5_table_bytes_per_training_token"] = [[p[0], round(p[2] / p[0], 1)] for p in o5]

# M15 / M19: tokens per pass against store tokens (own answers + context), and accepted length of own answers
for tag, f in (("M15_135M", "exp03b_replay_SmolLM2-135M-Instruct.json"), ("M19_360M", "exp03b_replay_SmolLM2-360M-Instruct.json")):
    d = R(f)
    e = {"file": "results/" + f, "x": "store tokens"}
    for src in ("self+context", "self", "human"):
        pts = sorted((p["store_tokens"], p["speed_ratio_alpha0"], p["mean_accepted_L"]) for p in d["scaling"][src])
        e[src + "_tokens_per_pass"] = dict(fit([p[0] for p in pts], [p[1] for p in pts]),
                                           stored_fit_per_decade=round(d["scaling_fit"][src]["speed_ratio_alpha0"]["linear_per_decade"], 4),
                                           stored_fit_intercept=round(d["scaling_fit"][src]["speed_ratio_alpha0"]["linear_intercept"], 4))
        e[src + "_accepted_length_power_law_exponent_stored"] = round(d["scaling_fit"][src]["mean_accepted_L"]["power_law_exponent"], 4)
        lg = fit([p[0] for p in pts], [math.log10(p[2]) for p in pts])
        e[src + "_accepted_length_power_law_refit"] = {"exponent": lg["slope_per_decade"], "rms_residual_log10": lg["rms_residual"]}
    out[tag + "_speculation_vs_store"] = e

# M18(d): index size (fits are stored by worker w4; copied with their ranges)
w4 = R("w4_index_scaling.json")
out["M18d_index_size"] = {"file": "results/w4_index_scaling.json", "x": "index tokens", "quantity": "test bits/token"}
for k, v in w4["fits"].items():
    if isinstance(v, dict) and "slope_bits_per_decade" in v:
        xs = v.get("index_tokens")
        out["M18d_index_size"][k] = {"slope_per_decade": round(v["slope_bits_per_decade"], 4), "rms_residual": round(v["rms_residual_bits"], 4),
                                     "n_points": v["n_points"], "x_min": min(xs) if xs else None, "x_max": max(xs) if xs else None,
                                     "decades": round(math.log10(max(xs) / min(xs)), 3) if xs else None}
rows = sorted(w4["rows"], key=lambda r: r["index_tokens"])
rows = [r for r in rows if r["seed"] == 0 and r["m"] == 64]
out["M18d_index_size"]["true_token_in_shortlist_points_per_decade"] = fit([r["index_tokens"] for r in rows], [100 * r["true_in_shortlist"] for r in rows])
out["M18d_index_size"]["greedy_needs_tail_fraction_per_decade"] = fit([r["index_tokens"] for r in rows], [r["greedy_needs_tail"] for r in rows])
out["M18d_index_size"]["index_bytes_per_token"] = [[r["index_tokens"], round(r["index_bytes"] / r["index_tokens"], 1)] for r in rows]
out["M18d_index_size"]["seed_noise"] = w4["seed_noise_at_index_frac_0.8_m64"]

# M18(e): core size at 20 M tokens, same index
core = []
for name in ("esc64_prior_L0", "esc64_prior_d64L1", "esc64_prior_L1", "esc64_prior", "esc64_prior_L4"):
    d = R(f"exp04g_{name}.json")
    core.append({"name": name, "core_params": d["core_params"], "test_bits_per_token": round(d["test"]["bits_per_token"], 4),
                 "top1": round(d["test"]["top1_acc_exact_greedy"], 4)})
out["M18e_core_size_20M_tokens"] = {"files": "results/exp04g_esc64_prior*.json", "points": core,
                                    "fit_excluding_the_zero_layer_model": fit([c["core_params"] for c in core[1:]], [c["test_bits_per_token"] for c in core[1:]])}

# M18(b): training tokens, d = 128 (two points each)
a20, a60 = R("exp04e_d128L2_dense.json")["test"]["bits_per_token"], R("exp04e_w1_d128L2_dense_60M.json")["test"]["bits_per_token"]
e20, e60 = R("exp04g_esc64_prior.json")["test"]["bits_per_token"], R("exp04g_w1_esc64_d128L2_60M_idx80.json")["test"]["bits_per_token"]
dec = math.log10(3)
out["M18b_training_tokens_d128"] = {"files": ["results/exp04e_d128L2_dense.json", "results/exp04e_w1_d128L2_dense_60M.json", "results/exp04g_esc64_prior.json", "results/exp04g_w1_esc64_d128L2_60M_idx80.json"],
                                    "full_softmax": {"20M": round(a20, 4), "60M": round(a60, 4), "change": round(a60 - a20, 4), "per_decade_two_points": round((a60 - a20) / dec, 3)},
                                    "two_level_80pct_index": {"20M": round(e20, 4), "60M": round(e60, 4), "change": round(e60 - e20, 4), "per_decade_two_points": round((e60 - e20) / dec, 3)},
                                    "note": "two points per model: a slope, not a fit; no residual can be given"}
curves = {}
for name, f in (("two_level_60M_idx50", "exp04g_w1_esc64_d128L2_60M.json"), ("two_level_60M_idx80", "exp04g_w1_esc64_d128L2_60M_idx80.json"), ("full_softmax_60M", "exp04e_w1_d128L2_dense_60M.json")):
    c = [p for p in R(f)["curve"] if "valid_bits" in p and p["tokens"] >= 5e6]
    if len(c) >= 3:
        curves[name] = dict(fit([p["tokens"] for p in c], [p["valid_bits"] for p in c]), points=[[p["tokens"], round(p["valid_bits"], 3)] for p in c],
                            caveat="in-training validation subset under a decaying learning-rate schedule: a trend, not a scaling law")
out["M18b_training_curves_validation_subset"] = curves

# M18(c): speed advantage against core width, same container (worker w2)
sp = {}
for tag, f in (("d128", "exp05b_cpu_inference_w2_esc64_d128L2_ctrl.json"), ("d256", "exp05b_cpu_inference_w2_esc64_d256L2.json")):
    c = R(f)["configs"]
    ex, al, ho = (c[k]["new_tokens_per_s"] for k in ("exact_greedy_tail_on_demand", "always_tail", "head_only_never_tail"))
    sp[tag] = {"exact_tok_s": round(ex), "always_tail_tok_s": round(al), "head_only_tok_s": round(ho),
               "exact_over_always_tail": round(ex / al, 3), "head_only_over_always_tail": round(ho / al, 3)}
V = 8192
sp["analytic_cap_of_removing_the_output_product"] = {
    "formula": "1 + V*d / (12*L*d*d): multiply-adds of the full vocabulary product over the core's (formula of worker_w7_notes.md)",
    "values": {f"d={d},L={L}": round(1 + V * d / (12 * L * d * d), 2) for d, L in ((64, 1), (128, 1), (128, 2), (256, 2), (512, 2), (1024, 2))},
    "label": "DERIVED arithmetic, not a measurement; only d=128 and d=256 at L=2 were measured"}
out["M18c_speed_advantage_vs_core_width"] = dict(sp, files=["results/exp05b_cpu_inference_w2_esc64_d128L2_ctrl.json", "results/exp05b_cpu_inference_w2_esc64_d256L2.json"])

with open(os.path.join(ROOT, "results", "c1_scaling_checks.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
    f.write("\n")
print(json.dumps(out, indent=1)[:200])
