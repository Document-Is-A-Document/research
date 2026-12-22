"""EXP-06j (worker p1): collect the long-training TinyStories runs into one table, fit the gain per doubling of
gradient tokens and extrapolate (plainly labelled) to the quality of the published TinyStories-3M model.

  python experiments/06j_p1_summary.py            -> results/exp06_p1_summary.json and a markdown table on stdout
Reads only results files; runs that are missing are skipped. Nothing is estimated except the fields whose name starts
with "EXTRAPOLATION".
"""
import json, math, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
# reference engine speeds of the published models, measured by worker w7 in ANOTHER container (results/worker_w7_notes.md)
# CLEAN data (default): quality of the published models from worker p0 (branch main-io9rgj-p0, results/reference_table_clean.md);
# their engine speeds are w7's (speed does not depend on the evaluation data; measured in another container).
# `python experiments/06j_p1_summary.py contaminated` reproduces the superseded table of the runs made on the raw files.
import sys
OLD = len(sys.argv) > 1 and sys.argv[1] == "contaminated"
if OLD:
    REF = {"TinyStories-1M": {"bits_per_byte": 0.783, "bytes_per_s": (4730, 4866), "madds_per_byte": 865e3},
           "TinyStories-3M": {"bits_per_byte": 0.627, "bytes_per_s": (2588, 2590), "madds_per_byte": 1918e3}}
    RUNS = ["esc64_prior", "esc64_prior_40M", "p1_d128L2_80M"]
    EXTRA_POINTS = []
else:
    REF = {"TinyStories-1M": {"bits_per_byte": 0.773, "bits_per_byte_strict": 0.789, "bytes_per_s": (4730, 4866), "madds_per_byte": 871e3},
           "TinyStories-3M": {"bits_per_byte": 0.617, "bits_per_byte_strict": 0.633, "bytes_per_s": (2588, 2590), "madds_per_byte": 1933e3}}
    RUNS = ["p1c_d128L2_80M", "p1c_d128L2_240M", "p1c_d128L1_80M", "p1c_d192L2_80M"]
    # end points of shorter runs of the same configuration on clean data, quoted from worker p0's table (not my runs)
    EXTRA_POINTS = [(19996672, 0.761, 0.783, "p0 clean_esc64_prior (quoted from results/reference_table_clean.md, 3 decimals)"),
                    (39993344, 0.723, 0.744, "p0 clean_esc64_prior_40M (quoted, 3 decimals)")]
    # same-container speed of the published models (experiments/06_run_p1_dense.sh), if measured
    for k_, m_ in (("TinyStories-1M", "1M"), ("TinyStories-3M", "3M")):
        v_ = []
        for r_ in (1, 2):
            pth = os.path.join(RES, f"exp06_dense_engine_{m_}_p1_run{r_}.json")
            if os.path.exists(pth):
                v_.append(json.load(open(pth)))
        REF[k_]["bytes_per_s_other_container_w7"] = REF[k_]["bytes_per_s"]
        if v_:
            REF[k_]["bytes_per_s_same_container"] = (min(x["generated_bytes_per_s"] for x in v_), max(x["generated_bytes_per_s"] for x in v_))
            REF[k_]["tok_per_s_same_container"] = (min(x["new_tokens_per_s"] for x in v_), max(x["new_tokens_per_s"] for x in v_))


def load(f):
    p = os.path.join(RES, f)
    return json.load(open(p)) if os.path.exists(p) else None


def rng(vals):
    vals = [v for v in vals if v is not None]
    return [min(vals), max(vals)] if vals else None


rows = {}
for n in RUNS:
    R = load(f"exp06_ts_{n}.json")
    if not R or "eval" not in R:
        continue
    E, A = R["eval"], R["args"]
    d, L, m, V = int(A["d"]), int(A["L"]), int(A["m"]), R["vocab"]
    bpt = E["bytes_per_content_token"]
    tail = E["frac_positions_greedy_needs_tail"]
    madds = L * 12 * d * d + (m + 1) * d + tail * V * d
    row = {"d": d, "L": L, "m": m, "gradient_tokens": R["steps"] * int(A["bs"]) * int(A["T"]), "n_grad_available": R["gradient_train_tokens_available"],
           "core_params": R["core_params"], "total_params": R["total_trainable_params"], "train_seconds": R.get("train_seconds"),
           "threads": R["threads"],
           "bits_per_byte_excl_first_token": E["bits_per_byte_excl_first_token"], "bits_per_byte_content": E["bits_per_byte_content"],
           "bits_per_byte_incl_end_of_story": E["bits_per_byte_incl_end_of_story"], "bits_per_token_all": E["bits_per_token_all"],
           "top1_exact_content": E["top1_acc_exact_greedy_content"], "top1_head_only_content": E["top1_acc_head_only_greedy_content"],
           "strict": None if "strict" not in E else {k: E["strict"][k] for k in (
               "stories", "utf8_bytes", "bits_per_byte_excl_first_token", "bits_per_byte_content", "bits_per_byte_incl_end_of_story",
               "top1_acc_exact_greedy_content", "top1_acc_head_only_greedy_content", "true_token_in_shortlist", "frac_positions_greedy_needs_tail")},
           "true_token_in_shortlist": E["true_token_in_shortlist"], "tail_rate_teacher_forced": tail, "mean_p_escape": E["mean_p_escape"],
           "bytes_per_content_token": bpt, "madds_per_token_exact": madds, "madds_per_byte_exact": madds / bpt,
           "madds_per_byte_head_only": (L * 12 * d * d + (m + 1) * d) / bpt,
           "eval_curve": [{"tokens": e["tokens"], "lr": e["lr"], "bits_per_byte_excl_first_token": e["bits_per_byte_excl_first_token"],
                           "bits_per_byte_excl_first_token_strict": e.get("strict", {}).get("bits_per_byte_excl_first_token"),
                           "top1_exact_content": e["top1_acc_exact_greedy_content"]} for e in R.get("eval_curve", [])]}
    sp = {}
    for mode_e, mode_i in (("exact_greedy_tail_on_demand", "exact_greedy"), ("head_only_never_tail", "head_only"), ("always_tail", "always_tail")):
        ref_b, ref_t, fast_b, fast_t, ident, tailfree = [], [], [], [], [], []
        for f in (f"exp06_cpu_inference_{n}_run1.json", f"exp06_cpu_inference_{n}.json"):
            T_ = load(f)
            if T_:
                for ns in T_["runs"].values():
                    ref_b.append(ns[mode_e]["generated_bytes_per_s"]); ref_t.append(ns[mode_e]["new_tokens_per_s"])
                    tailfree.append(ns[mode_e]["tail_evaluations_per_new_token"])
        for tag in ("run1", "run2"):
            T_ = load(f"exp06i_fast_inference_{n}_{tag}.json")
            if T_:
                for ns in T_["runs"].values():
                    x = ns[mode_i]
                    ref_b.append(x["reference_engine"]["generated_bytes_per_s"]); ref_t.append(x["reference_engine"]["new_tokens_per_s"])
                    fast_b.append(x["fast_engine"]["generated_bytes_per_s"]); fast_t.append(x["fast_engine"]["new_tokens_per_s"])
                    ident.append(x["identical_tokens_between_engines"]); tailfree.append(x["fast_engine"]["tail_evaluations_per_new_token"])
        sp[mode_i] = {"reference_engine_tok_per_s": rng(ref_t), "reference_engine_bytes_per_s": rng(ref_b),
                      "fast_engine_tok_per_s": rng(fast_t), "fast_engine_bytes_per_s": rng(fast_b),
                      "engines_identical_tokens_all_runs": (all(ident) if ident else None),
                      "tail_evaluations_per_new_token_free_running": rng(tailfree), "timing_runs": len(ref_t)}
    row["speed"] = sp
    row["speed_note"] = "ranges over all timing runs (50- and 200-prompt, two processes each); cloud CPU child container, not target hardware"
    ex = sp["exact_greedy"]
    row["ratio_vs_published"] = {}
    for k, v in REF.items():
        r = {"madds_per_byte_ratio": v["madds_per_byte"] / row["madds_per_byte_exact"], "bits_per_byte_ours_minus_theirs": row["bits_per_byte_excl_first_token"] - v["bits_per_byte"],
             "bits_per_byte_ours_minus_theirs_strict": (row["strict"]["bits_per_byte_excl_first_token"] - v["bits_per_byte_strict"]) if row["strict"] and "bits_per_byte_strict" in v else None,
             "note": "published model speed measured by w7 in another container; cross-container ratios carry up to +-20%"}
        for eng in ("reference_engine", "fast_engine"):
            b = ex[f"{eng}_bytes_per_s"]
            if b:
                r[f"bytes_per_s_ratio_{eng}"] = [b[0] / v["bytes_per_s"][1], b[1] / v["bytes_per_s"][0]]
                if "bytes_per_s_same_container" in v:
                    sc = v["bytes_per_s_same_container"]
                    r[f"bytes_per_s_ratio_{eng}_SAME_CONTAINER"] = [b[0] / sc[1], b[1] / sc[0]]
        row["ratio_vs_published"][k] = r
    rows[n] = row

S = {"machine": "cloud CPU child container, not target hardware", "runs": rows, "published_reference_from_w7": REF}
# gain per doubling: end points of separate d=128 L=2 runs (each with its own full cosine schedule)
def fit(pts, target):
    x = np.log2([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    F = {"target_bits_per_byte_published_3M": target, "points": [{"run": p[2], "tokens": p[0], "bits_per_byte": p[1]} for p in pts],
         "gain_per_doubling_between_consecutive_points": [float((y[i] - y[i + 1]) / (x[i + 1] - x[i])) for i in range(len(pts) - 1)]}
    sl, ic = np.polyfit(x, y, 1)
    F["least_squares_all_points"] = {"bits_per_byte_per_doubling": float(sl), "rms_residual": float(np.sqrt(np.mean((sl * x + ic - y) ** 2)))}
    if y[-1] <= target:
        F["target_reached_by_a_measured_run"] = True
        return F
    if sl < 0:
        F["EXTRAPOLATION_tokens_to_reach_3M_quality_constant_gain_all_points"] = float(2 ** ((target - ic) / sl))
    last = (y[-1] - y[-2]) / (x[-1] - x[-2])
    if last < 0:
        F["EXTRAPOLATION_tokens_to_reach_3M_quality_constant_gain_last_interval"] = float(pts[-1][0] * 2 ** ((target - y[-1]) / last))
    if len(pts) >= 3:                                         # is the gain per doubling itself shrinking? then the curve may level off above the target
        g = [(y[i] - y[i + 1]) / (x[i + 1] - x[i]) for i in range(len(pts) - 1)]
        mid = [(x[i] + x[i + 1]) / 2 for i in range(len(pts) - 1)]
        if g[-1] > 0 and g[-2] > 0 and g[-1] < g[-2]:
            # model: instantaneous gain per doubling g(x) = g(mid_last) * r^(x - mid_last), r from the last two interval averages
            r = (g[-1] / g[-2]) ** (1.0 / (mid[-1] - mid[-2]))
            g_end = g[-1] * r ** (x[-1] - mid[-1])
            remaining = g_end / (-math.log(r))                # integral of g from the last point to infinity
            A_ = {"gain_ratio_per_doubling": float(r), "limit_bits_per_byte": float(y[-1] - remaining),
                  "note": "crude: fitted to the last two intervals only, one seed; says only whether the curve bends away from the target"}
            need = y[-1] - target
            if need < remaining:
                A_["tokens_to_reach_3M_quality"] = float(pts[-1][0] * 2 ** (math.log(1 - need * (-math.log(r)) / g_end) / math.log(r)))
            else:
                A_["target_not_reached_under_this_model"] = True
            F["EXTRAPOLATION_if_gain_per_doubling_keeps_shrinking_geometrically"] = A_
    F["EXTRAPOLATION_warning"] = "extrapolations, not measurements; gain per doubling usually shrinks, so the constant-gain token counts are lower bounds"
    return F


main = [n for n in RUNS if n in rows and rows[n]["d"] == 128 and rows[n]["L"] == 2]
pa = [(t, a_, src) for t, a_, st_, src in EXTRA_POINTS] + [(rows[n]["gradient_tokens"], rows[n]["bits_per_byte_excl_first_token"], n) for n in main]
if len(pa) >= 2:
    S["fit_d128_L2_all"] = fit(sorted(pa), REF["TinyStories-3M"]["bits_per_byte"])
if not OLD:
    ps = [(t, st_, src) for t, a_, st_, src in EXTRA_POINTS] + [(rows[n]["gradient_tokens"], rows[n]["strict"]["bits_per_byte_excl_first_token"], n) for n in main if rows[n]["strict"]]
    if len(ps) >= 2:
        S["fit_d128_L2_strict"] = fit(sorted(ps), REF["TinyStories-3M"]["bits_per_byte_strict"])
S["fit_caveat"] = ("one seed each; the shorter-run points come from other workers' runs whose gradient windows were sampled from 60M tokens, "
                   "mine from the whole stream after the index")
S["data"] = "CONTAMINATED raw files, superseded" if OLD else "clean (de-duplicated) TinyStories"
json.dump(S, open(os.path.join(RES, "exp06_p1_summary_contaminated.json" if OLD else "exp06_p1_summary.json"), "w"), indent=1)

f2 = lambda r: "—" if r is None else (f"{r[0]:,.0f}–{r[1]:,.0f}" if r[1] - r[0] > 0.5 else f"{r[0]:,.0f}")
print("| run | d | L | grad tokens | bits/byte all (tokens 2..) | strict | content | incl. end | top-1 | head-only top-1 | in head | tail rate (TF) | madds/byte | train s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, r in rows.items():
    print(f"| {n} | {r['d']} | {r['L']} | {r['gradient_tokens'] / 1e6:.1f}M | {r['bits_per_byte_excl_first_token']:.4f} | "
          f"{'—' if not r['strict'] else '%.4f' % r['strict']['bits_per_byte_excl_first_token']} | {r['bits_per_byte_content']:.4f} | "
          f"{r['bits_per_byte_incl_end_of_story']:.4f} | {100 * r['top1_exact_content']:.2f}% | {100 * r['top1_head_only_content']:.2f}% | "
          f"{100 * r['true_token_in_shortlist']:.1f}% | {100 * r['tail_rate_teacher_forced']:.1f}% | {r['madds_per_byte_exact'] / 1e3:.0f}k | "
          f"{(r['train_seconds'] or 0):,.0f} |")
print()
print("| run | mode | ref tok/s | ref bytes/s | fast tok/s | fast bytes/s | engines identical | tail evals/token (free) |")
print("|---|---|---|---|---|---|---|---|")
for n, r in rows.items():
    for mode, s in r["speed"].items():
        if s["timing_runs"]:
            print(f"| {n} | {mode} | {f2(s['reference_engine_tok_per_s'])} | {f2(s['reference_engine_bytes_per_s'])} | {f2(s['fast_engine_tok_per_s'])} | "
                  f"{f2(s['fast_engine_bytes_per_s'])} | {s['engines_identical_tokens_all_runs']} | "
                  f"{'—' if not s['tail_evaluations_per_new_token_free_running'] else '%.3f–%.3f' % tuple(s['tail_evaluations_per_new_token_free_running'])} |")
print()
print("| run | vs | bits/byte ours − theirs, all | strict | bytes/s ratio ref engine (vs w7's container) | fast engine (vs w7's container) | ref engine, same container | fast engine, same container | madds/byte ratio |")
print("|---|---|---|---|---|---|---|---|---|")
for n, r in rows.items():
    for k, v in r["ratio_vs_published"].items():
        g = lambda key: "—" if key not in v else f"{v[key][0]:.1f}–{v[key][1]:.1f}×"
        print(f"| {n} | {k} | {v['bits_per_byte_ours_minus_theirs']:+.3f} | {'—' if v['bits_per_byte_ours_minus_theirs_strict'] is None else '%+.3f' % v['bits_per_byte_ours_minus_theirs_strict']} | {g('bytes_per_s_ratio_reference_engine')} | {g('bytes_per_s_ratio_fast_engine')} | {g('bytes_per_s_ratio_reference_engine_SAME_CONTAINER')} | {g('bytes_per_s_ratio_fast_engine_SAME_CONTAINER')} | {v['madds_per_byte_ratio']:.1f}× |")
print()
for n, r in rows.items():
    if r["eval_curve"]:
        print(n, "curve:", ", ".join(f"{e['tokens'] / 1e6:.0f}M {e['bits_per_byte_excl_first_token']:.4f}" + ("" if e['bits_per_byte_excl_first_token_strict'] is None else f"/{e['bits_per_byte_excl_first_token_strict']:.4f}") for e in r["eval_curve"]))
print(json.dumps({k: v for k, v in S.items() if k.startswith("fit")}, indent=1))
