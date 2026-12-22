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
REF = {"TinyStories-1M": {"bits_per_byte": 0.783, "bytes_per_s": (4730, 4866), "madds_per_byte": 865e3},
       "TinyStories-3M": {"bits_per_byte": 0.627, "bytes_per_s": (2588, 2590), "madds_per_byte": 1918e3}}
RUNS = ["esc64_prior", "esc64_prior_40M", "p1_d128L2_80M", "p1_d128L2_240M", "p1_d128L1_80M", "p1_d192L2_80M"]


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
           "true_token_in_shortlist": E["true_token_in_shortlist"], "tail_rate_teacher_forced": tail, "mean_p_escape": E["mean_p_escape"],
           "bytes_per_content_token": bpt, "madds_per_token_exact": madds, "madds_per_byte_exact": madds / bpt,
           "madds_per_byte_head_only": (L * 12 * d * d + (m + 1) * d) / bpt,
           "eval_curve": [{"tokens": e["tokens"], "lr": e["lr"], "bits_per_byte_excl_first_token": e["bits_per_byte_excl_first_token"],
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
             "note": "published model speed measured by w7 in another container; cross-container ratios carry up to +-20%"}
        for eng in ("reference_engine", "fast_engine"):
            b = ex[f"{eng}_bytes_per_s"]
            if b:
                r[f"bytes_per_s_ratio_{eng}"] = [b[0] / v["bytes_per_s"][1], b[1] / v["bytes_per_s"][0]]
        row["ratio_vs_published"][k] = r
    rows[n] = row

S = {"machine": "cloud CPU child container, not target hardware", "runs": rows, "published_reference_from_w7": REF}
# gain per doubling: end points of separate d=128 L=2 runs (each with its own full cosine schedule)
pts = [(rows[n]["gradient_tokens"], rows[n]["bits_per_byte_excl_first_token"], n) for n in RUNS[:4] if n in rows]
if len(pts) >= 2:
    x = np.log2([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    target = REF["TinyStories-3M"]["bits_per_byte"]
    F = {"points": [{"run": p[2], "tokens": p[0], "bits_per_byte": p[1]} for p in pts],
         "gain_per_doubling_between_consecutive_points": [float((y[i] - y[i + 1]) / (x[i + 1] - x[i])) for i in range(len(pts) - 1)],
         "caveat": "20M and 40M points are w7's runs with gradient windows sampled from 60M tokens (train[200M:260M]); the 80M and 240M "
                   "points sample from 258M tokens (train[200M:458M]). One seed each."}
    sl, ic = np.polyfit(x, y, 1)
    F["least_squares_all_points"] = {"bits_per_byte_per_doubling": float(sl), "rms_residual": float(np.sqrt(np.mean((sl * x + ic - y) ** 2)))}
    if sl < 0:
        F["EXTRAPOLATION_tokens_to_reach_3M_quality_constant_gain_all_points"] = float(2 ** ((target - ic) / sl))
    last = (y[-1] - y[-2]) / (x[-1] - x[-2])
    if last < 0:
        F["EXTRAPOLATION_tokens_to_reach_3M_quality_constant_gain_last_interval"] = float(pts[-1][0] * 2 ** ((target - y[-1]) / last))
    if len(pts) >= 3:                                         # gain per doubling itself shrinking geometrically: is the target reachable at all?
        g = [(y[i] - y[i + 1]) / (x[i + 1] - x[i]) for i in range(len(pts) - 1)]
        if g[-1] > 0 and g[-2] > 0 and g[-1] < g[-2]:
            r = (g[-1] / g[-2]) ** (1.0 / (((x[-1] + x[-2]) - (x[-2] + x[-3])) / 2))      # decay of the gain per doubling, per doubling
            F["EXTRAPOLATION_asymptote_if_gain_per_doubling_keeps_shrinking_geometrically"] = {
                "gain_ratio_per_doubling": float(r), "limit_bits_per_byte": float(y[-1] - g[-1] * r ** ((x[-1] - x[-2]) / 2) / (1 - r)),
                "note": "crude: three intervals, one seed; says only whether the curve bends away from the target"}
    F["EXTRAPOLATION_warning"] = "extrapolations, not measurements; gain per doubling usually shrinks, so the constant-gain token counts are lower bounds"
    S["fit_d128_L2"] = F
json.dump(S, open(os.path.join(RES, "exp06_p1_summary.json"), "w"), indent=1)

f2 = lambda r: "—" if r is None else (f"{r[0]:,.0f}–{r[1]:,.0f}" if r[1] - r[0] > 0.5 else f"{r[0]:,.0f}")
print("| run | d | L | grad tokens | bits/byte (tokens 2..) | content | incl. end | top-1 | head-only top-1 | in head | tail rate (TF) | madds/byte | train s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, r in rows.items():
    print(f"| {n} | {r['d']} | {r['L']} | {r['gradient_tokens'] / 1e6:.1f}M | {r['bits_per_byte_excl_first_token']:.4f} | {r['bits_per_byte_content']:.4f} | "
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
print("| run | vs | bits/byte ours − theirs | bytes/s ratio, reference engine | bytes/s ratio, fast engine | madds/byte ratio |")
print("|---|---|---|---|---|---|")
for n, r in rows.items():
    for k, v in r["ratio_vs_published"].items():
        g = lambda key: "—" if key not in v else f"{v[key][0]:.1f}–{v[key][1]:.1f}×"
        print(f"| {n} | {k} | {v['bits_per_byte_ours_minus_theirs']:+.3f} | {g('bytes_per_s_ratio_reference_engine')} | {g('bytes_per_s_ratio_fast_engine')} | {v['madds_per_byte_ratio']:.1f}× |")
print()
for n, r in rows.items():
    if r["eval_curve"]:
        print(n, "curve:", ", ".join(f"{e['tokens'] / 1e6:.0f}M {e['bits_per_byte_excl_first_token']:.4f}" for e in r["eval_curve"]))
print(json.dumps(S.get("fit_d128_L2", {}), indent=1))
