"""Worker v1, item 2 (AN3): tables and statistics from results/v1_an3_pass_time.json.

  python experiments/v1_an3_report.py [in=results/v1_an3_pass_time.json] [out=results/v1_an3_summary.json]
Everything is derived from the raw samples of the benchmark (medians over rounds; intervals from a bootstrap over
ROUNDS, 2,000 resamples, seed 0: a round holds one sample of every k at both thread counts, so drift between rounds
is resampled together for all k). Models fitted to the median pass time t(k) over n = 1 + k positions:
     linear        t = F + P n
     one jump      t = F + P n + J [k >= kb]        for every possible break kb; the best kb and the two breaks that
                                                   would be "a step between k = 2 and k = 4" (kb = 3, kb = 4)
Break-even: a pass with k draft tokens costs r(k) = t(k) / t(0) one-token passes, so speculation with draft length
k pays only if it yields more than r(k) tokens per pass. The token counts per pass of the offline replay
(results/exp03b_replay_<model>_dedup.json, hardware-independent) are put next to it; "predicted speed" = replay
tokens per pass / r at the replay's mean number of drafted positions (linear interpolation of the measured
medians). A prediction is not a measurement: the measured loop speeds are part D of the benchmark.
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = {"in": "results/v1_an3_pass_time.json", "out": "results/v1_an3_summary.json"}
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = v
B = json.load(open(os.path.join(ROOT, A["in"])))
KS = B["ks"]
NB = 2000
rng = np.random.default_rng(0)


def mat(samples, key="wall"):
    return np.array([samples[str(k)][key] for k in KS])              # [k, rounds]


def fits(med):
    n = np.array([1 + k for k in KS], dtype=np.float64)
    X = np.stack([np.ones_like(n), n], 1)
    c, *_ = np.linalg.lstsq(X, med, rcond=None)
    sse_lin = float(((X @ c - med) ** 2).sum())
    out = {"fixed_ms": 1e3 * c[0], "per_position_ms": 1e3 * c[1], "rms_residual_ms": 1e3 * float(np.sqrt(sse_lin / len(n))), "jump": {}}
    for kb in KS[1:]:
        Xj = np.stack([np.ones_like(n), n, (np.array(KS) >= kb).astype(np.float64)], 1)
        cj, *_ = np.linalg.lstsq(Xj, med, rcond=None)
        sse = float(((Xj @ cj - med) ** 2).sum())
        out["jump"][kb] = {"fixed_ms": 1e3 * cj[0], "per_position_ms": 1e3 * cj[1], "jump_ms": 1e3 * cj[2],
                           "rms_residual_ms": 1e3 * float(np.sqrt(sse / len(n))), "sse_share_of_linear": sse / max(sse_lin, 1e-30)}
    return out


def analyse(samples):
    W = mat(samples)                                                 # seconds
    R_ = W.shape[1]
    med = np.median(W, 1)
    f = fits(med)
    best = min(f["jump"], key=lambda kb: f["jump"][kb]["rms_residual_ms"])
    draws = rng.integers(0, R_, size=(NB, R_))
    bm = np.median(W[:, draws], 2)                                   # [k, NB] medians of resampled rounds
    ratio = bm / bm[0]
    bf = [fits(bm[:, b]) for b in range(NB)]
    pc = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    out = {"repeats": int(R_),
           "median_ms": {str(k): 1e3 * float(m) for k, m in zip(KS, med)},
           "median_ms_ci95": {str(k): [1e3 * x for x in pc(bm[i])] for i, k in enumerate(KS)},
           "iqr_ms": {str(k): [1e3 * float(np.percentile(W[i], 25)), 1e3 * float(np.percentile(W[i], 75))] for i, k in enumerate(KS)},
           "min_ms": {str(k): 1e3 * float(W[i].min()) for i, k in enumerate(KS)},
           "ratio_to_one_token_pass": {str(k): float(med[i] / med[0]) for i, k in enumerate(KS)},
           "ratio_ci95": {str(k): pc(ratio[i]) for i, k in enumerate(KS)},
           "alpha": {str(k): float((med[i] / med[0] - 1) / k) for i, k in enumerate(KS) if k},
           "alpha_ci95": {str(k): pc((ratio[i] - 1) / k) for i, k in enumerate(KS) if k},
           "busy_cores": {str(k): float(np.sum(samples[str(k)]["cpu"]) / np.sum(samples[str(k)]["wall"])) for k in KS},
           "increment_ms_per_added_position": {f"{a}->{b}": {"ms": 1e3 * float((med[j + 1] - med[j]) / (b - a)),
                                                             "ci95": [1e3 * x / (b - a) for x in pc(bm[j + 1] - bm[j])]}
                                               for j, (a, b) in enumerate(zip(KS[:-1], KS[1:]))},
           "linear_fit": {"fixed_ms": f["fixed_ms"], "per_position_ms": f["per_position_ms"], "rms_residual_ms": f["rms_residual_ms"],
                          "fixed_ms_ci95": pc([x["fixed_ms"] for x in bf]), "per_position_ms_ci95": pc([x["per_position_ms"] for x in bf]),
                          "per_position_over_one_token_pass": float(f["per_position_ms"] / (1e3 * med[0]))},
           "best_single_jump": {"at_k": int(best), **f["jump"][best], "jump_ms_ci95": pc([x["jump"][best]["jump_ms"] for x in bf])},
           "jump_between_k2_and_k3": {**f["jump"][3], "jump_ms_ci95": pc([x["jump"][3]["jump_ms"] for x in bf])} if 3 in f["jump"] else None,
           "jump_between_k3_and_k4": {**f["jump"][4], "jump_ms_ci95": pc([x["jump"][4]["jump_ms"] for x in bf])} if 4 in f["jump"] else None}
    if 2 in KS and 4 in KS:                                          # the AN3 quantity itself: t(4) - t(2) against two positions at the fitted slope
        i2, i4 = KS.index(2), KS.index(4)
        ex = (bm[i4] - bm[i2]) - 2 * np.array([x["per_position_ms"] for x in bf]) / 1e3
        out["k2_to_k4"] = {"t4_minus_t2_ms": 1e3 * float(med[i4] - med[i2]), "ci95": [1e3 * x for x in pc(bm[i4] - bm[i2])],
                           "ratio_t4_over_t2": float(med[i4] / med[i2]), "ratio_ci95": pc(bm[i4] / bm[i2]),
                           "excess_over_two_positions_at_fitted_slope_ms": 1e3 * float((med[i4] - med[i2]) - 2 * f["per_position_ms"] / 1e3),
                           "excess_ci95": [1e3 * x for x in pc(ex)]}
    return out, med


S = {"source": A["in"], "model": B["model"], "machine": B["machine"], "cache_tokens": B["cache_tokens"], "rounds": B["rounds"],
     "bootstrap": {"over": "rounds", "resamples": NB, "seed": 0}, "part_A": {}, "part_B": {}}
MED = {}
for t in B["part_A_samples_seconds"]:
    S["part_A"][t] = {}
    for v in B["part_A_samples_seconds"][t]:
        S["part_A"][t][v], m = analyse(B["part_A_samples_seconds"][t][v])
        MED[(t, v)] = m
for C in B.get("part_B_samples_seconds", {}):
    S["part_B"][C] = {t: analyse(B["part_B_samples_seconds"][C][t])[0] for t in B["part_B_samples_seconds"][C]}
# earlier figures (results/exp03c_loop_<model>.json): measure_alpha, blocks of 12 passes per k, 4 threads
old_path = os.path.join(ROOT, "results", f"exp03c_loop_{B['model']}.json")
if os.path.exists(old_path):
    o = json.load(open(old_path))
    S["earlier_microbenchmark_exp03c"] = {"threads": o.get("threads"), "pass_ms_by_k": {k: 1e3 * v for k, v in o.get("pass_seconds_by_k", {}).items()},
                                          "alpha_by_k": o.get("alpha_by_k")}
# break-even against the replay's token counts
rp = os.path.join(ROOT, "results", f"exp03b_replay_{B['model']}_dedup.json")
if os.path.exists(rp):
    rep = json.load(open(rp))
    grid = [r for r in rep["policy_grid"] if r["k"] in KS]
    S["break_even"] = {}
    for t in S["part_A"]:
        med = MED[(t, "full_crop")]
        n_axis = np.array([1 + k for k in KS], dtype=np.float64)
        rows = []
        for r in grid:
            cost_full = float(med[KS.index(r["k"])] / med[0])
            cost_mean = float(np.interp(1 + r["drafted_positions_per_pass"], n_axis, med) / med[0])
            rows.append({"min_match_order": r["min_n"], "k": r["k"], "replay_tokens_per_pass": r["speed_ratio_alpha0"],
                         "replay_drafted_positions_per_pass": r["drafted_positions_per_pass"],
                         "break_even_tokens_per_pass_full_draft": cost_full, "pass_cost_at_mean_drafted_positions": cost_mean,
                         "predicted_speed_vs_plain_greedy": r["speed_ratio_alpha0"] / cost_mean})
        S["break_even"][t] = {"by_k_full_draft": {str(k): float(med[i] / med[0]) for i, k in enumerate(KS)}, "replay_policies": rows,
                              "best_predicted": max(rows, key=lambda x: x["predicted_speed_vs_plain_greedy"])}
if "part_D" in B:
    S["part_D"] = B["part_D"]
    # in-loop pass time by positions fed, against the microbenchmark median at the same number of positions
    S["part_D_vs_part_A"] = {}
    for t in B["part_D"]:
        calls = np.array([c for k in B["part_D_calls"][t] for c in B["part_D_calls"][t][k] if c[2] > 0], dtype=np.float64)
        med = MED[(t, "full_crop")]
        rows = {}
        for k in KS:
            sel = calls[:, 1] == 1 + k
            if sel.sum() >= 20:
                rows[str(1 + k)] = {"passes_in_loop": int(sel.sum()), "loop_median_ms": 1e3 * float(np.median(calls[sel, 3])),
                                    "loop_mean_cache_tokens": float(calls[sel, 2].mean()),
                                    "microbenchmark_median_ms_full_pass": 1e3 * float(med[KS.index(k)]),
                                    "loop_over_microbenchmark": float(np.median(calls[sel, 3]) / med[KS.index(k)])}
        S["part_D_vs_part_A"][t] = rows
json.dump(S, open(os.path.join(ROOT, A["out"]), "w"), indent=1)

# ---- markdown ----------------------------------------------------------------------------------------------------------
TH = list(S["part_A"])
print(f"model {B['model']}, cache {B['cache_tokens']} tokens, {B['rounds']} rounds; machine: {B['machine']}\n")
print("| k (draft tokens) | positions | " + " | ".join(f"{t} thread{'s' if t != '1' else ''}: median ms [95% CI] | ratio to k = 0 | busy cores" for t in TH) + " |")
print("|---|---|" + "---|---|---|" * len(TH))
for k in KS:
    cells = []
    for t in TH:
        a = S["part_A"][t]["full_crop"]
        cells += [f"{a['median_ms'][str(k)]:.1f} [{a['median_ms_ci95'][str(k)][0]:.1f}, {a['median_ms_ci95'][str(k)][1]:.1f}]",
                  f"{a['ratio_to_one_token_pass'][str(k)]:.3f} [{a['ratio_ci95'][str(k)][0]:.3f}, {a['ratio_ci95'][str(k)][1]:.3f}]", f"{a['busy_cores'][str(k)]:.2f}"]
    print(f"| {k} | {1 + k} | " + " | ".join(cells) + " |")
print()
for t in TH:
    for v in S["part_A"][t]:
        a = S["part_A"][t][v]
        lf, bj = a["linear_fit"], a["best_single_jump"]
        print(f"threads {t} {v}: fixed {lf['fixed_ms']:.1f} ms [{lf['fixed_ms_ci95'][0]:.1f}, {lf['fixed_ms_ci95'][1]:.1f}], per position {lf['per_position_ms']:.2f} ms "
              f"[{lf['per_position_ms_ci95'][0]:.2f}, {lf['per_position_ms_ci95'][1]:.2f}] (= {lf['per_position_over_one_token_pass']:.3f} of a one-token pass), rms residual {lf['rms_residual_ms']:.2f} ms; "
              f"best single jump at k >= {bj['at_k']}: {bj['jump_ms']:+.1f} ms [{bj['jump_ms_ci95'][0]:+.1f}, {bj['jump_ms_ci95'][1]:+.1f}], rms {bj['rms_residual_ms']:.2f} ms")
        for nm in ("jump_between_k2_and_k3", "jump_between_k3_and_k4"):
            j = a[nm]
            if j:
                print(f"      {nm}: {j['jump_ms']:+.1f} ms [{j['jump_ms_ci95'][0]:+.1f}, {j['jump_ms_ci95'][1]:+.1f}], per position {j['per_position_ms']:.2f} ms, rms {j['rms_residual_ms']:.2f}")
        if "k2_to_k4" in a:
            q = a["k2_to_k4"]
            print(f"      t(4) - t(2) = {q['t4_minus_t2_ms']:.1f} ms [{q['ci95'][0]:.1f}, {q['ci95'][1]:.1f}], t(4)/t(2) = {q['ratio_t4_over_t2']:.3f} [{q['ratio_ci95'][0]:.3f}, {q['ratio_ci95'][1]:.3f}], "
                  f"excess over two positions at the fitted slope {q['excess_over_two_positions_at_fitted_slope_ms']:+.1f} ms [{q['excess_ci95'][0]:+.1f}, {q['excess_ci95'][1]:+.1f}]")
        print("      increments ms/position:", {kk: round(x["ms"], 1) for kk, x in a["increment_ms_per_added_position"].items()})
for C in S["part_B"]:
    for t in S["part_B"][C]:
        a = S["part_B"][C][t]
        print(f"cache {C}, threads {t}: medians", {k: round(x, 1) for k, x in a["median_ms"].items()}, "fixed", round(a["linear_fit"]["fixed_ms"], 1), "per position", round(a["linear_fit"]["per_position_ms"], 2))
if "break_even" in S:
    print("\n| k | " + " | ".join(f"break-even tokens/pass, {t} thr" for t in TH) + " | replay tokens/pass (min order 1) | " + " | ".join(f"predicted speed, {t} thr" for t in TH) + " |")
    print("|---|" + "---|" * (2 * len(TH) + 1))
    for k in KS:
        rr = [next((r for r in S["break_even"][t]["replay_policies"] if r["k"] == k and r["min_match_order"] == 1), None) for t in TH]
        print(f"| {k} | " + " | ".join(f"{S['break_even'][t]['by_k_full_draft'][str(k)]:.3f}" for t in TH) + " | " + (f"{rr[0]['replay_tokens_per_pass']:.3f}" if rr[0] else "") + " | "
              + " | ".join((f"{r['predicted_speed_vs_plain_greedy']:.3f}" if r else "") for r in rr) + " |")
    for t in TH:
        print("best predicted policy,", t, "threads:", S["break_even"][t]["best_predicted"])
if "part_D" in S:
    print()
    for t in S["part_D"]:
        for k, s in S["part_D"][t].items():
            if k == "regression_all_passes":
                print("threads", t, "regression over all in-loop passes:", {a: round(b, 2) for a, b in s.items()})
            else:
                print(f"threads {t} k={k}: tokens/pass {s['tokens_per_pass']:.3f}, drafted/pass {s['drafted_positions_per_pass']:.2f}, ms/pass on cache {s['mean_ms_per_pass_on_cache']:.1f}, "
                      f"tok/s {s['tok_per_s']:.2f}, speed vs greedy {s.get('speedup_vs_plain_greedy_same_prompts_same_threads', float('nan')):.3f}, busy cores {s['busy_cores_cpu_over_wall']:.2f}, mismatches {s['prompts_differing_from_reference']}")
        print("   in-loop vs microbenchmark by positions fed:", {n: (r["passes_in_loop"], round(r["loop_median_ms"], 1), round(r["microbenchmark_median_ms_full_pass"], 1), round(r["loop_over_microbenchmark"], 3)) for n, r in S["part_D_vs_part_A"][t].items()})
