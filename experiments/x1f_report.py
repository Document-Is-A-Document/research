"""Task x1: tables for results/worker_x1_notes.md, read from the result files only (nothing is computed from memory).

  python experiments/x1f_report.py [model_name]
In : results/exp03b_replay_<model>_x1-<workload>_dedup.json (03b_replay.py), results/x1_loop_<model>.json (x1c_loop.py),
     results/x1_alpha_<model>.json (x1e_alpha.py), results/x1_quality.json (x1g_quality.py)
Out: results/x1_tables.md and results/x1_summary.json (the headline numbers per workload, incl. the falsifier and the
     pass-cost predictions, each labelled measured / predicted)
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1] if len(sys.argv) > 1 else "Qwen2.5-Coder-0.5B-Instruct"
WL = [("canitedit", "(a) code editing: CanItEdit"), ("hefix", "(a2) bug fixing: HumanEvalFix"),
      ("wikifix", "(b) document rewriting: WikiText typo fixing"), ("hesynth", "(c) control: HumanEval synthesis from a docstring")]
rd = lambda f: json.load(open(os.path.join(ROOT, "results", f))) if os.path.exists(os.path.join(ROOT, "results", f)) else None
out, S = [], {"model": name, "workloads": {}}
P = out.append
loop = rd(f"x1_loop_{name}.json"); alpha = rd(f"x1_alpha_{name}.json"); qual = rd("x1_quality.json")


def cost_fn(run):
    """pass cost in one-token passes as a function of the number of drafted positions (measured ratios, interpolated)"""
    ks = sorted(int(k) for k in run["ratio_to_one_token_pass_median"])
    ys = [run["ratio_to_one_token_pass_median"][str(k)] for k in ks]
    return lambda d: float(np.interp(d, ks, ys))


for w, title in WL:
    R = rd(f"exp03b_replay_{name}_x1-{w}_dedup.json")
    if R is None:
        continue
    Sw = S["workloads"].setdefault(w, {})
    ks = [k for k in ("4", "8", "16", "32", "64", "128", "256") if k in R["sources"]["context"]]
    P(f"\n### {title}\n")
    P(f"Replay (token and pass counts, hardware-independent): {R['n_test']} test prompts, {R['test_tokens']} generated tokens; own-answer store "
      f"{R['n_store_prompts']} prompts, {R['store_tokens']['self']} tokens; test prompts with a token-identical store prompt: "
      f"{R['dedup_prompts']['test_prompts_with_token_identical_store_prompt']} (store entries removed: {R['dedup_prompts']['store_entries_removed']}).\n")
    P("Tokens per weight pass by draft source and draft length k:\n")
    P("| Draft source | " + " | ".join(f"k={k}" for k in ks) + " | 95% interval at k=16 | at k=64 | mean accepted L (k=16 / 64) | passes that accept nothing (k=16 / 64) |")
    P("|---|" + "---|" * (len(ks) + 4))
    rows = [("context only (prompt + own output so far)", R["sources"]["context"]), ("own-answer store only", R["sources"]["self"]),
            ("own-answer store + context", R["sources"]["self+context"]), ("reference-answer store + context", R["sources"]["human+context"])]
    for a, v in (R.get("edit_policies") or {}).items():
        if v["params"].get("mode") == "sync":          # the two "longest" arms are the context / store + context rows above (checked equal)
            rows.append((f"policy `{a}` (its k replaced)", v["by_k"]))
        else:
            src = R["sources"]["self+context" if v["params"].get("use_store") else "context"]
            assert all(src[k]["passes"] == v["by_k"][k]["passes"] for k in ks), a
    if R.get("oracle_copy_bound"):
        rows.append(("oracle copy bound (NOT a policy: best context position chosen knowing the future)", R["oracle_copy_bound"]["by_k"]))
    for lab, d in rows:
        ci = lambda k: "{:.2f}-{:.2f}".format(*d[k]["speed_ratio_alpha0_ci95"]) if k in d else ""
        P(f"| {lab} | " + " | ".join(f"{d[k]['speed_ratio_alpha0']:.2f}" for k in ks) + f" | {ci('16')} | {ci('64')} | "
          f"{d['16']['mean_accepted_L']:.2f} / {d['64']['mean_accepted_L']:.2f} | {100 * d['16']['frac_passes_L0']:.0f}% / {100 * d['64']['frac_passes_L0']:.0f}% |")
    sc = R["sources"]["self+context"]
    Sw["replay"] = {"test_prompts": R["n_test"], "test_tokens": R["test_tokens"],
                    "tokens_per_pass": {src: {k: R["sources"][src][k]["speed_ratio_alpha0"] for k in ks} for src in ("context", "self", "self+context")},
                    "self+context_ci95": {k: sc[k]["speed_ratio_alpha0_ci95"] for k in ks},
                    "share_of_prompts_at_or_below_2.5_tokens_per_pass_self+context": {k: sc[k].get("share_of_prompts_at_or_below_2.5") for k in ks}}
    if R.get("edit_policies"):
        Sw["replay"]["oracle_copy_bound"] = {k: R["oracle_copy_bound"]["by_k"][k]["speed_ratio_alpha0"] for k in ks}
        Sw["replay"]["policies"] = {a: {k: v["by_k"][k]["speed_ratio_alpha0"] for k in ks} for a, v in R["edit_policies"].items()}
        Sw["replay"]["policies_ci95"] = {a: {k: v["by_k"][k]["speed_ratio_alpha0_ci95"] for k in ks} for a, v in R["edit_policies"].items()}
    P("\nAcceptance-length distribution, own-answer store + context (share of passes / share of emitted tokens):\n")
    labs = list(sc["16"]["accepted_L_hist"])
    P("| accepted draft tokens L | " + " | ".join(labs) + " | per-prompt tokens/pass: 5% / median / 95% | prompts at or below 2.5 |")
    P("|---|" + "---|" * (len(labs) + 2))
    hrows = [(f"k={k}", sc[k]) for k in ("16", "64") if k in sc]
    for a, v in (R.get("edit_policies") or {}).items():
        if a.startswith("sync") and "64" in v["by_k"]:
            hrows.append((f"`{a}`, k=64", v["by_k"]["64"]))
    for lab, d in hrows:
        h = d["accepted_L_hist"]; q = d["per_prompt_ratio_quantiles"]
        P(f"| {lab} | " + " | ".join(f"{100 * h[x]['share_of_passes']:.0f}% / {100 * h[x]['share_of_tokens']:.0f}%" for x in labs)
          + f" | {q['5']:.1f} / {q['50']:.1f} / {q['95']:.1f} | {100 * d['share_of_prompts_at_or_below_2.5']:.0f}% |")
    if "by_category" in sc["16"] and len(sc["16"]["by_category"]) > 1:
        P("\nBy category (own-answer store + context, k=16 / k=64): " + "; ".join(
            f"{c} {v['speed_ratio_alpha0']:.2f} / {sc['64']['by_category'][c]['speed_ratio_alpha0']:.2f} ({v['tokens']} tokens)" for c, v in sc["16"]["by_category"].items()) + ".")
    # predicted speed from the replay counts and the measured pass cost (PREDICTION, not a measurement)
    if alpha:
        P("\nPredicted lossless speed-up from the replay counts and the measured cost of a pass over 1 + k positions on this CPU "
          "(quiet machine; prediction = tokens per pass / cost of a pass with the mean number of drafted positions; ignores the prompt pass and drafting time; NOT a measurement), "
          "and under the task's GPU assumption (a pass over 16 drafted positions costs about one 1-position pass, so for k <= 16 the speed-up is the tokens per pass; "
          "no assumption is made for longer drafts):\n")
        P("| Policy, k | tokens/pass | drafted positions per pass | " + " | ".join(f"predicted, {r['threads']} thread(s), cache {r['cached_positions']}" for r in alpha["runs"]) + " | PREDICTION under the GPU assumption |")
        P("|---|---|---|" + "---|" * (len(alpha["runs"]) + 1))
        cand = [("own-answer store + context", k, sc[k]) for k in ks]
        for a, v in (R.get("edit_policies") or {}).items():
            if a.startswith("sync"):
                cand += [(f"`{a}`", k, v["by_k"][k]) for k in ks]
        Sw["predicted_speedup_cpu"] = {}
        for lab, k, d in cand:
            dpp = d["drafted_positions_per_pass"]
            # mean-field prediction: every pass costs cost(mean drafted); a slight simplification, flagged in the notes
            preds = [d["speed_ratio_alpha0"] / cost_fn(r)(dpp) for r in alpha["runs"]]
            gpu = f"{d['speed_ratio_alpha0']:.2f}x" if int(k) <= 16 else "not assumed"
            Sw["predicted_speedup_cpu"][f"{lab} k={k}"] = preds
            P(f"| {lab}, k={k} | {d['speed_ratio_alpha0']:.2f} | {dpp:.1f} | " + " | ".join(f"{x:.2f}x" for x in preds) + f" | {gpu} |")
    # the real loop
    if loop and w in loop["workloads"] and loop["workloads"][w].get("arms"):
        L = loop["workloads"][w]
        P(f"\nThe real loop (cloud CPU child container, NOT target hardware; 1 thread, pinned; first {L['loop_prompts']} test prompts, {L['loop_tokens']} tokens; "
          f"plain greedy in the same process: {L['greedy']['tok_per_s']:.2f} tok/s end to end, {1 / L['greedy']['seconds_per_token_after_prompt']:.2f} tok/s after the prompt pass):\n")
        P("| Arm | prompts token-identical to plain greedy | tokens/pass (95% interval) | drafted positions per pass | passes that accept nothing | wall-clock vs plain greedy, end to end (95% interval) | excluding the prompt pass (95% interval) | median per-prompt ratio | drafting share of time |")
        P("|---|---|---|---|---|---|---|---|---|")
        Sw["real_loop"] = {"prompts": L["loop_prompts"], "tokens": L["loop_tokens"], "greedy_tok_per_s": L["greedy"]["tok_per_s"], "arms": {}}
        for a, v in L["arms"].items():
            P(f"| `{a}` | {v['prompts_identical_to_plain_greedy']} / {v['prompts']} | {v['tokens_per_pass']:.2f} ({v['tokens_per_pass_ci95'][0]:.2f}-{v['tokens_per_pass_ci95'][1]:.2f}) | "
              f"{v['drafted_per_pass']:.1f} | {100 * v['frac_passes_L0']:.0f}% | {v['wall_clock_speedup_vs_greedy']:.2f}x ({v['wall_clock_speedup_ci95'][0]:.2f}-{v['wall_clock_speedup_ci95'][1]:.2f}) | "
              f"{v['speedup_excluding_the_prompt_pass']:.2f}x ({v['speedup_excluding_the_prompt_pass_ci95'][0]:.2f}-{v['speedup_excluding_the_prompt_pass_ci95'][1]:.2f}) | "
              f"{v['per_prompt_speedup_median']:.2f}x | {100 * v['draft_seconds_share']:.1f}% |")
            Sw["real_loop"]["arms"][a] = {k: v[k] for k in ("prompts", "prompts_identical_to_plain_greedy", "tokens_per_pass", "tokens_per_pass_ci95",
                                                           "wall_clock_speedup_vs_greedy", "wall_clock_speedup_ci95", "speedup_excluding_the_prompt_pass")}
    if qual and w in qual["workloads"]:
        Q = qual["workloads"][w]
        P("\nWhat the tokens are (automatic checks over all test outputs, `results/x1_quality.json`; counts are numbers of prompts): " + "; ".join(
            f"{k.replace('_', ' ')} {v['mean']:.2f} (mean)" if isinstance(v, dict) else f"{k.replace('_', ' ')} {v if isinstance(v, int) else round(v, 3)}" for k, v in Q.items()) + ".")
    Sw["falsifier_tokens_per_pass_at_or_below_2.5"] = {
        "self+context_k16": sc["16"]["speed_ratio_alpha0"] <= 2.5, "self+context_k64": sc["64"]["speed_ratio_alpha0"] <= 2.5,
        "upper_ci_k16_at_or_below_2.5": sc["16"]["speed_ratio_alpha0_ci95"][1] <= 2.5, "lower_ci_k16_above_2.5": sc["16"]["speed_ratio_alpha0_ci95"][0] > 2.5}

if alpha:
    P("\n### Cost of a verification pass (alpha by k), quiet machine, cloud CPU child container, NOT target hardware\n")
    ks = list(alpha["runs"][0]["median_seconds"])
    P("| threads | cached positions | one-token pass (median) | " + " | ".join(f"k={k}" for k in ks if k != "0") + " |")
    P("|---|---|---|" + "---|" * (len(ks) - 1))
    for r in alpha["runs"]:
        P(f"| {r['threads']} | {r['cached_positions']} | {1e3 * r['median_seconds']['0']:.1f} ms | "
          + " | ".join(f"{r['ratio_to_one_token_pass_median'][k]:.2f}x (alpha {r['alpha_median'][k]:.3f})" for k in ks if k != "0") + " |")
    S["alpha_runs"] = alpha["runs"]
open(os.path.join(ROOT, "results", "x1_tables.md"), "w").write("\n".join(out) + "\n")
json.dump(S, open(os.path.join(ROOT, "results", "x1_summary.json"), "w"), indent=1)
print("\n".join(out))
