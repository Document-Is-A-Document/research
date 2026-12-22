"""Q1d (worker q1): markdown tables of the Q1 results for results/worker_q1_notes.md, and results/q1_summary.json.

  python experiments/q1d_table.py [gates=top,mlptok,oracle]
Reads results/q1_<run>.json (q1a_train.py), results/q1_curve_<run>.json (q1b_curves.py), results/q1_decode_<tag>.json
(q1c_decode.py). Only numbers produced by those runs are printed; nothing is estimated here.
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = dict(gates="top,mlptok,oracle")
for kv_ in sys.argv[1:]:
    k, v = kv_.split("=", 1)
    A[k] = v
RES = os.path.join(ROOT, "results")
runs = {}
for p in sorted(glob.glob(os.path.join(RES, "q1_*.json"))):
    n = os.path.basename(p)[3:-5]
    if n.startswith(("curve_", "decode_", "summary", "mini_")):
        continue
    r = json.load(open(p))
    if "eval" in r and "args" in r:
        runs[n] = r
curves = {os.path.basename(p)[len("q1_curve_"):-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "q1_curve_*.json")))}
decodes = {os.path.basename(p)[len("q1_decode_"):-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "q1_decode_*.json")))}
S = {"runs": {}, "curves": {}, "speedups": {}}


def bpb(e):
    return e.get("bits_per_byte_excl_first_token", e.get("bits_per_byte"))


print("### Runs (evaluation set; bits/byte = story tokens 2.. over all story bytes, the convention of the comparison table)\n")
print("| run | data | d | L | exits | kv | exit after layer | summary | tokens | train s | exit | bits/byte | bits/token | top-1 (content) | exact greedy needs tail | held-out bits/token |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, r in runs.items():
    a = r["args"]
    for en in r["exit_names"]:
        e, h = r["eval"][en], r["held"][en]
        bt = e.get("bits_per_token_excl_first_token", e["bits_per_token_all"])
        print(f"| {n} | {a.get('data', 'ts')} | {int(a['d'])} | {int(a['L'])} | {int(a['exits'])} | {a['kv']} | {int(a['exit_layer'])} | {int(a.get('summ', 0))} | {a['tokens']:.0e} | "
              f"{r.get('train_seconds') or 0:.0f} | {en} | {bpb(e):.4f} | {bt:.3f} | {100 * e['top1_acc_exact_greedy_content']:.1f}% | "
              f"{100 * e['frac_positions_greedy_needs_tail']:.1f}% | {h['bits_per_token_all']:.3f} |")
        S["runs"].setdefault(n, {})[en] = {"bits_per_byte": bpb(e), "bits_per_token": bt, "top1": e["top1_acc_exact_greedy_content"],
                                           "needs_tail": e["frac_positions_greedy_needs_tail"], "held_bits_per_token": h["bits_per_token_all"]}
    S["runs"][n]["args"] = a; S["runs"][n]["train_seconds"] = r.get("train_seconds"); S["runs"][n]["madds_per_token"] = r["madds_per_token"]
    S["runs"][n]["step0_bits"] = r.get("step0_bits"); S["runs"][n]["end_bits"] = r.get("end_bits")

gates = A["gates"].split(",")
for n, c in curves.items():
    key = "bits_per_byte_excl_first_token" if "bits_per_byte_excl_first_token" in c["gates"]["top"][0]["eval"] else "bits_per_byte_incl_end_of_story"
    gl = [g for g in gates if g in c["gates"]]
    print(f"\n### Curve of {n}  (cost per token in multiply-adds: {c['cost_madds']})\n")
    ref = c.get("reference")
    if ref:
        print(f"Reference {ref['name']}: {ref['bits_per_byte']:.4f} bits/byte, {ref['madds_per_token_head_only']:.0f} multiply-adds/token head-only, "
              f"{ref['madds_per_token_exact_greedy']:.0f} with the tail at its teacher-forced rate.\n")
    hdr = "| " + ("theta" if c["gates"]["top"][0].get("theta") is not None else "target fraction") + " | "
    hdr += " | ".join(f"{g}: full-exit fraction | bits/byte | top-1 | tail rate | madds head-only | madds exact" for g in gl) + " |"
    print(hdr); print("|" + "---|" * (1 + 6 * len(gl)))
    for i, row0 in enumerate(c["gates"]["top"]):
        lab = row0.get("theta") if row0.get("theta") is not None else row0["target_frac"]
        cells = []
        for g in gl:
            e = c["gates"][g][i]["eval"]
            cells.append(f"{e['frac_full']:.3f} | {e[key]:.4f} | {100 * e['top1_exact_greedy_content']:.1f}% | {100 * e['tail_rate_exact_greedy']:.1f}% | "
                         f"{e['madds_per_token_head_only'] / 1000:.1f}k | {e['madds_per_token_exact_greedy'] / 1000:.1f}k")
        print(f"| {lab} | " + " | ".join(cells) + " |")
    S["curves"][n] = {g: [{"label": r_.get("theta", r_.get("target_frac")), "frac_full": r_["eval"]["frac_full"], "bits_per_byte": r_["eval"][key],
                           "top1": r_["eval"]["top1_exact_greedy_content"], "tail_rate": r_["eval"]["tail_rate_exact_greedy"],
                           "madds_head_only": r_["eval"]["madds_per_token_head_only"], "madds_exact": r_["eval"]["madds_per_token_exact_greedy"]}
                          for r_ in c["gates"][g]] for g in c["gates"]}
    if "speedup_vs_reference_madds" in c:
        print(f"\nSpeed-up of {n} over {ref['name']} in multiply-adds per token (first: head-only cost; second: with the tail at the measured teacher-forced "
              "rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):\n")
        print("| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |"); print("|---|---|---|---|---|")
        for g in c["speedup_vs_reference_madds"]:
            cells = []
            for tag in ("equal_bits_per_byte", "loss_0.005", "loss_0.01", "loss_0.02"):
                v = c["speedup_vs_reference_madds"][g][tag]
                h, x = v["madds_per_token_head_only"], v["madds_per_token_exact_greedy"]
                cells.append("not reached" if h is None else f"{h['speedup']:.2f}x / {x['speedup']:.2f}x ({h['frac_full']:.2f}){'*' if h['interpolated'] else ''}")
            print(f"| {g} | " + " | ".join(cells) + " |")
        S["speedups"][n] = c["speedup_vs_reference_madds"]
    if "gain_distribution_eval_bits" in c:
        gd = c["gain_distribution_eval_bits"]
        print(f"\nGain of the full exit per token (bits, evaluation set): mean {gd['mean_gain']:.3f} (positive part {gd['mean_positive_part']:.3f}, negative part {gd['mean_negative_part']:.3f}); "
              f"full exit better by > 0.1 bit on {100 * gd['frac_tokens_full_better_by_more_than']['0.1']:.1f}% of tokens, by > 1 bit on {100 * gd['frac_tokens_full_better_by_more_than']['1.0']:.1f}%; "
              f"cheap exit better by > 0.1 bit on {100 * gd['frac_tokens_cheap_better_by_more_than']['0.1']:.1f}%. "
              f"Share of the positive gain in the top 10% / 20% / 50% of tokens: {100 * gd['share_of_positive_gain_in_top_fraction_of_tokens']['0.1']:.0f}% / "
              f"{100 * gd['share_of_positive_gain_in_top_fraction_of_tokens']['0.2']:.0f}% / {100 * gd['share_of_positive_gain_in_top_fraction_of_tokens']['0.5']:.0f}%.")
        print("\n| cheap head's top probability | share of tokens | bits/token cheap | bits/token full | top-1 cheap | top-1 full | same greedy token |"); print("|---|---|---|---|---|---|---|")
        for b in gd["by_cheap_top_prob_bin"]:
            print(f"| {b['p_lo']:.2f}–{b['p_hi']:.2f} | {100 * b['frac_tokens']:.1f}% | {b['bits_cheap']:.3f} | {b['bits_full']:.3f} | {100 * b['top1_cheap']:.1f}% | "
                  f"{100 * b['top1_full']:.1f}% | {100 * b['same_greedy_token']:.1f}% |")
        S["curves"][n]["gain_distribution"] = gd
        if "gate_rank_correlation_with_gain_held" in c:
            print("\nRank correlation of each gate's score with the realised gain (held-out threshold part): " +
                  ", ".join(f"{k} {v:.3f}" for k, v in c["gate_rank_correlation_with_gain_held"].items()))

for tag, D in decodes.items():
    print(f"\n### Decoding session {tag}  ({D['machine']}; 1 thread; {D['sequences']} prompts of {D['prompt_tokens']} tokens, {D['new_tokens']} new tokens; best of {D['reps_per_pass']} in each of two passes)\n")
    print("| configuration | bits/byte (teacher-forced) | full-exit fraction (teacher-forced / free-running) | exact greedy tok/s (pass 1 / pass 2) | bytes/s (best) | us/token after the first | tails per token | head-only tok/s (pass 1 / pass 2) | head-only us/token after the first | checked against reference |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label, c in D["configs"].items():
        ex, ho = c["exact_greedy"], c["head_only"]
        tf_ = c.get("teacher_forced_eval", {})
        b = tf_.get("bits_per_byte_excl_first_token", c.get("bits_per_byte_excl_first_token"))
        ff = tf_.get("frac_full")
        print(f"| {label} | {b:.4f} | {'' if ff is None else f'{ff:.3f}'} / {ex['frac_full_exit_free_running']:.3f} | {ex['tokens_per_s_pass1']:.0f} / {ex['tokens_per_s_pass2']:.0f} | "
              f"{ex['bytes_per_s_best']:.0f} | {ex['us_per_token_after_the_first_best']:.1f} | {ex['tail_evaluations_per_new_token']:.3f} | "
              f"{ho['tokens_per_s_pass1']:.0f} / {ho['tokens_per_s_pass2']:.0f} | {ho['us_per_token_after_the_first_best']:.1f} | {c['exact_greedy_equals_reference_on_prompts']} |")
    S.setdefault("decode", {})[tag] = D["configs"]
json.dump(S, open(os.path.join(RES, "q1_summary.json"), "w"), indent=1)
