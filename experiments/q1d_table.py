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
    if "eval" in r and "args" in r and "exit_names" in r:
        runs[n] = r
curves = {os.path.basename(p)[len("q1_curve_"):-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "q1_curve_*.json")))}
decodes = {os.path.basename(p)[len("q1_decode_"):-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "q1_decode_*.json")))}
S = {"runs": {}, "curves": {}, "speedups": {}}


def bpb(e):
    return e.get("bits_per_byte_excl_first_token", e.get("bits_per_byte"))


SUBS = ("clean", "strict", "outside", "all")
print("### Runs. Bits/byte = bits of story tokens 2.. over the bytes of the same stories (the convention of the reference table). "
      "clean = evaluation stories not in the train file (headline), strict = clean without near-duplicates, all = CONTAMINATED (602 of 1,891 stories are verbatim in train)\n")
print("| run | data | d | L | kv | exit after | summary | trigger tables cheap / core | cheap MLP | tokens | train s | exit | bits/byte clean | strict | all (contaminated) | top-1 clean | needs tail (clean) | held-out bits/token |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, r in runs.items():
    a = r["args"]
    ts = a.get("data", "ts") == "ts"
    for en in r["exit_names"]:
        blocks = {"clean": r.get("eval_clean", {}).get(en), "strict": r.get("eval_strict", {}).get(en), "all": r["eval"][en]} if ts else {"all": r["eval"][en]}
        h = r["held"][en]
        c = blocks.get("clean") or blocks["all"]
        f4 = lambda b: "" if b is None else f"{bpb(b):.4f}"
        print(f"| {n} | {a.get('data', 'ts')} | {int(a['d'])} | {int(a['L'])} | {a['kv']} | {int(a['exit_layer'])} | {int(a.get('summ', 0))} | {int(a.get('cema', 0))} / {int(a.get('fema', 0))} | "
              f"{int(a.get('cmlp', 0))} | {a['tokens']:.0e} | {r.get('train_seconds') or 0:.0f} | {en} | {f4(blocks.get('clean'))} | {f4(blocks.get('strict'))} | {f4(blocks['all'])} | "
              f"{100 * c['top1_acc_exact_greedy_content']:.1f}% | {100 * c['frac_positions_greedy_needs_tail']:.1f}% | {h['bits_per_token_all']:.3f} |")
        S["runs"].setdefault(n, {})[en] = {sn: (None if b is None else {"bits_per_byte": bpb(b), "top1": b["top1_acc_exact_greedy_content"],
                                                                         "needs_tail": b["frac_positions_greedy_needs_tail"]}) for sn, b in blocks.items()}
        S["runs"][n][en]["held_bits_per_token"] = h["bits_per_token_all"]
    S["runs"][n]["args"] = a; S["runs"][n]["train_seconds"] = r.get("train_seconds"); S["runs"][n]["madds_per_token"] = r["madds_per_token"]
    S["runs"][n]["step0_bits"] = r.get("step0_bits"); S["runs"][n]["end_bits"] = r.get("end_bits")
    for kx in [k_ for k_ in r if "allfull" in k_ or "allskip" in k_ or "dump_" in k_]:
        S["runs"][n][kx] = r[kx]

gates = A["gates"].split(",")
for n, c in curves.items():
    if "headline_subset" not in c:
        continue                                             # a curve file written before the contamination notice
    HEAD = c["headline_subset"]
    key = "bits_per_byte_excl_first_token" if "bits_per_byte_excl_first_token" in c["gates"]["top"][0]["eval"][HEAD] else "bits_per_byte_incl_end_of_story"
    gl = [g for g in gates if g in c["gates"]]
    subs = [sn for sn in SUBS if sn in c["subsets"]]
    print(f"\n### Curve of {n}  (multiply-adds per token: {c['cost_madds']}; headline subset: {HEAD})\n")
    ref = c.get("reference")
    if ref:
        print("Reference " + ref["name"] + ": " + "; ".join(f"{sn}: {ref[sn]['bits_per_byte']:.4f} bits/byte, {ref[sn]['madds_per_token_head_only'] / 1000:.1f}k multiply-adds/token head-only, "
                                                              f"{ref[sn]['madds_per_token_exact_greedy'] / 1000:.1f}k with the tail at its teacher-forced rate" for sn in subs if sn in ref) + ".\n")
    theta = c["gates"]["top"][0].get("theta") is not None
    hdr = "| " + ("theta" if theta else "target fraction") + " | "
    hdr += " | ".join(f"{g}: full-exit fraction ({HEAD}) | bits/byte {HEAD} | " + " | ".join(sn for sn in subs if sn != HEAD) + " | top-1 | tail rate | madds head-only | madds exact" for g in gl) + " |"
    print(hdr); print("|" + "---|" * (1 + (6 + len(subs) - 1) * len(gl)))
    for i, row0 in enumerate(c["gates"]["top"]):
        lab = row0.get("theta") if theta else row0["target_frac"]
        cells = []
        for g in gl:
            ee = c["gates"][g][i]["eval"]
            e = ee[HEAD]
            cells.append(f"{e['frac_full']:.3f} | {e[key]:.4f} | " + " | ".join(f"{ee[sn][key]:.4f}" for sn in subs if sn != HEAD) +
                         f" | {100 * e['top1_exact_greedy_content']:.1f}% | {100 * e['tail_rate_exact_greedy']:.1f}% | "
                         f"{e['madds_per_token_head_only'] / 1000:.1f}k | {e['madds_per_token_exact_greedy'] / 1000:.1f}k")
        print(f"| {lab} | " + " | ".join(cells) + " |")
    S["curves"][n] = {g: [{"label": r_.get("theta") if theta else r_["target_frac"],
                           **{sn: {"frac_full": r_["eval"][sn]["frac_full"], "bits_per_byte": r_["eval"][sn][key], "top1": r_["eval"][sn]["top1_exact_greedy_content"],
                                   "tail_rate": r_["eval"][sn]["tail_rate_exact_greedy"], "madds_head_only": r_["eval"][sn]["madds_per_token_head_only"],
                                   "madds_exact": r_["eval"][sn]["madds_per_token_exact_greedy"]} for sn in subs}} for r_ in c["gates"][g]] for g in c["gates"]}
    if "speedup_vs_reference_madds" in c:
        for sn in subs:
            if sn not in c["speedup_vs_reference_madds"]:
                continue
            print(f"\nSpeed-up of {n} over {ref['name']} in multiply-adds per token, evaluation subset **{sn}**{' (CONTAMINATED)' if sn == 'all' and 'clean' in subs else ''} "
                  "(head-only cost / with the tail at the measured teacher-forced rate; in brackets the fraction of full-exit tokens; * = linear interpolation between two measured points):\n")
            print("| gate | equal bits/byte | +0.005 bits/byte | +0.01 bits/byte | +0.02 bits/byte |"); print("|---|---|---|---|---|")
            for g in c["speedup_vs_reference_madds"][sn]:
                cells = []
                for tag in ("equal_bits_per_byte", "loss_0.005", "loss_0.01", "loss_0.02"):
                    v = c["speedup_vs_reference_madds"][sn][g][tag]
                    h, x = v["madds_per_token_head_only"], v["madds_per_token_exact_greedy"]
                    cells.append("not reached" if h is None else f"{h['speedup']:.2f}x / {x['speedup']:.2f}x ({h['frac_full']:.2f}){'*' if h['interpolated'] else ''}")
                print(f"| {g} | " + " | ".join(cells) + " |")
        S["speedups"][n] = c["speedup_vs_reference_madds"]
    if "gain_distribution_eval_bits" in c:
        gd = c["gain_distribution_eval_bits"]
        print(f"\nGain of the full exit per token (bits, evaluation subset {gd.get('subset', 'all')}): mean {gd['mean_gain']:.3f} (positive part {gd['mean_positive_part']:.3f}, negative part {gd['mean_negative_part']:.3f}); "
              f"full exit better by > 0.1 bit on {100 * gd['frac_tokens_full_better_by_more_than']['0.1']:.1f}% of tokens, by > 1 bit on {100 * gd['frac_tokens_full_better_by_more_than']['1.0']:.1f}%; "
              f"cheap exit better by > 0.1 bit on {100 * gd['frac_tokens_cheap_better_by_more_than']['0.1']:.1f}%. "
              f"Share of the positive gain in the top 10% / 20% / 50% of tokens: {100 * gd['share_of_positive_gain_in_top_fraction_of_tokens']['0.1']:.0f}% / "
              f"{100 * gd['share_of_positive_gain_in_top_fraction_of_tokens']['0.2']:.0f}% / {100 * gd['share_of_positive_gain_in_top_fraction_of_tokens']['0.5']:.0f}%."
              + (f" Both exits pick the same greedy token on {100 * gd['same_greedy_token_overall']:.1f}% of tokens." if gd.get("same_greedy_token_overall") is not None else ""))
        print("\n| cheap head's top probability | share of tokens | bits/token cheap | bits/token full | top-1 cheap | top-1 full | same greedy token |"); print("|---|---|---|---|---|---|---|")
        for b in gd["by_cheap_top_prob_bin"]:
            print(f"| {b['p_lo']:.2f}–{b['p_hi']:.2f} | {100 * b['frac_tokens']:.1f}% | {b['bits_cheap']:.3f} | {b['bits_full']:.3f} | {100 * b['top1_cheap']:.1f}% | "
                  f"{100 * b['top1_full']:.1f}% | {100 * b['same_greedy_token']:.1f}% |")
        S["curves"][n]["gain_distribution"] = gd
        if "gate_rank_correlation_with_gain_held" in c:
            print("\nRank correlation of each gate's score with the realised gain (held-out threshold part): " +
                  ", ".join(f"{k} {v:.3f}" for k, v in c["gate_rank_correlation_with_gain_held"].items()) + f". Held-out data used: {c.get('held_out_used', 'all')}.")

for tag, D in decodes.items():
    print(f"\n### Decoding session {tag}  ({D['machine']}; 1 thread; {D['sequences']} prompts of {D['prompt_tokens']} tokens, {D['new_tokens']} new tokens; best of {D['reps_per_pass']} in each of two passes; prompts: {D.get('prompts', '')})\n")
    print("| configuration | bits/byte clean / strict (teacher-forced) | full-exit fraction (teacher-forced clean / free-running) | exact greedy tok/s (pass 1 / pass 2) | bytes/s (best) | us/token after the first | tails per token | head-only tok/s (pass 1 / pass 2) | head-only us/token after the first | checked against reference |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label, c in D["configs"].items():
        ex, ho = c["exact_greedy"], c["head_only"]
        ff = c.get("frac_full_teacher_forced_clean")
        print(f"| {label} | {c['bits_per_byte_clean']:.4f} / {c['bits_per_byte_strict']:.4f} | {'' if ff is None else f'{ff:.3f}'} / {ex['frac_full_exit_free_running']:.3f} | {ex['tokens_per_s_pass1']:.0f} / {ex['tokens_per_s_pass2']:.0f} | "
              f"{ex['bytes_per_s_best']:.0f} | {ex['us_per_token_after_the_first_best']:.1f} | {ex['tail_evaluations_per_new_token']:.3f} | "
              f"{ho['tokens_per_s_pass1']:.0f} / {ho['tokens_per_s_pass2']:.0f} | {ho['us_per_token_after_the_first_best']:.1f} | {c['exact_greedy_equals_reference_on_prompts']} |")
    S.setdefault("decode", {})[tag] = D["configs"]
json.dump(S, open(os.path.join(RES, "q1_summary.json"), "w"), indent=1)
