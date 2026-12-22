"""Task q5: markdown tables for results/worker_q5_notes.md from the results files (no measurement here).

  python experiments/q5c_tables.py [NAME ...]
Reads, for every NAME given (default: q5_d128L1_40M q5_d128L2_40M q5_d256L2_20M), whatever exists of
  results/q5_rescore_clean.json                          model quality on clean / strict / all / memorised stories
  results/q5_hit_rates_NAME.json                         hit rates by prompt set (clean = headline)
  results/q5_spec_timing_NAME[_set-SET][tag].json        timings: clean (full list), _repeat, _allprompts, strict, memorised
and prints the tables. Prompt sets: DATA CONTAMINATION NOTICE in experiments/tasks/COMMON.md.
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
names = [a for a in sys.argv[1:] if "=" not in a] or ["q5_d128L1_40M", "q5_d128L2_40M", "q5_d256L2_20M"]
SETS = ("clean", "strict", "memorised")


def load(fn):
    p = os.path.join(ROOT, "results", fn)
    return json.load(open(p)) if os.path.exists(p) else None


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


# ---- model quality ------------------------------------------------------------------------------------------------
RS = load("q5_rescore_clean.json")
if RS:
    print("### The models, re-scored on the clean stories of the original evaluation set (bits per UTF-8 byte)\n")
    print("| Model | d | L | gradient tokens | clean (1,289 stories) | strict (1,133) | all 1,891 stories, CONTAMINATED | memorised (602) | top-1 exact greedy, clean / strict / memorised | greedy needs the tail, clean |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n, r in RS.items():
        if n.startswith("_"):
            continue
        g = r["groups"]
        print(f"| {n} | {r['d']} | {r['L']} | {r['gradient_tokens']:.0e} | **{g['clean']['bits_per_byte_content']:.4f}** | {g['strict']['bits_per_byte_content']:.4f} | "
              f"{g['all_CONTAMINATED']['bits_per_byte_content']:.4f} | {g['memorised']['bits_per_byte_content']:.4f} | "
              f"{pct(g['clean']['top1_acc_exact_greedy_content'])} / {pct(g['strict']['top1_acc_exact_greedy_content'])} / {pct(g['memorised']['top1_acc_exact_greedy_content'])} | "
              f"{pct(g['clean']['frac_positions_greedy_needs_tail'])} |")
    print("\nConvention: every story token charged, end-of-story separators not, divided by the UTF-8 bytes of the stories of the group "
          "(`bits_per_byte_content`; the other two conventions are in the file).\n")

# ---- hit rates ------------------------------------------------------------------------------------------------------
print("### Hit rates: is the model's exact greedy token known before the network runs?\n")
print("**First guess right, by prompt set (greedy continuations: what decoding sees)**\n")
print("| Model | predictor | clean: 1st | 2nd | 3rd | 4th | any of 3 | P(hit \\| prev. hit) | P(hit \\| prev. miss) | strict: 1st | any of 3 | memorised: 1st | any of 3 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n in names:
    H = load(f"q5_hit_rates_{n}.json")
    if H is None:
        continue
    B = {s: H["by_set"][s]["greedy_continuations"]["predictors"] for s in SETS}
    for pn, v in B["clean"].items():
        q = v["q_rank_1_2_3_4"]
        print(f"| {n} (d={H['d']}, L={H['L']}) | {pn} | **{pct(q[0])}** | {pct(q[1])} | {pct(q[2])} | {pct(q[3])} | {pct(v['q_any_of_first_2_3_4'][1])} | "
              f"{pct(v['p_hit_given_previous_hit'])} | {pct(v['p_hit_given_previous_miss'])} | {pct(B['strict'][pn]['q_rank_1_2_3_4'][0])} | {pct(B['strict'][pn]['q_any_of_first_2_3_4'][1])} | "
              f"{pct(B['memorised'][pn]['q_rank_1_2_3_4'][0])} | {pct(B['memorised'][pn]['q_any_of_first_2_3_4'][1])} |")
print()
print("**Real text, teacher-forced (the model's choice after the TRUE prefix): here the memorised stories differ**\n")
print("| Model | set | model's exact choice = true token | index's 1st candidate = true token | index 1st = model's choice | 2nd | 3rd | choice is a tail token | tail evaluated |")
print("|---|---|---|---|---|---|---|---|---|")
for n in names:
    H = load(f"q5_hit_rates_{n}.json")
    if H is None:
        continue
    for s in SETS:
        g = H["by_set"][s]["real_text_teacher_forced"]
        q = g["predictors"]["index"]["q_rank_1_2_3_4"]
        print(f"| {n} | {s} | {pct(g['model_exact_choice_equals_true_token'])} | {pct(g['index_first_candidate_equals_true_token'])} | {pct(q[0])} | {pct(q[1])} | {pct(q[2])} | "
              f"{pct(g['choice_is_tail_token'])} | {pct(g['tail_evaluations_per_position'])} |")
print()
print("**Where the greedy choice sits in the index's short list, and the tail (greedy continuations)**\n")
print("| Model | set | 1st | 2nd | 3rd | 4th | in first 8 / 16 / 64 | is a tail token | tail evaluated | 5-grams already seen in an earlier continuation |")
print("|---|---|---|---|---|---|---|---|---|---|")
for n in names:
    H = load(f"q5_hit_rates_{n}.json")
    if H is None:
        continue
    for s in SETS:
        g = H["by_set"][s]["greedy_continuations"]
        c = g["choice_in_short_list_at_index_position_1_2_3_4"]; f = g["choice_in_short_list_first_8_16_64"]
        print(f"| {n} | {s} | {pct(c[0])} | {pct(c[1])} | {pct(c[2])} | {pct(c[3])} | {pct(f[0])} / {pct(f[1])} / {pct(f[2])} | {pct(g['choice_is_tail_token'])} | "
              f"{pct(g['tail_evaluations_per_position'])} | {pct(g.get('fraction_of_5grams_seen_in_an_earlier_continuation'))} |")
print()
print("**The index's own confidence (count share of its first candidate) against being right (clean prompts)**\n")
for n in names:
    H = load(f"q5_hit_rates_{n}.json")
    if H is None:
        continue
    bk = H["greedy_continuations"]["index_confidence"]["buckets_of_top_share"]
    print(f"{n}: " + "; ".join(f"share {b['share_from']:.2f}-{b['share_to']:.2f}: {pct(b['fraction_of_positions'])} of positions, first guess right {pct(b['p_first_guess_right'])}" for b in bk) + ".")
    th = H["greedy_continuations"]["index_confidence"]["positions_per_cycle_chain4_if_share_at_least_theta_else_mixed4"]
    print("  chain4 when the share is at least theta, else mixed4 (counts only; not built): " + ", ".join(f"theta {k}: {v:.3f}" for k, v in th.items()) + " positions per cycle.")
print()
print("### Positions committed per cycle (generated tokens only; = the speed-up if a cycle cost exactly one single-thread step)\n")
for n in names:
    H = load(f"q5_hit_rates_{n}.json")
    if H is None:
        continue
    for s in SETS:
        g = H["by_set"][s]["greedy_continuations"]["predictors"]
        schemes = list(next(iter(g.values()))["schemes"])
        print(f"**{n}, {s} prompts** ({H['by_set'][s]['sequences']} prompts; replay of the protocol on the greedy continuations; in brackets the closed form for independent guesses)\n")
        print("| predictor | " + " | ".join(f"{x} ({g['index']['schemes'][x]['threads']} thr)" for x in schemes) + " |")
        print("|---|" + "---|" * len(schemes))
        for pn, v in g.items():
            if s != "clean" and pn not in ("index", "last853_cold", "last853_warm"):
                continue
            print(f"| {pn} | " + " | ".join(f"{v['schemes'][x]['positions_per_cycle_generated_tokens']:.3f} ({v['schemes'][x]['independent_formula']:.3f})" for x in schemes) + " |")
        print()

# ---- timings --------------------------------------------------------------------------------------------------------
RUNS = (("", "clean (headline run)"), ("_repeat", "clean, repeat"), ("_allprompts", "clean, all distinct prompts"), ("_set-strict", "strict"), ("_set-memorised", "memorised"))
for n in names:
    R = load(f"q5_spec_timing_{n}.json")
    if R is None:
        continue
    C = R["configs"]
    print(f"### Timings, {n} (d={R['d']}, L={R['L']}), CLEAN prompts: {R['sequences']} prompts x {R['new_tokens']} new tokens, {R['rounds']} interleaved rounds\n")
    print(f"Machine: {R['machine']}. 1-thread baseline: `{R['baseline_1_thread']}`. Outputs identical to the fast engine in every round: **{R['all_outputs_identical_to_fast_engine']}**.\n")
    print("| configuration | threads | new tokens/s best | median | per-prompt minima | bytes/s best | speed-up best | median | minima | generation only | CPU-s per token (x baseline) | positions/cycle | started steps that were used |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for cn, c in C.items():
        if cn.endswith("headonly"):
            continue
        print(f"| `{cn}` | {c['threads']} | {c['new_tokens_per_s_best']:,.0f} | {c['new_tokens_per_s_median']:,.0f} | {c['new_tokens_per_s_per_prompt_minima']:,.0f} | {c['generated_bytes_per_s_best']:,.0f} | "
              f"{c['speedup_vs_baseline_best']:.2f} | {c['speedup_vs_baseline_median']:.2f} | {c['speedup_vs_baseline_per_prompt_minima']:.2f} | {c['generation_only_speedup_vs_baseline']:.2f} | "
              f"{c['cpu_seconds_per_token_best'] * 1e6:.1f} us ({c['cpu_per_token_relative_to_baseline']:.2f}) | {c.get('positions_per_cycle', 1.0):.2f} | "
              + (pct(c['useful_fraction_of_started_steps']) if 'useful_fraction_of_started_steps' in c else "") + " |")
    print()
    print("Head only (tail never evaluated; NOT exact greedy; shows the share of the tail):\n")
    print("| configuration | threads | new tokens/s best | median | speed-up vs fast:headonly best | median | minima |")
    print("|---|---|---|---|---|---|---|")
    for cn, c in C.items():
        if cn.endswith("headonly"):
            print(f"| `{cn}` | {c['threads']} | {c['new_tokens_per_s_best']:,.0f} | {c['new_tokens_per_s_median']:,.0f} | {c['speedup_vs_baseline_best']:.2f} | {c['speedup_vs_baseline_median']:.2f} | {c['speedup_vs_baseline_per_prompt_minima']:.2f} |")
    print()
    # the same configurations across runs and prompt sets
    runs = [(lab, load(f"q5_spec_timing_{n}{sfx}.json")) for sfx, lab in RUNS]
    runs = [(lab, r) for lab, r in runs if r is not None]
    if len(runs) > 1:
        keys = [k for k in runs[1][1]["configs"] if not k.endswith("headonly")]
        print(f"The same configurations by run and prompt set, {n}: new tokens/s best, speed-up over the 1-thread baseline of the same run (best / median / per-prompt minima), positions per cycle\n")
        print("| configuration | threads | " + " | ".join(f"{lab} ({r['sequences']} prompts, {r['rounds']} rounds)" for lab, r in runs) + " |")
        print("|---|---|" + "---|" * len(runs))
        for k in keys:
            cells = []
            for lab, r in runs:
                c = r["configs"].get(k)
                cells.append("-" if c is None else f"{c['new_tokens_per_s_best']:,.0f}; {c['speedup_vs_baseline_best']:.2f} / {c['speedup_vs_baseline_median']:.2f} / "
                             f"{c['speedup_vs_baseline_per_prompt_minima']:.2f}; {c.get('positions_per_cycle', 1.0):.2f}")
            print(f"| `{k}` | {runs[0][1]['configs'][k]['threads'] if k in runs[0][1]['configs'] else ''} | " + " | ".join(cells) + " |")
        print("\nEvery run: outputs identical to the fast engine: " + ", ".join(f"{lab}: **{r['all_outputs_identical_to_fast_engine']}**" for lab, r in runs) + ".\n")
    print("Predicted (model of the pipeline with the measured stage times) against measured, relative to the 1-thread decoder of the same code:\n")
    print("| configuration | threads | positions/cycle (model / measured) | predicted, 1-thread stage times | predicted, with neighbour slowdown and measured tail time | measured (best) | measured (per-prompt minima) |")
    print("|---|---|---|---|---|---|---|")
    for cn, c in C.items():
        mo = c.get("model")
        if mo is None or c["threads"] == 1:
            continue
        pr = mo["predicted_speedup_vs_1_thread_decoder"]
        print(f"| `{cn}` | {c['threads']} | {mo['positions_per_cycle']:.3f} / {c['positions_per_cycle']:.3f} | {pr['single_thread_stage_times']:.2f} | {pr['with_measured_neighbour_slowdown_and_tail']:.2f} | "
              f"{mo['measured_speedup_vs_1_thread_decoder']:.2f} | {mo['measured_speedup_vs_1_thread_decoder_per_prompt_minima']:.2f} |")
    print()
    st = R["stage_times_us_single_thread"]
    ho = R["handoff_round_trip_ns"]
    print("Stage times of the 1-thread decoder (us): " + ", ".join(f"{k} {st[k]:.2f}" for k in ("look", "step", "head", "tail", "row", "clog", "open")) +
          f"; fraction of a layer before its rows are published {st['fq']:.2f}.")
    print(f"Hand-off, round trip of one word between two spinning threads: {min(ho['pause']):.0f} ns with PAUSE (median {sorted(ho['pause'])[len(ho['pause']) // 2]:.0f}), "
          f"{min(ho['no_pause']):.0f} ns without (median {sorted(ho['no_pause'])[len(ho['no_pause']) // 2]:.0f}); one hand-off is half of that.")
    ins = [x["handoff_ns_mean"] for cn, c in C.items() if "stats_of_best_round" in c for x in c["stats_of_best_round"]["slots"] if x["handoff_ns_mean"]]
    if ins:
        print(f"Inside the decoder (publish of an assignment -> pick-up by a waiting thread, mean per slot and configuration): {min(ins):.0f}-{max(ins):.0f} ns.")
    print("Mean time of one tail evaluation by number of threads (us): " + ", ".join(f"{k}: {v:.0f}" for k, v in R["us_per_tail_by_threads_measured"].items()) + ".")
    ind = R["independent_single_thread_decoders_at_once"]
    print("k independent 1-thread decoders at once, slowdown of each against one alone: " + ", ".join(f"k={k}: {v['slowdown_vs_one_decoder_alone']:.2f}" for k, v in ind.items()) + ".")
    print()
    print("Where the CPU time of a session goes (best round; threads x wall time = 100%; a slot's time per started step is "
          "its lookup + step + scoring; 'used' = the main thread's steps and the accepted ones):\n")
    print("| configuration | threads | steps that were used | steps thrown away | tail work (all threads) | waiting and spinning |")
    print("|---|---|---|---|---|---|")
    for cn in ("spec:single:index:s16", "spec:chain2:index:gt+s16", "spec:chain3:index:gt+s16", "spec:chain4:index:gt+s16", "spec:mixed4:index:gt+s16", "spec:wide4:index:gt+s16",
               "spec:chain2:index:lt+s16", "spec:chain3:index:lt+s16", "spec:chain4:index:lt+s16"):
        st = C.get(cn, {}).get("stats_of_best_round")
        if not st:
            continue
        tot = st["threads"] * st["main_us_total"]
        used = thrown = 0.0
        for x in st["slots"]:
            w = x["us_lookup_predict_publish"] + x["us_step"] + x["us_head"] - x["us_wait_ancestor_rows"]
            acc = st["cycles"] if x["slot"] == 0 else st["accepted_by_slot"][x["slot"] - 1]
            f = acc / max(1, x["assignments_started"])
            used += w * f; thrown += w * (1 - f)
        tail = st["main_us_tails"] + sum(x["us_tail_blocks"] for x in st["slots"])
        print(f"| `{cn}` | {st['threads']} | {pct(used / tot)} | {pct(thrown / tot)} | {pct(tail / tot)} | {pct(max(0.0, 1 - (used + thrown + tail) / tot))} |")
    print()
    for key in ("spec:chain4:index:gt+s16", "spec:chain4:index:lt+s16"):
        c4 = C.get(key, {}).get("stats_of_best_round")
        if c4:
            us = c4["main_us_total"] / c4["cycles"]
            print(f"`{key}` cycle (best round): {us:.1f} us for {c4['positions_per_cycle']:.2f} positions = own work {c4['main_us_own_work'] / c4['cycles']:.1f} + tails {c4['main_us_tails'] / c4['cycles']:.1f} "
                  f"+ waiting for children {c4['main_us_waiting_for_children'] / c4['cycles']:.1f} + commit log {c4['main_us_commit_log'] / c4['cycles']:.1f} + rest; "
                  f"cycles by positions committed {c4['cycles_by_positions_committed']}; guess-table hit rate {C[key].get('guess_table_hit_rate') or 0:.2f}; "
                  f"give-ups {c4['giveups_child_not_started']} (child had not started) + {c4['giveups_timeout']} (timeout).")
    print()
