"""Task q5: markdown tables for results/worker_q5_notes.md from the results files (no measurement here).

  python experiments/q5c_tables.py [NAME ...] [tag=_run2]
Reads results/q5_hit_rates_<NAME>.json and results/q5_spec_timing_<NAME><tag>.json for every NAME given
(default: q5_d128L1_40M q5_d128L2_40M q5_d256L2_20M) and prints the tables; missing files are skipped.
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
names = [a for a in sys.argv[1:] if "=" not in a] or ["q5_d128L1_40M", "q5_d128L2_40M", "q5_d256L2_20M"]
tag = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("tag=")), "")


def load(fn):
    p = os.path.join(ROOT, "results", fn)
    return json.load(open(p)) if os.path.exists(p) else None


def pct(x):
    return f"{100 * x:.1f}%"


# ---- hit rates -------------------------------------------------------------------------------------------------
print("### Hit rates: where the model's exact greedy token sits among the guesses available before the network runs\n")
for part, title in (("greedy_continuations", "greedy continuations (what decoding sees)"), ("real_text_teacher_forced", "real text, teacher-forced")):
    print(f"**{title}**\n")
    print("| Model | bits/byte | positions | predictor | 1st | 2nd | 3rd | 4th | any of first 2 / 3 / 4 | P(hit \\| previous hit) | P(hit \\| previous miss) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        H = load(f"q5_hit_rates_{n}.json")
        if H is None:
            continue
        g = H[part]
        for pn, v in g["predictors"].items():
            q = v["q_rank_1_2_3_4"]
            a = v["q_any_of_first_2_3_4"]
            print(f"| {n} (d={H['d']}, L={H['L']}) | {H['eval_bits_per_byte_content']:.3f} | {g['positions']} | {pn} | {pct(q[0])} | {pct(q[1])} | {pct(q[2])} | {pct(q[3])} | "
                  f"{pct(a[0])} / {pct(a[1])} / {pct(a[2])} | {pct(v['p_hit_given_previous_hit'])} | {pct(v['p_hit_given_previous_miss'])} |")
    print()
print("**Where the choice sits in the index's short list, and the tail**\n")
print("| Model | text | 1st | 2nd | 3rd | 4th | in first 8 / 16 / 64 | is a tail token | tail evaluated |")
print("|---|---|---|---|---|---|---|---|---|")
for n in names:
    H = load(f"q5_hit_rates_{n}.json")
    if H is None:
        continue
    for part, title in (("greedy_continuations", "greedy"), ("real_text_teacher_forced", "real text")):
        g = H[part]
        c = g["choice_in_short_list_at_index_position_1_2_3_4"]; f = g["choice_in_short_list_first_8_16_64"]
        print(f"| {n} | {title} | {pct(c[0])} | {pct(c[1])} | {pct(c[2])} | {pct(c[3])} | {pct(f[0])} / {pct(f[1])} / {pct(f[2])} | {pct(g['choice_is_tail_token'])} | {pct(g['tail_evaluations_per_position'])} |")
print()
print("### Positions committed per cycle (generated tokens only; = speed-up if a cycle cost exactly one single-thread step)\n")
for n in names:
    H = load(f"q5_hit_rates_{n}.json")
    if H is None:
        continue
    g = H["greedy_continuations"]["predictors"]
    schemes = list(next(iter(g.values()))["schemes"])
    print(f"**{n}** (replay of the protocol on the greedy continuations; in brackets the closed form for independent guesses)\n")
    print("| predictor | " + " | ".join(f"{s} ({g['index']['schemes'][s]['threads']} thr)" for s in schemes) + " |")
    print("|---|" + "---|" * len(schemes))
    for pn, v in g.items():
        print(f"| {pn} | " + " | ".join(f"{v['schemes'][s]['positions_per_cycle_generated_tokens']:.3f} ({v['schemes'][s]['independent_formula']:.3f})" for s in schemes) + " |")
    print()

# ---- timings ---------------------------------------------------------------------------------------------------
for n in names:
    R = load(f"q5_spec_timing_{n}{tag}.json")
    if R is None:
        continue
    C = R["configs"]
    b = C[R["baseline_1_thread"]]
    print(f"### Timings, {n} (d={R['d']}, L={R['L']}), {R['sequences']} prompts x {R['new_tokens']} new tokens, {R['rounds']} interleaved rounds\n")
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
    print("Predicted (model of the pipeline with the measured stage times) against measured, relative to the 1-thread decoder of the same code:\n")
    print("| configuration | threads | positions/cycle (model = measured?) | predicted, 1-thread stage times | predicted, with neighbour slowdown and measured tail time | measured (best) | measured (per-prompt minima) |")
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
    for cn in ("spec:single:index:s16", "spec:chain2:index:gt+s16", "spec:chain3:index:gt+s16", "spec:chain4:index:gt+s16", "spec:mixed4:index:gt+s16", "spec:wide4:index:gt+s16"):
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
    c4 = C.get("spec:chain4:index:gt+s16", {}).get("stats_of_best_round")
    if c4:
        us = c4["main_us_total"] / c4["cycles"]
        print(f"chain4 cycle (best round): {us:.1f} us for {c4['positions_per_cycle']:.2f} positions = own work {c4['main_us_own_work'] / c4['cycles']:.1f} + tails {c4['main_us_tails'] / c4['cycles']:.1f} "
              f"+ waiting for children {c4['main_us_waiting_for_children'] / c4['cycles']:.1f} + commit log {c4['main_us_commit_log'] / c4['cycles']:.1f} + rest; "
              f"cycles by positions committed {c4['cycles_by_positions_committed']}; guess-table hit rate {C['spec:chain4:index:gt+s16'].get('guess_table_hit_rate') or 0:.2f}; "
              f"give-ups {c4['giveups_child_not_started']} (child had not started) + {c4['giveups_timeout']} (timeout).")
    print()
