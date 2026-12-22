"""EXP-q2g (worker q2): collect the EXP-q2 result files into one table (markdown on stdout, JSON in results/).

  python experiments/q2g_table.py [DECODE_OUT ...]     e.g.  q2g_table.py main main_repeat
Reads results/expq2_tok_*.json, expq2_kn_*.json, expq2_run_*.json, expq2_decode_<OUT>.json. Writes
results/expq2_summary.json. Nothing is computed here except ratios of the stored numbers.
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
ld = lambda p: json.load(open(p, encoding="utf-8"))
toks = {os.path.basename(p)[len("expq2_tok_"):-5]: ld(p) for p in glob.glob(os.path.join(R, "expq2_tok_*.json"))}
kns = {os.path.basename(p)[len("expq2_kn_"):-5]: ld(p) for p in glob.glob(os.path.join(R, "expq2_kn_*.json"))}
runs = {os.path.basename(p)[len("expq2_run_"):-5]: ld(p) for p in glob.glob(os.path.join(R, "expq2_run_*.json"))}
decs = {o: ld(os.path.join(R, f"expq2_decode_{o}.json")) for o in sys.argv[1:]}
order = sorted((n for n in toks if "eval" in toks[n]), key=lambda n: (toks[n]["kind"] != "ref", toks[n]["kind"], toks[n]["vocab"]))
# evaluation stories that are verbatim copies of an index-text story (results/expq2_eval_duplicates.json) and the
# per-story bits of each run (q2i_per_story.py): bits/byte on the copies and on the other stories
dupf = os.path.join(R, "expq2_eval_duplicates.json")
DUP = ld(dupf)["copy_of_index_text_story"] if os.path.exists(dupf) else None


def split(run):
    pth = os.path.join(R, f"expq2_perstory_{run}.json")
    if DUP is None or not os.path.exists(pth):
        return None, None
    P = ld(pth)
    num = [0.0, 0.0]; den = [0.0, 0.0]
    for b, nb, dflag in zip(P["story_bits"], P["story_bytes"], DUP):
        num[int(dflag)] += b; den[int(dflag)] += nb
    return num[0] / den[0], num[1] / den[1]
S = {"tokenizers": {}, "runs": {}}
f = lambda v, n=3: "-" if v is None else f"{v:.{n}f}"

print("### Tokenizers and count-only baselines\n")
print("| tokenizer | kind | vocabulary | bytes/token (eval) | index tokens | KN order 4 bits/byte: all / not copies / copies | KN order 5: all / not copies / copies | KN5 bits/token | order-4 index GB | eval tokens unseen in index text |")
print("|---|---|---|---|---|---|---|---|---|---|")
for n in order:
    t = toks[n]; k = kns.get(n, {})
    kn = k.get("kn", {}); ix = k.get("index", {}).get("4")
    g = lambda o, key: kn[str(o)]["eval"][key] if str(o) in kn else None
    row = {"kind": t["kind"], "vocab": t["vocab"], "bytes_per_token_eval": t["eval"]["bytes_per_content_token"],
           "index_tokens": t["index"]["tokens_incl_separators"] if "index" in t else None,
           "gradient_tokens": t["grad"]["tokens_incl_separators"] if "grad" in t else None,
           "kn4_bits_per_byte_content": g(4, "bits_per_byte_content"), "kn5_bits_per_byte_content": g(5, "bits_per_byte_content"),
           "kn4_bits_per_byte_incl_end_of_story": g(4, "bits_per_byte_incl_end_of_story"), "kn5_bits_per_byte_incl_end_of_story": g(5, "bits_per_byte_incl_end_of_story"),
           "kn5_bits_per_token_content": g(5, "bits_per_token_content"), "kn5_table_bytes": kn["5"]["table_bytes"] if "5" in kn else None,
           "index4_bytes": ix["index_bytes"] if ix else None,
           "index4_entries_by_context_length": ix["successor_entries_by_context_length"] if ix else None,
           "eval_tokens_unseen_in_index_text": t["vocab_stats"]["eval_content_tokens_never_seen_in_index_text"] if "vocab_stats" in t else None}
    for o in (4, 5):                                           # count-only baseline split (q2b3_kn_split.py)
        row[f"kn{o}_bits_per_byte_not_copies"], row[f"kn{o}_bits_per_byte_copies"] = split(f"kn{o}_{n}")
    S["tokenizers"][n] = row
    print(f"| {n} | {t['kind']} | {t['vocab']:,} | {f(row['bytes_per_token_eval'])} | {f(row['index_tokens'] / 1e6 if row['index_tokens'] else None, 1)}{'M' if row['index_tokens'] else ''} | "
          f"{f(row['kn4_bits_per_byte_content'])} / {f(row['kn4_bits_per_byte_not_copies'])} / {f(row['kn4_bits_per_byte_copies'])} | "
          f"{f(row['kn5_bits_per_byte_content'])} / {f(row['kn5_bits_per_byte_not_copies'])} / {f(row['kn5_bits_per_byte_copies'])} | {f(row['kn5_bits_per_token_content'], 2)} | "
          f"{f(row['index4_bytes'] / 1e9 if row['index4_bytes'] else None, 2)} | {'-' if row['eval_tokens_unseen_in_index_text'] is None else row['eval_tokens_unseen_in_index_text']} |")

print("\n### Two-level models\n")
hdr = ["run", "tokenizer", "V", "tail", "m", "index order", "T", "gradient tokens", "bytes/token", "bits/byte (all story tokens)", "stories that are NOT copies", "copies", "incl. end marker",
       "bits/token", "top-1 (token)", "top-1 (byte-weighted)", "true token in list", "mean P(ESC)", "P(ESC) > best candidate", "exact token from tail",
       "bits/byte from list / tail positions", "index GB", "madds/token", "madds/byte", "train s"]
print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
for n in sorted(runs, key=lambda n: (order.index(runs[n]["args"]["tok"]) if runs[n]["args"]["tok"] in order else 99, n)):
    r = runs[n]
    if "eval" not in r:
        continue
    a, e = r["args"], r["eval"]
    row = {"tok": a["tok"], "vocab": r["vocab"], "tail": a["tail"], "m": int(a["m"]), "order": int(a["order"]), "T": int(a["T"]), "d": int(a["d"]), "L": int(a["L"]),
           "gradient_tokens": r["steps"] * int(a["bs"]) * int(a["T"]), "seed": int(a["seed"]), "bytes_per_token": e["bytes_per_content_token"],
           "bits_per_byte_content": e["bits_per_byte_content"], "bits_per_byte_incl_end_of_story": e["bits_per_byte_incl_end_of_story"],
           "bits_per_byte_excl_first_token": e["bits_per_byte_excl_first_token"], "mean_bits_end_of_story_token": e["mean_bits_end_of_story_token"],
           "bits_per_token_content": e["bits_per_token_content"], "top1_token": e["top1_acc_exact_greedy_content"],
           "top1_byte_weighted": e["byte_weighted_top1_exact_greedy"], "true_token_in_list": e["true_token_in_shortlist"], "mean_p_escape": e["mean_p_escape"],
           "frac_p_escape_exceeds_best_candidate": e["frac_positions_p_escape_exceeds_best_candidate"],
           "frac_exact_token_from_tail": e["frac_positions_exact_greedy_token_is_tail_token"],
           "bits_per_byte_from_list_positions": e["bits_per_byte_contributed_by_in_list_positions"],
           "bits_per_byte_from_tail_positions": e["bits_per_byte_contributed_by_tail_positions"],
           "bits_per_position_in_list": e["bits_per_position_when_true_token_in_list"], "bits_per_position_in_tail": e["bits_per_position_when_true_token_in_tail"],
           "index_bytes": r["shortlist_index_bytes"], "tail_table_bytes": r["tail_table_bytes"], "madds_per_token": e["madds_per_token_exact_greedy"],
           "madds_per_byte": e["madds_per_byte_exact_greedy"], "train_seconds": r.get("train_seconds"), "threads": r["threads"],
           "gradient_passes": r["gradient_passes_over_the_gradient_text"]}
    row["bits_per_byte_not_copies"], row["bits_per_byte_copies"] = split(n)
    row["layers"] = int(a["L"])
    pf = os.path.join(R, f"expq2_prefix_{n}.json")
    row["matched_bytes_per_greedy_step"] = ld(pf)["exact_greedy"]["matched_bytes_per_step"] if os.path.exists(pf) else None
    row["text_correct_steps"] = ld(pf)["exact_greedy"]["text_correct_steps"] if os.path.exists(pf) else None
    pe_ = ld(pf)["exact_greedy"] if os.path.exists(pf) else {}
    for k in ("matched_bytes_per_step_not_copies", "matched_bytes_per_step_copies", "token_top1_not_copies", "token_top1_copies"):
        row[k] = pe_.get(k)
    S["runs"][n] = row
    print(f"| {n} | {row['tok']} | {row['vocab']:,} | {row['tail']} | {row['m']} | {row['order']} | {row['T']} | {row['gradient_tokens'] / 1e6:.0f}M | {f(row['bytes_per_token'], 2)} | "
          f"{f(row['bits_per_byte_content'], 4)} | **{f(row['bits_per_byte_not_copies'], 4)}** | {f(row['bits_per_byte_copies'], 4)} | {f(row['bits_per_byte_incl_end_of_story'], 4)} | {f(row['bits_per_token_content'])} | {100 * row['top1_token']:.1f}% | "
          f"{100 * row['top1_byte_weighted']:.1f}% | {100 * row['true_token_in_list']:.1f}% | {f(row['mean_p_escape'])} | {100 * row['frac_p_escape_exceeds_best_candidate']:.1f}% | "
          f"{100 * row['frac_exact_token_from_tail']:.2f}% | {f(row['bits_per_byte_from_list_positions'])} / {f(row['bits_per_byte_from_tail_positions'])} | "
          f"{row['index_bytes'] / 1e9:.2f} | {row['madds_per_token'] / 1e3:.0f}k | {row['madds_per_byte'] / 1e3:.1f}k | {f(row['train_seconds'], 0)} |")

for o, D in decs.items():
    print(f"\n### Decoding, session `{o}` ({D['machine']}; {D['args']['rounds']} interleaved rounds, best round; {D['args']['nseq']} prompts)\n")
    hdr = ["run", "V", "bits/byte (eval)", "bytes/token generated", "tok/s exact", "bytes/s exact", "bytes/s exact (median round)", "bytes/s head-only", "tok/s exact, fast core", "bytes/s exact, fast core",
           "tail consulted per token", "tail tokens emitted", "engine = PyTorch exact greedy", "madds per generated byte", "distinct word 4-grams"]
    print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
    S.setdefault("decode", {})[o] = {}
    for n, r in D["runs"].items():
        c = r["configs"]; ex = c["exact"]; ho = c.get("head_only"); fa = c.get("exact_fast")
        row = {"vocab": r["vocab"], "generated_bytes_per_token": ex["generated_bytes_per_token"], "tok_per_s_exact": ex["new_tokens_per_s"],
               "bytes_per_s_exact": ex["generated_bytes_per_s"], "bytes_per_s_exact_median_round": ex["generated_bytes_per_s_median_round"],
               "bytes_per_s_head_only": ho["generated_bytes_per_s"] if ho else None,
               "tok_per_s_exact_fast_core": fa["new_tokens_per_s"] if fa else None, "bytes_per_s_exact_fast_core": fa["generated_bytes_per_s"] if fa else None,
               "tail_consultations_per_token": ex["tail_consultations_per_new_token"], "tail_tokens_emitted_per_token": ex["tail_tokens_emitted_per_new_token"],
               "engine_equals_pytorch": r.get("engine_tokens_equal_pytorch_exact_greedy"), "madds_per_generated_byte": r["madds_per_generated_byte_exact"],
               "madds_per_new_token": r["madds_per_new_token_exact"], "classes_opened_per_token": ex.get("classes_opened_per_new_token"),
               "madds_per_byte_at_eval_bytes_per_token": r["madds_per_byte_at_eval_bytes_per_token"],
               "distinct_word_4gram_share": r.get("greedy_text_distinct_word_4gram_share_mean"),
               "eval_bits_per_byte_content": r["eval_bits_per_byte_content"], "new_tokens": r["new_tokens"]}
        S["decode"][o][n] = row
        g = lambda v, nd=0: "-" if v is None else f"{v:,.{nd}f}"
        print(f"| {n} | {r['vocab']:,} | {f(row['eval_bits_per_byte_content'], 4)} | {f(row['generated_bytes_per_token'], 2)} | {g(row['tok_per_s_exact'])} | {g(row['bytes_per_s_exact'])} | {g(row['bytes_per_s_exact_median_round'])} | "
              f"{g(row['bytes_per_s_head_only'])} | {g(row['tok_per_s_exact_fast_core'])} | {g(row['bytes_per_s_exact_fast_core'])} | {f(row['tail_consultations_per_token'])} | "
              f"{f(row['tail_tokens_emitted_per_token'], 4)} | {f(row['engine_equals_pytorch'], 4)} | {row['madds_per_generated_byte'] / 1e3:.1f}k | {f(row['distinct_word_4gram_share'], 2)} |")
# ---- the table asked for in the task, one line per run, numbers from the sections above ------------------------------
dsess = [o for o in decs]
print("\n### Main table\n")
hdr = ["run", "vocabulary", "bytes/token", "count-only KN4 / KN5 (all stories)", "count-only KN4, not copies", "two-level bits/byte: all", "not copies", "copies",
       "top-1 per token (not copies)", "bytes matched per greedy step (not copies)", "true token in list", "escape test fires", "index GB", "madds/byte"] + [f"bytes/s exact ({o})" for o in dsess]
print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
for n, row in S["runs"].items():
    t = S["tokenizers"].get(row["tok"], {})
    bs = [S["decode"][o][n]["bytes_per_s_exact"] if n in S.get("decode", {}).get(o, {}) else None for o in dsess]
    mb = [S["decode"][o][n]["madds_per_byte_at_eval_bytes_per_token"] for o in dsess if n in S.get("decode", {}).get(o, {})]
    if mb and row["tail"] != "count":                          # class / neural tail: tail costs as counted by the engine, free-running
        row["madds_per_byte_with_tail_costs_free_running"] = mb[0]
    print(f"| {n} | {row['vocab']:,} | {f(row['bytes_per_token'], 2)} | {f(t.get('kn4_bits_per_byte_content'))} / {f(t.get('kn5_bits_per_byte_content'))} | {f(t.get('kn4_bits_per_byte_not_copies'))} | "
          f"{f(row['bits_per_byte_content'])} | **{f(row['bits_per_byte_not_copies'])}** | {f(row['bits_per_byte_copies'])} | "
          f"{f(100 * row['token_top1_not_copies'] if row['token_top1_not_copies'] is not None else None, 1)}% | {f(row['matched_bytes_per_step_not_copies'], 2)} | "
          f"{100 * row['true_token_in_list']:.1f}% | {100 * row['frac_p_escape_exceeds_best_candidate']:.1f}% | {row['index_bytes'] / 1e9:.2f} | "
          f"{row.get('madds_per_byte_with_tail_costs_free_running', row['madds_per_byte']) / 1e3:.1f}k | "
          + " | ".join("-" if b is None else f"{b:,.0f}" for b in bs) + " |")
# ---- the same runs ordered by arithmetic per byte: who is ahead at equal cost on the stories that are not copies -----
print("\n### Runs ordered by multiply-adds per byte\n")
hdr = ["run", "vocabulary", "tail", "core", "m", "index", "madds/byte", "bits/byte NOT copies", "all stories", "copies"] + [f"bytes/s exact ({o})" for o in dsess]
print("| " + " | ".join(hdr) + " |"); print("|" + "---|" * len(hdr))
key = lambda kv: kv[1].get("madds_per_byte_with_tail_costs_free_running", kv[1]["madds_per_byte"])
for n, row in sorted(S["runs"].items(), key=key):
    if row["bits_per_byte_not_copies"] is None:
        continue
    bs = [S["decode"][o][n]["bytes_per_s_exact"] if n in S.get("decode", {}).get(o, {}) else None for o in dsess]
    print(f"| {n} | {row['vocab']:,} | {row['tail']} | d={row['d']}, {row['layers']} layer{'s' if row['layers'] > 1 else ''} | {row['m']} | order {row['order']}, {row['index_bytes'] / 1e9:.2f} GB | "
          f"{key((n, row)) / 1e3:.1f}k | **{f(row['bits_per_byte_not_copies'])}** | {f(row['bits_per_byte_content'])} | {f(row['bits_per_byte_copies'])} | "
          + " | ".join("-" if b is None else f"{b:,.0f}" for b in bs) + " |")
json.dump(S, open(os.path.join(R, "expq2_summary.json"), "w"), indent=1)
