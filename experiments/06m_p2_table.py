"""EXP-06m (worker p2): markdown table of all finished 06j runs (results/exp06j_*.json) -> stdout and results/exp06j_summary.json."""
import glob, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results", "exp06j_*.json"))):
    r = json.load(open(f))
    if "eval" not in r or "name" not in r:
        continue
    if "eval_clean" not in r:
        continue
    a, e = r["args"], r["eval_clean"]
    rows.append({"name": r["name"], "m": int(a["m"]), "T": int(a["T"]), "bs": int(a["bs"]), "prior": int(a["prior"]), "c": int(a["c"]), "feats": int(a["feats"]),
                 "recent": int(a["recent"]), "seed": int(a["seed"]), "tokens": a["tokens"], "threads": r["threads"],
                 "bpb_excl_first": e["bits_per_byte_excl_first_token"], "bpb_strict": r["eval_strict"]["bits_per_byte_excl_first_token"],
                 "bpb_all_contaminated": r["eval"]["bits_per_byte_excl_first_token"], "top1_strict": r["eval_strict"]["top1_acc_exact_greedy_content"],
                 "bits_per_token_strict": r["eval_strict"]["bits_per_token_all"], "resumed_at_steps": r.get("resumed_at_steps", []), "bpb_content": e["bits_per_byte_content"],
                 "bpb_incl_eos": e["bits_per_byte_incl_end_of_story"], "bits_per_token_all": e["bits_per_token_all"],
                 "top1": e["top1_acc_exact_greedy_content"], "top1_head_only": e["top1_acc_head_only_greedy_content"],
                 "in_head": e["true_token_in_shortlist"], "p_esc": e["mean_p_escape"], "tail_rate": e["frac_positions_greedy_needs_tail"],
                 "in_cache_slot": e.get("true_token_in_cache_slot"), "train_tok_s": r.get("train_tokens_per_s"), "train_seconds": r.get("train_seconds"),
                 "step0": r.get("step0"), "a": r.get("prior_scale_a"), "off": r.get("prior_offsets_by_context_order_0_to_3"),
                 "off_not_index": r.get("offset_not_index_candidate"), "wc": r.get("cache_feature_weights"), "soff": r.get("cache_source_offsets_1_2_3")})
json.dump(rows, open(os.path.join(ROOT, "results", "exp06j_summary.json"), "w"), indent=1)
print("| run | m | T | prior | cache c / feats / recent | seed | **clean** bits/byte (tokens 2..) | strict bits/byte | all stories (contaminated) | clean bits/byte content | clean bits/byte incl. end | clean bits/token | top-1 | true token in head | mean P(ESC) | tail rate | train tok/s (threads) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for x in rows:
    print(f"| {x['name']} | {x['m']} | {x['T']} | {'KN' if x['prior'] == 2 else 'raw share'} | {x['c']} / {x['feats']} / {x['recent']} | {x['seed']} | **{x['bpb_excl_first']:.4f}** | {x['bpb_strict']:.4f} | {x['bpb_all_contaminated']:.4f} | {x['bpb_content']:.4f} | {x['bpb_incl_eos']:.4f} | {x['bits_per_token_all']:.4f} | {100 * x['top1']:.2f}% | {100 * x['in_head']:.2f}% | {x['p_esc']:.4f} | {100 * x['tail_rate']:.2f}% | {x['train_tok_s'] or 0:.0f} ({x['threads']}) |")
print()
for x in rows:
    print(f"- {x['name']}: a={x['a']:.3f}, off={[round(v, 3) for v in x['off']]}" + (f", off[not index]={x['off_not_index']:.3f}, wc={ {k: round(v, 3) for k, v in x['wc'].items()} }, soff={[round(v, 3) for v in x['soff']]}" if x["wc"] else "") + f"; step0 {x['step0']}")
