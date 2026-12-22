"""EXP-06g: collect the EXP-06 result files into one comparison table (worker w7). No new measurement here.

  python experiments/06g_tinystories_table.py
In : results/exp06_*.json      Out: results/exp06_summary.json and a markdown table on stdout
Quality column: bits per byte on the fixed TinyStories evaluation set (1,891 stories, 1,500,706 bytes), story tokens
2.. charged, the first token of each story and the end-of-story marker not charged, divided by ALL story bytes
(the convention of 06b; the same for every row). Speeds: one thread, greedy, KV cache, 100 new tokens after a
16-token prompt, 50 prompts, best of 3, cloud CPU child container, not target hardware.
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_ = os.path.join(ROOT, "results")


def ld(name):
    p = os.path.join(R_, name)
    return json.load(open(p)) if os.path.exists(p) else None


rows = []
for o in (4, 5):
    k = ld(f"exp06_kn{o}_200000000.json")
    if k:
        e = k["eval"]
        rows.append({"model": f"Kneser-Ney order {o}, counts only (200M tokens)", "kind": "count", "params_core": 0, "params_total": 0,
                     "index_bytes": k["table_bytes"], "bits_per_byte": e["bits_per_byte_excl_first_token"],
                     "bits_per_byte_everything_charged": e["bits_per_byte_incl_end_of_story"],
                     "bits_per_token": e["bits_per_token_excl_first_token"], "bytes_per_token": e["utf8_bytes"] / e["content_tokens"]})
for m in ("1M", "3M", "8M", "28M", "33M"):
    e, t, g = ld(f"exp06_dense_{m}_eval.json"), ld(f"exp06_dense_{m}_time.json"), ld(f"exp06_dense_engine_{m}.json")
    if not e:
        continue
    r = {"model": f"TinyStories-{m} (published, GPT-Neo d={e['d']} L={e['layers']})", "kind": "dense", "params_core": e["params_core_excl_embeddings"],
         "params_total": e["params_total_unique"], "index_bytes": 0, "bits_per_byte": e["bits_per_byte_excl_first_token"],
         "bits_per_byte_everything_charged_first300_raw_layout": e["convention_check_first300"]["raw_layout_bits_per_byte_everything_charged"],
         "bits_per_byte_first300": e["convention_check_first300"]["bits_per_byte_excl_first_token_these_stories"],
         "bits_per_token": e["bits_per_token_scored"], "top1": e["top1_acc_scored"], "bytes_per_token": e["bytes_per_content_token"],
         "madds_per_token": e["madds_per_token_total"], "madds_per_token_core": e["madds_per_token_core"],
         "madds_per_token_output": e["madds_per_token_output_layer"]}
    if t:
        l = t["loops"]["manual_kv_loop"]
        r.update(pytorch_tok_s=l["new_tokens_per_s"], pytorch_bytes_s=l["generated_bytes_per_s"],
                 pytorch_hf_generate_tok_s=t["loops"]["hf_generate"]["new_tokens_per_s"])
    if g:
        r.update(engine_tok_s=g["new_tokens_per_s"], engine_bytes_s=g["generated_bytes_per_s"],
                 engine_madds_per_s=g["madds_per_s_achieved"], engine_check_logit_max_abs_diff=g["check_logits_max_abs_diff"],
                 engine_check_greedy_identical_of_20=g["check_greedy_sequences_identical_to_pytorch_of_20"])
    rows.append(r)
for name in sorted(f[len("exp06_ts_"):-5] for f in os.listdir(R_) if f.startswith("exp06_ts_") and f.endswith(".json")):
    q, t = ld(f"exp06_ts_{name}.json"), ld(f"exp06_cpu_inference_{name}.json")
    if not q or "eval" not in q:
        continue
    a, e = q["args"], q["eval"]
    full = bool(int(a["full"]))
    d, L, V = int(a["d"]), int(a["L"]), q["vocab"]
    r = {"model": (f"ours: full softmax, same core d={d} L={L}" if full else f"ours: two-level m={int(a['m'])}, d={d} L={L}") + f", {a['tokens'] / 1e6:.0f}M train tokens",
         "name": name, "kind": "ours_full" if full else "ours_two_level", "params_core": q["core_params"], "params_total": q["total_trainable_params"],
         "index_bytes": q["shortlist_index_bytes"], "bits_per_byte": e["bits_per_byte_excl_first_token"],
         "bits_per_byte_everything_charged": e["bits_per_byte_incl_end_of_story"], "bits_per_token": e["bits_per_token_excl_first_token"],
         "top1": e["top1_acc_exact_greedy_content"], "bytes_per_token": e["bytes_per_content_token"],
         "madds_per_token_core": q["madds_per_token_core"], "context_tokens": int(a["T"]), "train_seconds": q.get("train_seconds")}
    if full:
        r["madds_per_token"] = q["madds_per_token_core"] + V * d
        r["madds_per_token_output"] = V * d
    else:
        r.update(true_token_in_shortlist=e["true_token_in_shortlist"], tail_rate_teacher_forced=e["frac_positions_greedy_needs_tail"],
                 mean_p_escape=e["mean_p_escape"], top1_head_only=e["top1_acc_head_only_greedy_content"],
                 madds_per_token_output=e["expected_output_madds_exact_greedy"],
                 madds_per_token=q["madds_per_token_core"] + e["expected_output_madds_exact_greedy"],
                 madds_per_token_head_only=q["madds_per_token_core"] + q["madds_per_token_head"])
    if t:
        c = t["runs"]["50"]
        k = "full_softmax_greedy" if full else "exact_greedy_tail_on_demand"
        r.update(engine_tok_s=c[k]["new_tokens_per_s"], engine_bytes_s=c[k]["generated_bytes_per_s"],
                 engine_tok_s_200_prompts=t["runs"]["200"][k]["new_tokens_per_s"])
        if not full:
            r.update(tail_rate_free_running=c[k]["tail_evaluations_per_new_token"],
                     engine_head_only_tok_s=c["head_only_never_tail"]["new_tokens_per_s"],
                     engine_head_only_bytes_s=c["head_only_never_tail"]["generated_bytes_per_s"],
                     engine_always_tail_tok_s=c["always_tail"]["new_tokens_per_s"],
                     head_only_sequences_identical_to_exact=t["head_only_sequences_identical_to_exact"],
                     madds_per_token_free_running=q["madds_per_token_core"] + q["madds_per_token_head"]
                     + c[k]["tail_evaluations_per_new_token"] * V * d)
    rows.append(r)
for r in rows:
    if "madds_per_token" in r:
        r["madds_per_byte"] = r["madds_per_token"] / r["bytes_per_token"]
        if "madds_per_token_head_only" in r:
            r["madds_per_byte_head_only"] = r["madds_per_token_head_only"] / r["bytes_per_token"]

S = {"rows": rows, "comparisons": []}
dense = [r for r in rows if r["kind"] == "dense"]
for o in (r for r in rows if r["kind"] == "ours_two_level"):
    better = [r for r in dense if r["bits_per_byte"] <= o["bits_per_byte"]]
    worse = [r for r in dense if r["bits_per_byte"] > o["bits_per_byte"]]
    c = {"ours": o["model"], "ours_bits_per_byte": o["bits_per_byte"],
         "weakest_dense_model_that_is_at_least_as_good": min(better, key=lambda r: r["params_total"])["model"] if better else None,
         "strongest_dense_model_that_is_worse": min(worse, key=lambda r: r["bits_per_byte"])["model"] if worse else None, "ratios": {}}
    for tag, rr in (("vs_dense_worse", min(worse, key=lambda r: r["bits_per_byte"]) if worse else None),
                    ("vs_dense_better", min(better, key=lambda r: r["params_total"]) if better else None)):
        if rr is None:
            continue
        x = {"dense": rr["model"], "dense_bits_per_byte": rr["bits_per_byte"],
             "madds_per_byte_ratio_dense_over_ours_exact": rr["madds_per_byte"] / o["madds_per_byte"],
             "madds_per_byte_ratio_dense_over_ours_head_only": rr["madds_per_byte"] / o["madds_per_byte_head_only"]}
        if "engine_bytes_s" in o:
            if "engine_bytes_s" in rr:
                x["bytes_per_s_ratio_ours_exact_over_dense_same_engine"] = o["engine_bytes_s"] / rr["engine_bytes_s"]
                x["bytes_per_s_ratio_ours_head_only_over_dense_same_engine"] = o["engine_head_only_bytes_s"] / rr["engine_bytes_s"]
            if "pytorch_bytes_s" in rr:
                x["bytes_per_s_ratio_ours_exact_over_dense_pytorch"] = o["engine_bytes_s"] / rr["pytorch_bytes_s"]
                x["bytes_per_s_ratio_ours_head_only_over_dense_pytorch"] = o["engine_head_only_bytes_s"] / rr["pytorch_bytes_s"]
        if "engine_tok_s" in rr and "pytorch_tok_s" in rr:
            x["dense_pytorch_overhead_factor_engine_over_pytorch"] = rr["engine_tok_s"] / rr["pytorch_tok_s"]
        c["ratios"][tag] = x
    S["comparisons"].append(c)
json.dump(S, open(os.path.join(R_, "exp06_summary.json"), "w"), indent=1)

f = lambda v, n=0: "—" if v is None else (f"{v:,.{n}f}")
print("| Model | core / total params | index | bits/byte | top-1 | bytes/token | tok/s engine | bytes/s engine | tok/s PyTorch | bytes/s PyTorch | madds/token | madds/byte |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join([
        r["model"], f"{r['params_core'] / 1e6:.2f}M / {r['params_total'] / 1e6:.2f}M", f"{r['index_bytes'] / 1e9:.2f} GB" if r["index_bytes"] else "0",
        f"{r['bits_per_byte']:.3f}", f"{100 * r['top1']:.1f}%" if "top1" in r else "—", f"{r['bytes_per_token']:.2f}",
        f(r.get("engine_tok_s")) + (f" ({f(r['engine_head_only_tok_s'])} head-only)" if "engine_head_only_tok_s" in r else ""),
        f(r.get("engine_bytes_s")) + (f" ({f(r['engine_head_only_bytes_s'])})" if "engine_head_only_bytes_s" in r else ""),
        f(r.get("pytorch_tok_s")), f(r.get("pytorch_bytes_s")),
        (f"{r['madds_per_token'] / 1e6:.2f}M" + (f" ({r['madds_per_token_head_only'] / 1e6:.2f}M)" if "madds_per_token_head_only" in r else "")) if "madds_per_token" in r else "~10 lookups",
        (f"{r['madds_per_byte'] / 1e3:,.0f}k" + (f" ({r['madds_per_byte_head_only'] / 1e3:,.0f}k)" if "madds_per_byte_head_only" in r else "")) if "madds_per_byte" in r else "—"]) + " |")
print()
print(json.dumps(S["comparisons"], indent=1))
