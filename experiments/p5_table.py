"""Task p5: collect the result files into one table (no new measurement).

  python experiments/p5_table.py [TIMING_TAG ...]
In : results/p5_ts_*.json (quality), results/p5_cpu_inference_<TAG>_{a,b}.json and results/p5_dense_engine_*_<TAG>_*.json
     (decoding speed sessions of experiments/p5_run_timing.sh), results/exp06_dense_*_eval.json (published models, w7)
Out: results/p5_summary.json and a markdown table on stdout
Quality: bits per byte on the fixed TinyStories evaluation set, story tokens 2.. charged, divided by all story bytes
(the convention of the reference table). Speeds: one thread, greedy, 100 new tokens after a 16-token prompt, 50
prompts, best of 3 per session; the range over the sessions is shown. Cloud CPU child container, not target hardware.
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_ = os.path.join(ROOT, "results")
tags = sys.argv[1:]
ld = lambda p: json.load(open(p)) if os.path.exists(p) else None
rng = lambda v: None if not v else (round(min(v)), round(max(v)))

speed = {}       # name -> config -> list of (tok/s, bytes/s, tail rate) over sessions
dense = {}       # 1M / 3M -> list of (tok/s, bytes/s), the 06f engine (w7's script and its functions copied into p5_dense_fast_engine)
dense_fast = {}  # the same models in the tiny_infer_fast kernels with the int8-screened output layer
for tag in tags:
    for f in sorted(glob.glob(os.path.join(R_, f"p5_cpu_inference_{tag}_*.json"))):
        for name, M in ld(f)["models"].items():
            for c, r in M["runs"]["50"].items():
                speed.setdefault(name, {}).setdefault(c, []).append((r["new_tokens_per_s"], r["generated_bytes_per_s"],
                                                                     r["tail_evaluations_per_new_token"]))
    for m in ("1M", "3M"):
        for f in sorted(glob.glob(os.path.join(R_, f"p5_dense_engine_{m}_{tag}_*.json"))):
            d = ld(f)
            if d and "new_tokens_per_s" in d:
                dense.setdefault(m, []).append((d["new_tokens_per_s"], d["generated_bytes_per_s"]))
        for f in sorted(glob.glob(os.path.join(R_, f"p5_dense_fast_engine_{m}_{tag}_*.json"))):
            d = ld(f)["runs"]
            dense.setdefault(m, []).append((d["reference_engine_06f"]["new_tokens_per_s"], d["reference_engine_06f"]["generated_bytes_per_s"]))
            dense_fast.setdefault(m, []).append((d["fast_kernels_int8_screened_output"]["new_tokens_per_s"],
                                                 d["fast_kernels_int8_screened_output"]["generated_bytes_per_s"]))

rows = []
for m in ("1M", "3M", "8M"):
    e = ld(os.path.join(R_, f"exp06_dense_{m}_eval.json"))
    g = ld(os.path.join(R_, f"exp06_dense_engine_{m}.json"))
    if not e:
        continue
    r = {"model": f"TinyStories-{m} (published; GPT-Neo d={e['d']}, {e['layers']} layers, 50,257 tokens)", "kind": "dense",
         "bits_per_byte": e["bits_per_byte_excl_first_token"], "top1": e["top1_acc_scored"],
         "madds_per_token": e["madds_per_token_total"], "madds_per_byte": e["madds_per_token_total"] / e["bytes_per_content_token"],
         "w7_engine_bytes_s": g["generated_bytes_per_s"] if g else None}
    if m in dense:
        r["same_session_tok_s"] = rng([v[0] for v in dense[m]]); r["same_session_bytes_s"] = rng([v[1] for v in dense[m]])
    if m in dense_fast:
        r["fast_tok_s"] = rng([v[0] for v in dense_fast[m]]); r["fast_bytes_s"] = rng([v[1] for v in dense_fast[m]])
    rows.append(r)
for f in sorted(glob.glob(os.path.join(R_, "p5_ts_*.json"))):
    q = ld(f)
    if "eval" not in q:
        continue
    A, e, name = q["args"], q["eval"], q["name"]
    K = int(A["K"])
    r = {"name": name, "kind": "ours", "K": K, "D": int(A["D"]) if K else None, "Lt": int(A["Lt"]) if K else None, "d": int(A["d"]),
         "L": int(A["L"]), "T": int(A["T"]), "train_tokens": A["tokens"], "n_grad": A["n_grad"],
         "model": (f"trunk D={int(A['D'])}x{int(A['Lt'])} every K={K} + local d={int(A['d'])} L={int(A['L'])}" if K
                   else f"tiny two-level alone, d={int(A['d'])} L={int(A['L'])}, T={int(A['T'])}") + f", {A['tokens'] / 1e6:.0f}M tokens",
         "bits_per_byte": e["bits_per_byte_excl_first_token"], "bits_per_byte_everything_charged": e["bits_per_byte_incl_end_of_story"],
         "bits_per_token": e["bits_per_token_excl_first_token"], "top1": e["top1_acc_exact_greedy_content"],
         "dev_bits_per_token": q["dev"]["bits_per_token_all"], "tail_rate_teacher_forced": e["frac_positions_greedy_needs_tail"],
         "madds_per_token": e["madds_per_token_exact_greedy"], "madds_per_byte": e["madds_per_byte_exact_greedy"],
         "madds_parts": e["madds"], "params_local_core": q["local_core_params"], "params_trunk": q["trunk_params_incl_projections"],
         "params_total": q["total_trainable_params"], "train_seconds": q.get("train_seconds"), "threads": q.get("threads"),
         "evals_along_the_way": [(v["tokens"], v["eval"]["bits_per_byte_excl_first_token"], v["dev_bits_per_token"])
                                 for v in q.get("evals_along_the_way", [])]}
    for c, key in (("ref_exact", "ref"), ("fast_exact", "fast"), ("fast_head_only", "fast_head_only"), ("fast_trunk_off", "fast_trunk_off")):
        v = speed.get(name, {}).get(c)
        if v:
            r[f"{key}_tok_s"] = rng([x[0] for x in v]); r[f"{key}_bytes_s"] = rng([x[1] for x in v])
            if c == "ref_exact":
                r["tail_rate_free_running"] = sum(x[2] for x in v) / len(v)
    rows.append(r)
json.dump({"timing_tags": tags, "rows": rows}, open(os.path.join(R_, "p5_summary.json"), "w"), indent=1)

f3 = lambda v: "-" if v is None else f"{v:.3f}"
pc = lambda v: "-" if v is None else f"{100 * v:.1f}%"
kk = lambda v: "-" if v is None else f"{v / 1e3:,.0f}k"
rg = lambda v: "-" if not v else (f"{v[0]:,}" if v[0] == v[1] else f"{v[0]:,}-{v[1]:,}")
print("| Model | bits/byte | top-1 | dev bits/token | madds/token | madds/byte | bytes/s reference engine | bytes/s fast engine |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["kind"] == "dense":
        sp = rg(r.get("same_session_bytes_s")) + (f" (w7: {r['w7_engine_bytes_s']:,.0f})" if r.get("w7_engine_bytes_s") else "")
        print(f"| {r['model']} | {f3(r['bits_per_byte'])} | {pc(r['top1'])} | - | {kk(r['madds_per_token'])} | {kk(r['madds_per_byte'])} | {sp} | {rg(r.get('fast_bytes_s'))} |")
    else:
        print(f"| {r['model']} (`{r['name']}`) | {f3(r['bits_per_byte'])} | {pc(r['top1'])} | {f3(r['dev_bits_per_token'])} | {kk(r['madds_per_token'])} | "
              f"{kk(r['madds_per_byte'])} | {rg(r.get('ref_bytes_s'))} | {rg(r.get('fast_bytes_s'))} |")
