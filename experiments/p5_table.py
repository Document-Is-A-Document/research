"""Task p5: collect the result files into one table (no new measurement).

  python experiments/p5_table.py [TIMING_TAG ...]
In : results/p5_clean_*.json            ours, re-scored on the clean / strict evaluation stories (p5_rescore_clean.py)
     results/p5_dense_clean_<M>.json    published models on the same stories (p5_dense_clean_eval.py)
     results/p5_ts_*.json               training records (budget, dev loss, wall-clock)
     results/p5_cpu_inference_<TAG>_*.json, results/p5_dense_engine_*_<TAG>_*.json, results/p5_dense_fast_engine_*_<TAG>_*.json
                                        decoding-speed sessions (experiments/p5_run_timing.sh)
Out: results/p5_summary.json and a markdown table on stdout
Quality: bits per byte, story tokens 2.. charged, divided by the bytes of the same stories. CLEAN = the 1,289
evaluation stories that are not verbatim in the train file (headline); STRICT = the 1,133 of them that do not even share
their first 120 characters with a train story; ALL = the 1,891 stories of the original set (contaminated: 602 of them are
in the train file and therefore in the n-gram index). Speeds: one thread, greedy, 100 new tokens after a 16-token prompt,
50 prompts from clean stories, best of 3 per round; the range over all rounds of the given sessions is shown.
Cloud CPU child container, not target hardware.
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_ = os.path.join(ROOT, "results")
tags = sys.argv[1:]
ld = lambda p: json.load(open(p)) if os.path.exists(p) else None
rng = lambda v: None if not v else (round(min(v)), round(max(v)))

speed = {}       # name -> config -> list of (tok/s, bytes/s, tail rate) over rounds
dense = {}       # 1M / 3M -> list of (tok/s, bytes/s): the 06f engine (w7's script, and its functions copied into p5_dense_fast_engine)
dense_fast = {}  # the same models in the tiny_infer_fast kernels with the int8-screened output layer
for tag in tags:
    for f in sorted(glob.glob(os.path.join(R_, f"p5_cpu_inference_{tag}_*.json"))):
        for name, M in ld(f)["models"].items():
            for c, r in M["runs"]["50"].items():
                speed.setdefault(name, {}).setdefault(c, []).append((r["new_tokens_per_s"], r["generated_bytes_per_s"],
                                                                     r["tail_evaluations_per_new_token"]))
    for m in ("1M", "3M", "8M"):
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
    e = ld(os.path.join(R_, f"p5_dense_clean_{m}.json"))
    if not e:
        continue
    g = e["groups"]
    r = {"model": f"TinyStories-{m} (published; GPT-Neo d={e['d']}, {e['layers']} layers, 50,257 tokens)", "name": m, "kind": "dense",
         "clean": g["clean"]["bits_per_byte"], "strict": g["strict"]["bits_per_byte"], "all_contaminated": g["all"]["bits_per_byte"],
         "dup_stories": g["dup"]["bits_per_byte"], "top1_clean": g["clean"]["top1_tokens_2_onward"],
         "madds_per_token": e["madds_per_token_total"], "madds_per_byte": g["clean"]["madds_per_byte"]}
    if m in dense:
        r["ref_tok_s"] = rng([v[0] for v in dense[m]]); r["ref_bytes_s"] = rng([v[1] for v in dense[m]])
    if m in dense_fast:
        r["fast_tok_s"] = rng([v[0] for v in dense_fast[m]]); r["fast_bytes_s"] = rng([v[1] for v in dense_fast[m]])
    rows.append(r)
for f in sorted(glob.glob(os.path.join(R_, "p5_clean_*.json"))):
    c = ld(f)
    name = c["name"]
    if name.startswith("pilot"):                 # step-1000 pilot checkpoints (re-scored only to confirm a dev-based choice)
        continue
    suffix = c["checkpoint"][len(f"p5_{name}"):-3]
    q = ld(os.path.join(R_, f"p5_ts_{name}.json"))
    A, g = c["args"], c["groups"]
    K = int(A["K"])
    tokens = A["tokens"] if not suffix else float(suffix.replace("_at", "").replace("M", "")) * 1e6
    r = {"name": name + suffix, "kind": "ours" if not suffix else "ours_along_the_way", "K": K, "D": int(A["D"]) if K else None,
         "Lt": int(A["Lt"]) if K else None, "d": int(A["d"]), "L": int(A["L"]), "T": int(A["T"]), "train_tokens": tokens,
         "schedule_tokens": A["tokens"], "n_grad": A["n_grad"],
         "model": (f"trunk D={int(A['D'])}x{int(A['Lt'])} every K={K} + local d={int(A['d'])} L={int(A['L'])}" if K
                   else f"two-level alone, d={int(A['d'])} L={int(A['L'])}, T={int(A['T'])}")
                  + (f", {tokens / 1e6:.0f}M tokens" if not suffix else f", after {tokens / 1e6:.0f}M of {A['tokens'] / 1e6:.0f}M tokens"),
         "clean": g["clean"]["bits_per_byte"], "strict": g["strict"]["bits_per_byte"], "all_contaminated": g["all"]["bits_per_byte"],
         "dup_stories": g["dup"]["bits_per_byte"], "top1_clean": g["clean"]["top1_exact_greedy_tokens_2_onward"],
         "top1_strict": g["strict"]["top1_exact_greedy_tokens_2_onward"],
         "tail_rate_clean": g["clean"]["frac_positions_greedy_needs_tail"], "in_shortlist_clean": g["clean"]["true_token_in_shortlist"],
         "madds_per_token": g["clean"]["madds_per_token_exact_greedy"], "madds_per_byte": g["clean"]["madds_per_byte_exact_greedy"],
         "dev": c.get("dev", {}).get("bits_per_token_all"), "dev_clean": c.get("dev", {}).get("bits_per_token_stories_nowhere_earlier_in_train"),
         "params_local_core": q["local_core_params"], "params_trunk": q["trunk_params_incl_projections"],
         "params_total": q["total_trainable_params"], "train_seconds": q.get("train_seconds") if not suffix else None}
    for cfg, key in (("ref_exact", "ref"), ("fast_exact", "fast"), ("fast_head_only", "fast_head_only"), ("fast_trunk_off", "fast_trunk_off")):
        v = speed.get(name, {}).get(cfg) if not suffix else None
        if v:
            r[f"{key}_tok_s"] = rng([x[0] for x in v]); r[f"{key}_bytes_s"] = rng([x[1] for x in v])
            if cfg == "ref_exact":
                r["tail_rate_free_running"] = sum(x[2] for x in v) / len(v)
    rows.append(r)
order = {"dense": 0, "ours": 1, "ours_along_the_way": 2}
rows.sort(key=lambda r: (order[r["kind"]], r.get("schedule_tokens", 0), r.get("K") or 0, r.get("L", 0), r.get("train_tokens", 0)))
json.dump({"timing_tags": tags, "rows": rows}, open(os.path.join(R_, "p5_summary.json"), "w"), indent=1)

f3 = lambda v: "-" if v is None else f"{v:.4f}"
pc = lambda v: "-" if v is None else f"{100 * v:.1f}%"
kk = lambda v: "-" if v is None else f"{v / 1e3:,.0f}k"
rg = lambda v: "-" if not v else (f"{v[0]:,}" if v[0] == v[1] else f"{v[0]:,}-{v[1]:,}")
print("| Model | bits/byte CLEAN | strict | all (contaminated) | top-1 clean | madds/token | madds/byte | bytes/s reference engine | bytes/s fast engine |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["kind"] == "ours_along_the_way":
        continue
    nm = r["model"] + ("" if r["kind"] == "dense" else f" (`{r['name']}`)")
    print(f"| {nm} | **{f3(r['clean'])}** | {f3(r['strict'])} | {f3(r['all_contaminated'])} | {pc(r['top1_clean'])} | {kk(r['madds_per_token'])} | "
          f"{kk(r['madds_per_byte'])} | {rg(r.get('ref_bytes_s'))} | {rg(r.get('fast_bytes_s'))} |")
aw = [r for r in rows if r["kind"] == "ours_along_the_way"]
if aw:
    print("\nAlong the long runs (same learning-rate schedule for all three, so equal token counts are comparable):\n")
    print("| Tokens seen | " + " | ".join(sorted({r["name"].split("_at")[0] for r in aw})) + " |")
    print("|---|" + "---|" * len({r["name"].split("_at")[0] for r in aw}))
    for t in sorted({r["train_tokens"] for r in aw}):
        cells = []
        for n in sorted({r["name"].split("_at")[0] for r in aw}):
            v = [r for r in aw if r["name"].split("_at")[0] == n and r["train_tokens"] == t]
            cells.append(f"{v[0]['clean']:.4f} / {v[0]['strict']:.4f}" if v else "-")
        print(f"| {t / 1e6:.0f}M | " + " | ".join(cells) + " |")
