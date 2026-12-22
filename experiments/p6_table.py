"""p6: collect results/p6_*.json into one table (markdown on stdout) and results/p6_summary.json.
  python experiments/p6_table.py
Evaluation groups (contamination notice of 2026-12-22): "clean" = the 1,289 evaluation stories that are not in the raw
train file (headline), "strict" = the 1,133 of them that share no 120-character opening with a train story, "all" =
all 1,891 stories (602 are verbatim in the train file: CONTAMINATED, for the record only).
bits/byte = bits of story tokens 2.. / UTF-8 bytes of the same stories; bits/token and top-1 on story tokens 2..
Rows: published models (scored here by p6_teacher.py + p6_refs.py, 06b's protocol), count baselines in the same tokens if
present, and every p6 student run."""
import glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
rows = []
if os.path.exists(os.path.join(RES, "p6_refs.json")):
    for m, g in json.load(open(os.path.join(RES, "p6_refs.json")))["models"].items():
        rows.append({"model": f"published TinyStories-{m}", "kind": "published", "clean": g["clean"]["bits_per_byte"], "strict": g["strict"]["bits_per_byte"],
                     "all_contaminated": g["all_stories_contaminated"]["bits_per_byte"], "in_train_file": g["in_train_file"]["bits_per_byte"],
                     "bits_per_token_clean": g["clean"]["bits_per_token"], "top1_clean": g["clean"]["top1_over_compact_vocabulary"],
                     "bits_per_token_strict": g["strict"]["bits_per_token"], "top1_strict": g["strict"]["top1_over_compact_vocabulary"]})
skip = ("p6_summary", "p6_index_", "p6_kn", "p6_teacher_", "p6_cpu_inference_", "p6_dense_engine", "p6_test", "p6_refs", "p6_dedup")
for f in sorted(glob.glob(os.path.join(RES, "p6_*.json"))):
    if os.path.basename(f).startswith(skip):
        continue
    d = json.load(open(f))
    if "eval" not in d or "subsets" not in d["eval"]:
        continue
    A, E = d["args"], d["eval"]
    S = E["subsets"]
    c, st, al = S["clean"], S["strict"], S["all_stories_contaminated"]
    r = {"model": d["name"], "kind": "student", "w": A["w"], "kd": A.get("kd", "full") if A["w"] > 0 else "-", "seed": A["seed"],
         "dedup": int(A.get("dedup", 0)), "tokens_trained": d["curve"][-1]["tokens"] if d["curve"] else None,
         "pool": d["gradient_train_tokens_available"], "clean": c["bits_per_byte"], "strict": st["bits_per_byte"],
         "all_contaminated": al["bits_per_byte"], "in_train_file": S["in_train_file"]["bits_per_byte"],
         "bits_per_token_clean": c["bits_per_token"], "top1_clean": c["top1_exact_greedy"],
         "bits_per_token_strict": st["bits_per_token"], "top1_strict": st["top1_exact_greedy"],
         "everything_charged_clean": c["bits_per_byte_everything_charged"], "bits_end_of_story_clean": c["mean_bits_end_of_story"],
         "bits_first_token_clean": c["mean_bits_first_token"],
         "agree_teacher_clean": c.get("student_greedy_equals_teacher_greedy"), "agree_teacher_strict": st.get("student_greedy_equals_teacher_greedy"),
         "kl_clean": c.get("kl_teacher_student_bits"), "kl_strict": st.get("kl_teacher_student_bits"),
         "in_list_clean": c["true_token_in_shortlist"], "needs_tail_clean": c["greedy_needs_tail"], "p_escape_clean": c["mean_p_escape"],
         "train_seconds": d.get("train_seconds"), "train_cpu_seconds": d.get("train_cpu_seconds"), "threads": d["threads"],
         "restarts": d.get("restarts", 0), "prior_scale_a": d.get("prior_scale_a"),
         "madds_per_token_exact_greedy_clean": d["madds_per_token_core"] + d["madds_per_token_head"] + c["greedy_needs_tail"] * d["madds_per_token_full_softmax"],
         "train_ce_bits_end": d["curve"][-1]["train_ce_bits"] if d["curve"] else None, "step0": d.get("step0")}
    r["madds_per_byte_exact_greedy_clean"] = r["madds_per_token_exact_greedy_clean"] / c["bytes_per_content_token"]
    for suf in ("", "_run1"):
        cf = os.path.join(RES, f"p6_cpu_inference_{d['name']}{suf}.json")
        if os.path.exists(cf):
            t = json.load(open(cf))["runs"]["50"]
            r["tok_per_s" + suf] = t["exact_greedy_tail_on_demand"]["new_tokens_per_s"]; r["bytes_per_s" + suf] = t["exact_greedy_tail_on_demand"]["generated_bytes_per_s"]
            r["bytes_per_s_head_only" + suf] = t["head_only_never_tail"]["generated_bytes_per_s"]
    rows.append(r)
json.dump({"rows": rows}, open(os.path.join(RES, "p6_summary.json"), "w"), indent=1)
f3 = lambda v, n=3: "-" if v is None else f"{v:.{n}f}"
pc = lambda v: "-" if v is None else f"{100 * v:.1f}%"
print("| Model | data | w | train tokens | bits/byte clean | strict | all (contaminated) | bits/token clean | top-1 clean | = teacher greedy | KL(T‖S) bits | train CPU-s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    w = "-" if r["kind"] == "published" else (f"{r['w']:g}" + ("" if r["kd"] in ("-", "full") else " " + r["kd"]) + ("" if not r.get("seed") else f" seed {r['seed']}"))
    data = "-" if r["kind"] == "published" else ("dedup" if r["dedup"] else "raw")
    print(f"| {r['model']} | {data} | {w} | {'-' if not r.get('tokens_trained') else f'{r['tokens_trained'] / 1e6:.0f}M'} | **{f3(r['clean'])}** | {f3(r['strict'])} | "
          f"{f3(r['all_contaminated'])} | {f3(r['bits_per_token_clean'])} | {pc(r['top1_clean'])} | {pc(r.get('agree_teacher_clean'))} | {f3(r.get('kl_clean'))} | "
          f"{'-' if r.get('train_cpu_seconds') is None else f'{r['train_cpu_seconds']:.0f}'} |")
