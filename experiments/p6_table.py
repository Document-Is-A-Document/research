"""p6: collect results/p6_*.json into one table (markdown on stdout) and results/p6_summary.json.
  python experiments/p6_table.py
Rows: published models (06b results, same evaluation bytes and positions), count baselines in the same tokens if
present, and every p6 student run. bits/token and top-1 are on story tokens 2.. (the 06b positions)."""
import glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ld = lambda f: json.load(open(os.path.join(RES, f)))
rows = []
for m in ("1M", "3M", "8M", "28M", "33M"):
    f = f"exp06_dense_{m}_eval.json"
    if os.path.exists(os.path.join(RES, f)):
        d = ld(f)
        rows.append({"model": f"published TinyStories-{m} (06b)", "bits_per_byte": d["bits_per_byte_excl_first_token"],
                     "bits_per_token": d["bits_per_token_scored"], "top1": d["top1_acc_scored"], "tokens": d["tokens_scored"]})
for f in sorted(glob.glob(os.path.join(RES, "p6_kn*_*.json"))):
    d = json.load(open(f))
    rows.append({"model": f"Kneser-Ney order {d['order']}, counts only, gpt2c tokens ({d['train_tokens'] / 1e6:.0f}M)",
                 "bits_per_byte": d["eval"]["bits_per_byte_excl_first_token"], "bits_per_token": d["eval"]["bits_per_token_excl_first_token"]})
skip = ("p6_summary", "p6_index_", "p6_kn", "p6_teacher_", "p6_cpu_inference_", "p6_dense_engine", "p6_test")
for f in sorted(glob.glob(os.path.join(RES, "p6_*.json"))):
    if os.path.basename(f).startswith(skip):
        continue
    d = json.load(open(f))
    if "eval" not in d:
        continue
    A, E = d["args"], d["eval"]
    te = E.get("teacher", {})
    r = {"model": d["name"], "w": A["w"], "kd": A.get("kd", "full") if A["w"] > 0 else "-", "tokens_trained": d["curve"][-1]["tokens"] if d["curve"] else None,
         "pool": d["gradient_train_tokens_available"], "bits_per_byte": E["bits_per_byte_excl_first_token"],
         "bits_per_token": E["bits_per_token_excl_first_token"], "top1": E["top1_acc_exact_greedy_tokens_2_onward"],
         "bits_per_byte_everything_charged": E["bits_per_byte_incl_end_of_story"], "bits_end_of_story": E["mean_bits_end_of_story_token"],
         "bits_first_token": E["mean_bits_first_token_of_story"], "agree_teacher": te.get("student_greedy_equals_teacher_greedy_tokens_2_onward"),
         "kl_teacher_student_bits": te.get("kl_teacher_student_bits_tokens_2_onward"), "in_list": E["true_token_in_shortlist_tokens_2_onward"],
         "needs_tail": E["frac_positions_greedy_needs_tail"], "p_escape": E["mean_p_escape"],
         "train_seconds": d.get("train_seconds"), "train_cpu_seconds": d.get("train_cpu_seconds"), "threads": d["threads"],
         "madds_per_token_exact_greedy": d["madds_per_token_core"] + E["expected_output_madds_exact_greedy"],
         "train_ce_bits_end": d["curve"][-1]["train_ce_bits"] if d["curve"] else None, "step0": d.get("step0")}
    r["madds_per_byte_exact_greedy"] = r["madds_per_token_exact_greedy"] / E["bytes_per_content_token"]
    c = os.path.join(RES, f"p6_cpu_inference_{d['name']}.json")
    if os.path.exists(c):
        t = json.load(open(c))["runs"]["50"]["exact_greedy_tail_on_demand"]
        r.update(tok_per_s=t["new_tokens_per_s"], bytes_per_s=t["generated_bytes_per_s"])
    rows.append(r)
json.dump({"rows": rows}, open(os.path.join(RES, "p6_summary.json"), "w"), indent=1)
f3 = lambda v, n=3: "-" if v is None else f"{v:.{n}f}"
print("| Model | w | train tokens | bits/byte | bits/token | top-1 | = teacher greedy | KL(T‖S) bits | in list | needs tail | train CPU-s |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['model']} | {r.get('w', '-')} {r.get('kd', '') if r.get('kd', '-') not in ('-', 'full') else ''} | "
          f"{'-' if not r.get('tokens_trained') else f'{r['tokens_trained'] / 1e6:.0f}M'} | {f3(r['bits_per_byte'])} | {f3(r['bits_per_token'])} | "
          f"{'-' if r.get('top1') is None else f'{100 * r['top1']:.1f}%'} | {'-' if r.get('agree_teacher') is None else f'{100 * r['agree_teacher']:.1f}%'} | "
          f"{f3(r.get('kl_teacher_student_bits'))} | {'-' if r.get('in_list') is None else f'{100 * r['in_list']:.1f}%'} | "
          f"{'-' if r.get('needs_tail') is None else f'{100 * r['needs_tail']:.1f}%'} | {'-' if r.get('train_cpu_seconds') is None else f'{r['train_cpu_seconds']:.0f}'} |")
