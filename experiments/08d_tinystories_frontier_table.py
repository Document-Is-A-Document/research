"""EXP-08d (worker p8): the speed/quality frontier table of the two-level family on TinyStories, from the training
results (results/exp06_ts_p8_*.json, results/exp08_ts_p8_*.json) and ONE timing session
(results/exp08_frontier_timing_<OUT>.json of 08c). Pure bookkeeping: no measurement is made here.

  python experiments/08d_tinystories_frontier_table.py OUT      -> results/exp08_frontier_summary_<OUT>.json + markdown on stdout
Quality column: bits/byte with w7's convention (story tokens 2.. charged, first token and end marker not, divided by
all story bytes = "bits_per_byte_excl_first_token"), the convention of the published models' 0.783 / 0.627.
Multiply-adds per generated token (attention over the cache ignored, as elsewhere in the repository):
  neural tail: L*12*d^2 + 65*d + r*8192*d,  r = teacher-forced rate of positions where exact greedy needs the tail
               (also given with the free-running rate measured in the timing session)
  count tail : L*12*d^2 + 65*d   (plus table lookups, not multiply-adds)
  published  : L*(4d^2 + 2*d*4d) + 50,257*d
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]
T = json.load(open(os.path.join(ROOT, "results", f"exp08_frontier_timing_{OUT}.json")))


def find_pub(size):
    """w7's measured quality of the published model (results/exp06_dense_<size>_eval.json; not re-measured here)."""
    d = json.load(open(os.path.join(ROOT, "results", f"exp06_dense_{size}_eval.json")))
    return {"bits_per_byte_excl_first_token": d["bits_per_byte_excl_first_token"], "top1_acc": d["top1_acc_scored"],
            "bytes_per_token": d["bytes_per_content_token"]}


rows = []
for spec, M in T["models"].items():
    c = M["configs"]
    if spec.startswith("dense:"):
        size = spec.split(":")[1]
        ev = find_pub(size)
        bpb = ev["bits_per_byte_excl_first_token"]
        ma = M["madds_per_token_core"] + M["madds_per_token_output_layer"]
        bpt = M["generated_utf8_bytes"] / (T["sequences"] * T["new_tokens"])
        rows.append({"spec": spec, "label": f"TinyStories-{size} (published, d={M['d']} L={M['L']})", "family": "published",
                     "bits_per_byte": bpb, "top1": ev.get("top1_acc"), "madds_per_token": ma,
                     "bytes_per_token_eval": ev.get("bytes_per_token"), "madds_per_byte": ma / ev["bytes_per_token"] if ev.get("bytes_per_token") else None,
                     "exact": c["dense_engine"], "generated_bytes_per_token": bpt})
        continue
    count = spec.startswith("ct:")
    name = spec[3:] if count else spec
    meta = json.load(open(os.path.join(ROOT, "results", f"exp08_ts_{name}.json" if count else f"exp06_ts_{name}.json")))
    E = meta["eval"]
    d, L, m = M["d"], M["L"], M["m"]
    core = L * 12 * d * d + (m + 1) * d
    if count:
        r_tf = E["frac_positions_p_escape_exceeds_best_candidate"]
        r_free = c["fast_exact"]["tail_comparisons_per_new_token"]
        ma, ma_free = core, core
    else:
        r_tf = E["frac_positions_greedy_needs_tail"]
        r_free = c["fast_exact"]["tail_evaluations_per_new_token"]
        ma, ma_free = core + r_tf * 8192 * d, core + r_free * 8192 * d
    bpt = E["bytes_per_content_token"]
    rows.append({"spec": spec, "label": f"d={d} L={L} " + ("count tail" if count else "neural tail") + f" seed {int(meta['args']['seed'])}",
                 "family": "count" if count else "neural", "d": d, "L": L, "seed": int(meta["args"]["seed"]),
                 "core_params": meta["core_params"], "total_params": meta["total_trainable_params"],
                 "bits_per_byte": E["bits_per_byte_excl_first_token"], "bits_per_byte_content": E["bits_per_byte_content"],
                 "bits_per_token_content": E["bits_per_token_content"],
                 "top1": E["top1_acc_exact_greedy_content"], "top1_head_only": E["top1_acc_head_only_greedy_content"],
                 "true_token_in_list": E["true_token_in_shortlist"], "true_token_in_tail": 1 - E["true_token_in_shortlist"],
                 "tail_rate_teacher_forced": r_tf, "tail_rate_free_running": r_free,
                 "madds_per_token": ma, "madds_per_byte": ma / bpt, "madds_per_byte_free_running_rate": ma_free / bpt,
                 "madds_per_byte_head_only": core / bpt, "bytes_per_token_eval": bpt,
                 "train_seconds": meta.get("train_seconds"), "train_tokens": meta["steps"] * 64 * 128,
                 "exact": c["fast_exact"], "head_only": c["fast_head_only"], "ref_exact": c["ref_exact"],
                 "head_only_sequences_identical_to_exact": M["head_only_sequences_identical_to_exact"],
                 "checks": {k: v for k, v in M.items() if k.startswith("check")}})
pub = {r["spec"]: r for r in rows if r["family"] == "published"}
for r in rows:
    if r["family"] == "published":
        continue
    for k, p in pub.items():
        r[f"speed_ratio_bytes_vs_{k[6:]}_best"] = r["exact"]["bytes_per_s_best"] / p["exact"]["bytes_per_s_best"]
        r[f"speed_ratio_bytes_vs_{k[6:]}_median"] = r["exact"]["bytes_per_s_median"] / p["exact"]["bytes_per_s_median"]
        if p["madds_per_byte"]:
            r[f"madds_per_byte_ratio_vs_{k[6:]}"] = p["madds_per_byte"] / r["madds_per_byte"]
json.dump({"timing_file": f"exp08_frontier_timing_{OUT}.json", "machine": T["machine"], "rows": rows},
          open(os.path.join(ROOT, "results", f"exp08_frontier_summary_{OUT}.json"), "w"), indent=1)

f0 = lambda x: f"{x:,.0f}"
print("| model | core params | bits/byte | top-1 | true token in tail | tail consulted (teacher-forced / free-running) | exact tok/s best (median) | exact bytes/s best (median) | head-only bytes/s best (median) | madds/byte | x TinyStories-1M bytes/s best (median) | x TinyStories-3M bytes/s best (median) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in sorted(rows, key=lambda r: (r["family"] == "published", r["family"], r.get("d", 0) ** 2 * r.get("L", 0), r.get("seed", 0))):
    e = r["exact"]
    if r["family"] == "published":
        print(f"| {r['label']} | — | {r['bits_per_byte']:.3f} | {100 * r['top1']:.1f}% | — | — | {f0(e['tok_per_s_best'])} ({f0(e['tok_per_s_median'])}) | {f0(e['bytes_per_s_best'])} ({f0(e['bytes_per_s_median'])}) | — | {f0(r['madds_per_byte'] / 1000)}k | | |")
        continue
    h = r["head_only"]
    print(f"| {r['label']} | {r['core_params']:,} | {r['bits_per_byte']:.3f} | {100 * r['top1']:.1f}% | {100 * r['true_token_in_tail']:.1f}% | "
          f"{100 * r['tail_rate_teacher_forced']:.1f}% / {100 * r['tail_rate_free_running']:.1f}% | {f0(e['tok_per_s_best'])} ({f0(e['tok_per_s_median'])}) | "
          f"{f0(e['bytes_per_s_best'])} ({f0(e['bytes_per_s_median'])}) | {f0(h['bytes_per_s_best'])} ({f0(h['bytes_per_s_median'])}) | {f0(r['madds_per_byte'] / 1000)}k | "
          f"{r.get('speed_ratio_bytes_vs_1M_best', float('nan')):.1f} ({r.get('speed_ratio_bytes_vs_1M_median', float('nan')):.1f}) | "
          f"{r.get('speed_ratio_bytes_vs_3M_best', float('nan')):.1f} ({r.get('speed_ratio_bytes_vs_3M_median', float('nan')):.1f}) |")
print()
print("| model | fast exact tok/s best | reference engine exact tok/s best | fast / reference | head-only seqs identical to exact | fast == reference tokens | engine == PyTorch exact greedy |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    if r["family"] == "published":
        continue
    ck = r["checks"]
    print(f"| {r['label']} | {f0(r['exact']['tok_per_s_best'])} | {f0(r['ref_exact']['tok_per_s_best'])} | {r['exact']['tok_per_s_best'] / r['ref_exact']['tok_per_s_best']:.2f} | "
          f"{100 * r['head_only_sequences_identical_to_exact']:.1f}% | {ck['check_fast_exact_tokens_equal_reference_engine']} | {100 * ck['check_engine_tokens_equal_pytorch_exact_greedy']:.3f}% |")
