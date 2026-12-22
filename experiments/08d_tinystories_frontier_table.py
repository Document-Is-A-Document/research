"""EXP-08d (worker p8): the speed/quality frontier table of the two-level family on TinyStories. Pure bookkeeping
from: the re-scoring on clean stories (results/exp08_rescore_<name>.json of 08e, results/exp08_dense_clean_<M>.json
of 08f), the training results (results/exp06_ts_p8_*.json, results/exp08_ts_p8_*.json) and ONE timing session
(results/exp08_frontier_timing_<OUT>.json of 08c). No measurement is made here.

  python experiments/08d_tinystories_frontier_table.py OUT      -> results/exp08_frontier_summary_<OUT>.json + markdown on stdout
Quality: bits/byte, w7's convention (story tokens 2.. charged; first token and end marker not; divided by the bytes
of the scored stories), on  clean = evaluation stories not verbatim in the raw train file (headline),  strict =
clean and no shared 120-character opening with a train story,  all = the original 1,891 stories (CONTAMINATED).
Multiply-adds per generated token (attention over the cache ignored, as elsewhere in the repository):
  neural tail: L*12*d^2 + 65*d + r*8192*d,  r = teacher-forced rate, on the clean stories, of positions where exact
               greedy must evaluate the tail (also given with the free-running rate of the timing session)
  count tail : L*12*d^2 + 65*d   (plus table lookups, not multiply-adds)
  published  : L*(4d^2 + 2*d*4d) + 50,257*d
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]
ld = lambda f: json.load(open(os.path.join(ROOT, "results", f)))
T = ld(f"exp08_frontier_timing_{OUT}.json")
rows = []
for spec, M in T["models"].items():
    c = M["configs"]
    if spec.startswith("dense:"):
        size = spec.split(":")[1]
        S = ld(f"exp08_dense_clean_{size}.json")["subsets"]
        ma = M["madds_per_token_core"] + M["madds_per_token_output_layer"]
        rows.append({"spec": spec, "label": f"TinyStories-{size} (published, d={M['d']} L={M['L']})", "family": "published",
                     "core_params": M["madds_per_token_core"] and None,
                     "bits_per_byte_clean": S["clean"]["bits_per_byte_excl_first_token"], "bits_per_byte_strict": S["strict"]["bits_per_byte_excl_first_token"],
                     "bits_per_byte_all_contaminated": S["all_contaminated"]["bits_per_byte_excl_first_token"],
                     "bits_per_byte_dup_only": S["dup_only"]["bits_per_byte_excl_first_token"],
                     "top1_clean": S["clean"]["top1_acc_scored"], "madds_per_token": ma,
                     "madds_per_byte": ma / S["clean"]["bytes_per_content_token"], "exact": c["dense_engine"],
                     "pytorch_check_of_10": M["check_greedy_sequences_identical_to_pytorch_of_10"]})
        continue
    count = spec.startswith("ct:")
    name = spec[3:] if count else spec
    meta = ld(f"exp08_ts_{name}.json" if count else f"exp06_ts_{name}.json")
    S = ld(f"exp08_rescore_{name}.json")["subsets"]
    C = S["clean"]
    d, L, m = M["d"], M["L"], M["m"]
    core = L * 12 * d * d + (m + 1) * d
    r_tf = C["frac_positions_tail_consulted"]
    if count:
        r_free = c["fast_exact"]["tail_comparisons_per_new_token"]
        ma, ma_free = core, core
    else:
        r_free = c["fast_exact"]["tail_evaluations_per_new_token"]
        ma, ma_free = core + r_tf * 8192 * d, core + r_free * 8192 * d
    bpt = C["bytes_per_content_token"]
    rows.append({"spec": spec, "label": f"d={d} L={L} " + ("count tail" if count else "neural tail") + f", seed {int(meta['args']['seed'])}",
                 "family": "count" if count else "neural", "d": d, "L": L, "seed": int(meta["args"]["seed"]),
                 "core_params": meta["core_params"], "total_params": meta["total_trainable_params"],
                 "bits_per_byte_clean": C["bits_per_byte_excl_first_token"], "bits_per_byte_strict": S["strict"]["bits_per_byte_excl_first_token"],
                 "bits_per_byte_all_contaminated": S["all_contaminated"]["bits_per_byte_excl_first_token"],
                 "bits_per_byte_dup_only": S["dup_only"]["bits_per_byte_excl_first_token"],
                 "bits_per_byte_content_clean": C["bits_per_byte_content"],
                 "top1_clean": C["top1_acc_exact_greedy_content"], "top1_head_only_clean": C["top1_acc_head_only_greedy_content"],
                 "true_token_in_tail_clean": 1 - C["true_token_in_shortlist"],
                 "tail_rate_teacher_forced_clean": r_tf, "tail_rate_free_running": r_free,
                 "tail_token_emitted_teacher_forced_clean": C["frac_positions_exact_greedy_token_is_tail_token"],
                 "bits_per_byte_content_from_tail_positions_clean": C["bits_per_byte_content_from_tail_positions"],
                 "madds_per_token": ma, "madds_per_byte": ma / bpt, "madds_per_byte_free_running_rate": ma_free / bpt,
                 "madds_per_byte_head_only": core / bpt, "bytes_per_token_clean": bpt,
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
        r[f"madds_per_byte_ratio_vs_{k[6:]}"] = p["madds_per_byte"] / r["madds_per_byte"]
json.dump({"timing_file": f"exp08_frontier_timing_{OUT}.json", "machine": T["machine"], "rows": rows},
          open(os.path.join(ROOT, "results", f"exp08_frontier_summary_{OUT}.json"), "w"), indent=1)

f0 = lambda x: f"{x:,.0f}"
srt = sorted(rows, key=lambda r: (r["family"] == "published", r["family"] == "count", r.get("d", 0) ** 2 * r.get("L", 0), r.get("seed", 0)))
print("| model | core params | bits/byte clean | strict | all (contaminated) | top-1 clean | true token in tail | tail consulted, teacher-forced / free-running | exact tok/s best (median) | exact bytes/s best (median) | head-only bytes/s best (median) | madds/byte |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in srt:
    e = r["exact"]
    if r["family"] == "published":
        print(f"| {r['label']} | — | {r['bits_per_byte_clean']:.3f} | {r['bits_per_byte_strict']:.3f} | {r['bits_per_byte_all_contaminated']:.3f} | {100 * r['top1_clean']:.1f}% | — | — | "
              f"{f0(e['tok_per_s_best'])} ({f0(e['tok_per_s_median'])}) | {f0(e['bytes_per_s_best'])} ({f0(e['bytes_per_s_median'])}) | — | {f0(r['madds_per_byte'] / 1000)}k |")
        continue
    h = r["head_only"]
    print(f"| {r['label']} | {r['core_params']:,} | {r['bits_per_byte_clean']:.3f} | {r['bits_per_byte_strict']:.3f} | {r['bits_per_byte_all_contaminated']:.3f} | {100 * r['top1_clean']:.1f}% | "
          f"{100 * r['true_token_in_tail_clean']:.1f}% | {100 * r['tail_rate_teacher_forced_clean']:.1f}% / {100 * r['tail_rate_free_running']:.1f}% | "
          f"{f0(e['tok_per_s_best'])} ({f0(e['tok_per_s_median'])}) | {f0(e['bytes_per_s_best'])} ({f0(e['bytes_per_s_median'])}) | "
          f"{f0(h['bytes_per_s_best'])} ({f0(h['bytes_per_s_median'])}) | {f0(r['madds_per_byte'] / 1000)}k |")
print()
print("| model | bits/byte clean | Δ vs 1M | bytes/s ÷ 1M, best (median) | madds/byte: 1M ÷ ours | Δ vs 3M | bytes/s ÷ 3M, best (median) | madds/byte: 3M ÷ ours |")
print("|---|---|---|---|---|---|---|---|")
for r in srt:
    if r["family"] == "published":
        continue
    g = lambda k: r.get(k, float("nan"))
    print(f"| {r['label']} | {r['bits_per_byte_clean']:.3f} | {r['bits_per_byte_clean'] - pub['dense:1M']['bits_per_byte_clean']:+.3f} | {g('speed_ratio_bytes_vs_1M_best'):.1f} ({g('speed_ratio_bytes_vs_1M_median'):.1f}) | {g('madds_per_byte_ratio_vs_1M'):.1f} | "
          f"{r['bits_per_byte_clean'] - pub['dense:3M']['bits_per_byte_clean']:+.3f} | {g('speed_ratio_bytes_vs_3M_best'):.1f} ({g('speed_ratio_bytes_vs_3M_median'):.1f}) | {g('madds_per_byte_ratio_vs_3M'):.1f} |")
print()
print("| model | fast exact tok/s best (median) | reference engine exact tok/s best (median) | fast ÷ reference (best) | head-only sequences identical to exact | fast = reference tokens (exact / head-only) | engine = PyTorch exact greedy |")
print("|---|---|---|---|---|---|---|")
for r in srt:
    if r["family"] == "published":
        continue
    ck = r["checks"]
    print(f"| {r['label']} | {f0(r['exact']['tok_per_s_best'])} ({f0(r['exact']['tok_per_s_median'])}) | {f0(r['ref_exact']['tok_per_s_best'])} ({f0(r['ref_exact']['tok_per_s_median'])}) | {r['exact']['tok_per_s_best'] / r['ref_exact']['tok_per_s_best']:.2f} | "
          f"{100 * r['head_only_sequences_identical_to_exact']:.1f}% | {ck['check_fast_exact_tokens_equal_reference_engine']} / {ck['check_fast_head_only_tokens_equal_reference_engine']} | {100 * ck['check_engine_tokens_equal_pytorch_exact_greedy']:.3f}% |")
