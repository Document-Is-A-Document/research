"""EXP-06k (worker p4): tables for the equal-vocabulary dense baselines. Reads only results files; writes
results/exp06_p4_summary.json and results/worker_p4_tables.md (markdown, pasted into the notes).

  python experiments/06k_p4_table.py
Quality convention of every bits/byte in the tables unless named otherwise: "excl_first" = story tokens 2.. charged,
divided by all story bytes (the convention of w7's comparison table).
"""
import json, math, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(n):
    p = os.path.join(RES, n)
    return json.load(open(p)) if os.path.exists(p) else None


DENSE = [("p4_full_d128L2", "B1 dense d=128 L=2"), ("p4_full_d64L8", "B2 dense d=64 L=8"), ("p4_full_d128L8", "B3 dense d=128 L=8")]
md, S = [], {"dense": {}, "two_level": {}, "matched": []}


def speed(name, kind):
    """bytes/s and tok/s per engine: [run1, repeat] of the 50-prompt protocol, plus the 200-prompt variant."""
    out = {}
    for sfx in ("_run1", ""):
        a = load(f"exp06_cpu_inference_{name}{sfx}.json")
        if a:
            for k, v in a["runs"]["50"].items():
                out.setdefault("06e/" + k, []).append((v["new_tokens_per_s"], v["generated_bytes_per_s"]))
            for k, v in a["runs"]["200"].items():
                out.setdefault("06e200/" + k, []).append((v["new_tokens_per_s"], v["generated_bytes_per_s"]))
        b = load(f"exp06{kind}_fast_engine_{name}{sfx}.json")
        if b:
            for ns, tag in (("50", ""), ("200", "200")):
                for k, v in b["runs"][ns].items():
                    if isinstance(v, dict):
                        out.setdefault(f"06{kind}{tag}/" + k, []).append((v["new_tokens_per_s"], v["generated_bytes_per_s"]))
            out.setdefault("identical", []).append({k: v for ns in ("50", "200") for k, v in b["runs"][ns].items() if "identical" in k})
    return out


def rng(vals, i, fmt="{:,.0f}"):
    xs = [v[i] for v in vals]
    return fmt.format(xs[0]) if len(xs) == 1 else fmt.format(min(xs)) + "–" + fmt.format(max(xs))


# ---- two-level references
for n, label in (("esc64_prior", "two-level 20M (w7's run, w7's container)"), ("esc64_prior_40M", "two-level 40M (w7's run, w7's container)"),
                 ("p4_esc64_prior", "two-level 20M (re-trained here, this container)")):
    r = load(f"exp06_ts_{n}.json")
    if not r or "eval" not in r:
        continue
    e = r["eval"]; d, L, m = int(r["args"]["d"]), int(r["args"]["L"]), int(r["args"]["m"])
    madds = L * 12 * d * d + (m + 1) * d + e["frac_positions_greedy_needs_tail"] * r["vocab"] * d
    S["two_level"][n] = {"label": label, "bpb": e["bits_per_byte_excl_first_token"], "bpb_content": e["bits_per_byte_content"],
                         "bpb_incl_eos": e["bits_per_byte_incl_end_of_story"], "top1": e["top1_acc_exact_greedy_content"],
                         "madds_per_token": madds, "madds_per_byte": madds / e["bytes_per_content_token"],
                         "tail_rate_teacher_forced": e["frac_positions_greedy_needs_tail"], "speed": speed(n, "j")}

# ---- dense curves
md.append("### Training curves (full evaluation set at every point)\n")
for n, label in DENSE:
    r = load(f"exp06_ts_{n}.json")
    if not r or not r.get("evals"):
        continue
    d, L, V = int(r["args"]["d"]), int(r["args"]["L"]), r["vocab"]
    madds = L * 12 * d * d + V * d
    done = "eval" in r
    bpt = r["evals"][-1]["bytes_per_content_token"] if "bytes_per_content_token" in r["evals"][-1] else 1500706 / r["evals"][-1]["content_tokens"]
    D = {"label": label, "d": d, "L": L, "core_params": r["core_params"], "total_params": r["total_trainable_params"],
         "budget_tokens": r["steps"] * 64 * 128, "finished": done, "lr": r["args"]["lr"], "madds_per_token": madds,
         "madds_per_token_core": L * 12 * d * d, "madds_per_token_output": V * d, "madds_per_byte": madds / bpt,
         "bytes_per_token": bpt, "train_seconds": r.get("train_seconds"), "resumed_at_steps": r.get("resumed_at_steps", []),
         "curve": [{k: e.get(k) for k in ("tokens", "seconds", "lr", "bits_per_byte_excl_first_token", "bits_per_byte_content",
                                          "bits_per_byte_incl_end_of_story", "bits_per_token_content", "top1_acc_exact_greedy_content",
                                          "holdout_bits_per_token", "train_bits", "final")} for e in r["evals"]],
         "speed": speed(n, "h") if done else {}}
    S["dense"][n] = D
    md.append(f"**{label}** (`{n}`; core {r['core_params']:,} / total {r['total_trainable_params']:,} parameters; budget {D['budget_tokens'] / 1e6:.0f}M tokens; "
              f"{'finished' if done else 'NOT finished'}; train wall-clock {r.get('train_seconds', float('nan')):,.0f} s on 4 threads incl. evaluations)\n")
    md.append("| gradient tokens | lr at that point | bits/byte (tokens 2.., w7 convention) | bits/byte (all story tokens) | bits/byte (incl. end marker) | top-1 | held-out train slice, bits/token |")
    md.append("|---|---|---|---|---|---|---|")
    for e in D["curve"]:
        md.append(f"| {e['tokens'] / 1e6:.1f}M{' (final)' if e.get('final') else ''} | {e['lr']:.2e} | {e['bits_per_byte_excl_first_token']:.3f} | {e['bits_per_byte_content']:.3f} | "
                  f"{e['bits_per_byte_incl_end_of_story']:.3f} | {100 * e['top1_acc_exact_greedy_content']:.1f}% | {e['holdout_bits_per_token']:.3f} |")
    md.append("")

# ---- final table
md.append("### Final models: quality, speed (1 thread, this container), multiply-adds\n")
md.append("| Model | core / total params | gradient tokens | bits/byte | top-1 | tok/s reference engine | bytes/s reference engine | tok/s fast engine (int8 screen) | bytes/s fast engine (int8 screen) | tok/s fast engine (no screen) | bytes/s fast (no screen) | madds/token | madds/byte | engines emit identical tokens |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, D in S["dense"].items():
    if not D["finished"]:
        continue
    f, sp = D["curve"][-1], D["speed"]
    cell = lambda k, i: rng(sp[k], i) if k in sp else "not run"
    ident = "not run" if "identical" not in sp else ("yes" if all(all(x.values()) for x in sp["identical"]) else "NO: " + json.dumps(sp["identical"]))
    md.append(f"| {D['label']} | {D['core_params'] / 1e6:.2f}M / {D['total_params'] / 1e6:.2f}M | {f['tokens'] / 1e6:.0f}M | {f['bits_per_byte_excl_first_token']:.3f} | "
              f"{100 * f['top1_acc_exact_greedy_content']:.1f}% | {cell('06h/reference_engine', 0)} | {cell('06h/reference_engine', 1)} | {cell('06h/fast_engine_int8_screen', 0)} | "
              f"{cell('06h/fast_engine_int8_screen', 1)} | {cell('06h/fast_engine_no_screen', 0)} | {cell('06h/fast_engine_no_screen', 1)} | {D['madds_per_token'] / 1e6:.2f}M | {D['madds_per_byte'] / 1e3:.0f}k | {ident} |")
for n, T in S["two_level"].items():
    sp = T["speed"]
    cell = lambda k, i: rng(sp[k], i) if k in sp else "see w7"
    ident = "—" if "identical" not in sp else ("yes" if all(all(x.values()) for x in sp["identical"]) else "NO: " + json.dumps(sp["identical"]))
    md.append(f"| {T['label']}, exact greedy | 0.40M / 1.46M + 0.81 GB index | {'40M' if '40M' in n else '20M'} | {T['bpb']:.3f} | {100 * T['top1']:.1f}% | "
              f"{cell('06j/exact_greedy/reference_engine', 0)} | {cell('06j/exact_greedy/reference_engine', 1)} | {cell('06j/exact_greedy/fast_engine_int8_screen', 0)} | "
              f"{cell('06j/exact_greedy/fast_engine_int8_screen', 1)} | {cell('06j/exact_greedy/fast_engine_no_screen', 0)} | {cell('06j/exact_greedy/fast_engine_no_screen', 1)} | "
              f"{T['madds_per_token'] / 1e6:.2f}M | {T['madds_per_byte'] / 1e3:.0f}k | {ident} |")
md.append("\nRanges = first timing run and its repeat (each best of 3, 50 prompts). 06e (reference engine only) repeats, tok/s: " +
          "; ".join(f"{D['label']}: {rng(D['speed']['06e/full_softmax_greedy'], 0)}" for D in S["dense"].values() if "06e/full_softmax_greedy" in D["speed"]) + ".\n")

# ---- matched quality
md.append("### Matched quality: where each dense curve crosses the two-level model's quality\n")
md.append("| two-level model | its bits/byte | dense model | first measured point at or below it | interpolated crossing (log-linear between the bracketing points) | dense final bits/byte |")
md.append("|---|---|---|---|---|---|")
for tn, T in S["two_level"].items():
    for n, D in S["dense"].items():
        c = D["curve"]; target = T["bpb"]
        first = next((e for e in c if e["bits_per_byte_excl_first_token"] <= target), None)
        cross = None
        if first is not None:
            i = c.index(first)
            if i > 0:
                a, b = c[i - 1], c[i]
                fa, fb = a["bits_per_byte_excl_first_token"], b["bits_per_byte_excl_first_token"]
                cross = math.exp(math.log(a["tokens"]) + (fa - target) / (fa - fb) * (math.log(b["tokens"]) - math.log(a["tokens"])))
            else:
                cross = first["tokens"]
        S["matched"].append({"two_level": tn, "target_bpb": target, "dense": n, "first_point_tokens": first and first["tokens"],
                             "first_point_bpb": first and first["bits_per_byte_excl_first_token"], "interpolated_crossing_tokens": cross,
                             "dense_last_bpb": c[-1]["bits_per_byte_excl_first_token"], "dense_last_tokens": c[-1]["tokens"]})
        md.append(f"| {T['label']} | {target:.3f} | {D['label']} | " +
                  (f"{first['tokens'] / 1e6:.0f}M tokens ({first['bits_per_byte_excl_first_token']:.3f})" if first else f"never (last point {c[-1]['bits_per_byte_excl_first_token']:.3f} at {c[-1]['tokens'] / 1e6:.0f}M)") +
                  f" | {('%.1fM tokens' % (cross / 1e6)) if cross else '—'} | {c[-1]['bits_per_byte_excl_first_token']:.3f}{'' if D['finished'] else ' (run not finished)'} |")
md.append("")

# ---- speed ratios, same container where possible
md.append("### Speed and multiply-add ratios, two-level (exact greedy) ÷ dense\n")
md.append("| two-level timing source | dense model | bytes/s ratio, reference engine both | bytes/s ratio, fast engine both (int8 screen both) | bytes/s ratio, fast engine both (no screen both) | bytes/s ratio, best engine each | madds/byte ratio (dense ÷ two-level) |")
md.append("|---|---|---|---|---|---|---|")
W7 = {"esc64_prior": (36799, 40335), "esc64_prior_40M": (48201, 48201)}        # bytes/s from results/worker_w7_notes.md (w7's container)


def ratio(a, b):
    lo, hi = min(a) / max(b), max(a) / min(b)
    return f"{lo:.1f}–{hi:.1f}×" if hi - lo > 0.05 else f"{lo:.1f}×"


for tn, T in S["two_level"].items():
    for n, D in S["dense"].items():
        sp, ts = D["speed"], T["speed"]
        if "06h/reference_engine" not in sp:
            continue
        dref = [v[1] for v in sp["06h/reference_engine"]]
        row = {"two_level": tn, "dense": n, "madds_per_byte_ratio": D["madds_per_byte"] / T["madds_per_byte"]}
        if "06j/exact_greedy/reference_engine" in ts:
            cells = []
            for kt, kd in (("reference_engine", "reference_engine"), ("fast_engine_int8_screen", "fast_engine_int8_screen"), ("fast_engine_no_screen", "fast_engine_no_screen")):
                a = [v[1] for v in ts["06j/exact_greedy/" + kt]]; b = [v[1] for v in sp["06h/" + kd]]
                cells.append(ratio(a, b)); row[f"bytes_s_ratio_{kt}"] = [min(a) / max(b), max(a) / min(b)]
            besta = [max(v[1] for k, vs in ts.items() if k.startswith("06j/exact_greedy/") for v in vs)]
            bestb = [max(v[1] for k, vs in sp.items() if k.startswith("06h/") for v in vs)]
            cells.append(ratio(besta, bestb)); row["bytes_s_ratio_best_each"] = besta[0] / bestb[0]
            src = "this container"
        else:
            cells = [ratio(W7[tn], dref) + " (CROSS-CONTAINER)", "—", "—", "—"]
            row["bytes_s_ratio_reference_engine_cross_container"] = [min(W7[tn]) / max(dref), max(W7[tn]) / min(dref)]
            src = "w7's container (cross-container, ±20%)"
        S["matched"].append(row)
        md.append(f"| {T['label']}; {src} | {D['label']} | " + " | ".join(cells) + f" | {row['madds_per_byte_ratio']:.2f}× |")
md.append("")
json.dump(S, open(os.path.join(RES, "exp06_p4_summary.json"), "w"), indent=1)
open(os.path.join(RES, "worker_p4_tables.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
