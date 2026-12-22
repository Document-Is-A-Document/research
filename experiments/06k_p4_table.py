"""EXP-06k (worker p4): tables for the equal-vocabulary dense baselines. Reads only results files; writes
results/exp06_p4_summary.json and results/worker_p4_tables.md (markdown, pasted into the notes).

  python experiments/06k_p4_table.py
Quality convention of every bits/byte: story tokens 2.. charged, divided by the UTF-8 bytes of the stories scored (w7's
convention). Subsets (results/tinystories_eval_v1_flags.json, re-scored by 06l): clean = stories not verbatim in the
train file (headline), strict = clean without near-duplicates, all = all 1,891 stories (CONTAMINATED), dup = the 602
stories that are verbatim in train.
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


def clean_points(n):
    c = load(f"exp06l_clean_{n}.json")
    return {p["tokens"]: p for p in c["points"]} if c else {}


KEY = "bits_per_byte_excl_first_token"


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
    cp = [p for p in clean_points(n).values() if p["final"]]
    T_ = {"label": label, "tokens": r["steps"] * 64 * 128, "all": e[KEY], "top1_all": e["top1_acc_exact_greedy_content"], "speed": speed(n, "j"),
          "train_seconds": r.get("train_seconds"), "in_container": n.startswith("p4_")}
    sub = cp[0]["clean"] if cp else None                   # multiply-adds use the CLEAN stories' tail rate and bytes/token when available
    tail = sub["frac_positions_greedy_needs_tail"] if sub else e["frac_positions_greedy_needs_tail"]
    bpt = sub["bytes_per_content_token"] if sub else e["bytes_per_content_token"]
    madds = L * 12 * d * d + (m + 1) * d + tail * r["vocab"] * d
    T_.update(madds_per_token=madds, madds_per_byte=madds / bpt, tail_rate_teacher_forced=tail, madds_from_clean_stories=bool(sub))
    if cp:
        for k in ("clean", "strict", "dup_only"):
            T_[k] = cp[0][k][KEY]; T_["top1_" + k] = cp[0][k]["top1_acc_exact_greedy_content"]
            T_["in_shortlist_" + k] = cp[0][k]["true_token_in_shortlist"]; T_["tail_rate_" + k] = cp[0][k]["frac_positions_greedy_needs_tail"]
    S["two_level"][n] = T_

# ---- dense curves
SUBS = ("clean", "strict", "all_contaminated", "dup_only")
md.append("### Training curves (every saved evaluation point; bits/byte, story tokens 2.. charged)\n")
for n, label in DENSE:
    r = load(f"exp06_ts_{n}.json")
    if not r or not r.get("evals"):
        continue
    d, L, V = int(r["args"]["d"]), int(r["args"]["L"]), r["vocab"]
    madds = L * 12 * d * d + V * d
    done = "eval" in r
    cp = clean_points(n)
    curve = []
    for e in r["evals"]:
        row = {k: e.get(k) for k in ("tokens", "seconds", "lr", "holdout_bits_per_token", "train_bits", "final")}
        row["all_contaminated"] = e[KEY]; row["all_content_convention"] = e["bits_per_byte_content"]; row["all_incl_end_marker"] = e["bits_per_byte_incl_end_of_story"]
        row["top1_all_contaminated"] = e["top1_acc_exact_greedy_content"]
        c = cp.get(e["tokens"])
        if c:
            for k in ("clean", "strict", "dup_only"):
                row[k] = c[k][KEY]; row["top1_" + k] = c[k]["top1_acc_exact_greedy_content"]
                row[k + "_content_convention"] = c[k]["bits_per_byte_content"]; row[k + "_incl_end_marker"] = c[k]["bits_per_byte_incl_end_of_story"]
            row["bytes_per_token_clean"] = c["clean"]["bytes_per_content_token"]
        curve.append(row)
    bpt = next((c["bytes_per_token_clean"] for c in curve if "bytes_per_token_clean" in c), 1500706 / r["evals"][-1]["content_tokens"])
    D = {"label": label, "d": d, "L": L, "core_params": r["core_params"], "total_params": r["total_trainable_params"],
         "budget_tokens": r["steps"] * 64 * 128, "finished": done, "lr": r["args"]["lr"], "madds_per_token": madds,
         "madds_per_token_core": L * 12 * d * d, "madds_per_token_output": V * d, "madds_per_byte": madds / bpt,
         "bytes_per_token": bpt, "train_seconds": r.get("train_seconds"), "resumed_at_steps": r.get("resumed_at_steps", []),
         "curve": curve, "speed": speed(n, "h") if done else {}}
    S["dense"][n] = D
    md.append(f"**{label}** (`{n}`; core {r['core_params']:,} / total {r['total_trainable_params']:,} parameters; budget {D['budget_tokens'] / 1e6:.0f}M tokens; "
              f"{'finished' if done else 'NOT finished'}; train wall-clock {r.get('train_seconds', float('nan')):,.0f} s on 4 threads incl. periodic evaluations)\n")
    md.append("| gradient tokens | lr at that point | **clean** | strict | all stories (contaminated) | the 602 duplicated stories | top-1 clean | clean, all story tokens charged | clean, incl. end marker | held-out train slice, bits/token |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    g = lambda e, k, f="{:.3f}": f.format(e[k]) if k in e else "not re-scored yet"
    for e in curve:
        md.append(f"| {e['tokens'] / 1e6:.1f}M{' (final)' if e.get('final') else ''} | {e['lr']:.2e} | **{g(e, 'clean')}** | {g(e, 'strict')} | {e['all_contaminated']:.3f} | {g(e, 'dup_only')} | "
                  f"{('%.1f%%' % (100 * e['top1_clean'])) if 'top1_clean' in e else '—'} | {g(e, 'clean_content_convention')} | {g(e, 'clean_incl_end_marker')} | {e['holdout_bits_per_token']:.3f} |")
    md.append("")

# ---- final table
md.append("### Final models: quality, speed (1 thread, this container, prompts from non-duplicated stories), multiply-adds\n")
md.append("| Model | core / total params | gradient tokens | **bits/byte clean** | strict | all (contaminated) | duplicated stories only | top-1 clean | tok/s reference engine | bytes/s reference engine | tok/s fast engine (int8 screen) | bytes/s fast engine (int8 screen) | tok/s fast engine (no screen) | bytes/s fast engine (no screen) | madds/token | madds/byte | engines emit identical tokens |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
fm = lambda x, k, f="{:.3f}": f.format(x[k]) if k in x else "—"
for n, D in S["dense"].items():
    if not D["finished"]:
        continue
    f, sp = D["curve"][-1], D["speed"]
    cell = lambda k, i: rng(sp[k], i) if k in sp else "not run"
    ident = "not run" if "identical" not in sp else ("yes" if all(all(x.values()) for x in sp["identical"]) else "NO: " + json.dumps(sp["identical"]))
    md.append(f"| {D['label']} | {D['core_params'] / 1e6:.2f}M / {D['total_params'] / 1e6:.2f}M | {f['tokens'] / 1e6:.0f}M | **{fm(f, 'clean')}** | {fm(f, 'strict')} | {f['all_contaminated']:.3f} | {fm(f, 'dup_only')} | "
              f"{('%.1f%%' % (100 * f['top1_clean'])) if 'top1_clean' in f else '—'} | {cell('06h/reference_engine', 0)} | {cell('06h/reference_engine', 1)} | {cell('06h/fast_engine_int8_screen', 0)} | "
              f"{cell('06h/fast_engine_int8_screen', 1)} | {cell('06h/fast_engine_no_screen', 0)} | {cell('06h/fast_engine_no_screen', 1)} | {D['madds_per_token'] / 1e6:.2f}M | {D['madds_per_byte'] / 1e3:.0f}k | {ident} |")
for n, T in S["two_level"].items():
    sp = T["speed"]
    cell = lambda k, i: rng(sp[k], i) if k in sp else "see w7 notes"
    ident = "—" if "identical" not in sp else ("yes" if all(all(x.values()) for x in sp["identical"]) else "NO: " + json.dumps(sp["identical"]))
    md.append(f"| {T['label']}, exact greedy | 0.40M / 1.46M + 0.81 GB index | {T['tokens'] / 1e6:.0f}M | **{fm(T, 'clean')}** | {fm(T, 'strict')} | {T['all']:.3f} | {fm(T, 'dup_only')} | "
              f"{('%.1f%%' % (100 * T['top1_clean'])) if 'top1_clean' in T else '—'} | "
              f"{cell('06j/exact_greedy/reference_engine', 0)} | {cell('06j/exact_greedy/reference_engine', 1)} | {cell('06j/exact_greedy/fast_engine_int8_screen', 0)} | "
              f"{cell('06j/exact_greedy/fast_engine_int8_screen', 1)} | {cell('06j/exact_greedy/fast_engine_no_screen', 0)} | {cell('06j/exact_greedy/fast_engine_no_screen', 1)} | "
              f"{T['madds_per_token'] / 1e6:.2f}M | {T['madds_per_byte'] / 1e3:.0f}k | {ident} |")
    if "06j/head_only/reference_engine" in sp:
        md.append(f"| same, head-only (approximate) | | | | | | | | {cell('06j/head_only/reference_engine', 0)} | {cell('06j/head_only/reference_engine', 1)} | {cell('06j/head_only/fast_engine_int8_screen', 0)} | "
                  f"{cell('06j/head_only/fast_engine_int8_screen', 1)} | {cell('06j/head_only/fast_engine_no_screen', 0)} | {cell('06j/head_only/fast_engine_no_screen', 1)} | | | |")
md.append("\nRanges = first timing run and its repeat (each best of 3, 50 prompts). Multiply-adds per byte use the clean stories' bytes per token "
          "(and, for the two-level model, the clean stories' teacher-forced tail rate) where the re-score exists. "
          "06e protocol (reference engine, prompts from ALL stories incl. duplicated ones, one run), tok/s / bytes/s: " +
          "; ".join(f"{X['label']}: {rng(X['speed'][k], 0)} / {rng(X['speed'][k], 1)}" for X in list(S["dense"].values()) + list(S["two_level"].values())
                    for k in ("06e/full_softmax_greedy", "06e/exact_greedy_tail_on_demand") if k in X["speed"]) + ".\n")

# ---- matched quality
md.append("### Matched quality: where each dense training curve crosses the two-level model's quality (same stories, same convention)\n")
md.append("| two-level model | subset | its bits/byte | dense model | first measured point at or below it | interpolated crossing (log-linear in tokens between the bracketing points) | dense last point |")
md.append("|---|---|---|---|---|---|---|")
for tn, T in S["two_level"].items():
    for sub in (("clean", "strict") if "clean" in T else ("all_contaminated",)):
        target = T[sub] if sub in T else T["all"]
        for n, D in S["dense"].items():
            c = [e for e in D["curve"] if sub in e]
            if not c:
                continue
            first = next((e for e in c if e[sub] <= target), None)
            cross = None
            if first is not None:
                i = c.index(first)
                if i > 0:
                    a, b = c[i - 1], c[i]
                    cross = math.exp(math.log(a["tokens"]) + (a[sub] - target) / (a[sub] - b[sub]) * (math.log(b["tokens"]) - math.log(a["tokens"])))
                else:
                    cross = first["tokens"]
            S["matched"].append({"two_level": tn, "subset": sub, "target_bpb": target, "dense": n, "first_point_tokens": first and first["tokens"],
                                 "first_point_bpb": first and first[sub], "interpolated_crossing_tokens": cross,
                                 "dense_last_bpb": c[-1][sub], "dense_last_tokens": c[-1]["tokens"], "dense_finished": D["finished"]})
            md.append(f"| {T['label']} | {sub.replace('_', ' ')} | {target:.3f} | {D['label']} | " +
                      (f"{first['tokens'] / 1e6:.0f}M tokens ({first[sub]:.3f})" if first else "never reached") +
                      f" | {('%.1fM tokens' % (cross / 1e6)) if cross else '—'} | {c[-1][sub]:.3f} at {c[-1]['tokens'] / 1e6:.0f}M{'' if D['finished'] else ' (run not finished)'} |")
md.append("")

# ---- speed ratios, same container where possible
md.append("### Speed and multiply-add ratios, two-level (exact greedy) ÷ dense (dense FINAL model; see the matched-quality table for which dense model matches)\n")
md.append("| two-level timing source | dense model | bytes/s ratio, reference engine both | bytes/s ratio, fast engine both (int8 screen both) | bytes/s ratio, fast engine both (no screen both) | bytes/s ratio, best engine each | madds/byte ratio (dense ÷ two-level) |")
md.append("|---|---|---|---|---|---|---|")
W7 = {"esc64_prior": (36799, 40335), "esc64_prior_40M": (48201, 48201)}        # bytes/s from results/worker_w7_notes.md (w7's container)


def ratio(a, b):
    lo, hi = min(a) / max(b), max(a) / min(b)
    return f"{lo:.2f}–{hi:.2f}×" if hi - lo > 0.005 else f"{lo:.2f}×"


for tn, T in S["two_level"].items():
    for n, D in S["dense"].items():
        sp, ts = D["speed"], T["speed"]
        if "06h/reference_engine" not in sp:
            continue
        dref = [v[1] for v in sp["06h/reference_engine"]]
        row = {"two_level": tn, "dense": n, "madds_per_byte_ratio": D["madds_per_byte"] / T["madds_per_byte"]}
        if "06j/exact_greedy/reference_engine" in ts:
            cells = []
            for kt in ("reference_engine", "fast_engine_int8_screen", "fast_engine_no_screen"):
                a = [v[1] for v in ts["06j/exact_greedy/" + kt]]; b = [v[1] for v in sp["06h/" + kt]]
                cells.append(ratio(a, b)); row[f"bytes_s_ratio_{kt}"] = [min(a) / max(b), max(a) / min(b)]
            besta = [max(v[1] for k, vs in ts.items() if k.startswith("06j/exact_greedy/") for v in vs)]
            bestb = [max(v[1] for k, vs in sp.items() if k.startswith("06h/") for v in vs)]
            cells.append(ratio(besta, bestb)); row["bytes_s_ratio_best_each"] = besta[0] / bestb[0]
            src = "this container"
        elif tn in W7:
            cells = [ratio(W7[tn], dref) + " (CROSS-CONTAINER, contaminated prompts)", "—", "—", "—"]
            row["bytes_s_ratio_reference_engine_cross_container"] = [min(W7[tn]) / max(dref), max(W7[tn]) / min(dref)]
            src = "w7's container"
        else:
            continue
        S["ratios"] = S.get("ratios", []) + [row]
        md.append(f"| {T['label']}; {src} | {D['label']} | " + " | ".join(cells) + f" | {row['madds_per_byte_ratio']:.2f}× |")
md.append("")
json.dump(S, open(os.path.join(RES, "exp06_p4_summary.json"), "w"), indent=1)
open(os.path.join(RES, "worker_p4_tables.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
