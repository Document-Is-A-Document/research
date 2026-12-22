"""P0 step 7: collect the clean re-baseline into results/exp06_summary_clean.json and results/reference_table_clean.md.
No measurement here; rows whose result file does not exist yet are listed as pending.

  python experiments/p0_table.py
In : results/exp06clean_*.json (p0_evalsets, p0_dense_eval, p0_score_stream, p0_timing), results/exp06_summary.json
     (worker w7's contaminated table, quoted only in the contamination section)
"""
import json, os, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_ = os.path.join(ROOT, "results")
V, M_HEAD = 8192, 64


def ld(name):
    p = os.path.join(R_, name)
    return json.load(open(p)) if os.path.exists(p) else None


ES = ld("exp06clean_evalsets.json")
OURS = [("clean_esc64_prior", "Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0"),
        ("clean_esc64_prior_seed1", "Same, seed 1"),
        ("clean_esc64_prior_40M", "Same, 40M gradient tokens, seed 0"),
        ("clean_full_d128L2", "Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0"),
        ("clean_full_d128L2_40M", "Same, 40M gradient tokens, seed 0")]
rows, pending = [], []
for o in (4, 5):
    k = ld(f"exp06clean_kn{o}_200000000.json")
    if not k:
        pending.append(f"Kneser-Ney order {o}"); continue
    rows.append({"key": f"kn{o}", "model": f"Count tier alone, Kneser-Ney order {o} on the first 200M tokens of the clean stream", "kind": "count",
                 "params_core": 0, "params_total": 0, "index_bytes": k["table_bytes"], "clean": k["clean"], "old": k["old"]})
for m in ("1M", "3M", "8M", "28M", "33M"):
    e = ld(f"exp06clean_dense_{m}.json")
    if not e:
        pending.append(f"TinyStories-{m}"); continue
    rows.append({"key": f"dense_{m}", "model": f"Published TinyStories-{m} (GPT-Neo d={e['d']}, {e['layers']} layers, 50,257-token vocabulary)", "kind": "dense",
                 "params_core": e["params_core_excl_embeddings"], "params_total": e["params_total_unique"], "index_bytes": 0,
                 "clean": e["clean"], "old": e["old"], "madds_per_token_core": e["madds_per_token_core"],
                 "madds_per_token_output": e["madds_per_token_output_layer"], "madds_per_token": e["madds_per_token_total"],
                 "core_steps_per_token_long_text": 1.0,
                 "raw_layout_everything_charged_first300": e["convention_check_first300_clean"]})
for name, label in OURS:
    q = ld(f"exp06clean_ts_{name}.json")
    if not q:
        pending.append(label + f" ({name})"); continue
    a = q["args"]
    full = bool(int(a["full"]))
    d, L = int(a["d"]), int(a["L"])
    core = L * 12 * d * d
    q0 = ld(f"exp06_ts_{name}.json") or {}
    c0 = (q0.get("curve") or [{}])[0]
    r = {"key": name, "model": label, "kind": "ours_full" if full else "ours_two_level", "params_core": q["core_params"],
         "step0_train_bits_per_token_one_batch": c0.get("train_bits"), "step0_heldout_bits_per_token_first40k": c0.get("eval_first40k_bits"),
         "threads": (q0.get("args") or {}).get("threads"),
         "params_total": q["total_trainable_params"], "index_bytes": q["shortlist_index_bytes"], "clean": q["clean"], "old": q["old"],
         "madds_per_token_core": core, "context_tokens": int(a["T"]), "train_seconds": q.get("train_seconds"),
         "gradient_tokens": a["tokens"], "seed": int(a["seed"]), "core_steps_per_token_long_text": 2.0}
    if full:
        r["madds_per_token_output"] = V * d
    else:
        tr = q["clean"]["all"]["frac_positions_greedy_needs_tail_all"]
        r["tail_rate_teacher_forced_clean_all"] = tr
        r["madds_per_token_output"] = (int(a["m"]) + 1) * d + tr * V * d
        r["madds_per_token_head_only"] = core + (int(a["m"]) + 1) * d
    r["madds_per_token"] = core + r["madds_per_token_output"]
    rows.append(r)
for r in rows:
    if "madds_per_token" in r:
        bpt = r["clean"]["all"]["bytes_per_content_token"]
        r["madds_per_byte"] = r["madds_per_token"] / bpt
        # long text in the scored configuration: ours re-reads 64 tokens of context every 64 tokens (T = 128, stride 64)
        r["madds_per_byte_long_text_scored_configuration"] = (r["madds_per_token"] + (r["core_steps_per_token_long_text"] - 1) * r["madds_per_token_core"]) / bpt

BPB = "bits_per_byte_excl_first_token"
by = {r["key"]: r for r in rows}
S = {"generated_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "data": "TinyStories de-duplicated by experiments/06a0_tinystories_dedup.py",
     "evaluation_sets": ES, "convention": "bits of story tokens 2.. / UTF-8 bytes of all text of the stories (first token and end marker not charged), every model",
     "rows": rows, "pending": pending}

# ---- contamination effect (step 5) -----------------------------------------------------------------------------
ref = by.get("dense_1M")
C = []
if ref:
    for r in rows:
        o = r["old"]
        if o["in_train"].get("stories", 0) == 0:
            continue
        c = {"key": r["key"], "model": r["model"]}
        for g in ("all", "in_train", "not_in_train", "in_train_copy_in_index", "in_train_copy_in_gradient", "in_train_copy_in_unused"):
            if o.get(g, {}).get("stories", 0):
                c[g] = o[g][BPB]
                c[g + "_advantage_over_published_1M"] = ref["old"][g][BPB] - o[g][BPB]
        c["in_train_minus_not_in_train"] = c["in_train"] - c["not_in_train"]
        c["contamination_effect_vs_published_1M"] = c["in_train_advantage_over_published_1M"] - c["not_in_train_advantage_over_published_1M"]
        c["contamination_effect_on_whole_old_set_vs_published_1M"] = c["all_advantage_over_published_1M"] - c["not_in_train_advantage_over_published_1M"]
        C.append(c)
S["contamination"] = C
W7 = ld("exp06_summary.json")
w7 = {}
if W7:
    for r in W7["rows"]:
        k = r.get("name") or r["model"]
        w7[k] = r["bits_per_byte"]
S["w7_contaminated_table_bits_per_byte"] = w7
T = {n[len("exp06clean_timing_"):-5]: ld(n) for n in sorted(os.listdir(R_)) if n.startswith("exp06clean_timing_") and n.endswith(".json")}
S["timing_runs"] = {k: {"machine": v["machine"], "rounds": v["rounds"], "workload_tf": v["workload_tf"], "workload_fr": v["workload_fr"],
                        "loadavg_start": v["loadavg_start"], "loadavg_end": v["loadavg_end"],
                        "cores_busy_during_rounds_system_wide": v.get("cores_busy_during_rounds_system_wide"), "checks": v["checks"],
                        "configs": {c: {x: y for x, y in cv.items() if x != "seconds"} for c, cv in v["configs"].items()}} for k, v in T.items()}
json.dump(S, open(os.path.join(R_, "exp06_summary_clean.json"), "w"), indent=1)

# ---- markdown -------------------------------------------------------------------------------------------------
f3 = lambda v: "pending" if v is None else f"{v:.3f}"
st0 = lambda r: "-" if r.get("step0_train_bits_per_token_one_batch") is None else f"{r['step0_train_bits_per_token_one_batch']:.2f} / {r['step0_heldout_bits_per_token_first40k']:.2f}"
L = []
w = L.append
w("# TinyStories reference table on CLEAN data (worker p0)")
w("")
w(f"Generated {S['generated_utc']} UTC by `experiments/p0_table.py` from `results/exp06clean_*.json`; machine-readable: `results/exp06_summary_clean.json`. "
  "This table REPLACES the contaminated reference table of `experiments/tasks/COMMON.md` / `results/worker_w7_notes.md`.")
if pending:
    w("")
    w("**Not finished yet (rows will be added; the rows below are final):** " + "; ".join(pending) + ".")
w("")
w("## Data and conventions")
w("")
if ES:
    c, o = ES["clean"], ES["old"]
    w(f"- Data: TinyStories de-duplicated by `experiments/06a0_tinystories_dedup.py` (train: first copy of each story kept; validation: every story that occurs in train removed). "
      f"Clean train stream 386,421,480 tokens of the 8,192-token BPE trained on the clean train file.")
    w(f"- **Evaluation set \"all\"**: the first {c['all']['stories']:,} stories of the clean validation file, {c['all']['utf8_bytes']:,} UTF-8 bytes of story text "
      f"({c['content_tokens']:,} content tokens of our BPE). `data/tinystories/eval_stories.json`, `data/tok/ts_bpe8k_eval.npy`.")
    w(f"- **Evaluation set \"strict\"**: the {c['strict_flag0']['stories']:,} of those stories ({c['strict_flag0']['utf8_bytes']:,} bytes) whose flag in "
      f"`data/tinystories/valid_clean_neardup_flags.json` is 0, i.e. that do NOT share their first 120 normalised characters with a train story "
      f"({c['neardup_flag1']['stories']} flagged stories removed).")
w("- Bits/byte, same convention for every row (worker w7's, unchanged): bits of story tokens 2.. divided by the UTF-8 bytes of ALL text of the same stories; "
  "the first token of a story and the end-of-story marker are not charged. Published models: each story scored from its start with no leading token, "
  "context = the whole story so far. Ours and the count tier: the stream `SEP story SEP ...`; ours has 128 positions and every scored token has 64-127 tokens "
  "of context (windows of 128, stride 64).")
w("- A group's number uses only the tokens and bytes of the stories of that group; \"strict\" is the same pass as \"all\", restricted to the unflagged stories.")
w("- Top-1: share of story tokens 2.. whose greedy prediction is the true token, per token of each model's own tokenizer (only roughly comparable across tokenizers). "
  "For the two-level model it is the exact greedy token.")
w("- Multiply-adds per token are analytic (attention over the cache ignored): published L(4d^2+8d^2)+50,257d; ours 24d^2 per layer-pair core + 65d head + "
  "(teacher-forced tail rate on the clean set) x 8,192d; full softmax 24d^2 + 8,192d. \"long text\" adds the second core step per token that the 128-position "
  "model needs to keep >= 64 tokens of context (the configuration that was scored); within one 128-token window (the 06e timing protocol) one step is enough.")
w("")
w("## Quality (clean data, both evaluation variants)")
w("")
w("| Model | core / total params | index | bits/byte, all | bits/byte, strict | top-1 all / strict | bytes/token | multiply-adds per byte (<=128 tokens / long text) |")
w("|---|---|---|---|---|---|---|---|")
for r in rows:
    a, s = r["clean"]["all"], r["clean"]["strict_flag0"]
    t1 = (lambda g: g.get("top1_acc_scored", g.get("top1_acc_exact_greedy_tokens_2on")))
    top = "-" if t1(a) is None else f"{100 * t1(a):.1f}% / {100 * t1(s):.1f}%"
    ma = "-" if "madds_per_byte" not in r else (f"{r['madds_per_byte'] / 1e3:,.0f}k" + ("" if r["kind"] == "dense" else f" / {r['madds_per_byte_long_text_scored_configuration'] / 1e3:,.0f}k"))
    par = "0" if r["kind"] == "count" else f"{r['params_core'] / 1e6:.2f}M / {r['params_total'] / 1e6:.2f}M"
    idx = f"{r['index_bytes'] / 1e9:.2f} GB" if r["index_bytes"] else "0"
    w(f"| {r['model']} | {par} | {idx} | **{a[BPB]:.3f}** | **{s[BPB]:.3f}** | {top} | "
      f"{a['bytes_per_content_token']:.2f} | {ma} |")
w("")
tl = [r for r in rows if r["kind"] == "ours_two_level"]
if tl:
    w("Two-level models, clean set (all / strict): true token among the 64 candidates, positions where exact greedy needs the tail, head-only top-1.")
    w("")
    w("| Model | bits/token (tokens 2..) | true token in the head | exact greedy needs tail | head-only top-1 | everything charged, bits/byte | step 0: train batch / held-out, bits/token |")
    w("|---|---|---|---|---|---|---|")
    for r in tl + [r for r in rows if r["kind"] == "ours_full"]:
        a, s = r["clean"]["all"], r["clean"]["strict_flag0"]
        if r["kind"] == "ours_two_level":
            w(f"| {r['model']} | {a['bits_per_token_excl_first_token']:.3f} / {s['bits_per_token_excl_first_token']:.3f} | "
              f"{100 * a['true_token_in_shortlist_all']:.1f}% / {100 * s['true_token_in_shortlist_all']:.1f}% | "
              f"{100 * a['frac_positions_greedy_needs_tail_all']:.1f}% / {100 * s['frac_positions_greedy_needs_tail_all']:.1f}% | "
              f"{100 * a['top1_acc_head_only_greedy_tokens_2on']:.1f}% / {100 * s['top1_acc_head_only_greedy_tokens_2on']:.1f}% | "
              f"{a['bits_per_byte_incl_end_of_story']:.3f} / {s['bits_per_byte_incl_end_of_story']:.3f} | {st0(r)} |")
        else:
            w(f"| {r['model']} | {a['bits_per_token_excl_first_token']:.3f} / {s['bits_per_token_excl_first_token']:.3f} | - | - | - | "
              f"{a['bits_per_byte_incl_end_of_story']:.3f} / {s['bits_per_byte_incl_end_of_story']:.3f} | {st0(r)} |")
    w("")
    w("Step 0 as printed by `06d` (leak check M17: a count prior that had seen the training windows would make the train number much LOWER than the held-out one). "
      "The train number is the loss of the first batch before any update (8,192 tokens, windows starting anywhere, so 0-127 tokens of context); the held-out number is the first 40,000 "
      "evaluation tokens with >= 64 tokens of context, measured right after that first update (learning rate about 1e-5). The two are not measured alike; the like-for-like check is "
      "`experiments/p0_leak_check.py` (`results/exp06clean_leak_check.json`): before any update, same windowing, held-out stream 5.07 bits/token, gradient slice 4.82 / 5.20 / 5.02 in three chunks.")
    w("")
d1 = by.get("dense_1M")
if d1 and tl:
    w("## Ours against the published 1M model (clean data)")
    w("")
    w("Positive = ours is WORSE (more bits per byte).")
    w("")
    w("| Ours | ours - published 1M, all | ours - published 1M, strict | ours - published 3M, all | strict |")
    w("|---|---|---|---|---|")
    d3 = by.get("dense_3M")
    for r in tl + [r for r in rows if r["kind"] == "ours_full"]:
        g = lambda ref, v: "pending" if ref is None else f"{r['clean'][v][BPB] - ref['clean'][v][BPB]:+.3f}"
        w(f"| {r['model']} | {g(d1, 'all')} | {g(d1, 'strict_flag0')} | {g(d3, 'all')} | {g(d3, 'strict_flag0')} |")
    w("")
if C:
    o = ES["old"]
    w("## The contamination effect, measured (old evaluation set of worker w7, scored with the CLEAN pipeline's models)")
    w("")
    w(f"Old evaluation set = first {o['all']['stories']:,} stories of the RAW validation file ({o['all']['utf8_bytes']:,} bytes). "
      f"{o['in_train']['stories']} of them occur verbatim in the train file (\"in train\", {o['in_train']['utf8_bytes']:,} bytes); "
      f"{o['not_in_train']['stories']:,} do not (\"not in train\"; these are also in the clean set). De-duplication keeps ONE copy of each train story, so an in-train story is still "
      f"in the clean train stream: for {o['in_train_by_place_of_the_copy_in_the_clean_stream']['index']['stories']} stories the copy lies in the indexed first 200M tokens, "
      f"for {o['in_train_by_place_of_the_copy_in_the_clean_stream']['gradient']['stories']} in the gradient slice (200M-260M), "
      f"for {o['in_train_by_place_of_the_copy_in_the_clean_stream']['unused']['stories']} beyond 260M (seen by neither index nor gradient training of ours)"
      + (f", {o['in_train_by_place_of_the_copy_in_the_clean_stream']['straddle']['stories']} straddle a boundary" if o['in_train_by_place_of_the_copy_in_the_clean_stream']['straddle']['stories'] else "") + ".")
    w("")
    w("| Model | old set, all (w7's number) | in train | of which copy in the index | copy beyond 260M (unused) | not in train | in train - not in train | advantage over published 1M: in train / not in train | contamination effect vs 1M: on in-train stories / on the whole old set |")
    w("|---|---|---|---|---|---|---|---|---|")
    w7key = {"kn4": "Kneser-Ney order 4, counts only (200M tokens)", "kn5": "Kneser-Ney order 5, counts only (200M tokens)",
             "clean_esc64_prior": "esc64_prior", "clean_esc64_prior_40M": "esc64_prior_40M", "clean_full_d128L2": "full_d128L2"}
    for c in C:
        k = c["key"]
        old = None
        if k.startswith("dense_"):
            old = next((v for kk, v in w7.items() if kk.startswith(f"TinyStories-{k[6:]} ")), None)
        elif k in w7key:
            old = w7.get(w7key[k])
        w(f"| {c['model']} | {c['all']:.3f} ({'-' if old is None else f'{old:.3f}'}) | {c['in_train']:.3f} | {f3(c.get('in_train_copy_in_index'))} | {f3(c.get('in_train_copy_in_unused'))} | "
          f"{c['not_in_train']:.3f} | {c['in_train_minus_not_in_train']:+.3f} | {c['in_train_advantage_over_published_1M']:+.3f} / {c['not_in_train_advantage_over_published_1M']:+.3f} | "
          f"{c['contamination_effect_vs_published_1M']:+.3f} / {c['contamination_effect_on_whole_old_set_vs_published_1M']:+.3f} |")
    w("")
    w("Reading: \"advantage over published 1M\" = published 1M bits/byte minus the model's (positive = better than the 1M model). The contamination effect is the difference of that "
      "advantage between the two groups; the last number is how much the whole-set comparison against the 1M model was shifted by the in-train stories. "
      "In brackets: the number in worker w7's contaminated table (its models used the raw-file index and tokenizer; the published models are the same files, so their bracket must agree).")
    w("")
MI = ld("exp06clean_index_minus_200000000.json")
MR = []
for key, fn in [("kn4", "exp06clean_kn4_200000000_minus.json"), ("kn5", "exp06clean_kn5_200000000_minus.json")] + [(n, f"exp06clean_ts_{n}_idxminus.json") for n, _ in OURS]:
    q = ld(fn)
    if q and key in by:
        MR.append((by[key], q))
S["index_without_copies"] = {"index": MI, "rows": [{"key": r["key"], "model": r["model"], "with_copies": {"clean": r["clean"], "old": r["old"]},
                                                     "without_copies": {"clean": q["clean"], "old": q["old"]}} for r, q in MR]}
json.dump(S, open(os.path.join(R_, "exp06_summary_clean.json"), "w"), indent=1)
if MR and MI:
    w("## The verbatim copies, removed: same weights, same stories, index with and without them")
    w("")
    w(f"`experiments/p0_index_minus.py` removes from the indexed first 200M tokens exactly the {MI['removed_stories']} token spans ({MI['removed_tokens']:,} tokens, each verified token-identical "
      f"to its evaluation story) that are copies of old-evaluation-set stories, and rebuilds the index / the count tables from the remaining {MI['tokens_left']:,} tokens. "
      "The network weights are the same checkpoint; only the index differs. Bits/byte, with copies -> without copies.")
    w("")
    w("| Model | in train, copy in index (552 stories) | change | in train, copy beyond 260M (50) | not in train (1,289) | old set, all | clean set, all | published 1M minus model on the 552 stories: with -> without copies |")
    w("|---|---|---|---|---|---|---|---|")
    for r, q in MR:
        g = lambda grp, st="old": f"{r[st][grp][BPB]:.3f} -> {q[st][grp][BPB]:.3f}"
        adv = "-" if ref is None else (f"{ref['old']['in_train_copy_in_index'][BPB] - r['old']['in_train_copy_in_index'][BPB]:+.3f} -> "
                                        f"{ref['old']['in_train_copy_in_index'][BPB] - q['old']['in_train_copy_in_index'][BPB]:+.3f}")
        w(f"| {r['model']} | {g('in_train_copy_in_index')} | {q['old']['in_train_copy_in_index'][BPB] - r['old']['in_train_copy_in_index'][BPB]:+.3f} | {g('in_train_copy_in_unused')} | "
          f"{g('not_in_train')} | {g('all')} | {g('all', 'clean')} | {adv} |")
    w("")
if T:
    w("## Decoding speed, one session, interleaved rounds (cloud CPU child container, NOT target hardware; one thread)")
    w("")
    for tn, tv in T.items():
        wt = tv["workload_tf"]
        w(f"Run `{tn}` ({tv['machine']}): {tv['rounds']} rounds, every configuration once per round in rotated order; "
          f"{tv.get('cores_busy_during_rounds_system_wide', float('nan')):.2f} cores busy system-wide during the rounds (1.00 = this process alone). "
          f"TF = teacher-forced over the same {wt['utf8_bytes']:,} evaluation bytes (first {wt['stories']} clean stories; s64 = the scored configuration of ours, s128 = no re-reading, not scored). "
          f"FR = free-running greedy, {tv['workload_fr']['new_tokens']} new tokens after a {tv['workload_fr']['prompt_tokens']}-token prompt, {tv['workload_fr']['prompts']} prompts (bytes of each model's own continuation).")
        w("")
        w("| Configuration | workload | tokens/s best | tokens/s median | bytes/s best | bytes/s median | tail per token | core steps per token | multiply-adds per byte |")
        w("|---|---|---|---|---|---|---|---|---|")
        for cn, cv in tv["configs"].items():
            w(f"| {cn.rsplit('|', 1)[0].replace('|', ', ')}{' (APPROXIMATE)' if cv.get('approximate') else ''} | {cn.rsplit('|', 1)[1]} | {cv['tokens_per_s_best']:,.0f} | {cv['tokens_per_s_median']:,.0f} | "
              f"{cv['bytes_per_s_best']:,.0f} | {cv['bytes_per_s_median']:,.0f} | {cv['tail_evaluations_per_prediction']:.3f} | {cv['core_steps_per_prediction']:.2f} | {cv['madds_per_byte'] / 1e3:,.0f}k |")
        w("")
# ---- speed ratios, per round (both configurations of a pair are measured in the same round) --------------------------
import statistics


def ratio(tv, a, b):
    ca, cb = tv["configs"].get(a), tv["configs"].get(b)
    if not ca or not cb:
        return None
    pr = [(ca["utf8_bytes"] / x) / (cb["utf8_bytes"] / y) for x, y in zip(ca["seconds"], cb["seconds"])]
    return {"numerator": a, "denominator": b, "bytes_per_s_ratio_best_over_best": ca["bytes_per_s_best"] / cb["bytes_per_s_best"],
            "bytes_per_s_ratio_median_over_median": ca["bytes_per_s_median"] / cb["bytes_per_s_median"],
            "per_round_ratio_median": statistics.median(pr), "per_round_ratio_min": min(pr), "per_round_ratio_max": max(pr),
            "tokens_per_s_ratio_best_over_best": ca["tokens_per_s_best"] / cb["tokens_per_s_best"],
            "madds_per_byte_ratio_denominator_over_numerator": cb["madds_per_byte"] / ca["madds_per_byte"]}


RAT = {}
for tn, tv in T.items():
    rr = []
    escs = sorted({c.split("|")[0] for c in tv["configs"] if "|exact|" in c})
    fulls = sorted({c.split("|")[0] for c in tv["configs"] if "|full|" in c})
    for wl in ("TF_s64", "TF_s128", "FR"):
        dw = "TF" if wl.startswith("TF") else "FR"
        for e in escs:
            for eng in ("ref", "fast_int8screen"):
                for dn in ("dense_1M", "dense_3M"):
                    rr.append((f"{e}|exact|{eng}|{wl}", f"{dn}|{dw}"))
                for fu in fulls:
                    rr.append((f"{e}|exact|{eng}|{wl}", f"{fu}|full|{eng}|{wl}"))
            for eng in ("ref", "fast_int8screen"):
                rr.append((f"{e}|headonly|{eng}|{wl}", f"dense_1M|{dw}"))
            rr.append((f"{e}|exact|fast_int8screen|{wl}", f"{e}|exact|ref|{wl}"))
        for fu in fulls:
            for eng in ("ref", "fast_int8screen"):
                rr.append((f"{fu}|full|{eng}|{wl}", f"dense_1M|{dw}"))
    RAT[tn] = [x for x in (ratio(tv, a, b) for a, b in rr) if x]
S["speed_ratios"] = RAT
json.dump(S, open(os.path.join(R_, "exp06_summary_clean.json"), "w"), indent=1)
if RAT:
    w("## Speed ratios within one session (bytes/s of the first configuration / bytes/s of the second)")
    w("")
    w("TF pairs are over the same bytes. \"per round\" = the ratio formed inside each round, then the median and the range over the rounds; "
      "the last column is the analytic multiply-add ratio for the same workload. s64 = the scored configuration of ours; s128 and FR do not re-read context (ours then spends one core step per token).")
    w("")
    for tn, rows_ in RAT.items():
        w(f"Run `{tn}`:")
        w("")
        w("| faster configuration | reference configuration | best / best | median / median | per round: median (min - max) | multiply-adds per byte, reference / faster |")
        w("|---|---|---|---|---|---|")
        nm = lambda c: c.replace("|", ", ")
        for x in rows_:
            w(f"| {nm(x['numerator'])}{' (APPROXIMATE)' if 'headonly' in x['numerator'] else ''} | {nm(x['denominator'])} | {x['bytes_per_s_ratio_best_over_best']:.2f}x | {x['bytes_per_s_ratio_median_over_median']:.2f}x | "
              f"{x['per_round_ratio_median']:.2f}x ({x['per_round_ratio_min']:.2f} - {x['per_round_ratio_max']:.2f}) | {x['madds_per_byte_ratio_denominator_over_numerator']:.2f}x |")
        w("")
d1 = by.get("dense_1M")
o1 = by.get("clean_esc64_prior")
if d1 and o1:
    c1, out1 = d1["madds_per_token_core"], d1["madds_per_token_output"]
    oc, tr = o1["madds_per_token_core"], o1["tail_rate_teacher_forced_clean_all"]
    eq = c1 + V * 64
    two = oc + 65 * 128 + tr * V * 128
    two2 = 2 * oc + 65 * 128 + tr * V * 128
    S["analytic_multiply_add_split"] = {
        "published_1M_core": c1, "published_1M_output_50257x64": out1, "published_1M_total": c1 + out1,
        "hypothetical_1M_style_core_with_8192_token_output": eq, "ours_core_per_step": oc, "ours_head_65x128": 65 * 128,
        "ours_tail_8192x128": V * 128, "ours_tail_rate_teacher_forced_clean_all": tr,
        "ours_two_level_one_core_step_per_token": two, "ours_two_level_long_text_two_core_steps_per_token": two2,
        "ours_full_softmax_one_core_step": oc + V * 128, "ours_full_softmax_long_text": 2 * oc + V * 128,
        "ratio_published_1M_over_ours_one_core_step": (c1 + out1) / two, "ratio_published_1M_over_ours_long_text": (c1 + out1) / two2,
        "factor_from_vocabulary_50257_vs_8192_at_the_1M_core": (c1 + out1) / eq,
        "factor_left_at_equal_vocabulary_one_core_step": eq / two, "factor_left_at_equal_vocabulary_long_text": eq / two2,
        "note": "per token, not per byte (ours 4.20 bytes/token, GPT-2 BPE 4.14 on the clean set); attention over the cache ignored"}
    json.dump(S, open(os.path.join(R_, "exp06_summary_clean.json"), "w"), indent=1)
    w("## Where the multiply-adds go (analytic, per token)")
    w("")
    w("| | core | output layer | total | published 1M / this |")
    w("|---|---|---|---|---|")
    w(f"| Published TinyStories-1M | {c1:,} | {out1:,} (50,257 x 64) | {c1 + out1:,} | 1.00x |")
    w(f"| The same core with an 8,192-token output (hypothetical, not trained, quality unknown) | {c1:,} | {V * 64:,} | {eq:,} | {(c1 + out1) / eq:.2f}x |")
    w(f"| Ours two-level, one core step per token (generation within 128 tokens) | {oc:,} | {65 * 128:,} + {tr:.3f} x {V * 128:,} | {two:,.0f} | {(c1 + out1) / two:.2f}x |")
    w(f"| Ours two-level, long text in the scored configuration (two core steps per token) | {2 * oc:,} | same | {two2:,.0f} | {(c1 + out1) / two2:.2f}x |")
    w(f"| Ours full softmax, one core step / long text | {oc:,} / {2 * oc:,} | {V * 128:,} | {oc + V * 128:,} / {2 * oc + V * 128:,} | {(c1 + out1) / (oc + V * 128):.2f}x / {(c1 + out1) / (2 * oc + V * 128):.2f}x |")
    w("")
    w(f"The published 1M model's core costs exactly what ours costs per step ({c1:,}); {100 * out1 / (c1 + out1):.0f}% of its arithmetic is the 50,257-token output product. "
      f"Of the {(c1 + out1) / two:.2f}x per-token ratio, {(c1 + out1) / eq:.2f}x is the vocabulary (50,257 against 8,192 at the same core) and {eq / two:.2f}x is the two-level head against a plain "
      f"8,192-token output; on long text in the scored configuration the second factor is {eq / two2:.2f}x. (tail rate {tr:.3f} = teacher-forced, whole clean set.)")
    w("")
open(os.path.join(R_, "reference_table_clean.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
