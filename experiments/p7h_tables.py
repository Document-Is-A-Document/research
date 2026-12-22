"""p7h: collect the results of task p7 into markdown tables (printed) and results/p7_summary.json.

  python experiments/p7h_tables.py
Reads results/p7_replay_<T>_test.json, p7_tree_<T>.json, p7_tiny_*.json, p7_loop_*.json, p7_verbatim.json,
p7_dense_agreement_*.json, p7_layout_check_*.json, p7_prompt_flags.json: whatever exists. Nothing is computed here except
ratios of numbers that are in those files. Headline subset: prompts from CLEAN stories (not verbatim in the train file).
"""
import glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TARGETS = ("28M", "8M", "3M")


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


rep = {t: load(f"p7_replay_{t}_test.json") for t in TARGETS}
rep = {t: (r if r and "subsets" in r else None) for t, r in rep.items()}      # files of the first (pre-notice) format are skipped
tree = {t: load(f"p7_tree_{t}.json") for t in TARGETS}
S = {"tokens_per_pass_k16": {}, "agreement": {}, "alpha": {}, "loop": {}, "trees": {}}


def find(R, name, k, sub):
    """entry for a drafter / combination / parallel / dev-selected rule in a replay file."""
    if R is None:
        return None
    for sec in ("single", "combos", "parallel"):
        e = R[sec].get(name, {}).get(sub, {}).get(str(k))
        if e:
            return e
    return R.get("selected_on_dev", {}).get("n0", {}).get(name, {}).get(sub, {}).get(str(k))


def c(e, d=2):
    return "—" if e is None else f"{e['tokens_per_pass']:.{d}f}"


rows = [("none (plain greedy)", "none (plain greedy)"),
        ("(a) prompt lookup (context)", "context"),
        ("(b) human text, 1e6 tokens", "human_1e6"), ("(b) human text, 1e7 tokens", "human_1e7"),
        ("(b) human text, 1e8 tokens", "human_1e8"), ("(b) human text, whole train file (4.64e8 tokens)", "human_all"),
        ("(a+b) human text (whole file) + context", "human_all+context"),
        ("(c) target's own outputs, first 16,384 prompts (when more exist)", "self_16384"), ("(c) target's own outputs, all prompts generated (28M: 51,456; 8M, 3M: 16,384)", "self"),
        ("(a+c) own outputs + context", "self+context"),
        ("(a+b+c) own outputs + human text + context", "self+human_all+context"),
        ("(d) tiny two-level model", "tiny"), ("(d) tiny model, head-only drafts", "tinyho"),
        ("(e) tiny model trained for agreement (16,384 documents)", "tinyA"),
        ("(e+) the same, trained on 51,456 documents (28M only)", "tinyA_65k"),
        ("(f) own outputs + context if match order >= n0, else (d)", "self+context>=n0|tiny"),
        ("(f) context if match order >= n0, else (e)", "context>=n0|tinyA"),
        ("(f) own outputs + context if >= n0, else (e)", "self+context>=n0|tinyA"),
        ("(f) own + human + context if >= n0, else (e)", "self+human_all+context>=n0|tinyA"),
        ("(f) own outputs + context if >= n0, else (e+)", "self+context>=n0|tinyA_65k"),
        ("2 drafts per pass: (d) and its second choice", "tiny x2"),
        ("2 drafts per pass: (e) and its second choice", "tinyA x2"),
        ("2 drafts per pass: own outputs + context, (e)", "self+context || tinyA"),
        ("3 drafts per pass: own outputs + context, (e) x2", "self+context || tinyA x2"),
        ("3 drafts per pass: own + human + context, (e) x2", "self+human_all+context || tinyA x2"),
        ("2 drafts per pass: (e+) and its second choice", "tinyA_65k x2"),
        ("3 drafts per pass: own outputs + context, (e+) x2", "self+context || tinyA_65k x2"),
        ("3 drafts per pass: own + human + context, (e+) x2", "self+human_all+context || tinyA_65k x2")]

for t in TARGETS:
    if rep[t]:
        print(f"Prompt subsets, target {t}: " + ", ".join(f"{s} {v['prompts']} prompts / {v['tokens']:,} tokens" for s, v in rep[t]["subsets"].items())
              + f"; own-output documents: {rep[t]['own_output_documents']:,}")
for sub, title in (("clean", "CLEAN prompts (headline)"), ("strict", "STRICT prompts (clean, no near-duplicate story, prompt not among the own-output prompts)"),
                   ("memorised", "MEMORISED prompts (source story verbatim in the train file)")):
    print(f"\n### Tokens per target weight pass, draft length k = 16, {title}\n")
    print("| Drafter | target 28M | 95% CI | target 8M | 95% CI | target 3M | 95% CI | 28M: mean accepted L | 28M: passes accepting nothing |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, name in rows:
        es = [find(rep[t], name, 16, sub) for t in TARGETS]
        if all(e is None for e in es):
            continue
        n0s = [rep[t]["selected_on_dev"]["n0"][name][sub]["16"]["n0"] if rep[t] and sub in rep[t].get("selected_on_dev", {}).get("n0", {}).get(name, {}) else None for t in TARGETS]
        lab = label + (f" (n0 = {'/'.join('-' if x is None else str(x) for x in n0s)})" if any(x is not None for x in n0s) else "")
        cells = []
        for e in es:
            cells += [c(e), "—" if e is None or not e.get("tokens_per_pass_ci95") else f"{e['tokens_per_pass_ci95'][0]:.2f}–{e['tokens_per_pass_ci95'][1]:.2f}"]
        e0 = es[0]
        print(f"| {lab} | " + " | ".join(cells) + " | " + ("—" if e0 is None else f"{e0['mean_accepted_L']:.2f}") + " | "
              + ("—" if e0 is None else f"{100 * e0['frac_passes_L0']:.0f}%") + " |")
        S["tokens_per_pass_k16"].setdefault(sub, {})[name] = {t: (e["tokens_per_pass"] if e else None) for t, e in zip(TARGETS, es)}

for t in TARGETS:
    if rep[t] is None:
        continue
    print(f"\n### Target {t}: tokens per pass by draft length, clean prompts\n")
    print("| Drafter | k = 4 | k = 8 | k = 16 | k = 32 | drafted positions per pass (k = 16) |")
    print("|---|---|---|---|---|---|")
    for label, name in rows[1:]:
        es = [find(rep[t], name, k, "clean") for k in (4, 8, 16, 32)]
        if all(e is None for e in es):
            continue
        print(f"| {label} | " + " | ".join(c(e, 3) for e in es) + f" | {es[2]['drafted_positions_per_pass']:.1f} |")

print("\n### Per-token agreement of the tiny model's greedy token with the target's greedy token (teacher-forced along the target's output)\n")
print("| Target | drafter | clean | strict | memorised | clean, ordinary tokens only | 1/(1-p), clean | measured tokens/pass k = 32, clean | second choice right when first is wrong (clean) | first or second right (clean) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for t in TARGETS:
    if rep[t] is None:
        continue
    for tn, a in rep[t]["agreement"].items():
        g = lambda s, f="top1_agreement_all_positions": (f"{100 * a[s][f]:.1f}%" if s in a and f in a[s] else "—")
        m = rep[t]["single"][tn]["clean"]["32"]["tokens_per_pass"]
        print(f"| {t} | {tn} | {g('clean')} | {g('strict')} | {g('memorised')} | {g('clean', 'top1_agreement_ordinary_tokens')} | "
              f"{a['clean']['independence_limit_1_over_1_minus_p']:.2f} | {m:.2f} | {g('clean', 'second_choice_right_when_first_is_wrong')} | {g('clean', 'first_or_second_choice_right')} |")
        S["agreement"].setdefault(t, {})[tn] = {s: a[s]["top1_agreement_all_positions"] for s in a}
    da = load(f"p7_dense_agreement_{t}.json")
    if da and "parts" in da:
        for sm, a in da["drafters"].items():
            g = lambda s, f="top1_agreement_all_positions": (f"{100 * a[s][f]:.1f}%" if s in a else "—")
            print(f"| {t} | published {sm} (NOT free: {a['madds_per_token'] / 1e6:.1f}M multiply-adds per token) | {g('clean')} | — | {g('memorised')} | "
                  f"{g('clean', 'top1_agreement_ordinary_tokens')} | {a['clean']['independence_limit_1_over_1_minus_p']:.2f} | not replayed | — | — |")

print("\n### Predicted lossless wall-clock ratio, tokens / (passes + alpha * drafted positions), free drafts, clean prompts; policy (n0, confidence cut tau, k) chosen on the clean dev prompts\n")
print("| Target | drafter family | alpha = 0.02 | alpha = 0.05 | alpha = 0.1 | alpha = 0.2 |")
print("|---|---|---|---|---|---|")
for t in TARGETS:
    if rep[t] is None or "selected_on_dev" not in rep[t]:
        continue
    for key, g in rep[t]["selected_on_dev"]["alpha"].items():
        if key not in ("context", "human_all+context", "self+context", "tiny", "tinyA", "tinyA_65k", "self+context>=n0|tinyA", "self+context>=n0|tinyA_65k"):
            continue
        cells = []
        for a in ("0.02", "0.05", "0.1", "0.2"):
            e = g["clean"][a]
            par = ", ".join(f"{x}={e[x]}" for x in ("n0", "tau", "k") if e.get(x))
            cells.append(f"{e['predicted_speed_ratio']:.2f} ({par}; {e['drafted_positions_per_pass']:.1f} drafted/pass)")
        print(f"| {t} | {key} | " + " | ".join(cells) + " |")
        S["alpha"].setdefault(t, {})[key] = {a: {s: g[s][a]["predicted_speed_ratio"] for s in g} for a in ("0.02", "0.05", "0.1", "0.2")}

print("\n### Store-size scaling (k = 16): tokens per pass, store alone\n")
for t in TARGETS:
    if rep[t] is None:
        continue
    for fam, by in rep[t].get("scaling", {}).items():
        for s in ("clean", "strict", "memorised"):
            if s not in by:
                continue
            sc = by[s]
            pts = "; ".join(f"{p['store_tokens']:.3g}: {p['alone_k16']:.3f}" for p in sc["points"])
            fit = sc["linear_fit"].get("alone_k16", {})
            print(f"- {t}, {fam} store, {s} prompts — {pts}. Slope {fit.get('tokens_per_pass_per_decade', float('nan')):.3f} tokens/pass per decade of store tokens.")

print("\n### Tree speculation (offline replay from rank sequences): tokens per target pass, clean prompts\n")
for t in TARGETS:
    if tree[t] is None:
        continue
    T = tree[t]
    print(f"**Target {t}** (clean prompts: {T['subsets'].get('clean')}; fitted trees: {T['fit_on']}; chain check against the single-chain replay all equal: {T['chain_check_all_equal']})\n")
    for key, byN in T["trees"].items():
        rd = T["rank_distribution"][key]
        print(f"Drafter `{key}`: target's token is rank 1 / in top 2 / 4 / 8 / 16: " + " / ".join(f"{100 * x:.1f}%" for x in rd["cumulative_top_1_2_4_8_16"]) + "\n")
        shapes = ["chain", "2 chains", "4 chains", "comb2", "binary", "fitted on dev"]
        print("| nodes N | " + " | ".join(shapes) + " | fitted: 95% CI | STRICT prompts: chain | STRICT: tree fitted on strict dev | MEMORISED: chain | MEMORISED: tree fitted on strict dev | fitted, clean: predicted ratio at alpha = 0.02 / 0.05 / 0.1 |")
        print("|---|" + "---|" * (len(shapes) + 6))
        for N, bs in byN.items():
            f = bs["fitted on dev"]; fs = bs.get("fitted on strict dev", {})
            print(f"| {N} | " + " | ".join(c(bs[sh]["clean"], 2) if sh in bs else "—" for sh in shapes)
                  + f" | {f['clean']['tokens_per_pass_ci95'][0]:.2f}–{f['clean']['tokens_per_pass_ci95'][1]:.2f} | " + c(bs["chain"].get("strict")) + " | " + c(fs.get("strict"))
                  + " | " + c(bs["chain"].get("memorised")) + " | " + c(fs.get("memorised")) + " | " + " / ".join(f"{f['clean']['speed_ratio_alpha'][a]:.2f}" for a in ("0.02", "0.05", "0.1")) + " |")
            S["trees"].setdefault(t, {}).setdefault(key, {})[N] = {sh: bs[sh]["clean"]["tokens_per_pass"] for sh in bs}
        print()

print("\n### The real loop (PyTorch, one thread; cloud CPU child container, not target hardware)\n")
for f in sorted(glob.glob(os.path.join(RES, "p7_loop_*.json"))):
    L = json.load(open(f))
    tag = os.path.basename(f)[8:-5]
    print(f"**{tag}** — drafter `{L['drafter']}`" + (f", confidence cut tau = {L['confidence_cut_tau']}" if L.get("confidence_cut_tau") else "")
          + f"; prompts {L.get('prompts')}")
    for k, e in L.get("exactness", {}).items():
        if k == "greedy_k0":
            print(f"- baseline loop (k = 0) vs reference: {e['prompts'] - e['prompts_differing_from_reference']} of {e['prompts']} prompts identical")
        else:
            bs = e.get("by_subset", {})
            print(f"- k = {k}: {e['prompts'] - e['prompts_differing_from_reference']} of {e['prompts']} prompts identical to the reference; "
                  + "; ".join(f"{s}: passes {v['passes']:,} (replay {v['replay_passes']:,}), tokens/pass {v['tokens_per_pass']:.3f}, pass counts equal the replay on identical prompts: {v['passes_equal_replay_on_identical_prompts']}"
                              for s, v in bs.items()))
            for d in e["differences"]:
                print(f"    - prompt {d['prompt']} ({'clean' if d.get('clean') else 'memorised'}) position {d['position']}: reference margin {d['reference_margin_there']}, "
                      f"top-1 minus top-2 in a full pass {d['top1_minus_top2_full_pass']:.2e}, loop token is the target's {'runner-up' if d['loop_token'] in d['top3_tokens_full_pass'][:2] else 'other token'}")
    for s, tv in L.get("timing", {}).items():
        print(f"\n{s} prompts ({tv['prompts']}):\n")
        print("| config | tok/s (best round) | all rounds | speed-up vs plain greedy | if drafting were free | tokens/pass | drafted/pass | draft ms/pass | target ms/pass |")
        print("|---|---|---|---|---|---|---|---|---|")
        for cfg, e in tv.items():
            if cfg == "prompts":
                continue
            b = e["best_of_rounds"]
            print(f"| {cfg} | {b['tok_per_s']:.1f} | {', '.join(f'{x:.1f}' for x in e['all_rounds_tok_per_s'])} | "
                  + (f"{e['wall_clock_speedup_vs_plain_greedy_same_session']:.2f}x | {e['speedup_if_drafting_were_free']:.2f}x" if "wall_clock_speedup_vs_plain_greedy_same_session" in e else "1 | 1")
                  + f" | {e['tokens_per_pass']:.2f} | {e['drafted_positions_per_pass']:.1f} | {1e3 * e['draft_seconds_per_pass']:.2f} | {1e3 * e['target_seconds_per_pass']:.2f} |")
        S["loop"].setdefault(tag, {})[s] = {cfg: {"tok_per_s": e["best_of_rounds"]["tok_per_s"], "speedup": e.get("wall_clock_speedup_vs_plain_greedy_same_session", 1.0)}
                                           for cfg, e in tv.items() if cfg != "prompts"}
    if L.get("alpha_by_k"):
        print("\nalpha (marginal cost of a verified position relative to a one-position pass): " + ", ".join(f"k={k}: {v:.3f}" for k, v in L["alpha_by_k"].items())
              + "; pass seconds: " + ", ".join(f"{k}: {1e3 * v:.2f} ms" for k, v in L["pass_seconds_by_k"].items()))
        S["loop"].setdefault(tag, {})["alpha_by_k"] = L["alpha_by_k"]
    print()

V = load("p7_verbatim.json")
if V:
    print("\n### Verbatim reproduction of train text (runs of >= 32 tokens found in the raw train file), test + extra prompts\n")
    print("| Continuation | subset | prompts | prompts with a verbatim run >= 32 | continuation tokens inside such runs | prompt + whole continuation verbatim | mean longest run |")
    print("|---|---|---|---|---|---|---|")
    for name, by in V["results"].items():
        for s, e in by.get("test+extra", {}).items():
            if s == "all":
                continue
            print(f"| {name} | {s} | {e['prompts']} | {100 * e['prompts_with_run_ge_32']:.1f}% | {100 * e['tokens_in_runs_ge_32']:.1f}% | {100 * e['prompts_fully_verbatim']:.1f}% | {e['mean_longest_run']:.1f} |")
    S["verbatim"] = {n: by.get("test+extra") for n, by in V["results"].items()}

lc = [load(f"p7_layout_check_{m}.json") for m in ("1M", "3M", "8M", "28M", "33M")]
if any(lc):
    print("\n### Layout check: published models on w7's 1,891 evaluation stories (all stories, contaminated set) in the file layout (one NL between paragraphs) and in their own layout (NL NL)\n")
    print("| Model | bits/byte, file layout (as w7) | bits/byte, model's layout | difference | mean bits of the token after a single NL | after NL NL | top-1 file / own |")
    print("|---|---|---|---|---|---|---|")
    for m, r in zip(("1M", "3M", "8M", "28M", "33M"), lc):
        if r:
            a, b = r["file_layout_single_newline"], r["target_layout_double_newline"]
            print(f"| {m} | {a['bits_per_byte_original_bytes']:.3f} | {b['bits_per_byte_original_bytes']:.3f} | {r['bits_per_byte_file_minus_target_layout']:.3f} | "
                  f"{a['mean_bits_of_the_token_after_a_newline_run']:.2f} | {b['mean_bits_of_the_token_after_a_newline_run']:.2f} | {100 * a['top1']:.1f}% / {100 * b['top1']:.1f}% |")
            S.setdefault("layout_check", {})[m] = {"file": a["bits_per_byte_original_bytes"], "model_layout": b["bits_per_byte_original_bytes"]}
json.dump(S, open(os.path.join(RES, "p7_summary.json"), "w"), indent=1)
