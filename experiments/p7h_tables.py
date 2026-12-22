"""p7h: collect the results of task p7 into markdown tables (printed) and results/p7_summary.json.

  python experiments/p7h_tables.py
Reads results/p7_replay_<T>_test.json (and _dev), p7_tiny_*.json, p7_loop_*.json, p7_selfgen_*.json,
p7_dense_agreement_*.json, p7_layout_check_*.json: whatever exists. Nothing is computed here except ratios of numbers
that are in those files.
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TARGETS = ("28M", "8M", "3M")


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


rep = {t: load(f"p7_replay_{t}_test.json") for t in TARGETS}
dev = {t: load(f"p7_replay_{t}_dev.json") for t in TARGETS}
S = {"tokens_per_pass": {}, "agreement": {}, "alpha": {}, "loop": {}}


def cell(e, digits=2):
    return "—" if e is None else f"{e['tokens_per_pass']:.{digits}f}"


def find(R, name, k):
    """entry for a drafter / combination / parallel name in a replay file."""
    if R is None:
        return None
    for sec in ("single", "combos", "parallel"):
        if name in R[sec] and str(k) in R[sec][name]:
            return R[sec][name][str(k)]
    sel = R.get("selected_on_dev", {}).get("n0", {})
    if name in sel and str(k) in sel[name]:
        return sel[name][str(k)]
    return None


rows = [("none (plain greedy)", "none (plain greedy)"),
        ("(a) prompt lookup (context)", "context"),
        ("(b) human text, 1e6 tokens", "human_1e6"), ("(b) human text, 1e7 tokens", "human_1e7"),
        ("(b) human text, 1e8 tokens", "human_1e8"), ("(b) human text, whole train file (4.64e8)", "human_all"),
        ("(a+b) human text (whole file) + context", "human_all+context"),
        ("(c) target's own outputs", "self"), ("(a+c) own outputs + context", "self+context"),
        ("(a+b+c) own outputs + human text + context", "self+human_all+context"),
        ("(d) tiny two-level model", "tiny"), ("(d) tiny model, head-only drafts", "tinyho"),
        ("(e) tiny model trained for agreement", "tinyA"),
        ("(f) context if match order >= n0, else (d)", "context>=n0|tiny"),
        ("(f) own outputs + context if >= n0, else (d)", "self+context>=n0|tiny"),
        ("(f) own + human + context if >= n0, else (d)", "self+human_all+context>=n0|tiny"),
        ("(f) context if >= n0, else (e)", "context>=n0|tinyA"),
        ("(f) own outputs + context if >= n0, else (e)", "self+context>=n0|tinyA"),
        ("(f) own + human + context if >= n0, else (e)", "self+human_all+context>=n0|tinyA"),
        ("2 drafts in parallel: (d) and its second choice", "tiny x2"),
        ("2 drafts in parallel: (e) and its second choice", "tinyA x2"),
        ("2 drafts in parallel: own outputs + context, (e)", "self+context || tinyA"),
        ("3 drafts in parallel: own outputs + context, (e) x2", "self+context || tinyA x2"),
        ("3 drafts in parallel: own + human + context, (e) x2", "self+human_all+context || tinyA x2")]

print("\n### Tokens emitted per target weight pass (test prompts), draft length k = 16\n")
print("| Drafter | " + " | ".join(f"target {t}" for t in TARGETS) + " | 28M: 95% CI | 28M: mean accepted L | 28M: passes accepting nothing | 28M: drafted positions per pass |")
print("|---|" + "---|" * (len(TARGETS) + 4))
for label, name in rows:
    es = [find(rep[t], name, 4 if name.startswith("none") else 16) for t in TARGETS]
    if all(e is None for e in es):
        continue
    e0 = es[0]
    extra = ["—"] * 4 if e0 is None else [f"{e0['tokens_per_pass_ci95'][0]:.2f}–{e0['tokens_per_pass_ci95'][1]:.2f}", f"{e0['mean_accepted_L']:.2f}",
                                          f"{100 * e0['frac_passes_L0']:.0f}%", f"{e0['drafted_positions_per_pass']:.1f}"]
    n0s = [rep[t]["selected_on_dev"]["n0"][name]["16"]["n0"] if rep[t] and name in rep[t].get("selected_on_dev", {}).get("n0", {}) else None for t in TARGETS]
    lab = label + (f" (n0 = {'/'.join('-' if x is None else str(x) for x in n0s)}, chosen on dev)" if any(x is not None for x in n0s) else "")
    print(f"| {lab} | " + " | ".join(cell(e) for e in es) + " | " + " | ".join(extra) + " |")
    S["tokens_per_pass"][name] = {t: (e["tokens_per_pass"] if e else None) for t, e in zip(TARGETS, es)}

for t in TARGETS:
    if rep[t] is None:
        continue
    print(f"\n### Target {t}: tokens per pass by draft length (test prompts, {rep[t]['tokens']:,} tokens, {rep[t]['prompts']} prompts)\n")
    print("| Drafter | k = 4 | k = 8 | k = 16 | k = 32 | passes accepting nothing (k = 16) |")
    print("|---|---|---|---|---|---|")
    for label, name in rows[1:]:
        es = [find(rep[t], name, k) for k in (4, 8, 16, 32)]
        if all(e is None for e in es):
            continue
        print(f"| {label} | " + " | ".join(cell(e, 3) for e in es) + f" | {100 * es[2]['frac_passes_L0']:.0f}% |")

print("\n### Per-token agreement of the tiny model's greedy token with the target's greedy token (teacher-forced along the target's output, test prompts)\n")
print("| Target | drafter | all positions | ordinary tokens | 1/(1-p) | measured tokens/pass k = 32 | second choice right when the first is wrong | first or second right |")
print("|---|---|---|---|---|---|---|---|")
for t in TARGETS:
    if rep[t] is None:
        continue
    for tn, a in rep[t]["agreement"].items():
        m = rep[t]["single"][tn]["32"]["tokens_per_pass"]
        print(f"| {t} | {tn} | {100 * a['top1_agreement_all_positions']:.1f}% | {100 * a['top1_agreement_ordinary_tokens']:.1f}% | "
              f"{a['independence_limit_1_over_1_minus_p']:.2f} | {m:.2f} | "
              + (f"{100 * a['second_choice_right_when_first_is_wrong']:.1f}% | {100 * a['first_or_second_choice_right']:.1f}% |" if "first_or_second_choice_right" in a else "— | — |"))
        S["agreement"].setdefault(t, {})[tn] = a["top1_agreement_all_positions"]
    da = load(f"p7_dense_agreement_{t}.json")
    if da:
        for sm, a in da["drafters"].items():
            print(f"| {t} | published {sm} (not free: {a['madds_per_token'] / 1e6:.1f}M multiply-adds per token) | {100 * a['top1_agreement_all_positions']:.1f}% | "
                  f"{100 * a['top1_agreement_ordinary_tokens']:.1f}% | {a['independence_limit_1_over_1_minus_p']:.2f} | not replayed | — | — |")

print("\n### Predicted lossless wall-clock ratio T / (passes + alpha * drafted positions), free drafts; policy (rule, n0, confidence cut tau, k) chosen on dev, value on test\n")
print("| Target | drafter family | alpha = 0.02 | alpha = 0.05 | alpha = 0.1 | alpha = 0.2 |")
print("|---|---|---|---|---|---|")
for t in TARGETS:
    if rep[t] is None or "selected_on_dev" not in rep[t]:
        continue
    for key, g in rep[t]["selected_on_dev"]["alpha"].items():
        if key not in ("context", "human_all+context", "self+context", "tiny", "tinyA", "self+context>=n0|tiny", "self+context>=n0|tinyA",
                       "self+human_all+context>=n0|tinyA"):
            continue
        cells = []
        for a in ("0.02", "0.05", "0.1", "0.2"):
            e = g[a]
            par = ", ".join(f"{x}={e[x]}" for x in ("n0", "tau", "k") if x in e and not (x == "n0" and e[x] == 0))
            cells.append(f"{e['predicted_speed_ratio']:.2f} ({par}; {e['drafted_positions_per_pass']:.1f} drafted/pass)")
        print(f"| {t} | {key} | " + " | ".join(cells) + " |")
        S["alpha"].setdefault(t, {})[key] = {a: g[a]["predicted_speed_ratio"] for a in g}

print("\n### Store-size scaling (test prompts, k = 16)\n")
for t in TARGETS:
    if rep[t] is None:
        continue
    for fam, sc in rep[t].get("scaling", {}).items():
        pts = "; ".join(f"{p['store_tokens']:.3g} tokens: {p['alone_k16']:.3f}" + (f" (+context {p['with_context_k16']:.3f})" if "with_context_k16" in p else "") for p in sc["points"])
        fit = sc["linear_fit"].get("alone_k16", {})
        print(f"- {t}, {fam}: {pts}. Slope {fit.get('tokens_per_pass_per_decade', float('nan')):.3f} tokens/pass per decade of store.")

print("\n### The real loop (PyTorch, one thread; cloud CPU child container, not target hardware)\n")
for f in sorted(glob.glob(os.path.join(RES, "p7_loop_*.json"))):
    L = json.load(open(f))
    tag = os.path.basename(f)[8:-5]
    print(f"**{tag}** drafter `{L['drafter']}`" + (f", confidence cut tau = {L['confidence_cut_tau']}" if L.get("confidence_cut_tau") else ""))
    if L.get("exactness"):
        for k, e in L["exactness"].items():
            if k == "greedy_k0":
                print(f"- baseline loop (k = 0) vs reference: {e['prompts'] - e['prompts_differing_from_reference']} of {e['prompts']} prompts identical")
            else:
                print(f"- k = {k}: {e['prompts'] - e['prompts_differing_from_reference']} of {e['prompts']} prompts identical to the reference; passes {e['passes']:,} "
                      f"(replay {e['replay_passes']:,}); tokens/pass {e['tokens_per_pass']:.3f} (replay {e['replay_tokens_per_pass']:.3f}); "
                      f"identical prompts whose pass count differs from the replay: {e['identical_prompts_with_pass_count_different_from_replay']}")
    if L.get("timing"):
        print("\n| config | tok/s (best round) | all rounds | speed-up vs plain greedy | if drafting were free | tokens/pass | drafted/pass | draft ms/pass | target ms/pass |")
        print("|---|---|---|---|---|---|---|---|---|")
        for c, e in L["timing"].items():
            b = e["best_of_rounds"]
            print(f"| {c} | {b['tok_per_s']:.1f} | {', '.join(f'{x:.1f}' for x in e['all_rounds_tok_per_s'])} | "
                  + (f"{e['wall_clock_speedup_vs_plain_greedy_same_session']:.2f}x | {e['speedup_if_drafting_were_free']:.2f}x" if "wall_clock_speedup_vs_plain_greedy_same_session" in e else "1 | 1")
                  + f" | {e['tokens_per_pass']:.2f} | {e['drafted_positions_per_pass']:.1f} | {1e3 * e['draft_seconds_per_pass']:.2f} | {1e3 * e['target_seconds_per_pass']:.2f} |")
        print("\nalpha (marginal cost of a verified position / one-position pass): " + ", ".join(f"k={k}: {v:.3f}" for k, v in L.get("alpha_by_k", {}).items()))
        S["loop"][tag] = {c: {"tok_per_s": e["best_of_rounds"]["tok_per_s"], "speedup": e.get("wall_clock_speedup_vs_plain_greedy_same_session", 1.0)} for c, e in L["timing"].items()}
        S["loop"][tag]["alpha_by_k"] = L.get("alpha_by_k")
    print()

lc = [load(f"p7_layout_check_{m}.json") for m in ("1M", "3M", "8M", "28M", "33M")]
if any(lc):
    print("\n### Layout check: published models scored on w7's evaluation stories in the file layout (one NL between paragraphs) and in their own layout (NL NL)\n")
    print("| Model | stories | bits/byte, file layout (as w7) | bits/byte, model's layout | difference | mean bits of the token after a single NL | after NL NL |")
    print("|---|---|---|---|---|---|---|")
    for m, r in zip(("1M", "3M", "8M", "28M", "33M"), lc):
        if r:
            a, b = r["file_layout_single_newline"], r["target_layout_double_newline"]
            print(f"| {m} | {r['stories']} | {a['bits_per_byte_original_bytes']:.3f} | {b['bits_per_byte_original_bytes']:.3f} | {r['bits_per_byte_file_minus_target_layout']:.3f} | "
                  f"{a['mean_bits_of_the_token_after_a_newline_run']:.2f} | {b['mean_bits_of_the_token_after_a_newline_run']:.2f} |")
            S.setdefault("layout_check", {})[m] = {"file": a["bits_per_byte_original_bytes"], "model_layout": b["bits_per_byte_original_bytes"]}
json.dump(S, open(os.path.join(RES, "p7_summary.json"), "w"), indent=1)
