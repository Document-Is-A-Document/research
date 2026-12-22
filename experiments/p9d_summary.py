"""p9: print the tables of results/worker_p9_notes.md from the result files (no computation beyond sums/ratios).

  python experiments/p9d_summary.py > results/p9_tables.md                        (de-duplicated store, the headline)
  python experiments/p9d_summary.py _origstore > results/p9_tables_origstore.md   (the store of M15/M19, duplicates included)
"""
import glob, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ("SmolLM2-135M-Instruct", "SmolLM2-360M-Instruct")
NS = (4, 8, 16, 32, 64, 128, 256)
ALPHAS = ("0.005", "0.01", "0.02", "0.05", "0.1", "0.2")


SUF = sys.argv[1] if len(sys.argv) > 1 else ""


def load(pat, suf=None):
    p = os.path.join(ROOT, "results", pat.replace(".json", (SUF if suf is None else suf) + ".json"))
    return json.load(open(p)) if os.path.exists(p) else None


def row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def f(x, d=3):
    return f"{x:.{d}f}"


out = []
out.append("# p9 tables — " + ("de-duplicated store (store entries whose prompt equals a test prompt removed); the headline version"
                               if SUF == "" else "original store of M15/M19 (includes store prompts identical to test prompts)") + "\n")
if SUF == "":
    # ---------------- effect of removing the duplicated prompts
    out.append("## Effect of the de-duplication (original store → de-duplicated store)\n")
    for m in MODELS:
        Bd, Bo = load(f"p9b_tree_replay_{m}.json", ""), load(f"p9b_tree_replay_{m}.json", "_origstore")
        Ad, Ao = load(f"p9a_rank_stats_{m}.json", ""), load(f"p9a_rank_stats_{m}.json", "_origstore")
        if None in (Bd, Bo, Ad, Ao):
            continue
        aff = Bd["test_prompts_with_an_identical_store_prompt"]
        out.append(f"**{m}**: {Bd['store_entries_removed']} store entries removed (their prompt is token-identical to one of {len(aff)} test prompts, "
                   f"indices {aff}); store prompts {Bo['store_prompts_used']} → {Bd['store_prompts_used']}, store tokens {Bo['store_tokens']:,} → {Bd['store_tokens']:,}.\n")
        out.append(row(["quantity (all 300 prompts)", "original store", "de-duplicated store"]))
        out.append(row(["---"] * 3))
        for k in ("1", "4", "16"):
            out.append(row([f"drafter `both`, rank ≤ {k}", f(100 * Ao["drafters"]["both"]["all_300"]["p_rank_le"][k], 1) + "%", f(100 * Ad["drafters"]["both"]["all_300"]["p_rank_le"][k], 1) + "%"]))
        for k in ("4", "16", "64"):
            lo, ld = Bo["legacy_chain"]["all"][k], Bd["legacy_chain"]["all"][k]
            out.append(row([f"M15/M19 chain k={k}: passes, tokens/pass", f"{lo['passes']}, {f(lo['tokens_per_pass'])}", f"{ld['passes']}, {f(ld['tokens_per_pass'])}"]))
        ci_o, ci_d = Bo["legacy_chain"]["all"]["16"]["tokens_per_pass_ci95"], Bd["legacy_chain"]["all"]["16"]["tokens_per_pass_ci95"]
        out.append(row(["M15/M19 chain k=16: 95% interval over prompts", f"{ci_o[0]:.2f}–{ci_o[1]:.2f}", f"{ci_d[0]:.2f}–{ci_d[1]:.2f}"]))
        Fo, Fd = Bo["fitted"]["cross_fitted_all_300"], Bd["fitted"]["cross_fitted_all_300"]
        for N in NS:
            out.append(row([f"bf2 tree, N={N}, cross-fitted", f(Fo[str(N)]["bf2"]["tokens_per_pass"]), f(Fd[str(N)]["bf2"]["tokens_per_pass"])]))
        for N in (16, 64, 256):
            ro, rd = Fo[str(N)]["bf2"]["ratio_to_M15_chain16_same_prompts_ci95"], Fd[str(N)]["bf2"]["ratio_to_M15_chain16_same_prompts_ci95"]
            out.append(row([f"bf2 N={N} ÷ chain k=16 (paired 95%)", f"{ro[0]:.3f} ({ro[1]:.3f}–{ro[2]:.3f})", f"{rd[0]:.3f} ({rd[1]:.3f}–{rd[2]:.3f})"]))
        out.append(row(["limit of unlimited nodes, w=16", f(Fo["limit_unlimited_depth_width_w"]["16"]["tokens_per_pass"], 2), f(Fd["limit_unlimited_depth_width_w"]["16"]["tokens_per_pass"], 2)]))
        Ts = None
        import gzip
        G = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{m}.json.gz"), "rt"))
        Ts = [len(t["gen"]) for t in G["test"]]
        po, pd = Bo["legacy_chain"]["all"]["16"]["passes_per_prompt"], Bd["legacy_chain"]["all"]["16"]["passes_per_prompt"]
        out.append("\nThe affected test prompts, M15/M19 chain k=16 (tokens ÷ passes, original → de-duplicated): " +
                   "; ".join(f"prompt {i}: {Ts[i]} tokens, {po[i]} → {pd[i]} passes" for i in aff) +
                   f". All other prompts together: {sum(Ts) - sum(Ts[i] for i in aff)} tokens, {sum(po) - sum(po[i] for i in aff)} → {sum(pd) - sum(pd[i] for i in aff)} passes.\n")
for m in MODELS:
    A = load(f"p9a_rank_stats_{m}.json")
    B = load(f"p9b_tree_replay_{m}.json")
    if A is None or B is None:
        continue
    out.append(f"\n## {m}\n")
    out.append(f"Test: {A['n_test']} prompts, {A['test_tokens']:,} generated tokens. Store ({A['store_version']}): {A['store_prompts_used']} prompts, {A['store_tokens']:,} tokens of the model's own answers "
               f"(successor tables {A['store_table_bytes'] / 1e6:.0f} MB); {A['store_entries_removed']} entries removed as duplicates of test prompts.\n")
    # ---------------- step 1
    out.append("### Step 1. Rank of the model's token in the candidate list (teacher-forced, all 300 prompts)\n")
    out.append(row(["drafter", "rank 1", "≤ 2", "≤ 3", "≤ 4", "≤ 8", "≤ 16", "absent", "mean list length"]))
    out.append(row(["---"] * 9))
    for v in ("context", "store", "both"):
        d = A["drafters"][v]["all_300"]
        out.append(row([v] + [f(100 * d["p_rank_le"][k], 1) + "%" for k in ("1", "2", "3", "4", "8", "16")] + [f(100 * d["p_absent"], 1) + "%", f(d["mean_candidates"], 1)]))
    d = A["drafters"]["both"]["all_300"]
    out.append("\nShare of positions at each exact rank, drafter `both`: " +
               ", ".join(f"{r + 1}: {100 * p:.1f}%" for r, p in enumerate(d["p_rank"])) + f"; absent {100 * d['p_absent']:.1f}%.\n")
    out.append("By longest match length (drafter `both`, longest of context and store match):\n")
    out.append(row(["match length", "share of positions", "rank 1", "≤ 2", "≤ 4", "≤ 16", "absent"]))
    out.append(row(["---"] * 7))
    groups = [("0 (no candidate)", [0]), ("1", [1]), ("2", [2]), ("3", [3]), ("4", [4]), ("5-8", [5, 6, 7, 8]), ("9-15", list(range(9, 16))), ("16+", [16])]
    bm = d["by_match_length"]
    for gname, ns in groups:
        n = sum(bm[str(k)]["n"] for k in ns if str(k) in bm)
        if n == 0:
            continue
        pr = np.sum([np.asarray(bm[str(k)]["p_rank"]) * bm[str(k)]["n"] for k in ns if str(k) in bm], axis=0) / n
        out.append(row([gname, f(100 * n / d["n"], 1) + "%", f(100 * pr[0], 1) + "%", f(100 * pr[:2].sum(), 1) + "%", f(100 * pr[:4].sum(), 1) + "%",
                        f(100 * pr.sum(), 1) + "%", f(100 * (1 - pr.sum()), 1) + "%"]))
    pc = A["first_candidate_precision_by_own_match_length"]
    out.append("\nPrecision of each source's own first candidate by that source's longest match (all 300 prompts): " +
               "; ".join(f"n={n}: context {100 * pc['context'][str(n)]['p_rank1']:.0f}% / store {100 * pc['store'][str(n)]['p_rank1']:.0f}%"
                         for n in (1, 2, 3, 4, 6, 8, 12, 16) if str(n) in pc["context"] and str(n) in pc["store"]) + ".\n")
    bf = A["drafters"]["both_fit"]
    out.append("Level order fitted on one half (levels by measured precision), other half: " +
               "; ".join(f"{k}: rank 1 {100 * v['both_fit']['p_rank_le']['1']:.1f}% (default order {100 * v['both_default_same_prompts']['p_rank_le']['1']:.1f}%), "
                         f"≤ 16 {100 * v['both_fit']['p_rank_le']['16']:.1f}% ({100 * v['both_default_same_prompts']['p_rank_le']['16']:.1f}%)" for k, v in bf.items()) + ".\n")
    # ---------------- step 2
    out.append("### Step 2. Tokens per weight pass versus tree size N (offline replay)\n")
    chk = B["m15_check"]
    out.append(f"M15/M19 check (legacy chain through the tree harness, all 300 prompts; exp03b used the original store): all pass counts identical to exp03b = {chk['all_identical']}; "
               + "; ".join(f"k={k}: {v['passes']} passes here, {v['passes_exp03b']} in exp03b ({f(v['tokens_per_pass'], 4)} vs {f(v['tokens_per_pass_exp03b'], 4)})" for k, v in chk["self+context"].items()) + ".\n")
    for tag, title in (("fit_A_eval_B", "Evaluation half B (prompts 0-149), everything fitted on half A (prompts 150-299)"),
                       ("fit_B_eval_A", "Reverse direction: evaluation half A, fitted on half B"),
                       ("cross_fitted_all_300", "All 300 prompts, cross-fitted (each half evaluated with tables fitted on the other)")):
        F = B["fitted"][tag]
        h = {"fit_A_eval_B": "B", "fit_B_eval_A": "A", "cross_fitted_all_300": "all"}[tag]
        out.append(f"**{title}**\n")
        out.append(row(["tree"] + [f"N={N}" for N in NS]))
        out.append(row(["---"] * (len(NS) + 1)))
        out.append(row(["M15 chain (legacy, k=N)"] + [f(B["legacy_chain"][h][str(N)]["tokens_per_pass"]) for N in NS]))
        out.append(row(["chain, re-queried (1,1,1,…)"] + [f(B["fixed"][h][f"chain(D={min(N, 128)})"]["tokens_per_pass"]) for N in NS]))
        if tag != "cross_fitted_all_300":
            bfx = B["best_fixed"][tag]
            out.append(row(["best full(w,D) ≤ N nodes"] + [f(bfx[str(N)]["full"]["tokens_per_pass"]) + " " + bfx[str(N)]["full"]["shape"][4:] for N in NS]))
            out.append(row(["best comb(w,D) ≤ N nodes"] + [f(bfx[str(N)]["comb"]["tokens_per_pass"]) + " " + bfx[str(N)]["comb"]["shape"][4:] for N in NS]))
        else:
            fx = B["fixed"]["all"]
            for fam in ("full", "comb"):
                cells = []
                for N in NS:
                    c = [s for s, v in fx.items() if s.startswith(fam) and v["N"] <= N]
                    b = max(c, key=lambda s: fx[s]["tokens_per_pass"])
                    cells.append(f(fx[b]["tokens_per_pass"]) + " " + b[4:])
                out.append(row([f"best {fam}(w,D) ≤ N nodes (picked on these prompts)"] + cells))
        for pol, lab in (("toppaths_independence_static", "N most probable rank paths, independence (fixed trie)"),
                         ("bf0", "best-first, independence (bf0)"), ("bf1", "best-first, given longest match (bf1)"),
                         ("bf2", "best-first, given context & store match (bf2)"), ("bf3", "bf2 + agreement of top level (bf3)"), ("bf4", "bf2 + rank class of the previous token (bf4)"), ("bf5", "bf2 + run of first-candidate hits (bf5)"),
                         ("bf2_fitted_level_order", "bf2, fitted level order"), ("bf2_context_only", "bf2, context drafts only"),
                         ("bf2_store_only", "bf2, store drafts only")):
            if pol in F[str(NS[0])]:
                out.append(row([lab] + [f(F[str(N)][pol]["tokens_per_pass"]) for N in NS]))
        out.append(row(["bf2: 95% interval over prompts"] + [f"{F[str(N)]['bf2']['tokens_per_pass_ci95'][0]:.2f}–{F[str(N)]['bf2']['tokens_per_pass_ci95'][1]:.2f}" for N in NS]))
        if tag == "cross_fitted_all_300":
            out.append(row(["bf2 ÷ M15 chain k=16, same prompts (paired 95%)"] + [
                f"{F[str(N)]['bf2']['ratio_to_M15_chain16_same_prompts_ci95'][0]:.3f} ({F[str(N)]['bf2']['ratio_to_M15_chain16_same_prompts_ci95'][1]:.3f}–{F[str(N)]['bf2']['ratio_to_M15_chain16_same_prompts_ci95'][2]:.3f})" for N in NS]))
        out.append(row(["bf2: nodes drafted per pass"] + [f(F[str(N)]["bf2"]["nodes_per_pass"], 1) for N in NS]))
        lim = F["limit_unlimited_depth_width_w"]
        out.append("\nLimit of large N (full tree of width w, unlimited depth; a pass ends only when the true token is not among the first w candidates): "
                   + ", ".join(f"w={w}: {f(v['tokens_per_pass'], 2)}" for w, v in lim.items()) + ".\n")
        fine = sorted(int(k) for k in F if k.isdigit())
        tpp = [F[str(N)]["bf2"]["tokens_per_pass"] for N in NS]
        out.append("bf2 gain per doubling of N: " + ", ".join(f"{NS[i]}→{NS[i + 1]}: +{tpp[i + 1] - tpp[i]:.3f}" for i in range(len(NS) - 1)) +
                   f"; least-squares slope over N = 4..256: {np.polyfit(np.log2(NS), tpp, 1)[0]:.3f} tokens/pass per doubling.\n")
        out.append("bf2 on the finer grid: " + ", ".join(f"N={N}: {f(F[str(N)]['bf2']['tokens_per_pass'])}" for N in fine) + ".\n")
        th = F["threshold"]
        out.append("Variable-size trees (bf2, every node with path probability ≥ θ): " +
                   ", ".join(f"θ={k}: {f(v['tokens_per_pass'], 2)} tok/pass at {f(v['nodes_per_pass'], 1)} nodes/pass" for k, v in th.items()) + ".\n")
    sh = B["tree_shape_bf2_fit_A_eval_B"]
    out.append("Shape of the bf2 trees (half B): " + "; ".join(
        f"N={N}: {v['mean_nodes_at_depth_1']:.1f} nodes at depth 1, mean maximum depth {v['mean_max_depth']:.1f}, "
        f"accepted tokens that were rank 1 / 2 / 3: {100 * v['accepted_tokens_by_rank']['1']:.0f}% / {100 * v['accepted_tokens_by_rank']['2']:.0f}% / {100 * v['accepted_tokens_by_rank']['3']:.0f}%, "
        f"passes accepting nothing {100 * v['accepted_length_hist']['0']:.0f}%" for N, v in sh.items()) + ".\n")
    if "calibration" in sh["16"]:
        for N, v in sh.items():
            c = v["calibration"]
            out.append(f"Calibration of the bf2 path probabilities, N={N}, half B: expected accepted tokens per pass under the fitted table "
                       f"{c['expected_accepted_per_pass_under_the_table']:.3f}, measured {c['measured_accepted_per_pass']:.3f}; by score bin (mean score → accepted fraction, nodes): "
                       + "; ".join(f"{b['mean_score']:.4f} → {b['accepted_fraction']:.4f} ({b['nodes']:,})" for b in c["by_score_bin"]) + ".\n")
    ab, ba = B["fitted"]["fit_A_eval_B"], B["fitted"]["fit_B_eval_A"]
    cats = sorted(B["legacy_chain"]["all"]["16"]["by_category"])

    def cat_tpp(N, c):                                  # both halves merged (cross-fitted)
        T = P = 0.0
        for half in (ab, ba):
            v = half[str(N)]["bf2"]["by_category"].get(c)
            if v:
                T += v["tokens"]; P += v["tokens"] / v["tokens_per_pass"]
        return T / P
    out.append("By task, all 300 prompts, tokens per pass:\n")
    out.append(row(["task", "tokens", "M15 chain k=16", "bf2 N=16", "bf2 N=64", "bf2 N=256"]))
    out.append(row(["---"] * 6))
    for c in cats:
        lc = B["legacy_chain"]["all"]["16"]["by_category"][c]
        out.append(row([c, lc["tokens"], f(lc["tokens_per_pass"], 2)] + [f(cat_tpp(N, c), 2) for N in (16, 64, 256)]))
    out.append("")
    # ---------------- step 4
    out.append("### Step 4. Predicted wall-clock ratio to plain greedy, M7 with N nodes: tokens / (passes + α · nodes drafted)\n")
    out.append("A prediction for hardware where α was not measured; not a timing.\n")
    for tag, title in (("cross_fitted_all_300", "all 300 prompts, cross-fitted"), ("fit_A_eval_B", "half B")):
        F = B["fitted"][tag]
        h = "all" if tag.startswith("cross") else "B"
        fine = sorted(int(k) for k in F if k.isdigit())
        out.append(f"**{title}**\n")
        out.append(row(["α", "bf2, best fixed N", "predicted ratio", "tok/pass there", "bf2 by threshold, best θ", "predicted ratio", "nodes/pass there",
                        "M15 chain, best k", "predicted ratio"]))
        out.append(row(["---"] * 9))
        for a in ALPHAS:
            bN = max(fine, key=lambda N: F[str(N)]["bf2"]["predicted_ratio_alpha"][a])
            bt = max(F["threshold"], key=lambda t: F["threshold"][t]["predicted_ratio_alpha"][a])
            lc = B["legacy_chain"][h]
            bk = max(lc, key=lambda k: lc[k]["predicted_ratio_alpha"][a])
            out.append(row([a, f"N={bN}", f(F[str(bN)]["bf2"]["predicted_ratio_alpha"][a], 2), f(F[str(bN)]["bf2"]["tokens_per_pass"], 2),
                            f"θ={bt}", f(F["threshold"][bt]["predicted_ratio_alpha"][a], 2), f(F["threshold"][bt]["nodes_per_pass"], 1),
                            f"k={bk}", f(lc[bk]["predicted_ratio_alpha"][a], 2)]))
        out.append("\nPredicted ratio for every N (bf2): \n")
        out.append(row(["α"] + [f"N={N}" for N in fine]))
        out.append(row(["---"] * (len(fine) + 1)))
        out.append(row(["0 (tokens/pass)"] + [f(F[str(N)]["bf2"]["tokens_per_pass"], 2) for N in fine]))
        for a in ALPHAS:
            out.append(row([a] + [f(F[str(N)]["bf2"]["predicted_ratio_alpha"][a], 2) for N in fine]))
        out.append("")

# ---------------- store-size scaling
out.append("\n## Store-size scaling (p9e): tokens per pass versus store tokens, all 300 prompts, cross-fitted\n")
for m in MODELS:
    E = load(f"p9e_store_scaling_{m}.json")
    if E is None:
        continue
    keys = ["legacy_chain_16", "chain_requery_16", "bf2_N4", "bf2_N16", "bf2_N64", "bf2_N256"]
    out.append(f"**{m}** (means over 3 random subsets; the full store is one point)\n")
    out.append(row(["store prompts", "store tokens", "rank 1", "≤ 16"] + keys))
    out.append(row(["---"] * (4 + len(keys))))
    for nd in sorted({p["docs"] for p in E["points"]}):
        pts = [p for p in E["points"] if p["docs"] == nd]
        out.append(row([nd, f"{int(np.mean([p['store_tokens'] for p in pts])):,}", f(100 * np.mean([p["p_rank1"] for p in pts]), 1) + "%",
                        f(100 * np.mean([p["p_rank_le16"] for p in pts]), 1) + "%"] + [f(np.mean([p["tokens_per_pass"][k] for p in pts])) for k in keys]))
    x = np.log10([p["store_tokens"] for p in E["points"]])
    cells_lin, cells_pow = [], []
    for k in keys:
        y = np.array([p["tokens_per_pass"][k] for p in E["points"]])
        cells_lin.append(f(np.polyfit(x, y, 1)[0], 3))
        cells_pow.append(f(np.polyfit(x, np.log10(y - 1), 1)[0], 3))
    out.append(row(["slope, tokens/pass per decade of store", "", "", ""] + cells_lin))
    out.append(row(["power-law exponent of (tokens/pass − 1)", "", "", ""] + cells_pow))
    out.append("")

# ---------------- step 3
out.append("\n## Step 3. The real loop (timings: cloud CPU child container, not target hardware)\n")
for path in sorted(glob.glob(os.path.join(ROOT, "results", "p9c_tree_loop_*.json"))):
    if path.endswith("_origstore.json") != (SUF == "_origstore"):
        continue
    L = json.load(open(path))
    if "tokens_per_pass" not in next(iter(L["configs"].values())):
        continue
    out.append(f"**{os.path.basename(path)}** — {L['model']}, {L['n_test']} prompts, {L['threads']} thread(s), repeats {L.get('repeats', 1)}, store {L.get('store_version', 'orig')}, machine: {L['machine']}\n")
    out.append(row(["configuration", "tokens", "passes", "tok/pass", "nodes/pass", "≠ reference", "≠ greedy this run", "passes ≠ replay", "accept lengths ≠ replay",
                    "tok/s", "ratio to greedy", "model ms/pass", "draft / prep / cache ms per pass", "α in loop (model only / all overheads)"]))
    out.append(row(["---"] * 14))
    for c, r in L["configs"].items():
        oh = r["overhead_ms_per_pass"]
        out.append(row([c, r["tokens"], f"{r['passes']} (replay {r['replay_passes']})", f(r["tokens_per_pass"]), f(r["nodes_per_pass"], 1),
                        r["prompts_differing_from_reference"], r["prompts_differing_from_greedy_this_run"], r["prompts_with_passes_unequal_replay"],
                        r["prompts_with_accept_lengths_unequal_replay"], f(r["tok_per_s"], 2),
                        f(r["wall_clock_ratio_vs_greedy_same_run"], 3) + (" (by repeat: " + ", ".join(f(x, 3) for x in r["wall_clock_ratio_vs_greedy_by_repeat"]) + ")" if L.get("repeats", 1) > 1 else "")
                        if "wall_clock_ratio_vs_greedy_same_run" in r else "1",
                        f(r["model_ms_per_pass_after_prefill"], 1), f"{oh['draft']:.2f} / {oh['prep']:.2f} / {oh['cache']:.2f}",
                        f"{r['alpha_in_loop_model_only']:.4f} / {r['alpha_in_loop_all_overheads']:.4f}" if "alpha_in_loop_model_only" in r else "-"]))
    if "alpha_microbenchmark" in L:
        mb = L["alpha_microbenchmark"]
        out.append(f"\nPer-node cost α(N) = (pass over 1 + N positions ÷ one-token pass − 1) ÷ N, cache of {mb['cache_tokens']} tokens, best of {mb['rounds']} round medians:\n")
        ks = list(mb["alpha"]["tree"].keys())
        out.append(row(["N"] + ks))
        out.append(row(["---"] * (len(ks) + 1)))
        out.append(row(["tree mask: pass ms"] + [f(1e3 * mb["pass_seconds"]["tree"][k], 1) for k in ks]))
        out.append(row(["tree mask: α"] + [f(mb["alpha"]["tree"][k], 4) for k in ks]))
        out.append(row(["plain chain: α"] + [f(mb["alpha"]["chain"][k], 4) for k in ks]))
        out.append(f"\nOne-token pass: {1e3 * mb['pass_seconds']['tree']['0']:.1f} ms.\n")
print("\n".join(out))
