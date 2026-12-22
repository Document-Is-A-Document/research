"""EXP-10j (worker p10): print the markdown tables of the notes straight from the result files (no number is typed by hand).

  python experiments/10j_tables.py <head tag> [model]
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "SmolLM2-135M-Instruct"
J = lambda f: json.load(open(os.path.join(ROOT, "results", f)))
P = J(f"exp10d_policies_{name}_{tag}.json")
f3 = lambda x: f"{x:.3f}"
ci = lambda d: f"{d['tokens_per_pass']:.3f} ({d['ci95'][0]:.2f}–{d['ci95'][1]:.2f})"

print(f"### Tokens per pass, chains, {P['test_prompts']} test prompts without an identical store prompt ({P['test_tokens']} tokens), de-duplicated store, head `{tag}`\n")
print("| Drafter | k=2 | k=4 | k=8 | k=16 (95% CI over prompts) | mean accepted L at k=16 | passes accepting nothing, k=16 |")
print("|---|---|---|---|---|---|---|")
rows = [("context lookup (prompt + generated so far)", P["index"]["context"]), ("suffix store of own answers", P["index"]["self"]),
        ("index = suffix store + context (M15)", P["index"]["self+context"]), ("head alone", P["head"]),
        ("switch: index if match order ≥ n, else head", {k: v["test"] for k, v in P["switch"].items()}),
        ("fused: head + logit prior on index candidates", P["fused"]["test"])]
for nm, d in rows:
    print(f"| {nm} | " + " | ".join(f3(d[k]["tokens_per_pass"]) for k in ("2", "4", "8")) + f" | {ci(d['16'])} | {d['16']['mean_accepted_L']:.3f} | {100 * d['16']['frac_passes_L0']:.1f}% |")
print("\nswitch thresholds chosen on held-out:", {k: v["n_chosen_on_val"] for k, v in P["switch"].items()})
print("fused logit biases chosen on held-out (order buckets", P["fused"]["buckets"], "): context", P["fused"]["bias_context"], "store", P["fused"]["bias_store"])

print("\n### Trees (one pass verifies the whole tree), test prompts\n")
print("| Nodes N | head tree: shape (nodes per depth) | head tree | head tree + 16-token index chain (N+16 nodes) | fused tree: shape | fused tree |")
print("|---|---|---|---|---|---|")
for N, e in P["trees"].items():
    print(f"| {N} | {e['head_tree_shape']['nodes_per_depth']} | {ci(e['head'])} | {ci(e['head+index_chain']['16'])} | {e['fused_tree_shape']['nodes_per_depth']} | {ci(e['fused+index_chain_at_first_pass_only'])} |")

A = P["agreement_test"]
print("\n### Agreement of the head's drafted tokens with the target, test prompts\n")
print("| draft depth j (task's step j+1) | " + " | ".join(str(j) for j in range(1, 9)) + " | 12 | 16 |")
print("|---|" + "---|" * 10)
sel = list(range(8)) + [11, 15]
for nm, key in (("true tokens fed (all positions)", "by_depth_true_tokens_fed"), ("given all earlier drafted tokens right", "by_depth_given_all_earlier_right"),
                ("n for the row above", "n_given_all_earlier_right"), ("target token in head's top-4", "top4_recall_by_depth"), ("in top-8", "top8_recall_by_depth")):
    print(f"| {nm} | " + " | ".join((str(A[key][j]) if key.startswith("n_") else f3(A[key][j])) for j in sel) + " |")
print("| fused chain, given all earlier right | " + " | ".join(f3(P["fused"]["agreement_test_given_all_earlier_right"][j]) for j in sel) + " |")

print("\n### By task category, k=16 chains\n")
print("| category | tokens | index | head | fused |")
print("|---|---|---|---|---|")
bc = P["by_category_k16"]
for c in bc["index"]:
    print(f"| {c} | {bc['index'][c]['tokens']} | {bc['index'][c]['tokens_per_pass']:.2f} | {bc['head'][c]['tokens_per_pass']:.2f} | {bc['fused'][c]['tokens_per_pass']:.2f} |")

if "all_test_prompts" in P:
    AP = P["all_test_prompts"]
    print(f"\n### The same settings on all {AP['prompts']} test prompts ({AP['tokens']} tokens; 7 of them have an identical prompt in the original store), de-duplicated store\n")
    print("| Drafter | k=2 | k=4 | k=8 | k=16 (95% CI) |")
    print("|---|---|---|---|---|")
    for nm, key in (("index", "index"), ("head alone", "head"), ("fused", "fused")):
        d = AP[key]
        print(f"| {nm} | " + " | ".join(f3(d[k]["tokens_per_pass"]) for k in ("2", "4", "8")) + f" | {ci(d['16'])} |")
    print("\n| Nodes N | head tree | head tree + 16-token index chain | fused tree |")
    print("|---|---|---|---|")
    for N, e in AP["trees"].items():
        print(f"| {N} | {ci(e['head'])} | {ci(e['head+index_chain16'])} | {ci(e['fused'])} |")
    print("\nM15 check:", json.dumps(P["m15_check"]))

pf = os.path.join(ROOT, "results", f"exp10h_predict_{name}_{tag}.json")
if os.path.exists(pf):
    H = json.load(open(pf))
    print("\n### PREDICTED speed ratio over plain greedy (formula of M7; not a measurement)\n")
    print("| alpha | c_0 | head cost | best policy (chosen on held-out) | its tokens/pass | predicted S (test) | best head-alone policy | S | best index-only policy | S |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in H["table"]:
        print(f"| {r['alpha']} | {r['c0']} | {r['head_cost']} | {r['best_policy']} | {r['best_tokens_per_pass_test']:.2f} | **{r['best_S_test']:.2f}** | {r['head_alone_policy']} | {r['head_alone_S_test']:.2f} | {r['index_only_policy']} | {r['index_only_S_test']:.2f} |")


# ---- tables that span several heads / result files (printed when the tag is the main head) ---------------------
def opt(f):
    p = os.path.join(ROOT, "results", f)
    return json.load(open(p)) if os.path.exists(p) else None


if len(sys.argv) > 3 and sys.argv[3] == "all":
    heads = sys.argv[4].split(",")
    C = opt(f"exp10e_head_cost_{name}.json") or {"heads": {}}
    print("\n### Head variants: quality (test prompts without an identical store prompt) and cost\n")
    print("| head | trained on | parameters | body mult-adds / drafted token | head alone k=2 | k=4 | k=8 | fused k=16 | fused tree N=64 | µs / drafted token, numpy, 1 thread: exact argmax | 4,096-token shortlist | body only | µs per emitted token (state hand-over) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for h in heads:
        Pj = opt(f"exp10d_policies_{name}_{h}.json"); Tj = opt(f"exp10b_train_{name}_{h}.json")
        if Pj is None or Tj is None:
            continue
        c = C["heads"].get(h, {})
        fu = Pj["fused"]["test"]["16"]["tokens_per_pass"] if "fused" in Pj else None
        ft = Pj["trees"]["64"]["fused+index_chain_at_first_pass_only"]["tokens_per_pass"] if "trees" in Pj else None
        us = lambda k1, k2: (f"{c[k1][k2]:.0f}" if k1 in c and k2 in c[k1] else "–")
        print(f"| `{h}` | {Tj['train_positions']:,} positions, {Tj['args']['epochs']} epochs | {Tj['params']:,} | {Tj['mult_adds']['body']:,} | "
              + " | ".join(f3(Pj["head"][k]["tokens_per_pass"]) for k in ("2", "4", "8"))
              + f" | {f3(fu) if fu else '–'} | {f3(ft) if ft else '–'} | {us('fast_1thread_us', 'per_drafted_token_total')} | "
              + f"{us('shortlist4096_1thread_us', 'fast_per_drafted_token_total')} | {us('fast_1thread_us', 'body_only_tokens_given')} | {us('fast_1thread_us', 'per_true_position_added')} |")
    if "target_pass_seconds" in C:
        tp = C["target_pass_seconds"]
        print("\nTarget, one pass over 1 + k positions with a 150-token cache (ms): "
              + "; ".join(f"{thr.replace('_', ' ')}: " + ", ".join(f"k={k} {1e3 * v:.1f}" for k, v in tp[thr].items()) for thr in tp))
    G10 = opt(f"exp10g_output_stage_{name}_{tag}.json")
    if G10:
        ex = G10["stages"][0]["mean_leading_correct"]
        print(f"\n### Cheaper output stages for `{tag}` ({G10['held_out_docs']} held-out prompts, {G10['starts']} starts, depth {G10['depth']}; mean leading-correct drafted tokens per start)\n")
        print("| output stage | mult-adds | mean leading correct | % of exact | head's argmax recovered |")
        print("|---|---|---|---|---|")
        for s_ in G10["stages"]:
            if s_["stage"].startswith("lowrank") and "data-aware" not in s_["stage"]:
                continue
            print(f"| {s_['stage']} | {s_['output_mult_adds'] / 1e6:.2f} M | {s_['mean_leading_correct']:.3f} | {100 * s_['mean_leading_correct'] / ex:.1f}% | {100 * s_['argmax_recall']:.1f}% |")
    for f in sorted(os.listdir(os.path.join(ROOT, "results"))):
        if f.startswith(f"exp10f_loop_{name}_"):
            L = json.load(open(os.path.join(ROOT, "results", f)))
            print(f"\n### Real loop `{f}`: head `{L['head']}`, k = {L['k']}, prompts {L.get('first_prompt', 0)}..{L.get('first_prompt', 0) + L['n_test'] - 1}, {L['threads']} threads, head path {L.get('head_path')}; {L['machine']}\n")
            print("| config | tokens | passes | tokens/pass | passes in replay | prompts whose pass count differs from replay | prompts differing from greedy reference | tok/s | ratio to greedy (same run) | target ms/pass | drafter ms/pass | drafter µs per head evaluation | alpha in loop |")
            print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for c_, e in L["configs"].items():
                g = lambda k_, fmt="{}": (fmt.format(e[k_]) if k_ in e else "–")
                print(f"| {c_} | {e['tokens']} | {e['passes']} | {e['tokens_per_pass']:.3f} | {g('replay_passes')} | {g('prompts_with_pass_count_different_from_replay')} | "
                      f"{e['prompts_differing_from_reference']} | {e['tok_per_s']:.1f} | {g('wall_clock_ratio_vs_greedy_same_session', '{:.3f}')} | {e['target_ms_per_pass']:.1f} | "
                      f"{e['drafter_ms_per_pass']:.2f} | {g('drafter_us_per_head_step', '{:.0f}')} | {g('alpha_in_loop', '{:.3f}')} |")
    Hp = opt(f"exp10h_predict_{name}_{tag}.json")
    if Hp and "break_even" in Hp:
        print("\n### PREDICTION: speed ratio vs cost of one head evaluation (fraction of a target pass); policy chosen on held-out, ratio on test\n")
        print("| alpha | break-even head cost | " + " | ".join(f"head cost {p_['head_evaluation_cost_fraction_of_pass']}" for p_ in Hp["break_even"]["rows"][0]["points"]) + " | index only |")
        print("|---|---|" + "---|" * (len(Hp["break_even"]["rows"][0]["points"]) + 1))
        for row in Hp["break_even"]["rows"]:
            print(f"| {row['alpha']} | {row['break_even_head_evaluation_cost_fraction_of_pass']:.3f} | "
                  + " | ".join(f"{p_['S_test']:.2f} ({p_['policy']})" for p_ in row["points"]) + f" | {row['points'][0]['index_only_S_test']:.2f} |")
