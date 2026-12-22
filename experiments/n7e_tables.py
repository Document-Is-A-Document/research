"""n7e: collect the n7 result files into markdown tables (results/n7_tables.md). No measurement is made here.

  python experiments/n7e_tables.py
"""
import glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: json.load(open(os.path.join(ROOT, "results", p))) if os.path.exists(os.path.join(ROOT, "results", p)) else None
out = []
P = out.append
f3 = lambda x: "-" if x is None else f"{x:.3f}"
pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"
k = lambda x: "-" if x is None else f"{x:,.0f}"

# ------------------------------------------------------------------------------------------- WikiText-103 quality
WT = [("w4_base", "ORDER-4 index (2.24 GB), orders 1-4 only"), ("w4_c8s", "ORDER-4 index, + cache + skip contexts"),
      ("w_base", "orders 1-5 only"), ("w_base_h2", "orders 1-5, + hashed 2-token weight sets"), ("w_base_lean", "orders 1-5, lean (one count input)"),
      ("w_bases", "orders 1-5 + skip contexts (no cache)"),
      ("w_c8", "+ window cache"), ("w_c8_h2", "+ cache, + hashed 2-token weight sets"), ("w_c8_min", "+ cache, per-order state weight sets only"),
      ("w_c8_lean", "+ cache, lean"), ("w_c8s", "+ cache + skip contexts"), ("w_c8s_h2", "+ cache + skip, + hashed 2-token weight sets"),
      ("w_c8s_l2", "+ cache + skip, second mixing layer"), ("w_c8s_lean", "+ cache + skip, lean")]
two = R("n7_two_level_eval.json")
P("## WikiText-103 test, 8,192-token BPE, index = first 80% of train (107,764,627 tokens), 321,472 scored tokens\n")
P("| Model | gradient tokens | trained params | bits/token, all | outside the verbatim-overlap spans | inside | first / second half | top-1 exact greedy | true token among 64 candidates |")
P("|---|---|---|---|---|---|---|---|---|")
if two and "kneser_ney_order5_same_index" in two:
    q = two["kneser_ney_order5_same_index"]
    P(f"| Count model alone: Kneser-Ney order 5 on the same index | 0 | 0 | {f3(q['bits_per_token'])} | {f3(q['outside_overlap_spans'])} | {f3(q['inside_overlap_spans'])} | {f3(q['first_half'])} / {f3(q['second_half'])} | - | - |")
for n, lab in (("n7_esc64_prior_L0", "Two-level, no transformer layer (d=128, L=0)"), ("n7_esc64_prior_d64L1", "Two-level, d=64, 1 layer"),
               ("n7_esc64_prior_L1", "Two-level, d=128, 1 layer"), ("n7_esc64_prior", "Two-level, d=128, 2 layers")):
    m = R(f"exp04g_{n}.json")
    if not m or "test" not in m:
        continue
    t = m["test"]
    e = (two or {}).get("models", {}).get(n, {})
    npar = m["core_params"] + 8192 * int(m["args"]["d"]) + 128 * int(m["args"]["d"])
    P(f"| {lab} (trained here, 04g) | 20.0M (sampled windows) | {k(npar)} | {f3(t['bits_per_token'])} | {f3(e.get('outside_overlap_spans'))} | {f3(e.get('inside_overlap_spans'))} | "
      f"{f3(e.get('first_half'))} / {f3(e.get('second_half'))} | {pct(t['top1_acc_exact_greedy'])} | {pct(t['true_token_in_shortlist'])} |")
for n, lab in WT:
    m = R(f"n7_cm_{n}.json")
    if not m or "test" not in m:
        continue
    t = m["test"]
    P(f"| Context mixing: {lab} (`{n}`) | {m['gradient_targets_used'] / 1e6:.1f}M (one pass) | {k(m['mixer_params'])} | **{f3(t['bits_per_token'])}** | {f3(t['outside_overlap_spans']['bits_per_token'])} | "
      f"{f3(t['inside_overlap_spans']['bits_per_token'])} | {f3(t['first_half']['bits_per_token'])} / {f3(t['second_half']['bits_per_token'])} | {pct(t['top1_acc_exact_greedy'])} | {pct(t['true_token_in_head'])} |")
WB = [("b_base_lr1", "orders 1-5 only, frequency-ordered codes, lr 0.01"), ("b_base_lr2", "orders 1-5 only, frequency-ordered codes"),
      ("b_c_lr1", "+ window cache, frequency-ordered codes, lr 0.01"), ("b_c_lr2", "+ window cache, frequency-ordered codes"),
      ("b_c_id", "+ window cache, token-id codes"), ("b_c_notok", "+ window cache, frequency-ordered codes, no current-token weight sets"),
      ("bs_base", "orders 1-5 only, similarity codes"), ("bs_c", "+ window cache, similarity codes"),
      ("bs_c_s1", "+ window cache, similarity codes, second seed (window order)"),
      ("bs_c_nocls", "+ window cache, similarity codes, no class-context weight sets"),
      ("bs4_base", "ORDER-4 index (1.25 GB in all), orders 1-4 only, similarity codes"), ("bs4_c", "ORDER-4 index, + window cache, similarity codes")]
for n, lab in WB:
    m = R(f"n7_bit_{n}.json")
    if not m or "test" not in m:
        continue
    t = m["test"]
    P(f"| Form B (bitwise over a code tree): {lab} (`{n}`) | {m['gradient_targets_used'] / 1e6:.1f}M (one pass) | {k(m['mixer_params'])} | **{f3(t['bits_per_token'])}** | {f3(t['outside_overlap_spans']['bits_per_token'])} | "
      f"{f3(t['inside_overlap_spans']['bits_per_token'])} | {f3(t['first_half']['bits_per_token'])} / {f3(t['second_half']['bits_per_token'])} | {pct(t['top1_acc_exact_greedy'])} | - |")
P("")
if any(R(f"n7_bit_{n}.json") for n, _ in WB):
    P("| Form B model | validation bits/token | step 0 train / held-out (first 40k validation tokens) | top-1 of the descent (approximate greedy) | search nodes per token on the test text: mean / median / 90% / 99% / max | token-sorted lists + context tables (GB) | train seconds (1 thread, shared machine) |")
    P("|---|---|---|---|---|---|---|")
    for n, lab in WB:
        m = R(f"n7_bit_{n}.json")
        if not m or "test" not in m:
            continue
        t = m["test"]
        q = t["search_nodes_percentiles_50_90_99_max"]
        P(f"| `{n}` | {f3(m['validation']['bits_per_token'])} | {f3(m.get('step0_train_bits'))} / {f3(m.get('step0_heldout_bits_first40k'))} | {pct(t['top1_acc_descent'])} | "
          f"{t['search_nodes_per_token_real_text']:.1f} / {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f} / {q[3]:.0f} | {m['bit_lists_bytes'] / 1e9:.2f} + {m['context_tables_bytes'] / 1e9:.2f} | {k(m.get('train_seconds'))} |")
    P("")
P("| Context-mixing model | validation bits/token | step 0 train / held-out (first 40k validation tokens) | bits per position: true token in head / in tail | P(ESC) mean | positions where ESCAPE > best candidate | positions where a tail token is the argmax | positions with the order-5 tail | train seconds (1 thread, shared machine) |")
P("|---|---|---|---|---|---|---|---|---|")
for n, lab in WT:
    m = R(f"n7_cm_{n}.json")
    if not m or "test" not in m:
        continue
    t = m["test"]
    P(f"| `{n}` | {f3(m['validation']['bits_per_token'])} | {f3(m.get('step0_train_bits'))} / {f3(m.get('step0_heldout_bits_first40k'))} | {f3(t['bits_per_position_true_token_in_head'])} / "
      f"{f3(t['bits_per_position_true_token_in_tail'])} | {f3(t['mean_p_escape'])} | {pct(t['frac_positions_tail_compared'])} | {pct(t['frac_positions_tail_token_is_argmax'])} | "
      f"{pct(t['frac_positions_with_order_N_tail'])} | {k(m.get('train_seconds'))} |")
P("")


def timing(name, title):
    T = R(f"n7_timing_{name}.json")
    if not T:
        return
    P(f"### {title} (`results/n7_timing_{name}.json`; {T['machine']}; {T['sequences']} prompts x {T['new_tokens']} new tokens, {T['rounds']} interleaved rounds)\n")
    P("| Configuration | bits/token | exact for its model? | new tokens/s best | median | microseconds/token (best) | tail work (form B: search nodes) per new token | sequences identical to exact greedy |")
    P("|---|---|---|---|---|---|---|---|")
    for label, c in T["configs"].items():
        n, mode = label.split("|")
        exact = "yes" if (mode.startswith("exact") or mode.startswith("replay")) else ("no (descent)" if mode == "descent" else "no (never a tail token)")
        P(f"| `{n}` {mode.replace('_', ' ')} ({c['kind']}{' form B' if c.get('form') else ''}{', ' + c['engine'] if 'engine' in c else ''}) | {f3(c.get('bits_per_token'))} | {exact} | {k(c['tok_per_s_best'])} | {k(c['tok_per_s_median'])} | "
          f"{c['us_per_token_best']:.2f} | {c['tail_evaluations_or_comparisons_per_new_token']:.3f} | {pct(c.get('sequences_identical_to_exact_greedy')) if 'sequences_identical_to_exact_greedy' in c else '-'} |")
    P("")
    cmx = [(l, c) for l, c in T["configs"].items() if c["kind"] == "context mixing" and l.endswith("|exact_greedy")]
    twl = [(l, c) for l, c in T["configs"].items() if c["kind"] == "two-level"]
    if cmx and twl:
        P("Same-session speed ratios, context mixing (exact greedy) over each two-level configuration: median of the per-round ratios [minimum - maximum over the rounds].\n")
        P("| Context mixing (bits/token) | " + " | ".join(f"`{l.split('|')[0].replace('n7_esc64_prior', '2L')}` {l.split('|')[1].replace('_', ' ')} ({f3(c.get('bits_per_token'))})" for l, c in twl) + " |")
        P("|---|" + "---|" * len(twl))
        import numpy as np
        for l, c in cmx:
            row = []
            for l2, c2 in twl:
                r = np.array(c["tok_per_s_all_rounds"]) / np.array(c2["tok_per_s_all_rounds"])
                row.append(f"{np.median(r):.1f}x [{r.min():.1f} - {r.max():.1f}]")
            P(f"| `{l.split('|')[0]}` ({f3(c.get('bits_per_token'))}) | " + " | ".join(row) + " |")
        P("")
    ok = all((v.get("fast_engine_equals_reference_engine", True) and v.get("exact_greedy_tokens_not_equal_to_pytorch_reference", 0) == 0
              and v.get("head_only_tokens_not_equal_to_pytorch_reference", 0) == 0 and v.get("fast_decoder_identical_to_reference_decoder_on_all_prompts", True))
             for v in T["checks"].values())
    P(f"Checks in that session ({'ALL PASSED' if ok else 'SOME FAILED'}): two-level fast engine = reference engine on the first {T['args']['check']} prompts; context-mixing reference decoder = PyTorch "
      f"reference model on every generated token of the first {int(T['args']['check'])} prompts (exact greedy and head-only); fast decoder = reference decoder on all {T['sequences']} prompts, both modes.\n")


for name, title in (("wt103_sessionA", "WikiText-103 decoding speed, session A"),
                    ("wt103_sessionB", "WikiText-103 decoding speed, session B (repeat, with the d=128 L=2 two-level model and form B)"),
                    ("wt103_sessionC", "WikiText-103 decoding speed, session C (repeat for form B)"),
                    ("wt103_order4", "WikiText-103 decoding speed, order-4 index variants")):
    timing(name, title)

def summary(names, title):
    """one row per configuration, best / median tokens per second in every session that timed it."""
    Ts = [(n, R(f"n7_timing_{n}.json")) for n in names]
    Ts = [(n, T) for n, T in Ts if T]
    if not Ts:
        return
    labels = []
    for n, T in Ts:
        for l in T["configs"]:
            if l not in labels:
                labels.append(l)
    P(f"### {title}: every session side by side (new tokens per second, best / median of the session's rounds; cloud CPU child container, 1 thread; not target hardware)\n")
    P("| Configuration | bits/token | " + " | ".join(n.split("_")[-1] for n, _ in Ts) + " |")
    P("|---|---|" + "---|" * len(Ts))
    for l in labels:
        name, mode = l.split("|")
        c0 = next(T["configs"][l] for _, T in Ts if l in T["configs"])
        cells = [f"{k(T['configs'][l]['tok_per_s_best'])} / {k(T['configs'][l]['tok_per_s_median'])}" if l in T["configs"] else "-" for _, T in Ts]
        P(f"| `{name}` {mode.replace('_', ' ')} ({c0['kind']}{' form B' if c0.get('form') else ''}) | {f3(c0.get('bits_per_token'))} | " + " | ".join(cells) + " |")
    P("")


summary(("wt103_sessionA", "wt103_sessionB", "wt103_sessionC", "wt103_order4"), "WikiText-103 decoding speed")
# ------------------------------------------------------------------------------------------------- TinyStories
TS = [("ts_base", "orders 1-5 only"), ("ts_c8", "+ window cache"), ("ts_c8_lean", "+ cache, lean"), ("ts_c8s", "+ cache + skip contexts"),
      ("ts_c8s_h2", "+ cache + skip, + hashed 2-token weight sets"), ("ts_c8s_lean", "+ cache + skip, lean")]
if any(R(f"n7_cm_{n}.json") for n, _ in TS):
    P("## TinyStories (CLEAN data), 8,192-token BPE, index = first 200M tokens of the clean train stream, gradient tokens from 200M-260M\n")
    P("bits/byte: bits of story tokens 2.. divided by the UTF-8 bytes of all text of the stories of the group (the convention of results/reference_table_clean.md).\n")
    P("| Model | bits/byte, all clean evaluation stories | bits/byte, strict (no near-duplicates) | bits/token (tokens 2..) all / strict | top-1 (tokens 2..) all / strict | true token among 64 candidates all / strict |")
    P("|---|---|---|---|---|---|")
    for n, lab in TS:
        m = R(f"n7_cm_{n}.json")
        if not m or "eval" not in m:
            continue
        g = m["eval"]["groups"]
        a, s = g["all"], g.get("strict", {})
        P(f"| Context mixing: {lab} (`{n}`) | **{f3(a['bits_per_byte_excl_first_token'])}** | **{f3(s.get('bits_per_byte_excl_first_token'))}** | {f3(a['bits_per_token_excl_first_token'])} / "
          f"{f3(s.get('bits_per_token_excl_first_token'))} | {pct(a['top1_acc_exact_greedy_tokens_2on'])} / {pct(s.get('top1_acc_exact_greedy_tokens_2on'))} | "
          f"{pct(a['true_token_in_head_tokens_2on'])} / {pct(s.get('true_token_in_head_tokens_2on'))} |")
    for n, lab in (("ts_b_base", "orders 1-5 only, frequency-ordered codes"), ("ts_b_c", "+ window cache, frequency-ordered codes"),
                   ("ts_bs_base", "orders 1-5 only, similarity codes"), ("ts_bs_c", "+ window cache, similarity codes")):
        m = R(f"n7_bit_{n}.json")
        if not m or "eval" not in m or "groups" not in m["eval"]:
            continue
        g = m["eval"]["groups"]
        a, s = g["all"], g.get("strict", {})
        P(f"| Form B (bitwise over a code tree): {lab} (`{n}`) | **{f3(a['bits_per_byte_excl_first_token'])}** | **{f3(s.get('bits_per_byte_excl_first_token'))}** | {f3(a['bits_per_token_excl_first_token'])} / "
          f"{f3(s.get('bits_per_token_excl_first_token'))} | {pct(a['top1_acc_exact_greedy_tokens_2on'])} / {pct(s.get('top1_acc_exact_greedy_tokens_2on'))} | - |")
    for n, lab in (("n7_esc64_prior_L0", "Two-level, no transformer layer (d=128, L=0)"), ("n7_esc64_prior_d64L1", "Two-level, d=64, 1 layer"),
                   ("n7_esc64_prior_L1", "Two-level, d=128, 1 layer")):
        m = R(f"n7_ts_two_level_eval.json")
        e = (m or {}).get("models", {}).get(n)
        if not e:
            continue
        a, s = e["all"], e.get("strict", {})
        P(f"| {lab} (trained here, 06d) | {f3(a['bits_per_byte_excl_first_token'])} | {f3(s.get('bits_per_byte_excl_first_token'))} | {f3(a['bits_per_token_excl_first_token'])} / "
          f"{f3(s.get('bits_per_token_excl_first_token'))} | {pct(a.get('top1_acc_exact_greedy_tokens_2on'))} / {pct(s.get('top1_acc_exact_greedy_tokens_2on'))} | "
          f"{pct(a.get('true_token_in_head_tokens_2on'))} / {pct(s.get('true_token_in_head_tokens_2on'))} |")
    P("")
    for name, title in (("ts_sessionA", "TinyStories decoding speed, session A"), ("ts_sessionB", "TinyStories decoding speed, session B (repeat, with form B)"),
                        ("ts_sessionC", "TinyStories decoding speed, session C (repeat for form B)")):
        timing(name, title)
    summary(("ts_sessionA", "ts_sessionB", "ts_sessionC"), "TinyStories decoding speed")
open(os.path.join(ROOT, "results", "n7_tables.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
