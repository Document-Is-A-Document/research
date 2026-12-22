"""Task q6: collect every finished run into tables (markdown on stdout and results/q6_tables.md) and
results/q6_summary.json.  Missing runs are shown as "-".  No measurement is made here.

  python experiments/q6_table.py
Conditions (bits/byte on the domain's evaluation set; in brackets the ORIGINAL TinyStories evaluation set):
  a  base model, nothing changed          b  new text written to the index (no gradient step)
  c  index replaced by the new text only  d  gradient fine-tuning, index untouched (two-level model; same-core full softmax)
  e  written, then fine-tuned (80% written, fine-tuned on the other 20%, then that 20% written too)
"""
import glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
NAMES = {"d1": "D1 TinyStoriesV2-GPT4 (same genre, GPT-4 only)", "d2": "D2 WikiText-103 (far out of domain)",
         "d3": "D3 TinyStories with invented character names"}
SIZES = [100_000, 1_000_000, 10_000_000, 50_000_000]


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def sz(n):
    return {100_000: "1e5", 1_000_000: "1e6", 4_000_000: "4e6", 10_000_000: "1e7", 50_000_000: "5e7"}.get(int(n), f"{n:.0e}")


def cell(r, key="bpb"):
    """'domain (original; cost)' for a result dict with domain_eval / original_eval."""
    if r is None:
        return "-"
    return f"{r['domain_eval'][key]:.3f} ({r['original_eval']['bpb']:.3f})"


FT = {}
for p in glob.glob(os.path.join(RES, "q6_ft_*.json")):
    r = json.load(open(p))
    FT[r["name"]] = r
S = {"domains": {}}
out = []
P = out.append
for dom in ("d1", "d2", "d3"):
    M, MT = load(f"q6_memory_{dom}.json"), load(f"q6_memory_tail_{dom}.json")
    if M is None:
        continue
    Sd = S["domains"][dom] = {"rows": []}
    a = M["a_base"]
    P(f"\n### {NAMES[dom]}\n")
    P(f"Base two-level model (a): **{a['domain_eval']['bpb']:.3f}** bits/byte on this domain, {a['original_eval']['bpb']:.3f} on the original "
      f"evaluation set; true token in the 64-candidate list {100 * a['domain_eval']['in_shortlist']:.1f}%.")
    fa = None
    full0 = load("q6_full_base_eval.json")
    if full0 and dom in full0:
        fa = full0[dom]
        P(f"Base full-softmax model, same core: **{fa['domain_eval']['bpb']:.3f}** on this domain, {fa['original_eval']['bpb']:.3f} on the original set.")
    Sd["a_two_level"] = a
    Sd["a_full_softmax"] = fa
    P("")
    P(f"Fine-tuning budgets (gradient tokens): 1e5 added -> 1e5 (1 epoch) / 1e6 (10 epochs); 1e6 -> 1e6 / 4e6; 1e7 -> 1e7 (1 epoch). "
      f"e: 1e5, 1e6, 1e6 gradient tokens on the last 20% of the text.\n")
    P("| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (small / large budget) | e write + FT | e write + 6 scalars |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    budgets = {100_000: (100_000, 1_000_000), 1_000_000: (1_000_000, 4_000_000), 10_000_000: (None, 10_000_000), 50_000_000: (None, None)}
    eG = {100_000: 100_000, 1_000_000: 1_000_000, 10_000_000: 1_000_000}
    runs = {r["added_tokens"]: r for r in M["runs"]}
    for N in SIZES:
        if N not in runs:
            continue
        r = runs[N]
        g1, g2 = budgets[N]
        d1 = FT.get(f"{dom}_d_two_N{sz(N)}_G{sz(g1)}") if g1 else None
        d2 = FT.get(f"{dom}_d_two_N{sz(N)}_G{sz(g2)}") if g2 else None
        f1 = FT.get(f"{dom}_d_full_N{sz(N)}_G{sz(g1)}") if g1 else None
        f2 = FT.get(f"{dom}_d_full_N{sz(N)}_G{sz(g2)}") if g2 else None
        e = FT.get(f"{dom}_e_two_N{sz(N)}_G{sz(eG[N])}") if N in eG else None
        es = FT.get(f"{dom}_e_scalars_N{sz(N)}_G1e5") if N in eG else None
        c = lambda x, k="final": cell(x[k]) if x and k in x else "-"
        P(f"| {sz(N)} | {cell(r['b_added'])} | {cell(r['c_replaced'])} | {c(d1)} | {c(d2)} | {c(f1)} | {c(f2)} | {c(d1, 'final_then_write')} / {c(d2, 'final_then_write')} | {c(e)} | {c(es)} |")
        row = {"added_tokens": N, "a": a["domain_eval"]["bpb"], "b": r["b_added"]["domain_eval"]["bpb"], "c": r["c_replaced"]["domain_eval"]["bpb"],
               "b_original": r["b_added"]["original_eval"]["bpb"], "c_original": r["c_replaced"]["original_eval"]["bpb"],
               "b_write_cpu_seconds": r["b_added"]["write_cpu_seconds"], "c_build_cpu_seconds": r["c_replaced"]["build_cpu_seconds"]}
        for tag, x in (("d_two_small", d1), ("d_two_large", d2), ("d_full_small", f1), ("d_full_large", f2), ("e", e), ("e_scalars", es)):
            if x:
                row[tag] = x["final"]["domain_eval"]["bpb"]; row[tag + "_original"] = x["final"]["original_eval"]["bpb"]
                row[tag + "_cpu_seconds"] = x["finetune"]["cpu_seconds"]; row[tag + "_gradient_tokens"] = x["finetune"]["gradient_tokens"]
                if "final_then_write" in x:
                    row[tag + "_then_write"] = x["final_then_write"]["domain_eval"]["bpb"]
        Sd["rows"].append(row)
    P("")
    P("CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):")
    P("")
    P("| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |")
    P("|---|---|---|---|---|---|---|")
    for row in Sd["rows"]:
        g = lambda k: f(row.get(k), 0) if row.get(k) is not None else "-"
        P(f"| {sz(row['added_tokens'])} | {row['b_write_cpu_seconds']:.1f} | {row['c_build_cpu_seconds']:.1f} | {g('d_two_small_cpu_seconds')} / {g('d_two_large_cpu_seconds')} "
          f"| {g('d_full_small_cpu_seconds')} / {g('d_full_large_cpu_seconds')} | {g('e_cpu_seconds')} | {g('e_scalars_cpu_seconds')} |")
    if MT is not None:
        at = MT["a_base"]
        P("")
        P(f"Count-tail (\"memory-ready\") model, same core: base **{at['domain_eval']['bpb']:.3f}** on this domain, {at['original_eval']['bpb']:.3f} on the original set.")
        P("")
        P("| added tokens | b' write (index + tail) | c' replace (index + tail) | write CPU-s incl. tail |")
        P("|---|---|---|---|")
        Sd["tail_rows"] = []
        for r in MT["runs"]:
            P(f"| {sz(r['added_tokens'])} | {cell(r['b_added'])} | {cell(r['c_replaced'])} | {r['b_added'].get('write_incl_tail_cpu_seconds', 0):.1f} |")
            Sd["tail_rows"].append({"added_tokens": r["added_tokens"], "b": r["b_added"]["domain_eval"]["bpb"], "c": r["c_replaced"]["domain_eval"]["bpb"],
                                    "b_original": r["b_added"]["original_eval"]["bpb"], "c_original": r["c_replaced"]["original_eval"]["bpb"]})
        Sd["a_tail"] = at
    if dom == "d3":
        P("")
        P("Bits per occurrence of a character name (sum over the name's tokens); original names on the original evaluation set for reference:")
        P("")
        ref = a["original_eval"].get("bits_per_name_occurrence")
        P(f"| added tokens | a base | b write | c replace | d two-level FT large | d full FT large | e write + FT | familiar names, base model, original set |")
        P("|---|---|---|---|---|---|---|---|")
        for N in SIZES:
            if N not in runs:
                continue
            r = runs[N]
            g2 = budgets[N][1]
            x = lambda t: (FT.get(t) or {}).get("final", {}).get("domain_eval", {}).get("bits_per_name_occurrence")
            P(f"| {sz(N)} | {f(a['domain_eval']['bits_per_name_occurrence'], 1)} | {f(r['b_added']['domain_eval']['bits_per_name_occurrence'], 1)} "
              f"| {f(r['c_replaced']['domain_eval']['bits_per_name_occurrence'], 1)} | {f(x(f'{dom}_d_two_N{sz(N)}_G{sz(g2)}') if g2 else None, 1)} "
              f"| {f(x(f'{dom}_d_full_N{sz(N)}_G{sz(g2)}') if g2 else None, 1)} | {f(x(f'{dom}_e_two_N{sz(N)}_G{sz(eG[N])}') if N in eG else None, 1)} | {f(ref, 1)} |")
# clean single-thread write timings where they exist (the q6_memory runs were partly made beside other jobs)
_TM = load("q6_timing.json")
if _TM:
    clean = {(r["domain"], r["added_tokens"]): r["write_cpu_seconds"] for r in _TM["rows"]}
    for dom, Sd in S["domains"].items():
        for row in Sd["rows"]:
            if (dom, row["added_tokens"]) in clean:
                row["b_write_cpu_seconds_beside_other_jobs"] = row["b_write_cpu_seconds"]
                row["b_write_cpu_seconds"] = clean[(dom, row["added_tokens"])]
# ---- the plain answer: share of the fine-tuning gain that writing gives, and at what share of the cost
P("\n### Writing against fine-tuning: gain and cost\n")
P("Gain = bits/byte below the unchanged base two-level model (a) on the domain's evaluation set. Fine-tuning = the two-level model fine-tuned "
  "on the same text, larger budget (condition d). Cost = CPU-seconds (all threads; write = clean single-thread timing).\n")
P("| domain | added tokens | gain of writing (b) | gain of fine-tuning (d) | gain of both (e) | b as share of d | write CPU-s | fine-tune CPU-s | cost share | full-softmax FT reaches | b reaches |")
P("|---|---|---|---|---|---|---|---|---|---|---|")
for dom, Sd in S["domains"].items():
    for row in Sd["rows"]:
        d = row.get("d_two_large", row.get("d_two_small"))
        if d is None:
            continue
        cpu = row.get("d_two_large_cpu_seconds", row.get("d_two_small_cpu_seconds"))
        gb, gd = row["a"] - row["b"], row["a"] - d
        ge = row["a"] - row["e"] if "e" in row else None
        row.update(gain_b=gb, gain_d=gd, share_b_of_d=gb / gd if gd else None, cost_share=row["b_write_cpu_seconds"] / cpu)
        P(f"| {dom} | {sz(row['added_tokens'])} | {gb:.3f} | {gd:.3f} | {f(ge)} | {100 * gb / gd:.0f}% | {row['b_write_cpu_seconds']:.1f} | {cpu:.0f} "
          f"| {100 * row['b_write_cpu_seconds'] / cpu:.2f}% | {f(row.get('d_full_large', row.get('d_full_small')))} | {row['b']:.3f} |")
# ---- cost of writing and of looking up through the overlay (clean single-thread timings)
TM = load("q6_timing.json")
if TM:
    P("\n### Cost of the write and of the lookup (one thread, idle machine; cloud CPU, not target hardware)\n")
    P(f"Rebuilding the main index alone from scratch (2e8 tokens): {TM['full_rebuild_seconds_of_the_main_index_alone_for_reference']:.0f} s, ~8.8 GB peak. "
      f"Main index {TM['main_index_bytes'] / 1e6:.0f} MB + {TM['main_index_count_bytes'] / 1e6:.0f} MB of counts kept for merging.\n")
    P("| domain | added tokens | write s | tokens/s | delta state MB | overlay MB | lookup ns/position: main index | main + overlay (domain text) | ratio | main + overlay (original text) | ratio | context lookups answered by the overlay (domain / original) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in TM["rows"]:
        a, b = r["lookup"]["domain_eval"], r["lookup"]["original_eval"]
        P(f"| {r['domain']} | {sz(r['added_tokens'])} | {r['write_wall_seconds']:.2f} | {r['write_tokens_per_second'] / 1e3:.0f}k | {r['delta']['delta_state_bytes'] / 1e6:.0f} "
          f"| {r['delta']['overlay_bytes'] / 1e6:.0f} | {a['ns_per_position_main_index']:.0f} | {a['ns_per_position_main_plus_overlay']:.0f} | {a['ratio']:.2f} "
          f"| {b['ns_per_position_main_plus_overlay']:.0f} | {b['ratio']:.2f} | {100 * a['share_of_context_lookups_answered_by_overlay']:.0f}% / {100 * b['share_of_context_lookups_answered_by_overlay']:.0f}% |")
open(os.path.join(RES, "q6_tables.md"), "w").write("\n".join(out) + "\n")
json.dump(S, open(os.path.join(RES, "q6_summary.json"), "w"), indent=1)
print("\n".join(out))
