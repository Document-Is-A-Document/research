"""Worker n3: markdown tables for the notes, straight from the result files (no number is typed by hand).
  python experiments/n3_tables.py coverage     pilot coverage table (results/n3_coverage.json)
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
what = sys.argv[1] if len(sys.argv) > 1 else "coverage"
if what == "coverage":
    d = json.load(open(os.path.join(ROOT, "results", "n3_coverage.json")))["runs"]
    L = json.load(open(os.path.join(ROOT, "results", "n3_lists.json")))
    print("| source (levels) | index | list bytes | c=8 | c=16 | c=32 | keyed list alone, 64 slots | c=16 on gradient-split text |")
    print("|---|---|---|---|---|---|---|---|")
    for name, r in d.items():
        a = r["args"]
        if not a["src"]:
            continue
        v = {x["c"]: x for x in r["rows"] if x["split"] == "valid"}
        g = {x["c"]: x for x in r["rows"] if x["split"] != "valid"}
        if 0 not in v or 16 not in v:
            continue
        gain = lambda rows, c: f"{100 * (rows[c]['true_token_in_shortlist'] - rows[0]['true_token_in_shortlist']):+.2f}" if c in rows else "-"
        meta = r["sources"][0]
        lv = meta.get("pat") or f"{meta.get('key')}/{meta.get('pq')}: {meta.get('levels')}"
        if meta.get("cls"):
            lv += f" [{meta['cls']}]"
        key = f"{a['src']}@{float(a['index_frac'])}"
        by = f"{L[key]['bytes'] / 1e9:.2f} GB" if key in L else "-"
        print(f"| {lv} | {a['index_frac']} | {by} | {gain(v, 8)} | {gain(v, 16)} | {gain(v, 32)} | "
              f"{100 * v[64]['true_token_in_keyed_slot']:.1f}% | {gain(g, 16)} |" if 64 in v else "")
    b = [x for x in d.get("cov_base", {}).get("rows", []) if x["split"] == "valid"]
    if b:
        print(f"\nliteral index alone, m=64, index 0.8: {100 * b[0]['true_token_in_shortlist']:.2f}% of validation targets")

if what == "main":
    # python experiments/n3_tables.py main BASE RUN1 RUN2 ...   (differences are against BASE on identical tokens)
    names = sys.argv[2:]
    R = {n: json.load(open(os.path.join(ROOT, "results", f"n3_{n}.json"))) for n in names}
    b = R[names[0]]["test"]
    print("| run | keyed source | slots c | seed | index | test bits/token | Δ vs baseline | outside overlap | Δ | inside overlap | coverage | top-1 | exact greedy needs tail | keyed lists |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        r = R[n]; t = r["test"]; a = r["args"]
        src = "; ".join((m.get("pat") or f"codes {m.get('key')}/{m.get('pq')}: {m.get('levels')}") + (f" [{m['cls']}]" if m.get("cls") else "") for m in r.get("sources", [])) or "(none)"
        if a.get("aux"):
            src += " + logits of the frozen dense model"
        if int(a.get("freeze_core", 0)):
            src += " [frozen core]"
        d = lambda x, y: f"{x - y:+.4f}"
        print(f"| {n} | {src} | {r.get('keyed_slots_c', 0)} | {int(a['seed'])} | {a['index_frac']} | {t['bits_per_token']:.4f} | {d(t['bits_per_token'], b['bits_per_token'])} | "
              f"{t['outside_overlap32']['bits_per_token']:.4f} | {d(t['outside_overlap32']['bits_per_token'], b['outside_overlap32']['bits_per_token'])} | {t['inside_overlap32']['bits_per_token']:.3f} | "
              f"{100 * t['true_token_in_shortlist']:.2f}% | {100 * t['top1_acc_exact_greedy']:.2f}% | {100 * t['frac_positions_greedy_needs_tail']:.1f}% | {r.get('keyed_lists_bytes', 0) / 1e9:.2f} GB |")
