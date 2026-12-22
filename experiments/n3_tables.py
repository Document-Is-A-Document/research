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
    order = sorted(d.items(), key=lambda kv: (-float(kv[1]["args"]["index_frac"]), (kv[1]["sources"] or [{}])[0].get("kind", ""), kv[0]))
    for name, r in order:
        a = r["args"]
        if not a["src"] or name.startswith("smoke"):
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
        if meta.get("lag"):
            lv += f" (lag{meta['lag']})"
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

if what == "sweep":
    # python experiments/n3_tables.py sweep NEURAL_PREFIX CONTROL_PREFIX   e.g. nk ctl_class  (runs <prefix>_i<frac>, <prefix>_s0 for 0.8)
    npre, cpre = sys.argv[2], sys.argv[3]
    w4 = {0.1: "exp04g_w4_idx_0p1.json", 0.2: "exp04g_w4_idx_0p2.json", 0.4: "exp04g_w4_idx_0p4.json", 0.8: "exp04g_esc64_prior.json"}
    print("| index tokens | baseline (w4 / M17, all tokens) | neural keys: all / outside overlap (Δ baseline, all) | control: all / outside overlap (Δ baseline, all) | neural − control: all / outside | coverage: baseline / neural / control |")
    print("|---|---|---|---|---|---|")
    for fr in (0.1, 0.2, 0.4, 0.8):
        def ld(pre):
            f = os.path.join(ROOT, "results", f"n3_{pre}_{'s0' if fr == 0.8 else 'i' + str(fr)}.json")
            r = json.load(open(f)) if os.path.exists(f) else None
            return r if r and "test" in r else None
        n, c = ld(npre), ld(cpre)
        b = json.load(open(os.path.join(ROOT, "results", w4[fr])))
        o = lambda t: t["outside_overlap32"]["bits_per_token"]
        both = lambda r: "pending" if r is None else f"{r['test']['bits_per_token']:.4f} / {o(r['test']):.4f}"
        cov = lambda r: "pending" if r is None else f"{100 * r['test']['true_token_in_shortlist']:.2f}%"
        diff = "pending" if n is None or c is None else f"{n['test']['bits_per_token'] - c['test']['bits_per_token']:+.4f} / {o(n['test']) - o(c['test']):+.4f}"
        dn = "pending" if n is None else f"{n['test']['bits_per_token'] - b['test']['bits_per_token']:+.4f}"
        dc = "pending" if c is None else f"{c['test']['bits_per_token'] - b['test']['bits_per_token']:+.4f}"
        print(f"| {b['index_tokens'] / 1e6:.1f} M ({fr}) | {b['test']['bits_per_token']:.4f} | {both(n)} ({dn}) | {both(c)} ({dc}) | {diff} | "
              f"{100 * b['test']['true_token_in_shortlist']:.2f}% / {cov(n)} / {cov(c)} |")
if what == "timing":
    # python experiments/n3_tables.py timing OUT [OUT2 ...]
    for out in sys.argv[2:]:
        T_ = json.load(open(os.path.join(ROOT, "results", f"n3_timing_{out}.json")))
        ref = [k for k in next(iter(T_["configs"].values())) if k.startswith("ratio_to_")][0]
        print(f"\nsession {out}: {T_['rounds']} interleaved rounds, {T_['sequences']} prompts x {T_['new_tokens']} new tokens, 1 thread, {T_['machine']}")
        print("| configuration | cores per token | test bits/token | tok/s best | tok/s median | bytes/s median | speed vs two-level baseline exact (median of per-round ratios) | tail evaluations per token | CPU/wall |")
        print("|---|---|---|---|---|---|---|---|---|")
        for n, c in T_["configs"].items():
            bits = c.get("test_bits_per_token")
            print(f"| {n} | {c.get('cores_per_token', 1)} | {'-' if bits is None else f'{bits:.4f}'} | {c['tok_per_s_best']:.0f} | {c['tok_per_s_median']:.0f} | {c['tok_per_s_median'] * T_['bytes_per_token_test']:.0f} | "
                  f"{c[ref]:.3f} | {c['tail_evaluations_per_new_token']:.3f} | {c['cpu_over_wall']:.2f} |")
