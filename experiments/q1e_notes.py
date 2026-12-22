"""Q1e (worker q1): the compact tables of results/worker_q1_notes.md, printed as markdown from the result files
(no number is typed by hand).   python experiments/q1e_notes.py [session=TAG]
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import gated_tools as gt  # noqa: E402
RES = os.path.join(ROOT, "results")
A = dict(session="")
for kv_ in sys.argv[1:]:
    k, v = kv_.split("=", 1)
    A[k] = v
ld = lambda n: json.load(open(os.path.join(RES, n))) if os.path.exists(os.path.join(RES, n)) else None
K = "bits_per_byte_excl_first_token"

DESC = {
    "ref_L0": "plain two-level, no core", "ref_L1": "plain two-level, 1 layer", "ref_L2": "plain two-level, 2 layers",
    "ref_d64L1": "plain two-level, d=64, 1 layer", "ref_L1F": "plain 1 layer + trigger features in the core's input",
    "g_i": "(i) 1 layer, standard k/v; cheap exit of the brief", "g_is": "(iii) 1 layer, static k/v; cheap exit of the brief",
    "g_ii": "(ii) 2 layers, exit after layer 1", "g_iiis": "(iii) 2 layers, static k/v; cheap exit of the brief",
    "g_isS": "1 layer static + cached summary (trains the full state)", "g_isE": "1 layer static + trigger features",
    "g_isS2E": "1 layer static + read-only summary + trigger features", "g_isEM": "1 layer static + trigger features + MLP(128)",
    "g_L0EM": "NO core: trigger features + MLP(128) (\"full\" exit = plain zero-layer model)",
    "g_iiisEM": "2 layers static + trigger features + MLP(128)",
    "g_isFEM": "1 layer static, trigger features in the core's input (read by both exits) + MLP(128) in the cheap exit",
    "g_isEc": "g_isE with the combined head at full positions", "g_isEMc": "g_isEM with the combined head at full positions",
    "g_isFEMc": "g_isFEM with the combined head at full positions", "g_iiisEMc": "g_iiisEM with the combined head at full positions",
    "ref256_L2F": "plain two-level, d=256, 2 layers, trigger features in the core's input, 20M tokens",
    "g256FEM": "d=256, 2 layers static, trigger features in the core's input + MLP(256) in the cheap exit, 20M tokens",
    "g256FEMc": "g256FEM with the combined head at full positions",
    "g_isEM_80M": "1 layer static + trigger features + MLP(128), 80M tokens",
    "wt_ref_L0": "WikiText: plain, no core", "wt_ref_L1": "WikiText: plain, 1 layer", "wt_ref_L2": "WikiText: plain, 2 layers",
    "wt_g_is": "WikiText: 1 layer static; cheap exit of the brief", "wt_g_isEM": "WikiText: 1 layer static + trigger features + MLP(128)"}
ORDER = list(DESC)
runs = {}
for n in ORDER:
    r = ld(f"q1_{n}.json")
    if r and "eval" in r:
        runs[n] = r


def f4(x):
    return "" if x is None else f"{x:.4f}"


def blk(r, sub, en):
    b = r.get({"clean": "eval_clean", "strict": "eval_strict", "all": "eval", "outside": "eval_outside"}[sub])
    return None if b is None or en not in b else b[en]


print("### Models (bits/byte: clean / strict / all-contaminated; WikiText: all test tokens / outside train-overlap spans)\n")
print("| run | model | multiply-adds per token: cheap path / full path | cheap exit bits/byte | full exit bits/byte | top-1 clean: cheap / full | exact greedy needs tail (clean): cheap / full | train s |")
print("|---|---|---|---|---|---|---|---|")
for n, r in runs.items():
    ts = r["args"].get("data", "ts") == "ts"
    subs = ("clean", "strict", "all") if ts else ("all", "outside")
    kk = K if ts else "bits_per_byte"
    a = r["args"]
    two = len(r["exit_names"]) == 2
    m = gt.madds(int(a["d"]), int(a["L"]), int(a["m"]), r["vocab"], a["kv"] if a["kv"] != "mix" else "static", int(a["exit_layer"]), 2 if two else 1,
                 int(a.get("cmlp", 0)), int(a.get("cema", 0)) + int(a.get("fema", 0)))
    if int(a.get("summ", 0)):
        m["full"] += int(a["d"]) ** 2
    cost = f"{m['always'] / 1000:.1f}k" + (f"{'' if not m['skip'] else ' + ' + format(m['skip'] / 1000, '.1f') + 'k k/v'} / {(m['always'] + m['full']) / 1000:.1f}k" if two else "")
    def cell(en):
        return " / ".join(f4(blk(r, s_, en)[kk]) if blk(r, s_, en) else "" for s_ in subs)
    h = subs[0]
    c, f = (blk(r, h, "cheap") if two else None), blk(r, h, "full")
    print(f"| {n} | {DESC[n]} | {cost} | {cell('cheap') if two else ''} | {cell('full')} | "
          f"{'' if c is None else format(100 * c['top1_acc_exact_greedy_content'], '.1f') + '%'} / {100 * f['top1_acc_exact_greedy_content']:.1f}% | "
          f"{'' if c is None else format(100 * c['frac_positions_greedy_needs_tail'], '.1f') + '%'} / {100 * f['frac_positions_greedy_needs_tail']:.1f}% | {r.get('train_seconds') or 0:.0f} |")
print("\nFor the two models with a cached summary the cheap exit's number depends on the gate pattern; the table gives it for the top-probability gate at 0.5 (56–57% of the tokens full).")

curves = {n: ld(f"q1_curve_{n}.json") for n in ORDER}
curves = {n: c for n, c in curves.items() if c and "headline_subset" in c}
GRID = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
for sub in ("clean", "strict"):
    print(f"\n### Curves on the {sub} stories: bits/byte (fraction of tokens that take the full exit)\n")
    print("| model | gate | " + " | ".join(f"target {g:.1f}" if g not in (0, 1.0) else ("never" if g == 0 else "always") for g in GRID) + " |")
    print("|---|---|" + "---|" * len(GRID))
    for n, c in curves.items():
        if sub not in c["subsets"]:
            continue
        for g in ("top", "mlptok"):
            if g not in c["gates"]:
                continue
            rows = c["gates"][g]
            theta = rows[0].get("theta") is not None
            cells = []
            for t in GRID:
                lab = (lambda r_: r_["theta"]) if theta else (lambda r_: r_["target_frac"])
                tt = 1.01 if (theta and t == 1.0) else t
                rr = [r_ for r_ in rows if abs(lab(r_) - tt) < 1e-9]
                cells.append("" if not rr else f"{rr[0]['eval'][sub][K]:.4f} ({rr[0]['eval'][sub]['frac_full']:.2f})")
            print(f"| {n} | {g}{' (threshold on P, in the loop; column = threshold)' if theta else ''} | " + " | ".join(cells) + " |")

for sub in ("clean", "strict"):
    print(f"\n### Speed-up in multiply-adds per token over the plain model of the same depth at equal and near-equal bits/byte, {sub} stories\n")
    print("head-only cost / with the tail at its measured teacher-forced rate (fraction of tokens taking the full exit). All values are linear interpolations between the two neighbouring measured points of the curve.\n")
    print("| model | reference (bits/byte) | gate | equal | +0.005 | +0.01 | +0.02 |"); print("|---|---|---|---|---|---|---|")
    for n, c in curves.items():
        sp = c.get("speedup_vs_reference_madds", {}).get(sub)
        if not sp:
            continue
        for g in ("top", "mlptok", "oracle"):
            if g not in sp:
                continue
            cells = []
            for tag in ("equal_bits_per_byte", "loss_0.005", "loss_0.01", "loss_0.02"):
                v = sp[g][tag]
                h, x = v["madds_per_token_head_only"], v["madds_per_token_exact_greedy"]
                cells.append("not reached" if h is None else f"{h['speedup']:.2f}× / {x['speedup']:.2f}× ({h['frac_full']:.2f})")
            print(f"| {n} | {c['reference']['name']} ({c['reference'][sub]['bits_per_byte']:.4f}) | {g}{' (not a valid gate)' if g == 'oracle' else ''} | " + " | ".join(cells) + " |")

def interp_cost(rows, sub, target, ckey):
    pts = [(r_["eval"][sub][K], r_["eval"][sub][ckey], r_["eval"][sub]["frac_full"]) for r_ in rows]
    for i, (b, c_, f_) in enumerate(pts):
        if b <= target:
            if i == 0:
                return c_, f_
            b0, c0, f0 = pts[i - 1]
            w = (b0 - target) / (b0 - b) if b0 != b else 1.0
            return c0 + w * (c_ - c0), f0 + w * (f_ - f0)
    return None


print("\n### The same against the model's OWN full exit (no plain model involved): cost of always running the core / cost at a loss of X bits/byte, clean stories\n")
print("head-only multiply-adds / with the tail (fraction of tokens taking the full exit); linear interpolation between measured points.\n")
print("| model | own full exit, bits/byte | gate | +0.005 | +0.01 | +0.02 |"); print("|---|---|---|---|---|---|")
for n, c in curves.items():
    if "clean" not in c["subsets"]:
        continue
    for g in ("top", "mlptok"):
        if g not in c["gates"]:
            continue
        rows = c["gates"][g]
        full = rows[-1]["eval"]["clean"]
        cells = []
        for dlt in (0.005, 0.01, 0.02):
            a_ = interp_cost(rows, "clean", full[K] + dlt, "madds_per_token_head_only"); b_ = interp_cost(rows, "clean", full[K] + dlt, "madds_per_token_exact_greedy")
            cells.append("not reached" if a_ is None else f"{full['madds_per_token_head_only'] / a_[0]:.2f}× / {full['madds_per_token_exact_greedy'] / b_[0]:.2f}× ({a_[1]:.2f})")
        print(f"| {n} | {full[K]:.4f} | {g} | " + " | ".join(cells) + " |")

print("\n### Where the gain of the core sits (clean stories)\n")
print("| model | mean gain of the full exit, bits/token | full better by > 0.1 bit | cheap better by > 0.1 bit | both exits pick the same greedy token | share of the positive gain in the top 10% / 20% of tokens | rank correlation gate score vs realised gain: top / mlptok | cheap head's top probability > 0.5 / > 0.9 on |")
print("|---|---|---|---|---|---|---|---|")
for n, c in curves.items():
    gd = c.get("gain_distribution_eval_bits")
    if not gd:
        continue
    rc = c.get("gate_rank_correlation_with_gain_held", {})
    hi5 = sum(b["frac_tokens"] for b in gd["by_cheap_top_prob_bin"] if b["p_lo"] >= 0.5); hi9 = sum(b["frac_tokens"] for b in gd["by_cheap_top_prob_bin"] if b["p_lo"] >= 0.9)
    sg = gd.get("same_greedy_token_overall")
    print(f"| {n} | {gd['mean_gain']:.3f} | {100 * gd['frac_tokens_full_better_by_more_than']['0.1']:.0f}% | {100 * gd['frac_tokens_cheap_better_by_more_than']['0.1']:.0f}% | "
          f"{'' if sg is None else format(100 * sg, '.0f') + '%'} | {100 * gd['share_of_positive_gain_in_top_fraction_of_tokens']['0.1']:.0f}% / {100 * gd['share_of_positive_gain_in_top_fraction_of_tokens']['0.2']:.0f}% | "
          f"{rc.get('top', float('nan')):.2f} / {rc.get('mlptok', float('nan')):.2f} | {100 * hi5:.0f}% / {100 * hi9:.0f}% |")

print("\n### The core's gain by the cheap head's confidence (clean stories)\n")
print("| model | cheap head's top probability | share of tokens | bits/token cheap | bits/token full | gain of the core, bits/token | both exits pick the same greedy token |"); print("|---|---|---|---|---|---|---|")
for n, c in curves.items():
    gd = c.get("gain_distribution_eval_bits")
    if not gd or n.startswith("mini"):
        continue
    for lo, hi in ((0.0, 0.5), (0.5, 0.9), (0.9, 1.01)):
        bs = [b for b in gd["by_cheap_top_prob_bin"] if b["p_lo"] >= lo - 1e-9 and b["p_hi"] <= hi + 1e-9]
        w = sum(b["frac_tokens"] for b in bs)
        if not w:
            continue
        avg = lambda k_: sum(b[k_] * b["frac_tokens"] for b in bs) / w
        print(f"| {n} | {lo:.1f}–{min(hi, 1.0):.1f} | {100 * w:.1f}% | {avg('bits_cheap'):.3f} | {avg('bits_full'):.3f} | {avg('bits_cheap') - avg('bits_full'):.3f} | {100 * avg('same_greedy_token'):.1f}% |")

if A["session"]:
    D = ld(f"q1_decode_{A['session']}.json")
    print(f"\n### Decoding, session {A['session']} ({D['machine']}; 1 thread; {D['sequences']} prompts of {D['prompt_tokens']} tokens from clean stories, {D['new_tokens']} new tokens; best of {D['reps_per_pass']} in each of two passes)\n")
    base = None
    print("| configuration | bits/byte clean / strict (teacher-forced) | tokens taking the full exit: teacher-forced / free-running | exact greedy tok/s: pass 1 / pass 2 | bytes/s (best) | tails per token | head-only tok/s: pass 1 / pass 2 | µs per token after the first: exact / head-only | exact = reference |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, c in D["configs"].items():
        ex, ho = c["exact_greedy"], c["head_only"]
        ff = c.get("frac_full_teacher_forced_clean")
        print(f"| {label} | {c['bits_per_byte_clean']:.4f} / {c['bits_per_byte_strict']:.4f} | {'' if ff is None else format(ff, '.2f')} / {ex['frac_full_exit_free_running']:.2f} | "
              f"{ex['tokens_per_s_pass1']:,.0f} / {ex['tokens_per_s_pass2']:,.0f} | {ex['bytes_per_s_best']:,.0f} | {ex['tail_evaluations_per_new_token']:.3f} | "
              f"{ho['tokens_per_s_pass1']:,.0f} / {ho['tokens_per_s_pass2']:,.0f} | {ex['us_per_token_after_the_first_best']:.1f} / {ho['us_per_token_after_the_first_best']:.1f} | {c['exact_greedy_equals_reference_on_prompts']} |")

minis = {os.path.basename(p)[len("q1_mini_"):-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "q1_mini_*.json")))}
if minis:
    print("\n### Cheap-exit design mini-runs (6M gradient tokens, d=128, 1 layer; bits/token on the held-out train slice, 13% of which lies in stories that are also in the index)\n")
    print("| run | own token table D | match-order rows | previous-token tables | trigger tables | MLP | cheap loss weight | cheap exit | full exit |"); print("|---|---|---|---|---|---|---|---|---|")
    for n, r in minis.items():
        if "held" not in r:
            continue
        a = r["args"]
        two = len(r["exit_names"]) == 2
        print(f"| mini_{n} | {int(a['cemb']) if two else ''} | {int(a['clev']) if two else ''} | {int(a['cctx']) if two else ''} | {int(a.get('cema', 0)) if two else ''} | {int(a.get('cmlp', 0)) if two else ''} | "
              f"{a['wc'] if two else ''} | {f4(r['held']['cheap']['bits_per_token_all']) if two else ''} | {r['held']['full']['bits_per_token_all']:.4f} |")
