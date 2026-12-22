"""EXP-n1f (worker n1): the tables of results/worker_n1_notes.md, generated from the result files (no number is typed
by hand): results/n1_rho_<tag>.json (experiments/n1_rho.py), results/n1_decode_timing_*.json, results/n1_laptop_estimate.json.

  python experiments/n1_report.py [tag=main]  > results/n1_tables_<tag>.md
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag = "main"
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    if k == "tag":
        tag = v
R = json.load(open(os.path.join(ROOT, "results", f"n1_rho_{tag}.json")))
runs = R["runs"]
bt, bta = R["teacher_bits_per_byte"]["all"], R["teacher_bits_per_byte"]["strict"]
f = R["fast_lane_alone"][R["baseline_used_for_rho"]]
out = []
P = out.append
ci = lambda e, k: f"{e['rho'][k]:.3f} [{e['rho_95ci_story_bootstrap'][k][0]:.3f}, {e['rho_95ci_story_bootstrap'][k][1]:.3f}]"
plain = lambda e: e["variant"] == "final" and e["seed"] == 0

P("### rho(K), both families (seed 0, final-layer state added to the input)\n")
P(f"Fast lane alone {f['all']:.4f} bits/byte (strict {f['strict']:.4f}); heavy model {bt:.4f} (strict {bta:.4f}); the gap that rho measures is {f['all'] - bt:.4f} ({f['strict'] - bta:.4f}).\n")
P("| K | S: staleness | S: bits/byte all / strict | S: rho all [95% CI] | S: rho strict [95% CI] | P: staleness | P: bits/byte all / strict | P: rho all [95% CI] | P: rho strict [95% CI] |")
P("|---|---|---|---|---|---|---|---|---|")
for K in (1, 2, 4, 8, 16, 32):
    row = [str(K)]
    for fam in ("S", "P"):
        e = [v for v in runs.values() if v["family"] == fam and v["K"] == K and plain(v)]
        if e:
            e = e[0]
            row += [f"{e['staleness_range'][0]}-{e['staleness_range'][1]}", f"{e['bits_per_byte']['all']:.4f} / {e['bits_per_byte']['strict']:.4f}", ci(e, "all"), ci(e, "strict")]
        else:
            row += ["", "not finished", "", ""]
    P("| " + " | ".join(row) + " |")
P("")
P("### The same runs: tokens with and without a heavy state, validation slice, use of the state\n")
P("| run | tokens 2.. without a heavy state | rho on the tokens that have one | rho on the validation slice (bits/token) | top-1 (fast lane alone " + f"{100 * f['top1']:.1f}%) | train time, s (1 thread) |")
P("|---|---|---|---|---|---|")
for n, e in runs.items():
    if not plain(e):
        continue
    ws = e.get("tokens_with_heavy_state", {}).get("rho")
    P(f"| {n} | {100 * (e['frac_tokens_without_heavy_state'] or 0):.1f}% | {'-' if ws is None else format(ws, '.3f')} | "
      f"{'-' if 'rho_validation_slice' not in e else format(e['rho_validation_slice'], '.3f')} | {100 * e['top1']:.1f}% | {e['train_seconds']:.0f} |")
P("")

# ---- staleness curve ---------------------------------------------------------------------------------------------------
have = [(n, e) for n, e in runs.items() if plain(e) and "by_staleness_bits_per_token" in e]
if have:
    P("### rho by staleness (identical tokens for the three models; bits per token of story tokens 2..)\n")
    P("Each cell: rho = (fast - lagged)/(fast - heavy) on the evaluation tokens predicted at that staleness in that run.\n")
    stal = sorted({int(k) for _, e in have for k in e["by_staleness_bits_per_token"] if int(k) > 0})
    groups = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 8), (9, 12), (13, 16), (17, 24), (25, 32), (33, 48), (49, 64)]
    P("| run | " + " | ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in groups) + " |")
    P("|---|" + "---|" * len(groups))
    for n, e in have:
        cells = []
        for a, b in groups:
            rows = [v for k, v in e["by_staleness_bits_per_token"].items() if a <= int(k) <= b]
            if not rows:
                cells.append("")
                continue
            tok = sum(v["tokens"] for v in rows)
            bf = sum(v["bits_fast"] * v["tokens"] for v in rows) / tok
            bk = sum(v["bits_lagged"] * v["tokens"] for v in rows) / tok
            bh = sum(v["bits_teacher"] * v["tokens"] for v in rows) / tok
            cells.append(f"{(bf - bk) / (bf - bh):.3f}")
        P(f"| {n} | " + " | ".join(cells) + " |")
    P("")
if "advantage_by_position_in_story" in R:
    P("### Where the heavy model's advantage sits (position of the token in its story)\n")
    P("| token index in story | tokens | fast lane alone, bits/token | heavy model, bits/token | difference |")
    P("|---|---|---|---|---|")
    for k, v in R["advantage_by_position_in_story"].items():
        P(f"| {k} | {v['tokens']:,} | {v['bits_fast']:.3f} | {v['bits_teacher']:.3f} | {v['bits_fast'] - v['bits_teacher']:.3f} |")
    P("")

# ---- noise ----------------------------------------------------------------------------------------------------------
P("### Seed noise\n")
fl = R["fast_lane_alone"]
P("Fast lane alone: " + "; ".join(f"{n} (seed {v['seed']}): {v['all']:.4f} all / {v['strict']:.4f} strict" for n, v in fl.items()) + ".")
by = {}
for n, e in runs.items():
    by.setdefault((e["family"], e["K"], e["variant"]), []).append((n, e))
for (fam, K, var), lst in by.items():
    if len(lst) > 1:
        P(f"{fam}, K={K}, {var}: " + "; ".join(f"{n} (seed {e['seed']}): {e['bits_per_byte']['all']:.4f} bits/byte, rho {e['rho']['all']:.3f}"
                                                 + (" (by baseline seed: " + ", ".join(f"{b} {v:.3f}" for b, v in e["rho_all_by_baseline_seed"].items()) + ")" if "rho_all_by_baseline_seed" in e else "")
                                                 for n, e in lst) + ".")
P("")

# ---- variants ---------------------------------------------------------------------------------------------------------
var = [(n, e) for n, e in runs.items() if e["variant"] != "final"]
if var:
    P("### Variants (robustness of the K=8 result)\n")
    P("| run | family | K | what is different | bits/byte all / strict | rho all [95% CI] | rho strict | rho on tokens with a heavy state | plain run of the same family and K: rho all |")
    P("|---|---|---|---|---|---|---|---|---|")
    for n, e in var:
        ref = [v for v in runs.values() if v["family"] == e["family"] and v["K"] == e["K"] and plain(v)]
        ws = e.get("tokens_with_heavy_state", {}).get("rho")
        P(f"| {n} | {e['family']} | {e['K']} | {e['variant']} | {e['bits_per_byte']['all']:.4f} / {e['bits_per_byte']['strict']:.4f} | {ci(e, 'all')} | {e['rho']['strict']:.3f} | "
          f"{'-' if ws is None else format(ws, '.3f')} | {format(ref[0]['rho']['all'], '.3f') if ref else '-'} |")
    P("")

# ---- timing and estimate ------------------------------------------------------------------------------------------------
tfiles = sorted(glob.glob(os.path.join(ROOT, "results", "n1_decode_timing_*.json")))
if tfiles:
    P("### Decoding speed, one CPU thread, cloud CPU child container, NOT target hardware\n")
    P("| session | model | bits/byte | fast lane alone on the clock: tok/s best / median of rounds | bytes/s best | tail evaluations per token | heavy passes | ms per heavy pass (1 CPU thread) | both lanes on this one CPU thread, tok/s |")
    P("|---|---|---|---|---|---|---|---|---|")
    for tf in tfiles:
        T = json.load(open(tf))
        for n, e in T["models"].items():
            bb = e.get("eval_bits_per_byte")
            P(f"| {os.path.basename(tf)[17:-5]} | {n} ({e['family']}, K={e['K']}) | {'-' if bb is None else format(bb, '.4f')} | {e['fast_lane_tokens_per_s_best']:,.0f} / {e['fast_lane_tokens_per_s_median']:,.0f} | "
              f"{e['fast_lane_bytes_per_s_best']:,.0f} | {e['tail_evaluations_per_new_token']:.3f} | {e['heavy_passes']} | "
              f"{'-' if not e['heavy_passes'] else format(1000 * e['heavy_seconds_per_pass'], '.1f')} | {e['both_on_one_cpu_tokens_per_s']:,.0f} |")
        if "heavy_model_alone" in T:
            P(f"| {os.path.basename(tf)[17:-5]} | heavy model alone (PyTorch, own forward, key/value cache, full output layer) | | {T['heavy_model_alone']['new_tokens_per_s']:,.1f} | | | | | |")
    P("")
ep = os.path.join(ROOT, "results", "n1_laptop_estimate.json")
if os.path.exists(ep):
    E = json.load(open(ep))
    P("### Laptop throughput: ESTIMATE (modelled from the constants of M0; nothing here was measured on the laptop)\n")
    P(f"Fast lane rate used: {E['r_fast_tokens_per_s']:,.0f} tok/s ({E['r_fast_source']}).\n")
    da = E["dense_models_alone_on_the_gpu_one_token_per_pass"]
    P("Dense published models alone on the GPU, one token per pass [ESTIMATE]: " + ", ".join(f"{k} {v['tokens_per_s']:,.0f} tok/s" for k, v in da.items()) + ".\n")
    # the dense frontier: published models alone on the same GPU by the same model, with their measured clean bits/byte
    import math
    lad = []
    for k, v in da.items():
        tp = os.path.join(ROOT, "results", f"n1_teacher_{k}_eval.json")
        if os.path.exists(tp):
            lad.append((json.load(open(tp))["from_float32_state"]["all_eval_stories"]["bits_per_byte_excl_first_token"], v["tokens_per_s"], k))
    lad.sort()

    def dense_at(b):
        """tok/s [ESTIMATE] of a dense published-style model of bits/byte b alone on the GPU: log-linear interpolation
        between the two neighbouring published models (None outside their range)."""
        for (b0, r0, _), (b1, r1, _) in zip(lad[:-1], lad[1:]):
            if b0 <= b <= b1:
                w = (b - b0) / (b1 - b0)
                return math.exp((1 - w) * math.log(r0) + w * math.log(r1))
        return None

    P("Published models, measured clean bits/byte (this container) and estimated tok/s alone on the GPU: "
      + "; ".join(f"{k}: {b:.4f} bits/byte, {r:,.0f} tok/s" for b, r, k in lad) + ".\n")
    fa = dense_at(f["all"])
    P(f"Fast lane alone: {f['all']:.4f} bits/byte at {E['r_fast_tokens_per_s']:,.0f} tok/s on one CPU thread (cloud CPU measurement); a dense model of equal bits/byte "
      f"alone on the GPU: {fa:,.0f} tok/s [ESTIMATE, interpolated].\n" if fa else "")
    for heavy, H in E["two_lane"].items():
        if heavy != R["teacher"].split("-")[-1]:
            continue
        P(f"Heavy lane TinyStories-{heavy} (alone on the GPU: {H['heavy_model_alone_tokens_per_s']:,.0f} tok/s [ESTIMATE]). 'dense, equal quality' = tok/s [ESTIMATE] of a published-style dense model "
          f"of the same measured bits/byte alone on the same GPU; ratio = two-lane tok/s / that.\n")
        P("| K | heavy pass, microseconds | P: tok/s (limited by) | P: bits/byte measured (rho) | P: dense, equal quality; ratio | S: tok/s | S: bits/byte measured (rho) | S: dense, equal quality; ratio |")
        P("|---|---|---|---|---|---|---|---|")
        for K, e in H["by_K"].items():
            cell = {}
            for fam in ("S", "P"):
                r = [v for v in runs.values() if v["family"] == fam and v["K"] == int(K) and plain(v)]
                if r:
                    b = r[0]["bits_per_byte"]["all"]
                    dn = dense_at(b)
                    rate = e[f"{fam}_tokens_per_s"]
                    cell[fam] = (f"{b:.4f} ({r[0]['rho']['all']:.3f})", f"{dn:,.0f}; {rate / dn:.2f}x" if dn else "-")
                else:
                    cell[fam] = ("-", "-")
            P(f"| {K} | {e['t_heavy_pass_us']:.0f} | {e['P_tokens_per_s']:,.0f} ({e['P_limited_by']}) | {cell['P'][0]} | {cell['P'][1]} | {e['S_tokens_per_s']:,.0f} | {cell['S'][0]} | {cell['S'][1]} |")
        P("")
print("\n".join(out))
