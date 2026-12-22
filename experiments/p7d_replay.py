"""p7d: offline replay of lossless speculative decoding of a published TinyStories target with free drafts (step 3 of p7).

  python experiments/p7d_replay.py TARGET SET [drafters=context,human_1e6,...]      TARGET: 28M | 8M | 3M   SET: dev | test
In : results/p7_ref_<TARGET>_<SET>.json.gz (p7a), the drafters that exist (stores, tiny checkpoints)
Out: results/p7_replay_<TARGET>_<SET>.json;  per-position draft tables cached in data/p7/tab_*.npz

For every drafter the per-position table (p7_replay.build_table) says how many of its draft tokens (draft length 32) equal
the target's own greedy tokens at every position of every reference output. From the tables, for k in 4, 8, 16, 32:
tokens emitted per target weight pass (the lossless speed ratio if verifying extra positions were free), mean accepted
length, fraction of passes accepting nothing, drafted positions per pass, 95% bootstrap interval over prompts, and the
predicted speed ratio T / (passes + alpha * drafted positions) for alpha = 0.02, 0.05, 0.1, 0.2 (M7 with free drafts).
Token and pass counts are exact for greedy decoding and hardware-independent; nothing here is a timing.
Rules with a free parameter (minimum match order n0 below which the tiny model drafts instead of the suffix match;
confidence cut tau; k for a given alpha) are evaluated on a grid; with SET=test the value chosen on SET=dev (run first) is
reported as "selected", so that nothing is tuned on the prompts it is reported on.
"""
import gzip, json, os, re, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import p7_common as pc  # noqa: E402
import p7_replay as pr  # noqa: E402
import p7_factory as pf  # noqa: E402

TARGET, SET = sys.argv[1], sys.argv[2]
A = dict(drafters="")
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    A[k] = v
KS = (4, 8, 16, 32)
KGRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
N0S = (2, 3, 4, 5, 6, 8, 10, 12, 16)
TAUS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
C0S = (0.3, 0.5, 0.7, 0.9)
ALPHAS = ("0.02", "0.05", "0.1", "0.2")
G = json.load(gzip.open(os.path.join(ROOT, "results", f"p7_ref_{TARGET}_{SET}.json.gz"), "rt"))
items = G["items"]
P7 = os.path.join(ROOT, "data", "p7")
t_start = time.time()

# ---- which drafters exist ------------------------------------------------------------------------------------------
names = ["context", "human_1e6", "human_1e7", "human_1e8", "human_all"]
self_sizes = []
sg = os.path.join(P7, f"selfgen_{TARGET}.npz")
if os.path.exists(sg):
    nd = len(np.load(sg)["lens"])
    self_sizes = [f"self_{n}" for n in (256, 1024, 4096, 16384, 65536) if n < nd]
    names += self_sizes + ["self"]
ck = lambda n: os.path.exists(os.path.join(ROOT, "data", "ckpt", f"p7_{n}.pt")) and "eval" in json.load(open(os.path.join(ROOT, "results", f"p7_tiny_{n}.json")))
tinies = []
if ck("tiny40M"):
    tinies += ["tiny", "tinyho"]
if ck(f"tinyA_{TARGET}"):
    tinies += ["tinyA"]
for sfx in ("_65k", "_d256"):                                           # further agreement-trained drafters, if they exist
    if ck(f"tinyA_{TARGET}{sfx}"):
        tinies += [f"tinyA{sfx}"]
names += tinies
if A["drafters"]:
    names = A["drafters"].split(",")
    tinies = [n for n in names if n.startswith("tiny")]
    self_sizes = [n for n in names if n.startswith("self_")]
print(TARGET, SET, "drafters:", names, flush=True)

tabs, info = {}, {}
for name in names:
    p = os.path.join(P7, f"tab_{TARGET}_{SET}_{re.sub('[^A-Za-z0-9_.]', '-', name)}.npz")
    stamp = None
    if name.startswith("tiny"):                                         # a retrained checkpoint invalidates the table
        nm = f"tinyA_{TARGET}{name[5:]}" if name.startswith("tinyA") else (name.split(":")[1] if ":" in name else "tiny40M")
        stamp = os.path.getmtime(os.path.join(ROOT, "data", "ckpt", f"p7_{nm}.pt"))
    if name.startswith("self"):
        stamp = os.path.getmtime(sg)
    if os.path.exists(p) and (stamp is None or os.path.getmtime(p) > stamp):
        tabs[name] = dict(np.load(p))
    else:
        t0 = time.time()
        dr = pf.make(name, TARGET)
        tabs[name] = pr.build_table(items, dr, K=pr.K_MAX, want_conf=name.startswith("tiny"),
                                    want_alt=name.startswith("tiny") and not name.startswith("tinyho"))
        tabs[name]["seconds"] = np.float64(time.time() - t0)
        if name.startswith("tiny"):
            tabs[name]["drafter_steps"] = np.int64(dr.t.steps); tabs[name]["drafter_tail_evals"] = np.int64(dr.t.tail_evals)
        si = pf.store_info(name, TARGET)
        if si:
            tabs[name]["store_tokens"] = np.int64(si[0]); tabs[name]["store_bytes"] = np.int64(si[1])
            if len(si) > 2:
                tabs[name]["store_docs"] = np.int64(si[2]); tabs[name]["store_generated_tokens"] = np.int64(si[3])
        np.savez(p, **tabs[name])
        print("table", name, round(time.time() - t0, 1), "s", flush=True)
    info[name] = {k: float(tabs[name][k]) for k in ("store_tokens", "store_bytes", "store_docs", "store_generated_tokens",
                                                    "seconds", "drafter_steps", "drafter_tail_evals") if k in tabs[name]}
    if name.startswith("human_") and name != "human_all":            # free the smaller human stores
        pf._cache.pop(("human", int(float(name[6:]))), None)
off = tabs[names[0]]["off"]
NPOS = int(off[-1])
kind = np.zeros(NPOS, dtype=np.int8)        # 0 ordinary token, 1 second NL of a pair (layout), 2 EOT, 3 NL before EOT
for i, it in enumerate(items):
    y = it["gen"]; run = 0
    for t, g in enumerate(y):
        if g == pc.NL:
            run += 1
            if run % 2 == 0:
                kind[off[i] + t] = 1
            elif t + 1 < len(y) and y[t + 1] == pc.EOT:
                kind[off[i] + t] = 3
        else:
            run = 0
            if g == pc.EOT:
                kind[off[i] + t] = 2


def S(M, D, k):
    return pr.summarise(*pr.scan(M, D, off, k))


R = {"target": f"roneneldan/TinyStories-{TARGET}", "set": SET, "prompts": len(items), "tokens": NPOS, "max_draft": pr.K_MAX,
     "note": "token and pass counts only; hardware-independent; no wall-clock. tokens_per_pass = lossless speed ratio if "
             "verifying drafted positions were free; speed_ratio_alpha = tokens / (passes + alpha * drafted positions).",
     "position_kinds": {"ordinary": int((kind == 0).sum()), "second_NL_of_pair": int((kind == 1).sum()), "EOT": int((kind == 2).sum()),
                        "NL_before_EOT": int((kind == 3).sum())},
     "drafter_info": info, "single": {}, "combos": {}, "n0_grid": {}, "n0c0_grid": {}, "parallel": {}, "agreement": {}, "confcut": {}}
R["single"]["none (plain greedy)"] = {"4": S(np.zeros(NPOS, dtype=np.int16), np.zeros(NPOS, dtype=np.int16), 4)}
for name in names:
    R["single"][name] = {str(k): S(tabs[name]["M"], tabs[name]["D"], k) for k in KS}
    print(name, {k: round(v["tokens_per_pass"], 3) for k, v in R["single"][name].items()}, flush=True)

# ---- per-token agreement of the network drafters with the target (teacher-forced along the target's output) -----------
for tn in tinies:
    hit = tabs[tn]["M"] >= 1
    p = float(hit.mean())
    Mt = tabs[tn]["M"].astype(np.int64)
    R["agreement"][tn] = {
        "top1_agreement_all_positions": p,
        "top1_agreement_ordinary_tokens": float(hit[kind == 0].mean()),
        "top1_agreement_second_NL_of_pair": float(hit[kind == 1].mean()) if (kind == 1).any() else None,
        "top1_agreement_EOT": float(hit[kind == 2].mean()) if (kind == 2).any() else None,
        "top1_agreement_NL_before_EOT": float(hit[kind == 3].mean()) if (kind == 3).any() else None,
        "positions_with_empty_draft": int((tabs[tn]["D"] == 0).sum()),
        "independence_prediction_tokens_per_pass": {str(k): 1 + p * (1 - p ** k) / (1 - p) for k in KS},
        "independence_limit_1_over_1_minus_p": 1 / (1 - p),
        "mean_match_length_32_all_positions": float(Mt.mean()),
        "match_length_histogram_0_1_2_3_4to7_8to15_16to31_32": [int(((Mt >= a) & (Mt <= b)).sum()) for a, b in
                                                               ((0, 0), (1, 1), (2, 2), (3, 3), (4, 7), (8, 15), (16, 31), (32, 99))]}
    if "context" in tabs:
        c = tabs["context"]["M"] >= 1
        R["agreement"][tn]["first_token_right_tiny_and_context_/_tiny_only_/_context_only_/_neither"] = [
            float((hit & c).mean()), float((hit & ~c).mean()), float((~hit & c).mean()), float((~hit & ~c).mean())]
    print("agreement", tn, round(p, 4), flush=True)

# ---- suffix combinations (longest match wins, as 03b) ---------------------------------------------------------------
suffix_sets = {"human_all+context": ["human_all", "context"]}
if "self" in tabs:
    suffix_sets.update({"self+context": ["self", "context"], "self+human_all+context": ["self", "human_all", "context"],
                        "self+human_all": ["self", "human_all"]})
for hs in ("human_1e6", "human_1e7", "human_1e8"):
    suffix_sets[f"{hs}+context"] = [hs, "context"]
for ss in self_sizes:
    suffix_sets[f"{ss}+context"] = [ss, "context"]
suffix_sets = {k: v for k, v in suffix_sets.items() if all(x in tabs for x in v)}
for cname, order in suffix_sets.items():
    M, D, _ = pr.choose(tabs, order)
    R["combos"][cname] = {str(k): S(M, D, k) for k in KS}
    print(cname, {k: round(v["tokens_per_pass"], 3) for k, v in R["combos"][cname].items()}, flush=True)

# ---- suffix match if long enough, else the tiny model; and two drafts verified in parallel --------------------------
main_suffix = [c for c in ("context", "human_all+context", "self+context", "self+human_all+context", "self", "human_all")
               if c in suffix_sets or c in tabs]
for tn in tinies:
    for cname in main_suffix:
        order = suffix_sets.get(cname, [cname])
        key = f"{cname}>=n0|{tn}"
        R["n0_grid"][key] = {}
        for n0 in N0S:
            M, D, _ = pr.choose(tabs, order, n0, tn)
            R["n0_grid"][key][str(n0)] = {str(k): S(M, D, k) for k in KS}
        key2 = f"{cname}>=n0@c0|{tn}"                                  # ... and only where the tiny model is unsure
        R["n0c0_grid"][key2] = {}
        for n0 in N0S:
            for c0 in C0S:
                M, D, _ = pr.choose(tabs, order, n0, tn, c0)
                R["n0c0_grid"][key2][f"{n0}@{c0}"] = {str(k): S(M, D, k) for k in KS}
        Ms, Ds, _ = pr.choose(tabs, order)
        R["parallel"][f"{cname} || {tn}"] = {str(k): pr.summarise(*pr.scan_multi([(Ms, Ds), (tabs[tn]["M"], tabs[tn]["D"])], off, k)) for k in KS}
        if "M2" in tabs[tn]:                                            # ... plus the tiny model's second draft
            R["parallel"][f"{cname} || {tn} x2"] = {str(k): pr.summarise(*pr.scan_multi(
                [(Ms, Ds), (tabs[tn]["M"], tabs[tn]["D"]), (tabs[tn]["M2"], tabs[tn]["D2"])], off, k)) for k in KS}
    if "M2" in tabs[tn]:
        R["parallel"][f"{tn} x2"] = {str(k): pr.summarise(*pr.scan_multi(
            [(tabs[tn]["M"], tabs[tn]["D"]), (tabs[tn]["M2"], tabs[tn]["D2"])], off, k)) for k in KS}
        R["agreement"][tn]["second_choice_right_when_first_is_wrong"] = float(((tabs[tn]["M2"] >= 1) & (tabs[tn]["M"] == 0)).sum()
                                                                              / max(1, (tabs[tn]["M"] == 0).sum()))
        R["agreement"][tn]["first_or_second_choice_right"] = float(((tabs[tn]["M2"] >= 1) | (tabs[tn]["M"] >= 1)).mean())
    # confidence cut of the tiny model's draft
    R["confcut"][tn] = {}
    for tau in TAUS:
        M, D = (tabs[tn]["M"], tabs[tn]["D"]) if tau == 0 else pr.conf_cut_table(tabs[tn], np.log(tau))
        R["confcut"][tn][str(tau)] = {str(k): S(M, D, k) for k in KGRID}

# ---- best policy for a given verification cost alpha: grid over rule, n0, tau, k ------------------------------------
R["alpha_grid"] = {}
for tn in tinies:
    for cname in [None] + main_suffix:
        order = suffix_sets.get(cname, [cname]) if cname else None
        key = f"{cname}>=n0|{tn}" if cname else tn
        rows = []
        for tau in TAUS:
            Mt, Dt = (tabs[tn]["M"], tabs[tn]["D"]) if tau == 0 else pr.conf_cut_table(tabs[tn], np.log(tau))
            tt = dict(tabs); tt["_fb"] = {"M": Mt, "D": Dt}
            for n0 in (N0S if cname else (0,)):
                if cname:
                    M, D, _ = pr.choose(tt, order, n0, "_fb")
                else:
                    M, D = Mt, Dt
                for k in KGRID:
                    s = S(M, D, k)
                    rows.append({"tau": tau, "n0": n0, "k": k, "tokens_per_pass": s["tokens_per_pass"],
                                 "drafted_positions_per_pass": s["drafted_positions_per_pass"], **s["speed_ratio_alpha"]})
        R["alpha_grid"][key] = {"rows": rows, "best": {a: max(rows, key=lambda r: r[a]) for a in ALPHAS}}
for cname in main_suffix:                                               # suffix drafts alone, k grid
    order = suffix_sets.get(cname, [cname])
    M, D, _ = pr.choose(tabs, order)
    rows = []
    for k in KGRID:
        s = S(M, D, k)
        rows.append({"k": k, "tokens_per_pass": s["tokens_per_pass"], "drafted_positions_per_pass": s["drafted_positions_per_pass"],
                     **s["speed_ratio_alpha"]})
    R["alpha_grid"][cname] = {"rows": rows, "best": {a: max(rows, key=lambda r: r[a]) for a in ALPHAS}}

# ---- parameters chosen on dev, reported on this set ------------------------------------------------------------------
dev_path = os.path.join(ROOT, "results", f"p7_replay_{TARGET}_dev.json")
if SET != "dev" and os.path.exists(dev_path):
    Dv = json.load(open(dev_path))
    R["selected_on_dev"] = {"n0": {}, "alpha": {}}
    for key, grid in R["n0_grid"].items():
        if key not in Dv.get("n0_grid", {}):
            continue
        R["selected_on_dev"]["n0"][key] = {}
        for k in KS:
            n0 = max(Dv["n0_grid"][key], key=lambda n: Dv["n0_grid"][key][n][str(k)]["tokens_per_pass"])
            R["selected_on_dev"]["n0"][key][str(k)] = {"n0": int(n0), **grid[n0][str(k)]}
    R["selected_on_dev"]["n0c0"] = {}
    for key, grid in R["n0c0_grid"].items():
        if key not in Dv.get("n0c0_grid", {}):
            continue
        R["selected_on_dev"]["n0c0"][key] = {}
        for k in KS:
            b = max(Dv["n0c0_grid"][key], key=lambda n: Dv["n0c0_grid"][key][n][str(k)]["tokens_per_pass"])
            R["selected_on_dev"]["n0c0"][key][str(k)] = {"n0@c0": b, **grid[b][str(k)]}
    for key, g in R["alpha_grid"].items():
        if key not in Dv.get("alpha_grid", {}):
            continue
        R["selected_on_dev"]["alpha"][key] = {}
        for a in ALPHAS:
            b = Dv["alpha_grid"][key]["best"][a]
            mine = next(r for r in g["rows"] if all(r.get(x) == b.get(x) for x in ("tau", "n0", "k")))
            R["selected_on_dev"]["alpha"][key][a] = {**{x: b[x] for x in ("tau", "n0", "k") if x in b},
                                                     "predicted_speed_ratio": mine[a], "tokens_per_pass": mine["tokens_per_pass"],
                                                     "drafted_positions_per_pass": mine["drafted_positions_per_pass"],
                                                     "dev_predicted_speed_ratio": b[a]}
for key in list(R["alpha_grid"]):                                       # keep the file small: best rows only + k sweep without cut
    R["alpha_grid"][key] = {"best": R["alpha_grid"][key]["best"]}

# ---- store-size scaling -----------------------------------------------------------------------------------------------
R["scaling"] = {}
for fam, members in (("human", ["human_1e6", "human_1e7", "human_1e8", "human_all"]), ("self", self_sizes + (["self"] if "self" in tabs else []))):
    pts = []
    for m in members:
        if m not in tabs:
            continue
        row = {"drafter": m, "store_tokens": info[m].get("store_tokens"), "alone_k16": R["single"][m]["16"]["tokens_per_pass"],
               "alone_mean_L_k16": R["single"][m]["16"]["mean_accepted_L"]}
        cn = f"{m}+context"
        if cn in R["combos"]:
            row["with_context_k16"] = R["combos"][cn]["16"]["tokens_per_pass"]
        pts.append(row)
    if len(pts) >= 2:
        x = np.log10([p["store_tokens"] for p in pts])
        fit = {}
        for f in ("alone_k16", "with_context_k16"):
            if all(f in p for p in pts):
                a, b = np.polyfit(x, [p[f] for p in pts], 1)
                fit[f] = {"tokens_per_pass_per_decade": float(a), "intercept": float(b)}
        R["scaling"][fam] = {"points": pts, "linear_fit": fit}
R["seconds"] = time.time() - t_start
json.dump(R, open(os.path.join(ROOT, "results", f"p7_replay_{TARGET}_{SET}.json"), "w"), indent=1)
print("done", round(R["seconds"]), "s", flush=True)
