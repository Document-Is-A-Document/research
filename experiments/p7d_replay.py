"""p7d: offline replay of lossless speculative decoding of a published TinyStories target with free drafts (step 3 of p7).

  python experiments/p7d_replay.py TARGET SET [drafters=context,human_1e6,...]      TARGET: 28M | 8M | 3M   SET: dev | test
In : results/p7_ref_<TARGET>_<part>.json.gz (p7a; SET=test reads the parts "test" and "extra", SET=dev the part "dev"),
     results/p7_prompt_flags.json (p7i), the drafters that exist (stores, tiny checkpoints)
Out: results/p7_replay_<TARGET>_<SET>.json;  per-position draft tables cached in data/p7/tab_*.npz

For every drafter the per-position table (p7_replay.build_table) says how many of its draft tokens (draft length 32) equal
the target's own greedy tokens at every position of every reference output. From the tables, for k in 4, 8, 16, 32:
tokens emitted per target weight pass (the lossless speed ratio if verifying extra positions were free), mean accepted
length, fraction of passes accepting nothing, drafted positions per pass, 95% bootstrap interval over prompts, and the
predicted speed ratio T / (passes + alpha * drafted positions) for alpha = 0.02, 0.05, 0.1, 0.2 (M7 with free drafts).
Token and pass counts are exact for greedy decoding and hardware-independent; nothing here is a timing.

PROMPT SUBSETS (data-contamination notice of 22 Dec): every number is reported for
  clean      prompts whose source story is NOT verbatim in the raw train file            (the headline)
  memorised  prompts whose source story IS verbatim in the raw train file
  strict     clean, and the story does not share its first 120 characters with a train story, and the 16 prompt tokens
             are not the prompt of any document of the own-output material (store c, agreement training e)
  all        everything (clean + memorised)
Rules with a free parameter (minimum match order n0 below which the tiny model drafts instead of the suffix match;
confidence cut tau; k for a given alpha) are evaluated on a grid on the CLEAN dev prompts; with SET=test the value chosen
there is reported as "selected", so that nothing is tuned on the prompts it is reported on.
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
P7 = os.path.join(ROOT, "data", "p7")
t_start = time.time()
parts = [p for p in (("test", "extra") if SET == "test" else (SET,))
         if os.path.exists(os.path.join(ROOT, "results", f"p7_ref_{TARGET}_{p}.json.gz"))]
items_by_part = {p: json.load(gzip.open(os.path.join(ROOT, "results", f"p7_ref_{TARGET}_{p}.json.gz"), "rt"))["items"] for p in parts}
items = [it for p in parts for it in items_by_part[p]]
FL = json.load(open(os.path.join(ROOT, "results", "p7_prompt_flags.json")))
flag = {f: np.concatenate([np.asarray(FL["sets"][p][f]) for p in parts]) for f in ("dup", "near", "seen16k", "seen65k")}
for p in parts:
    assert FL["sets"][p]["story"] == [it["story"] for it in items_by_part[p]], "flags and references are not for the same prompts"
sg = os.path.join(P7, f"selfgen_{TARGET}.npz")
n_self_docs = len(np.load(sg)["lens"]) if os.path.exists(sg) else 0
seen = flag["seen65k"] if n_self_docs > 16384 else flag["seen16k"]
SUB = {"clean": np.flatnonzero(flag["dup"] == 0), "memorised": np.flatnonzero(flag["dup"] == 1),
       "strict": np.flatnonzero((flag["dup"] == 0) & (flag["near"] == 0) & (seen == 0)), "all": np.arange(len(items))}
SUB = {k: v for k, v in SUB.items() if len(v)}
SEL = "clean"                                                            # the subset rules are chosen on (dev) and headlined

# ---- which drafters exist ------------------------------------------------------------------------------------------
names = ["context", "human_1e6", "human_1e7", "human_1e8", "human_all"]
self_sizes = []
if n_self_docs:
    self_sizes = [f"self_{n}" for n in (256, 1024, 4096, 16384, 65536) if n < n_self_docs]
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
print(TARGET, SET, parts, {k: len(v) for k, v in SUB.items()}, "drafters:", names, flush=True)

tabs, info = {}, {}
for name in names:
    stamp = None
    if name.startswith("tiny"):                                         # a retrained checkpoint invalidates the table
        nm = f"tinyA_{TARGET}{name[5:]}" if name.startswith("tinyA") else (name.split(":")[1] if ":" in name else "tiny40M")
        stamp = os.path.getmtime(os.path.join(ROOT, "data", "ckpt", f"p7_{nm}.pt"))
    if name.startswith("self"):
        stamp = os.path.getmtime(sg)
    per_part = []
    for part in parts:
        p = os.path.join(P7, f"tab_{TARGET}_{part}_{re.sub('[^A-Za-z0-9_.]', '-', name)}.npz")
        if os.path.exists(p) and (stamp is None or os.path.getmtime(p) > stamp):
            per_part.append(dict(np.load(p)))
            continue
        t0 = time.time()
        dr = pf.make(name, TARGET)
        if name.startswith("tiny"):
            dr.t.steps = dr.t.tail_evals = 0
        tb = pr.build_table(items_by_part[part], dr, K=pr.K_MAX, want_conf=name.startswith("tiny"),
                            want_alt=name.startswith("tiny") and not name.startswith("tinyho"))
        tb["seconds"] = np.float64(time.time() - t0)
        if name.startswith("tiny"):
            tb["drafter_steps"] = np.int64(dr.t.steps); tb["drafter_tail_evals"] = np.int64(dr.t.tail_evals)
        si = pf.store_info(name, TARGET)
        if si:
            tb["store_tokens"] = np.int64(si[0]); tb["store_bytes"] = np.int64(si[1])
            if len(si) > 2:
                tb["store_docs"] = np.int64(si[2]); tb["store_generated_tokens"] = np.int64(si[3])
        np.savez(p, **tb)
        per_part.append(tb)
        print("table", name, part, round(time.time() - t0, 1), "s", flush=True)
    T = {k: np.concatenate([tb[k] for tb in per_part]) for k in ("M", "D", "n", "conf", "M2", "D2") if k in per_part[0]}
    offs, base = [np.zeros(1, dtype=np.int64)], 0
    for tb in per_part:
        offs.append(tb["off"][1:] + base); base += int(tb["off"][-1])
    T["off"] = np.concatenate(offs)
    tabs[name] = T
    info[name] = {k: float(per_part[0][k]) for k in ("store_tokens", "store_bytes", "store_docs", "store_generated_tokens") if k in per_part[0]}
    for k in ("seconds", "drafter_steps", "drafter_tail_evals"):
        if k in per_part[0]:
            info[name][k] = float(sum(tb[k] for tb in per_part))
    if name.startswith("human_") and name != "human_all":            # free the smaller human stores
        pf._cache.pop(("human", int(float(name[6:]))), None)
off = tabs[names[0]]["off"]
NPOS = int(off[-1])
kind = np.zeros(NPOS, dtype=np.int8)        # 0 ordinary token, 1 second NL of a pair (layout), 2 EOT, 3 NL before EOT
pos_prompt = np.zeros(NPOS, dtype=np.int64)
for i, it in enumerate(items):
    y = it["gen"]; run = 0
    pos_prompt[off[i]:off[i + 1]] = i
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
POSMASK = {s: np.isin(pos_prompt, ix) for s, ix in SUB.items()}


def S(M, D, k, sub, ci=True):
    return pr.summarise(*pr.scan(M, D, off, k, prompts=SUB[sub]), ci=ci)


def Sm(rows, k, sub):
    return pr.summarise(*pr.scan_multi(rows, off, k, prompts=SUB[sub]))


def by_sub(fn):
    """{subset: {k: summary}} for k in KS."""
    return {s: {str(k): fn(k, s) for k in KS} for s in SUB}


R = {"target": f"roneneldan/TinyStories-{TARGET}", "set": SET, "parts": parts, "max_draft": pr.K_MAX,
     "subsets": {s: {"prompts": int(len(ix)), "tokens": int(POSMASK[s].sum())} for s, ix in SUB.items()},
     "subset_definitions": {"clean": "source story not verbatim in the raw train file (dup = 0); the headline",
                            "memorised": "source story verbatim in the raw train file (dup = 1)",
                            "strict": "clean, first 120 normalised characters not shared with a train story, and the 16 prompt "
                                      "tokens not among the prompts of the own-output documents",
                            "all": "clean + memorised"},
     "own_output_documents": n_self_docs,
     "note": "token and pass counts only; hardware-independent; no wall-clock. tokens_per_pass = lossless speed ratio if "
             "verifying drafted positions were free; speed_ratio_alpha = tokens / (passes + alpha * drafted positions).",
     "position_kinds_all": {"ordinary": int((kind == 0).sum()), "second_NL_of_pair": int((kind == 1).sum()), "EOT": int((kind == 2).sum()),
                            "NL_before_EOT": int((kind == 3).sum())},
     "drafter_info": info, "single": {}, "combos": {}, "n0_grid": {}, "n0c0_grid_best3": {}, "parallel": {}, "agreement": {},
     "confcut": {}}
Z = np.zeros(NPOS, dtype=np.int16)
R["single"]["none (plain greedy)"] = by_sub(lambda k, s: S(Z, Z, k, s))
for name in names:
    R["single"][name] = by_sub(lambda k, s: S(tabs[name]["M"], tabs[name]["D"], k, s))
    print(name, {s: round(v["16"]["tokens_per_pass"], 3) for s, v in R["single"][name].items()}, flush=True)

# ---- per-token agreement of the network drafters with the target (teacher-forced along the target's output) -----------
for tn in tinies:
    R["agreement"][tn] = {}
    for s, pm in POSMASK.items():
        hit = (tabs[tn]["M"] >= 1)[pm]; kd = kind[pm]
        p = float(hit.mean())
        Mt = tabs[tn]["M"].astype(np.int64)[pm]
        e = {"positions": int(pm.sum()), "top1_agreement_all_positions": p,
             "top1_agreement_ordinary_tokens": float(hit[kd == 0].mean()),
             "top1_agreement_second_NL_of_pair": float(hit[kd == 1].mean()) if (kd == 1).any() else None,
             "top1_agreement_EOT": float(hit[kd == 2].mean()) if (kd == 2).any() else None,
             "top1_agreement_NL_before_EOT": float(hit[kd == 3].mean()) if (kd == 3).any() else None,
             "independence_prediction_tokens_per_pass": {str(k): 1 + p * (1 - p ** k) / (1 - p) for k in KS},
             "independence_limit_1_over_1_minus_p": 1 / (1 - p),
             "mean_match_length_32_all_positions": float(Mt.mean()),
             "match_length_histogram_0_1_2_3_4to7_8to15_16to31_32": [int(((Mt >= a) & (Mt <= b)).sum()) for a, b in
                                                                    ((0, 0), (1, 1), (2, 2), (3, 3), (4, 7), (8, 15), (16, 31), (32, 99))]}
        if "M2" in tabs[tn]:
            m1, m2 = tabs[tn]["M"][pm], tabs[tn]["M2"][pm]
            e["second_choice_right_when_first_is_wrong"] = float(((m2 >= 1) & (m1 == 0)).sum() / max(1, (m1 == 0).sum()))
            e["first_or_second_choice_right"] = float(((m2 >= 1) | (m1 >= 1)).mean())
        R["agreement"][tn][s] = e
    print("agreement", tn, {s: round(v["top1_agreement_all_positions"], 4) for s, v in R["agreement"][tn].items()}, flush=True)

# ---- suffix combinations (longest match wins, as 03b) ---------------------------------------------------------------
suffix_sets = {"human_all+context": ["human_all", "context"]}
if "self" in tabs:
    suffix_sets.update({"self+context": ["self", "context"], "self+human_all+context": ["self", "human_all", "context"]})
for hs in ("human_1e6", "human_1e7", "human_1e8"):
    suffix_sets[f"{hs}+context"] = [hs, "context"]
for ss in self_sizes:
    suffix_sets[f"{ss}+context"] = [ss, "context"]
suffix_sets = {k: v for k, v in suffix_sets.items() if all(x in tabs for x in v)}
for cname, order in suffix_sets.items():
    M, D, _ = pr.choose(tabs, order)
    R["combos"][cname] = by_sub(lambda k, s: S(M, D, k, s))

# ---- suffix match if long enough, else the tiny model; and several drafts verified in parallel ----------------------
main_suffix = [c for c in ("context", "human_all+context", "self+context", "self+human_all+context") if c in suffix_sets or c in tabs]
dev_path = os.path.join(ROOT, "results", f"p7_replay_{TARGET}_dev.json")
Dv = json.load(open(dev_path)) if SET != "dev" and os.path.exists(dev_path) else None
if Dv is not None:
    R["selected_on_dev"] = {"selection_subset": "clean dev prompts", "n0": {}, "alpha": {}}
for tn in tinies:
    for cname in main_suffix:
        order = suffix_sets.get(cname, [cname])
        key = f"{cname}>=n0|{tn}"
        if SET == "dev":                                                # grids on the clean dev prompts only
            R["n0_grid"][key] = {str(n0): {str(k): S(*pr.choose(tabs, order, n0, tn)[:2], k, SEL, ci=False) for k in KS} for n0 in N0S}
            g2 = {f"{n0}@{c0}": S(*pr.choose(tabs, order, n0, tn, c0)[:2], 16, SEL, ci=False)["tokens_per_pass"] for n0 in N0S for c0 in C0S}
            R["n0c0_grid_best3"][f"{cname}>=n0@c0|{tn}"] = sorted(g2.items(), key=lambda x: -x[1])[:3]
        elif Dv is not None and key in Dv.get("n0_grid", {}):
            R["selected_on_dev"]["n0"][key] = {}
            for k in KS:
                n0 = max(Dv["n0_grid"][key], key=lambda n: Dv["n0_grid"][key][n][str(k)]["tokens_per_pass"])
                M, D, _ = pr.choose(tabs, order, int(n0), tn)
                for s in SUB:
                    R["selected_on_dev"]["n0"][key].setdefault(s, {})[str(k)] = {"n0": int(n0), **S(M, D, k, s)}
        Ms, Ds, _ = pr.choose(tabs, order)
        R["parallel"][f"{cname} || {tn}"] = by_sub(lambda k, s: Sm([(Ms, Ds), (tabs[tn]["M"], tabs[tn]["D"])], k, s))
        if "M2" in tabs[tn]:                                            # ... plus the tiny model's second draft
            R["parallel"][f"{cname} || {tn} x2"] = by_sub(lambda k, s: Sm([(Ms, Ds), (tabs[tn]["M"], tabs[tn]["D"]), (tabs[tn]["M2"], tabs[tn]["D2"])], k, s))
    if "M2" in tabs[tn]:
        R["parallel"][f"{tn} x2"] = by_sub(lambda k, s: Sm([(tabs[tn]["M"], tabs[tn]["D"]), (tabs[tn]["M2"], tabs[tn]["D2"])], k, s))

# ---- best policy for a given verification cost alpha: grid over rule, n0, tau, k (dev: fit; test: evaluate the chosen) --
R["alpha_grid"] = {}


def policy_tables(tn, cname, tau, n0):
    Mt, Dt = (tabs[tn]["M"], tabs[tn]["D"]) if tau == 0 else pr.conf_cut_table(tabs[tn], np.log(tau))
    if cname is None:
        return Mt, Dt
    tt = dict(tabs); tt["_fb"] = {"M": Mt, "D": Dt}
    return pr.choose(tt, suffix_sets.get(cname, [cname]), n0, "_fb")[:2]


fams = [(tn, cname) for tn in tinies for cname in [None] + main_suffix] + [(None, cname) for cname in main_suffix]
for tn, cname in fams:
    key = (f"{cname}>=n0|{tn}" if cname else tn) if tn else cname
    if SET == "dev":
        rows = []
        for tau in (TAUS if tn else (0.0,)):
            for n0 in (N0S if (tn and cname) else (0,)):
                M, D = policy_tables(tn, cname, tau, n0) if tn else pr.choose(tabs, suffix_sets.get(cname, [cname]))[:2]
                for k in KGRID:
                    s_ = S(M, D, k, SEL, ci=False)
                    rows.append({"tau": tau, "n0": n0, "k": k, "tokens_per_pass": s_["tokens_per_pass"],
                                 "drafted_positions_per_pass": s_["drafted_positions_per_pass"], **s_["speed_ratio_alpha"]})
        R["alpha_grid"][key] = {"best": {a: max(rows, key=lambda r: r[a]) for a in ALPHAS}}
    elif Dv is not None and key in Dv.get("alpha_grid", {}):
        R["selected_on_dev"]["alpha"][key] = {}
        for a in ALPHAS:
            b = Dv["alpha_grid"][key]["best"][a]
            M, D = policy_tables(tn, cname, b["tau"], b["n0"]) if tn else pr.choose(tabs, suffix_sets.get(cname, [cname]))[:2]
            for s in SUB:
                s_ = S(M, D, b["k"], s, ci=False)
                R["selected_on_dev"]["alpha"][key].setdefault(s, {})[a] = {
                    "tau": b["tau"], "n0": b["n0"], "k": b["k"], "predicted_speed_ratio": s_["speed_ratio_alpha"][a],
                    "tokens_per_pass": s_["tokens_per_pass"], "drafted_positions_per_pass": s_["drafted_positions_per_pass"],
                    "dev_predicted_speed_ratio": b[a]}
for tn in tinies:                                                       # the confidence cut on its own, k = 16
    R["confcut"][tn] = {str(tau): {s: S(*((tabs[tn]["M"], tabs[tn]["D"]) if tau == 0 else pr.conf_cut_table(tabs[tn], np.log(tau))), 16, s, ci=False)
                                   for s in SUB} for tau in TAUS}

# ---- store-size scaling -----------------------------------------------------------------------------------------------
R["scaling"] = {}
for fam, members in (("human", ["human_1e6", "human_1e7", "human_1e8", "human_all"]), ("self", self_sizes + (["self"] if "self" in tabs else []))):
    for s in SUB:
        pts = []
        for m in members:
            if m not in tabs:
                continue
            row = {"drafter": m, "store_tokens": info[m].get("store_tokens"), "alone_k16": R["single"][m][s]["16"]["tokens_per_pass"],
                   "alone_mean_L_k16": R["single"][m][s]["16"]["mean_accepted_L"]}
            cn = f"{m}+context"
            if cn in R["combos"]:
                row["with_context_k16"] = R["combos"][cn][s]["16"]["tokens_per_pass"]
            pts.append(row)
        if len(pts) >= 2:
            x = np.log10([p["store_tokens"] for p in pts])
            fit = {}
            for f in ("alone_k16", "with_context_k16"):
                if all(f in p for p in pts):
                    a, b = np.polyfit(x, [p[f] for p in pts], 1)
                    fit[f] = {"tokens_per_pass_per_decade": float(a), "intercept": float(b)}
            R["scaling"].setdefault(fam, {})[s] = {"points": pts, "linear_fit": fit}
R["seconds"] = time.time() - t_start
json.dump(R, open(os.path.join(ROOT, "results", f"p7_replay_{TARGET}_{SET}.json"), "w"), indent=1)
print("done", round(R["seconds"]), "s", flush=True)
