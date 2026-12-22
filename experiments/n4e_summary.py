"""EXP-N4e: tables and the falsifier of task n4 from the finished runs (results/n4_run_*.json, data/n4/eval_*.npz).

  python experiments/n4e_summary.py
Out: results/n4_summary.json, results/n4_table.md
 - one row per run: index, index tokens / bytes, bits/token and bits/byte (convention of 06b: story tokens 2..,
   divided by all story bytes) on all evaluation stories and on the strict subset, coverage, tail rate;
 - hard-index scaling curve (bits/token against log10 index tokens and log10 index bytes; seed 0 runs);
 - for every soft / mixed run: the equivalent corpus multiplier = hard index tokens that give the same bits (linear
   interpolation in log10 tokens between the two neighbouring hard runs; extrapolated with the last segment's slope
   beyond the largest hard index, flagged), divided by the soft index's own corpus tokens; the same in index bytes;
 - paired differences between runs with a bootstrap over evaluation stories (per-token log-probabilities of both
   runs on the same tokens; stories resampled 2,000 times): 95% intervals in bits/token.
"""
import glob, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import n4_common as nc  # noqa: E402

runs = {}
for f in sorted(glob.glob(os.path.join(ROOT, "results", "n4_run_*.json"))):
    r = json.load(open(f))
    if "eval" in r:
        runs[r["name"]] = r
ev = nc.load_eval().astype(np.int64)
sid, nbytes, flags = nc.eval_story_info()
tg, prev, s = ev[1:], ev[:-1], sid[1:]
scored = (tg != 0) & (prev != 0)                              # story tokens 2.. (the 06b convention)
LN2 = math.log(2)


def index_tokens(r):
    j = os.path.join(ROOT, "results", f"n4_index_{r['index']}.json")
    return json.load(open(j))["index_tokens"] if os.path.exists(j) else None


def count_head(r):
    """network-free bits/token of the run's index on the held-out stream tokens (n4b), if recorded."""
    j = os.path.join(ROOT, "results", f"n4_index_{r['index']}.json")
    return json.load(open(j))["heldout"].get("count_head_bits_per_token") if os.path.exists(j) else None


def kind(r):
    ix = r["index"]
    k = "hard" if ix.startswith("hard_") else "raw" if ix.startswith("raw_") else "soft"
    return k + ("+KD" if float(r["args"]["kd_w"]) > 0 else "")


rows = []
for n, r in runs.items():
    E = r["eval"]
    rows.append({"name": n, "kind": kind(r), "index": r["index"], "index_tokens": index_tokens(r), "seed": int(r["args"]["seed"]),
                 "kd_w": float(r["args"]["kd_w"]), "train_tokens": int(r["steps"]) * int(r["args"]["bs"]) * int(r["args"]["T"]),
                 "index_bytes": r["index_stats"]["bytes"], "index_bytes_trimmed": r["index_bytes_trimmed_to_m_per_context"],
                 "index_entries": sum(r["index_stats"]["entries"]), "count_head_bits_per_token_heldout": count_head(r),
                 "heldout_stream_40k_bits_after_training": r.get("heldout_stream_40k_bits_after_training"),
                 **{f"{k}_{sub}": E[sub][k] for sub in ("all", "strict") for k in
                    ("bits_per_token_excl_first_token", "bits_per_byte_excl_first_token", "bits_per_byte_incl_end_of_story",
                     "top1_acc_exact_greedy_content", "true_token_in_shortlist", "frac_positions_greedy_needs_tail", "mean_p_escape")},
                 "train_seconds": r.get("train_seconds"), "threads": r.get("threads")})
rows.sort(key=lambda x: (x["kind"], x["index_tokens"] or 0, x["name"]))
S = {"runs": rows, "convention": "bits of story tokens 2.. (first token of each story and separators not charged); bits/byte divides by "
                                  "all story bytes; 'all' = 1,888 evaluation stories of the clean set, 'strict' = those without the near-duplicate flag"}

# ---- hard scaling curve and multipliers ------------------------------------------------------------------------
KEY = "bits_per_token_excl_first_token"
for sub in ("all", "strict"):
    hard = sorted([x for x in rows if x["kind"] == "hard" and x["seed"] == 0 and x["train_tokens"] == max(y["train_tokens"] for y in rows)],
                  key=lambda x: x["index_tokens"])
    if len(hard) < 2:
        continue
    lt = np.log10([x["index_tokens"] for x in hard]); lb = np.log10([x["index_bytes_trimmed"] for x in hard])
    bt = np.array([x[f"{KEY}_{sub}"] for x in hard])
    slope_t, ic_t = np.polyfit(lt, bt, 1)
    slope_b, ic_b = np.polyfit(lb, bt, 1)
    S[f"hard_curve_{sub}"] = {"index_tokens": [x["index_tokens"] for x in hard], "index_bytes_trimmed": [x["index_bytes_trimmed"] for x in hard],
                              "bits_per_token": bt.tolist(), "slope_bits_per_decade_of_tokens": float(slope_t),
                              "slope_bits_per_decade_of_bytes": float(slope_b),
                              "rms_residual_of_line_in_log_tokens": float(np.sqrt(np.mean((ic_t + slope_t * lt - bt) ** 2)))}

    def equivalent(x_log, bits):
        """log10 size at which the piecewise-linear hard curve equals `bits`; (value, extrapolated?)"""
        for i in range(len(bt) - 1):
            if min(bt[i], bt[i + 1]) <= bits <= max(bt[i], bt[i + 1]) and bt[i] != bt[i + 1]:
                return x_log[i] + (bits - bt[i]) * (x_log[i + 1] - x_log[i]) / (bt[i + 1] - bt[i]), False
        j = (0, 1) if bits > bt[0] else (len(bt) - 2, len(bt) - 1)
        sl = (bt[j[1]] - bt[j[0]]) / (x_log[j[1]] - x_log[j[0]])
        return (x_log[j[0]] + (bits - bt[j[0]]) / sl, True) if sl != 0 else (float("nan"), True)

    mult = []
    for x in rows:
        if x["kind"].startswith("soft") or x["kind"].startswith("raw") or x["kind"] == "hard+KD":
            et, ex_t = equivalent(lt, x[f"{KEY}_{sub}"])
            eb, ex_b = equivalent(lb, x[f"{KEY}_{sub}"])
            same = [h for h in hard if h["index_tokens"] == x["index_tokens"]]
            mult.append({"name": x["name"], "kind": x["kind"], "index_tokens": x["index_tokens"], "bits_per_token": x[f"{KEY}_{sub}"],
                         "gain_bits_over_hard_same_tokens": (same[0][f"{KEY}_{sub}"] - x[f"{KEY}_{sub}"]) if same else None,
                         "equivalent_hard_index_tokens": float(10 ** et), "corpus_multiplier": float(10 ** et / x["index_tokens"]),
                         "corpus_multiplier_extrapolated": bool(ex_t),
                         "equivalent_hard_index_bytes_trimmed": float(10 ** eb),
                         "bytes_multiplier_trimmed": float(10 ** eb / x["index_bytes_trimmed"]), "bytes_multiplier_extrapolated": bool(ex_b)})
    S[f"multipliers_{sub}"] = mult

# ---- the same multipliers without a network (count head on held-out stream tokens) ---------------------------------
hc = []                                                       # every hard index that was built, whether or not a run used it
for f in glob.glob(os.path.join(ROOT, "results", "n4_index_hard_*.json")):
    j = json.load(open(f))
    if "count_head_bits_per_token" in j["heldout"]:
        hc.append({"index_tokens": j["index_tokens"], "index_bytes_trimmed": j["bytes_trimmed_to_64_per_context"],
                   "count_head_bits_per_token_heldout": j["heldout"]["count_head_bits_per_token"]})
hc.sort(key=lambda x: x["index_tokens"])
if len(hc) >= 2:
    lt = np.log10([x["index_tokens"] for x in hc]); cb = np.array([x["count_head_bits_per_token_heldout"] for x in hc])
    lbm = np.log10([x["index_bytes_trimmed"] for x in hc])

    def eq(xl, bits):
        for i in range(len(cb) - 1):
            if min(cb[i], cb[i + 1]) <= bits <= max(cb[i], cb[i + 1]):
                return xl[i] + (bits - cb[i]) * (xl[i + 1] - xl[i]) / (cb[i + 1] - cb[i])
        j = (0, 1) if bits > cb[0] else (len(cb) - 2, len(cb) - 1)
        return xl[j[0]] + (bits - cb[j[0]]) * (xl[j[1]] - xl[j[0]]) / (cb[j[1]] - cb[j[0]])
    S["count_head_multipliers"] = [
        {"name": x["name"], "index": x["index"], "count_head_bits": x["count_head_bits_per_token_heldout"],
         "gain_over_hard_same_tokens": next((h["count_head_bits_per_token_heldout"] for h in hc if h["index_tokens"] == x["index_tokens"]), float("nan")) - x["count_head_bits_per_token_heldout"],
         "corpus_multiplier": float(10 ** eq(lt, x["count_head_bits_per_token_heldout"]) / x["index_tokens"]),
         "bytes_multiplier_trimmed": float(10 ** eq(lbm, x["count_head_bits_per_token_heldout"]) / x["index_bytes_trimmed"])}
        for x in rows if x["kind"] in ("soft", "raw") and x["seed"] == 0 and x["count_head_bits_per_token_heldout"]]
    S["count_head_hard_curve"] = {"index_tokens": [x["index_tokens"] for x in hc], "bits_per_token": cb.tolist()}

# ---- paired bootstrap over stories -----------------------------------------------------------------------------
LP = {}
for n in runs:
    p = os.path.join(nc.D4, f"eval_{n}.npz")
    if os.path.exists(p):
        LP[n] = -np.load(p)["lp"].astype(np.float64) / LN2
nst = len(nbytes)


def paired(a, b, strict=False, n_boot=2000, seed=0):
    """bits/token of run a minus run b on story tokens 2.., with a 95% bootstrap interval over stories."""
    keep = scored & ((flags == 0)[s] if strict else True)
    d = np.bincount(s[keep], weights=(LP[a] - LP[b])[keep], minlength=nst)
    c = np.bincount(s[keep], minlength=nst).astype(np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, nst, (n_boot, nst))
    bs = d[ix].sum(1) / c[ix].sum(1)
    return {"a": a, "b": b, "subset": "strict" if strict else "all", "diff_bits_per_token_a_minus_b": float(d.sum() / c.sum()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


pairs = []
names = list(LP)
by_idx = {}
for x in rows:
    by_idx.setdefault((x["index_tokens"], x["seed"]), []).append(x)
for (it, seed), xs in by_idx.items():
    base = [x for x in xs if x["kind"] == "hard" and x["name"] in LP]
    for x in xs:
        if x["kind"] != "hard" and x["name"] in LP and base:
            for st in (False, True):
                pairs.append(paired(x["name"], base[0]["name"], st))
kd = [x for x in rows if x["kind"] == "hard+KD" and x["name"] in LP]
for x in rows:                                               # the falsifier pair: every soft run against hard + distillation
    if x["kind"] == "soft" and x["name"] in LP:
        for k in kd:
            if k["index_tokens"] == x["index_tokens"] and k["seed"] == x["seed"]:
                for st in (False, True):
                    pairs.append(paired(x["name"], k["name"], st))
    if x["kind"] == "soft+KD" and x["name"] in LP:
        for k in kd:
            if k["index_tokens"] == x["index_tokens"] and k["seed"] == x["seed"] and k["kd_w"] == x["kd_w"]:
                for st in (False, True):
                    pairs.append(paired(x["name"], k["name"], st))
S["paired_differences"] = pairs
json.dump(S, open(os.path.join(ROOT, "results", "n4_summary.json"), "w"), indent=1)

# ---- markdown ----------------------------------------------------------------------------------------------------
f3 = lambda v: "-" if v is None else f"{v:.3f}"
L = ["| run | kind | index tokens | index GB (trimmed) | train tokens | bits/token all | bits/byte all | bits/token strict | bits/byte strict | top-1 all | true token in list | tail needed |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for x in rows:
    L.append(f"| {x['name']} | {x['kind']} | {x['index_tokens'] / 1e6:.1f}M | {x['index_bytes'] / 1e9:.3f} ({x['index_bytes_trimmed'] / 1e9:.3f}) | "
             f"{x['train_tokens'] / 1e6:.0f}M | {x[KEY + '_all']:.3f} | {x['bits_per_byte_excl_first_token_all']:.4f} | {x[KEY + '_strict']:.3f} | "
             f"{x['bits_per_byte_excl_first_token_strict']:.4f} | {100 * x['top1_acc_exact_greedy_content_all']:.1f}% | "
             f"{100 * x['true_token_in_shortlist_all']:.1f}% | {100 * x['frac_positions_greedy_needs_tail_all']:.1f}% |")
for sub in ("all", "strict"):
    if f"multipliers_{sub}" in S:
        L += ["", f"Equivalent corpus multipliers ({sub}; hard curve slope {S[f'hard_curve_{sub}']['slope_bits_per_decade_of_tokens']:.3f} bits/token per decade of index tokens):", "",
              "| run | bits/token | gain over hard index of the same tokens | equivalent hard tokens | corpus multiplier | bytes multiplier (trimmed) |", "|---|---|---|---|---|---|"]
        for m_ in S[f"multipliers_{sub}"]:
            L.append(f"| {m_['name']} | {m_['bits_per_token']:.3f} | {f3(m_['gain_bits_over_hard_same_tokens'])} | {m_['equivalent_hard_index_tokens'] / 1e6:.1f}M"
                     f"{' (extrapolated)' if m_['corpus_multiplier_extrapolated'] else ''} | {m_['corpus_multiplier']:.2f} | {m_['bytes_multiplier_trimmed']:.2f}"
                     f"{' (extrapolated)' if m_['bytes_multiplier_extrapolated'] else ''} |")
if "count_head_multipliers" in S:
    L += ["", "Without a network (count head on 200k held-out stream tokens; hard curve " + ", ".join(f"{t / 1e6:g}M: {b:.3f}" for t, b in zip(S["count_head_hard_curve"]["index_tokens"], S["count_head_hard_curve"]["bits_per_token"])) + "):", "",
          "| run | index | count-head bits/token | gain over hard index of the same tokens | corpus multiplier | bytes multiplier (trimmed) |", "|---|---|---|---|---|---|"]
    for m_ in S["count_head_multipliers"]:
        L.append(f"| {m_['name']} | {m_['index']} | {m_['count_head_bits']:.3f} | {m_['gain_over_hard_same_tokens']:.3f} | {m_['corpus_multiplier']:.2f} | {m_['bytes_multiplier_trimmed']:.2f} |")
L += ["", "Paired differences (bits/token, story tokens 2.., bootstrap over stories):", "", "| a | b | subset | a - b | 95% interval |", "|---|---|---|---|---|"]
for p in pairs:
    L.append(f"| {p['a']} | {p['b']} | {p['subset']} | {p['diff_bits_per_token_a_minus_b']:+.4f} | [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] |")
open(os.path.join(ROOT, "results", "n4_table.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
