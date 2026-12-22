"""Worker p3: tables and fits from the results files (no model is run).

  python experiments/08e_p3_table.py
Evaluation stories are split with results/p3_stream_check.json:
   all     all 1,891 stories (the convention of every earlier table)
   clean   stories that occur nowhere in the train stream verbatim
   strict  clean stories that also do not share their first 120 normalised characters with a train story
           (results/tinystories_eval_v1_flags.json, made by the parent session)
   dup     stories that occur verbatim somewhere in the train stream; "dup in index" = inside train[:N]
bits/byte of a group = bits of story tokens 2.. of the group's stories / UTF-8 bytes of the group's stories.
Fits: least squares of the metric on log10(index tokens). Out: results/p3_summary.json and a markdown table on stdout.
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
J = lambda f: json.load(open(os.path.join(RES, f)))
sc = J("p3_stream_check.json")
first = np.array(sc["first_train_position_of_each_eval_story_or_minus1"])
nbytes = np.array(sc["utf8_bytes_of_each_eval_story"], dtype=np.float64)
clean = first < 0
FL = J("tinystories_eval_v1_flags.json")                    # the parent's flags: dup = verbatim in train, near = same first 120 normalised characters
assert np.array_equal(np.array(FL["dup"]) == 1, ~clean), "my verbatim-duplicate flags differ from the parent's"
strict = clean & (np.array(FL["near"]) == 0)
assert int(nbytes[clean].sum()) == FL["bytes_clean"] and int(nbytes[strict].sum()) == FL["bytes_strict"]
NS = [10**7, 3 * 10**7, 10**8, 2 * 10**8, 4 * 10**8]


def groups(ps, N):
    """per-group metrics from per-story sums. N = index tokens (None for a model without an index)."""
    b, n = np.array(ps["bits"]), np.array(ps["n"], dtype=np.float64)
    G = {"all": np.ones(len(b), bool), "clean": clean, "strict": strict, "dup": ~clean}
    if N is not None:
        G["dup_in_index"] = (first >= 0) & (first < N)
        G["dup_not_in_index"] = first >= N
    out = {}
    for g, mk in G.items():
        if mk.sum() == 0:
            continue
        r = {"stories": int(mk.sum()), "bits_per_byte": float(b[mk].sum() / nbytes[mk].sum()), "bits_per_token": float(b[mk].sum() / n[mk].sum())}
        for k_in, k_out in (("top1_exact", "top1"), ("top1", "top1"), ("in_shortlist", "true_token_in_head"), ("needs_tail", "tail_rate"),
                            ("p_escape", "mean_p_escape"), ("matched_top_order", "top_order_ngram_seen")):
            if k_in in ps:
                r[k_out] = float(np.array(ps[k_in], dtype=np.float64)[mk].sum() / n[mk].sum())
        out[g] = r
    return out


def fit(xs, ys):
    x = np.log10(np.array(xs, dtype=np.float64)); y = np.array(ys)
    A = np.c_[x, np.ones(len(x))]
    (s, c), *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ np.array([s, c])
    return {"slope_per_decade": float(s), "intercept_at_log10N_0": float(c), "rms_residual": float(np.sqrt((res ** 2).mean())),
            "residuals": res.tolist(), "points": len(x)}


S = {"groups_definition": __doc__, "stories": {"all": int(len(first)), "clean": int(clean.sum()), "strict": int(strict.sum()), "dup": int((~clean).sum())}, "runs": {}, "kn": {}, "dense": {}, "fits": {}}
runs = {}
for f in sorted(os.listdir(RES)):
    if f.startswith("exp06_ts_p3_") and f.endswith(".json"):
        d = J(f)
        if "eval" not in d or "eval_per_story" not in d:
            continue
        a = d["args"]; N = int(a["n_index"])
        e = d["eval"]
        runs[d["name"]] = S["runs"][d["name"]] = {
            "index_tokens": N, "index_order": int(a.get("index_order", 4)), "m": int(a["m"]), "gradient_tokens": a["tokens"], "index_bytes": d["shortlist_index_bytes"],
            "train_seconds": d.get("train_seconds"), "threads": d["threads"], "bits_per_byte_all_file": e["bits_per_byte_excl_first_token"],
            "prior_scale_a": d.get("prior_scale_a"), "offsets": d.get("prior_offsets_by_context_order_0_to_3"), "groups": groups(d["eval_per_story"], N)}
for N in NS:
    for o in (4, 5):
        p = f"p3_kn{o}_{N}.json"
        if os.path.exists(os.path.join(RES, p)):
            d = J(p)
            if "eval_per_story" in d:
                S["kn"][f"kn{o}_{N}"] = {"index_tokens": N, "order": o, "table_bytes": d["table_bytes"], "peak_rss_gb": d["peak_rss_gb"],
                                         "bits_per_byte_all_file": d["eval"]["bits_per_byte_excl_first_token"], "groups": groups(d["eval_per_story"], N)}
for o in (4, 5):
    p = f"p3_kn{o}_200000000_start200000000.json"
    if os.path.exists(os.path.join(RES, p)) and "eval_per_story" in J(p):
        d = J(p); f2 = first.copy()
        S["kn"][f"kn{o}_second_200M"] = {"train_slice": [2 * 10**8, 4 * 10**8], "order": o, "groups": groups(d["eval_per_story"], None)}
for m in ("1M", "3M", "8M", "28M", "33M"):
    p = f"p3_dense_per_story_{m}.json"
    if os.path.exists(os.path.join(RES, p)):
        d = J(p)
        assert d["eval_per_story"]["utf8_bytes"] == [int(x) for x in nbytes]
        S["dense"][m] = {"bits_per_byte_all_file": d["bits_per_byte_tokens_2_onward"], "groups": groups(d["eval_per_story"], None)}

sweep = {N: runs.get(f"p3_N{N:.0e}".replace("e+0", "e")) for N in NS}
have = [N for N in NS if sweep[N]]
for g in ("all", "clean", "strict"):
    for metric in ("bits_per_byte", "bits_per_token"):
        if len(have) >= 3:
            S["fits"][f"two_level_{g}_{metric}"] = fit(have, [sweep[N]["groups"][g][metric] for N in have])
            S["fits"][f"two_level_{g}_{metric}"]["index_tokens"] = have
            if g == "all" and 10**8 in have:                                  # the part of the sweep without duplicates in the index
                pass
        for o in (4, 5):
            hk = [N for N in NS if f"kn{o}_{N}" in S["kn"]]
            if len(hk) >= 3:
                S["fits"][f"kn{o}_{g}_{metric}"] = fit(hk, [S["kn"][f"kn{o}_{N}"]["groups"][g][metric] for N in hk])
                S["fits"][f"kn{o}_{g}_{metric}"]["index_tokens"] = hk
# extrapolation (labelled as such): index tokens at which the fitted line reaches the published models' level
S["extrapolation_NOT_A_MEASUREMENT"] = {}
for g in ("all", "clean", "strict"):
    k = f"two_level_{g}_bits_per_byte"
    if k in S["fits"]:
        f_ = S["fits"][k]
        tg = {m: S["dense"][m]["groups"][g]["bits_per_byte"] for m in S["dense"]} if S["dense"] else {}
        if g == "all":
            tg.update({"3M_w7": 0.627, "8M_w7": 0.524})
        S["extrapolation_NOT_A_MEASUREMENT"][g] = {m: {"target_bits_per_byte": t, "log10_index_tokens": (t - f_["intercept_at_log10N_0"]) / f_["slope_per_decade"],
                                                         "index_tokens": float(10 ** min(300, (t - f_["intercept_at_log10N_0"]) / f_["slope_per_decade"]))}
                                                     for m, t in tg.items() if f_["slope_per_decade"] < 0}
json.dump(S, open(os.path.join(RES, "p3_summary.json"), "w"), indent=1)

pc = lambda v: "—" if v is None else f"{100 * v:.1f}%"
print("| N | index bytes | bits/byte all | clean | strict | dup | bits/token all | clean | top-1 all | in head all | in head clean | tail rate | KN4 all | KN4 clean | KN5 all | KN5 clean | 2L−KN5 all | 2L−KN5 clean |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for N in NS:
    r = sweep[N]; k4 = S["kn"].get(f"kn4_{N}"); k5 = S["kn"].get(f"kn5_{N}")
    c = lambda d, g, m: (d["groups"][g][m] if d and g in d["groups"] else None)
    f3 = lambda v: "—" if v is None else f"{v:.3f}"
    df = lambda a, b: "—" if a is None or b is None else f"{a - b:+.3f}"
    print(f"| {N:.0e} | {r['index_bytes'] / 1e9:.3f} GB |" if r else f"| {N:.0e} | — |",
          f3(c(r, 'all', 'bits_per_byte')), "|", f3(c(r, 'clean', 'bits_per_byte')), "|", f3(c(r, 'strict', 'bits_per_byte')), "|", f3(c(r, 'dup', 'bits_per_byte')), "|",
          f3(c(r, 'all', 'bits_per_token')), "|", f3(c(r, 'clean', 'bits_per_token')), "|", pc(c(r, 'all', 'top1')), "|",
          pc(c(r, 'all', 'true_token_in_head')), "|", pc(c(r, 'clean', 'true_token_in_head')), "|", pc(c(r, 'all', 'tail_rate')), "|",
          f3(c(k4, 'all', 'bits_per_byte')), "|", f3(c(k4, 'clean', 'bits_per_byte')), "|", f3(c(k5, 'all', 'bits_per_byte')), "|", f3(c(k5, 'clean', 'bits_per_byte')), "|",
          df(c(r, 'all', 'bits_per_byte'), c(k5, 'all', 'bits_per_byte')), "|", df(c(r, 'clean', 'bits_per_byte'), c(k5, 'clean', 'bits_per_byte')), "|")
print()
print("| run | N | order | m | grad tokens | index GB | bits/byte all | clean | strict | dup | bits/token all | clean | top-1 all | clean | in head all | clean | tail all | clean |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for name, r in runs.items():
    g = r["groups"]
    print(f"| {name} | {r['index_tokens']:.0e} | {r['index_order']} | {r['m']} | {r['gradient_tokens']:.0e} | {r['index_bytes'] / 1e9:.3f} | {g['all']['bits_per_byte']:.3f} | {g['clean']['bits_per_byte']:.3f} | {g['strict']['bits_per_byte']:.3f} | {g['dup']['bits_per_byte']:.3f} | "
          f"{g['all']['bits_per_token']:.3f} | {g['clean']['bits_per_token']:.3f} | {pc(g['all']['top1'])} | {pc(g['clean']['top1'])} | {pc(g['all']['true_token_in_head'])} | {pc(g['clean']['true_token_in_head'])} | {pc(g['all']['tail_rate'])} | {pc(g['clean']['tail_rate'])} |")
print()
for m, d in S["dense"].items():
    g = d["groups"]
    print(f"dense {m}: all {g['all']['bits_per_byte']:.3f}  clean {g['clean']['bits_per_byte']:.3f}  strict {g['strict']['bits_per_byte']:.3f}  dup {g['dup']['bits_per_byte']:.3f}  top1 all {pc(g['all']['top1'])} clean {pc(g['clean']['top1'])}")
for k, v in S["kn"].items():
    g = v["groups"]
    print(k, {a: round(g[a]["bits_per_byte"], 4) for a in g})
for k, v in S["fits"].items():
    print(k, f"slope {v['slope_per_decade']:+.4f}/decade  rms {v['rms_residual']:.4f}  residuals {[round(x, 4) for x in v['residuals']]}")
print(json.dumps(S["extrapolation_NOT_A_MEASUREMENT"], indent=1))
