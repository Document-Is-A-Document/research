"""q9g: join the blind grades with the key and summarise them (worker q9, step 4).

  python experiments/q9g_grades.py [prefix=grades] [dir=results/q9_blind] [out=results] [flags=results/q9_prompt_flags.json]
                                   (prefix=grades2: a second grader's files; flags=none: no prompt groups)
In : results/q9_blind/key.json, results/q9_blind/<prefix>_XX.jsonl   (rows: {"id", "g", "c", "p", "note"}; g may be null
     for an empty continuation)
Out: results/q9_<prefix>.jsonl             one row per graded item with its source
     results/q9_<prefix>_summary.json      per source (model x temperature, human): mean G, C, P and overall score with
                                           95% bootstrap intervals (10,000 resamples of the 60 prompts); paired
                                           differences and wins / ties / losses of the two-level model against every
                                           other source at the same temperature (overall = G + C + P; a tie counts half);
                                           under "groups" the same statistics for the prompts from clean stories, strictly
                                           clean stories and stories that are verbatim in the raw train file (q9l flags)
"""
import glob, json, os, sys
from math import comb
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9_common import MODELS, TEMPS, cells  # noqa: E402

B = 10000


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def sign_test(w, l):
    """two-sided exact binomial p-value for w wins against l losses (ties dropped)."""
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return float(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n))


if __name__ == "__main__":
    A = dict(prefix="grades", dir="results/q9_blind", out="results", flags="results/q9_prompt_flags.json")
    for kv in sys.argv[1:]:
        k, v = kv.split("=", 1); A[k] = v
    D = os.path.join(ROOT, A["dir"])
    key = json.load(open(os.path.join(D, "key.json")))
    G = {}
    for fp in sorted(glob.glob(os.path.join(D, f"{A['prefix']}_[0-9][0-9].jsonl"))):
        for line in open(fp):
            if line.strip():
                r = json.loads(line)
                assert r["id"] in key and r["id"] not in G, (fp, r["id"])
                assert all(r[k] in (1, 2, 3, 4, 5) for k in ("c", "p")) and r["g"] in (None, 1, 2, 3, 4, 5), r
                G[r["id"]] = r
    missing = sorted(set(key) - set(G))
    assert not missing, f"{len(missing)} items not graded, e.g. {missing[:5]}"
    rows = []
    for iid, k in key.items():
        g = G[iid]
        overall = 1.0 if g["g"] is None else (g["g"] + g["c"] + g["p"]) / 3
        rows.append(dict(id=iid, **k, G=g["g"], C=g["c"], P=g["p"], overall=overall, note=g.get("note", "")))
    rows.sort(key=lambda r: (r["batch"], r["id"]))
    with open(os.path.join(ROOT, A["out"], f"q9_{A['prefix']}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pids = sorted({r["prompt_id"] for r in rows})
    ix = {p: i for i, p in enumerate(pids)}
    n = len(pids)
    M = {}                                                  # source -> [n, 4] array of G, C, P, overall (nan = not graded)
    for r in rows:
        a = M.setdefault((r["model"], r["temperature"]), np.full((n, 4), np.nan))
        a[ix[r["prompt_id"]]] = [np.nan if r["G"] is None else r["G"], r["C"], r["P"], r["overall"]]
    def summarise(sel, seed=0):
        """statistics over the prompts with index in sel (bootstrap: prompts resampled within sel)."""
        sel = np.asarray(sel)
        m = len(sel)
        boot = sel[np.random.default_rng(seed).integers(0, m, (B, m))]
        O = {"prompts": int(m), "sources": {}, "two_level_vs": {}}
        for src in cells():
            a = M[src]
            e = {"n": int(m), "empty_continuations": int(np.isnan(a[sel, 0]).sum())}
            for j, nm in enumerate(("G", "C", "P", "overall")):
                e[nm] = {"mean": float(np.nanmean(a[sel, j])), "ci95": ci(np.nanmean(a[boot, j], axis=1))}
            e["score_histogram_G_C_P"] = {nm: [int((a[sel, j] == v).sum()) for v in (1, 2, 3, 4, 5)] for j, nm in enumerate(("G", "C", "P"))}
            O["sources"][f"{src[0]}|{src[1]}"] = e
        for t in TEMPS:
            a = M[("two_level_40M", t)]
            for other in [(mm, t) for mm in MODELS if mm != "two_level_40M"] + [("human", None)]:
                b = M[other]
                dall = a[:, 3] - b[:, 3]
                d = dall[sel]
                w, l, ti = int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((np.abs(d) <= 1e-9).sum())
                wr = (dall[boot] > 1e-9).mean(1) + 0.5 * (np.abs(dall[boot]) <= 1e-9).mean(1)
                e = {"wins": w, "ties": ti, "losses": l, "win_rate_ties_half": (w + 0.5 * ti) / m, "win_rate_ci95": ci(wr),
                     "sign_test_p": sign_test(w, l),
                     "mean_difference_overall": float(d.mean()), "mean_difference_overall_ci95": ci(dall[boot].mean(1))}
                for j, nm in enumerate(("G", "C", "P")):
                    dj = a[:, j] - b[:, j]
                    e[f"mean_difference_{nm}"] = float(np.nanmean(dj[sel])); e[f"mean_difference_{nm}_ci95"] = ci(np.nanmean(dj[boot], axis=1))
                O["two_level_vs"][f"{other[0]}|{t}"] = e
        # both temperatures pooled (2 pairs per prompt; the bootstrap keeps the two temperatures of a prompt together)
        for mm in [x for x in MODELS if x != "two_level_40M"]:
            dall = np.stack([M[("two_level_40M", t)][:, 3] - M[(mm, t)][:, 3] for t in TEMPS], 1)   # [n, 2]
            d = dall[sel]
            w, l, ti = int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((np.abs(d) <= 1e-9).sum())
            db = dall[boot]                                                                         # [B, m, 2]
            wr = (db > 1e-9).mean((1, 2)) + 0.5 * (np.abs(db) <= 1e-9).mean((1, 2))
            O["two_level_vs"][f"{mm}|both"] = {"wins": w, "ties": ti, "losses": l, "win_rate_ties_half": (w + 0.5 * ti) / d.size,
                                               "win_rate_ci95": ci(wr), "sign_test_p": sign_test(w, l),
                                               "mean_difference_overall": float(d.mean()), "mean_difference_overall_ci95": ci(db.mean((1, 2)))}
        return O

    S = {"grader_files": A["prefix"], "items": len(rows), "bootstrap_resamples": B}
    S.update(summarise(np.arange(n)))                       # all graded prompts (clean and memorised mixed), as before
    fl_path = os.path.join(ROOT, A["flags"])
    if A["flags"] != "none" and os.path.exists(fl_path):   # prompt groups of the data-contamination notice (q9l)
        fl = {r["prompt_id"]: r for r in json.load(open(fl_path))["prompts"]}
        grp = {"clean": [ix[p] for p in pids if fl[p]["dup"] == 0],
               "strict": [ix[p] for p in pids if fl[p]["strict"]],
               "memorised": [ix[p] for p in pids if fl[p]["dup"] == 1],
               "memorised_copy_in_index": [ix[p] for p in pids if fl[p]["n_copies_whole_in_index"] > 0]}
        S["group_definition"] = ("clean: the prompt's validation story is not in the raw train file; strict: clean and no train "
                                 "story shares its first 120 normalised characters; memorised: the story is verbatim in the raw "
                                 "train file; memorised_copy_in_index: a verbatim copy lies in train tokens [0, n_index), the "
                                 "slice the n-gram index is built from. Flags: results/q9_prompt_flags.json")
        S["groups"] = {g: summarise(sel, seed=1 + i) for i, (g, sel) in enumerate(grp.items()) if len(sel)}
    json.dump(S, open(os.path.join(ROOT, A["out"], f"q9_{A['prefix']}_summary.json"), "w"), indent=1)
    def show(O, title):
        print(f"--- {title}: {O['prompts']} prompts")
        print(f"{'source':28s}  n  empty   G     C     P     overall [95% CI]")
        for src in cells():
            e = O["sources"][f"{src[0]}|{src[1]}"]
            print(f"{src[0] + ' T=' + str(src[1]):28s} {e['n']:3d} {e['empty_continuations']:3d}   {e['G']['mean']:.2f}  {e['C']['mean']:.2f}  {e['P']['mean']:.2f}  "
                  f"{e['overall']['mean']:.2f} [{e['overall']['ci95'][0]:.2f}, {e['overall']['ci95'][1]:.2f}]")
        for k, e in O["two_level_vs"].items():
            print(f"two-level vs {k:24s} W/T/L {e['wins']:3d}/{e['ties']:3d}/{e['losses']:3d}  win rate {e['win_rate_ties_half']:.3f} "
                  f"[{e['win_rate_ci95'][0]:.2f}, {e['win_rate_ci95'][1]:.2f}]  diff {e['mean_difference_overall']:+.2f} "
                  f"[{e['mean_difference_overall_ci95'][0]:+.2f}, {e['mean_difference_overall_ci95'][1]:+.2f}]  sign p {e['sign_test_p']:.3f}")

    show(S, "all graded prompts (clean and memorised mixed)")
    for g, O in S.get("groups", {}).items():
        show(O, g)
