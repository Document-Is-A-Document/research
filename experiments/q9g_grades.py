"""q9g: join the blind grades with the key and summarise them (worker q9, step 4).

  python experiments/q9g_grades.py [prefix=grades] [dir=results/q9_blind] [out=results]     (prefix=grades2: a second grader's files)
In : results/q9_blind/key.json, results/q9_blind/<prefix>_XX.jsonl   (rows: {"id", "g", "c", "p", "note"}; g may be null
     for an empty continuation)
Out: results/q9_<prefix>.jsonl             one row per graded item with its source
     results/q9_<prefix>_summary.json      per source (model x temperature, human): mean G, C, P and overall score with
                                           95% bootstrap intervals (10,000 resamples of the 60 prompts); paired
                                           differences and wins / ties / losses of the two-level model against every
                                           other source at the same temperature (overall = G + C + P; a tie counts half)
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
    A = dict(prefix="grades", dir="results/q9_blind", out="results")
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
    rng = np.random.default_rng(0)
    boot = rng.integers(0, n, (B, n))
    S = {"grader_files": A["prefix"], "prompts": n, "items": len(rows), "bootstrap_resamples": B, "sources": {}, "two_level_vs": {}}
    for src in cells():
        a = M[src]
        e = {"n": int(n), "empty_continuations": int(np.isnan(a[:, 0]).sum())}
        for j, nm in enumerate(("G", "C", "P", "overall")):
            e[nm] = {"mean": float(np.nanmean(a[:, j])), "ci95": ci(np.nanmean(a[boot, j], axis=1))}
        e["score_histogram_G_C_P"] = {nm: [int((a[:, j] == v).sum()) for v in (1, 2, 3, 4, 5)] for j, nm in enumerate(("G", "C", "P"))}
        S["sources"][f"{src[0]}|{src[1]}"] = e
    for t in TEMPS:
        a = M[("two_level_40M", t)]
        for other in [(m, t) for m in MODELS if m != "two_level_40M"] + [("human", None)]:
            b = M[other]
            d = a[:, 3] - b[:, 3]
            w, l, ti = int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((np.abs(d) <= 1e-9).sum())
            wr = (d[boot] > 1e-9).mean(1) + 0.5 * (np.abs(d[boot]) <= 1e-9).mean(1)
            e = {"wins": w, "ties": ti, "losses": l, "win_rate_ties_half": (w + 0.5 * ti) / n, "win_rate_ci95": ci(wr),
                 "sign_test_p": sign_test(w, l),
                 "mean_difference_overall": float(d.mean()), "mean_difference_overall_ci95": ci(d[boot].mean(1))}
            for j, nm in enumerate(("G", "C", "P")):
                dj = a[:, j] - b[:, j]
                e[f"mean_difference_{nm}"] = float(np.nanmean(dj)); e[f"mean_difference_{nm}_ci95"] = ci(np.nanmean(dj[boot], axis=1))
            S["two_level_vs"][f"{other[0]}|{t}"] = e
    # both temperatures pooled (120 pairs; bootstrap over prompts keeps the two temperatures of a prompt together)
    for m in [x for x in MODELS if x != "two_level_40M"]:
        d = np.stack([M[("two_level_40M", t)][:, 3] - M[(m, t)][:, 3] for t in TEMPS], 1)       # [n, 2]
        w, l, ti = int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((np.abs(d) <= 1e-9).sum())
        db = d[boot]                                                                               # [B, n, 2]
        wr = (db > 1e-9).mean((1, 2)) + 0.5 * (np.abs(db) <= 1e-9).mean((1, 2))
        S["two_level_vs"][f"{m}|both"] = {"wins": w, "ties": ti, "losses": l, "win_rate_ties_half": (w + 0.5 * ti) / d.size,
                                           "win_rate_ci95": ci(wr), "sign_test_p": sign_test(w, l),
                                           "mean_difference_overall": float(d.mean()), "mean_difference_overall_ci95": ci(db.mean((1, 2)))}
    json.dump(S, open(os.path.join(ROOT, A["out"], f"q9_{A['prefix']}_summary.json"), "w"), indent=1)
    print(f"{'source':28s}  n  empty   G     C     P     overall [95% CI]")
    for src in cells():
        e = S["sources"][f"{src[0]}|{src[1]}"]
        print(f"{src[0] + ' T=' + str(src[1]):28s} {e['n']:3d} {e['empty_continuations']:3d}   {e['G']['mean']:.2f}  {e['C']['mean']:.2f}  {e['P']['mean']:.2f}  "
              f"{e['overall']['mean']:.2f} [{e['overall']['ci95'][0]:.2f}, {e['overall']['ci95'][1]:.2f}]")
    for k, e in S["two_level_vs"].items():
        print(f"two-level vs {k:24s} W/T/L {e['wins']:3d}/{e['ties']:3d}/{e['losses']:3d}  win rate {e['win_rate_ties_half']:.3f} "
              f"[{e['win_rate_ci95'][0]:.2f}, {e['win_rate_ci95'][1]:.2f}]  diff {e['mean_difference_overall']:+.2f} "
              f"[{e['mean_difference_overall_ci95'][0]:+.2f}, {e['mean_difference_overall_ci95'][1]:+.2f}]  sign p {e['sign_test_p']:.3f}")
