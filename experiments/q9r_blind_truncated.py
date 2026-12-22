"""q9r: blind grading of the TRUNCATED samplers (appendix of the audit; worker q9).

The audit proper grades exact ancestral sampling. This appendix grades, with the same rubric and the same blind
procedure, the three truncated samplers of results/q9_samples_truncated.jsonl on the same 60 graded prompts:
    two_level_40M_headonly  the two-level model's head-only sampler (never ESCAPE: the 64 candidates renormalised)
    ts1M_top64, ts3M_top64  TinyStories-1M / -3M with top-64 sampling
at temperatures 1.0 and 0.7: 60 prompts x 6 sources = 360 items in 6 batches of 10 prompts (60 items, shuffled).
Graded by fresh model instances only ("grader 2" of the audit: rubric + one batch each, nothing else).

  python experiments/q9r_blind_truncated.py make     -> results/q9_blind_truncated/batch_01..06.txt, key.json, RUBRIC.md
  python experiments/q9r_blind_truncated.py verify   re-reads batches and key against the samples (prints counts only)
  python experiments/q9r_blind_truncated.py join     results/q9_blind_truncated/grades2_XX.jsonl + key
                                                     -> results/q9_grades_truncated.jsonl, results/q9_grades_truncated_summary.json
The summary gives, per prompt group (clean / memorised / all; results/q9_prompt_flags.json), mean G, C, P and overall
per source with 95% bootstrap intervals over prompts (10,000 resamples), and the head-only two-level sampler against
each top-64 sampler on the same prompt and temperature (wins / ties / losses on G + C + P, win rate with ties half).
"""
import glob, json, os, re, shutil, sys
from math import comb
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9_common import TEMPS, canon  # noqa: E402

SEED, PER_BATCH, B = 20261226, 10, 10000
ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"
LABELS = ["two_level_40M_headonly", "ts1M_top64", "ts3M_top64"]
D = os.path.join(ROOT, "results", "q9_blind_truncated")
ITEM = re.compile(r"### ITEM (\w+)\nPROMPT: (.*)\nCONTINUATION: (.*) (\[END OF STORY\]|\[CUT OFF AT LENGTH LIMIT\])\n")


def load():
    P = [p for p in json.load(open(os.path.join(ROOT, "results", "q9_prompts.json")))["prompts"] if p["graded"]]
    S = {(r["model"], r["temperature"], r["prompt_id"]): r
         for r in map(json.loads, open(os.path.join(ROOT, "results", "q9_samples_truncated.jsonl")))}
    return P, S


def shown(r):
    text = canon(r["text"]).strip().replace("\n", " ¶ ")
    return text if text else "(empty)", "[END OF STORY]" if r["ended"] else "[CUT OFF AT LENGTH LIMIT]"


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def sign_test(w, l):
    n, k = w + l, min(w, l)
    return 1.0 if n == 0 else float(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n))


if __name__ == "__main__":
    mode = sys.argv[1]
    P, S = load()
    srcs = [(m, t) for t in TEMPS for m in LABELS]
    if mode == "make":
        rng = np.random.default_rng(SEED)
        order = rng.permutation(len(P))
        os.makedirs(D, exist_ok=True)
        used, key = set(), {}
        for b in range(len(P) // PER_BATCH):
            items = []
            for j in order[b * PER_BATCH:(b + 1) * PER_BATCH]:
                p = P[int(j)]
                for model, temp in srcs:
                    while True:
                        iid = "".join(ALPHABET[int(k)] for k in rng.integers(0, len(ALPHABET), 5))
                        if iid not in used:
                            used.add(iid); break
                    items.append((iid, p["prompt"]) + shown(S[(model, temp, p["prompt_id"])]))
                    key[iid] = {"model": model, "temperature": temp, "prompt_id": p["prompt_id"], "batch": b + 1}
            with open(os.path.join(D, f"batch_{b + 1:02d}.txt"), "w") as f:
                f.write(f"BATCH {b + 1:02d}: {len(items)} items. Grade each item G, C, P (1-5) by the rubric.\n\n")
                for i in rng.permutation(len(items)):
                    iid, prompt, text, end = items[int(i)]
                    f.write(f"### ITEM {iid}\nPROMPT: {prompt}\nCONTINUATION: {text} {end}\n\n")
        json.dump(key, open(os.path.join(D, "key.json"), "w"), indent=0, sort_keys=True)
        shutil.copy(os.path.join(ROOT, "results", "q9_blind", "RUBRIC.md"), os.path.join(D, "RUBRIC.md"))
        print(len(P) // PER_BATCH, "batches,", len(key), "items written to", D)
    elif mode == "verify":
        key = json.load(open(os.path.join(D, "key.json")))
        PJ = {p["prompt_id"]: p for p in P}
        seen = set()
        for fp in sorted(glob.glob(os.path.join(D, "batch_[0-9][0-9].txt"))):
            b = int(os.path.basename(fp)[6:8])
            items = ITEM.findall(open(fp).read())
            assert len(items) == PER_BATCH * len(srcs), (b, len(items))
            cnt = {}
            for iid, prompt, text, end in items:
                k = key[iid]
                assert iid not in seen and k["batch"] == b
                seen.add(iid)
                assert (text, end) == shown(S[(k["model"], k["temperature"], k["prompt_id"])]) and prompt == PJ[k["prompt_id"]]["prompt"]
                cnt[(k["model"], k["temperature"])] = cnt.get((k["model"], k["temperature"]), 0) + 1
            assert len(cnt) == len(srcs) and set(cnt.values()) == {PER_BATCH}
        assert seen == set(key) and len(key) == len(P) * len(srcs)
        print(f"verified: {len(key)} items, every id once, every source {PER_BATCH} times per batch, texts and end marks match the samples")
    elif mode == "join":
        key = json.load(open(os.path.join(D, "key.json")))
        G = {}
        for fp in sorted(glob.glob(os.path.join(D, "grades2_[0-9][0-9].jsonl"))):
            for line in open(fp):
                if line.strip():
                    r = json.loads(line)
                    assert r["id"] in key and r["id"] not in G, (fp, r["id"])
                    assert all(r[k] in (1, 2, 3, 4, 5) for k in ("c", "p")) and r["g"] in (None, 1, 2, 3, 4, 5), r
                    G[r["id"]] = r
        assert set(G) == set(key), f"{len(set(key) - set(G))} items not graded"
        rows = []
        for iid, k in key.items():
            g = G[iid]
            rows.append(dict(id=iid, **k, G=g["g"], C=g["c"], P=g["p"],
                             overall=1.0 if g["g"] is None else (g["g"] + g["c"] + g["p"]) / 3, note=g.get("note", "")))
        rows.sort(key=lambda r: (r["batch"], r["id"]))
        with open(os.path.join(ROOT, "results", "q9_grades_truncated.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pids = sorted({r["prompt_id"] for r in rows})
        ix = {p: i for i, p in enumerate(pids)}
        M = {}
        for r in rows:
            a = M.setdefault((r["model"], r["temperature"]), np.full((len(pids), 4), np.nan))
            a[ix[r["prompt_id"]]] = [np.nan if r["G"] is None else r["G"], r["C"], r["P"], r["overall"]]
        fl = {r["prompt_id"]: r for r in json.load(open(os.path.join(ROOT, "results", "q9_prompt_flags.json")))["prompts"]}
        groups = {"clean": [ix[p] for p in pids if fl[p]["dup"] == 0], "memorised": [ix[p] for p in pids if fl[p]["dup"] == 1],
                  "all": list(range(len(pids)))}
        OUT = {"grader": "fresh model instances (rubric + one batch each); not graded by grader 1", "items": len(rows),
               "bootstrap_resamples": B, "groups": {}}
        for gi, (gname, sel) in enumerate(groups.items()):
            sel = np.asarray(sel)
            boot = sel[np.random.default_rng(gi).integers(0, len(sel), (B, len(sel)))]
            O = {"prompts": int(len(sel)), "sources": {}, "head_only_two_level_vs": {}}
            for src in srcs:
                a = M[src]
                O["sources"][f"{src[0]}|{src[1]}"] = {
                    **{nm: {"mean": float(np.nanmean(a[sel, j])), "ci95": ci(np.nanmean(a[boot, j], axis=1))}
                       for j, nm in enumerate(("G", "C", "P", "overall"))},
                    "empty_continuations": int(np.isnan(a[sel, 0]).sum())}
            for other in LABELS[1:]:
                for t in list(TEMPS) + ["both"]:
                    ts_ = TEMPS if t == "both" else [t]
                    dall = np.stack([M[(LABELS[0], x)][:, 3] - M[(other, x)][:, 3] for x in ts_], 1)
                    d, db = dall[sel], dall[boot]
                    w, l, ti = int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((np.abs(d) <= 1e-9).sum())
                    wr = (db > 1e-9).mean((1, 2)) + 0.5 * (np.abs(db) <= 1e-9).mean((1, 2))
                    O["head_only_two_level_vs"][f"{other}|{t}"] = {
                        "wins": w, "ties": ti, "losses": l, "win_rate_ties_half": (w + 0.5 * ti) / d.size, "win_rate_ci95": ci(wr),
                        "sign_test_p": sign_test(w, l), "mean_difference_overall": float(d.mean()),
                        "mean_difference_overall_ci95": ci(db.mean((1, 2)))}
            OUT["groups"][gname] = O
        json.dump(OUT, open(os.path.join(ROOT, "results", "q9_grades_truncated_summary.json"), "w"), indent=1)
        for gname, O in OUT["groups"].items():
            print(f"--- {gname}: {O['prompts']} prompts")
            for k, e in O["sources"].items():
                print(f"{k:30s} G {e['G']['mean']:.2f}  C {e['C']['mean']:.2f}  P {e['P']['mean']:.2f}  overall {e['overall']['mean']:.2f} "
                      f"[{e['overall']['ci95'][0]:.2f}, {e['overall']['ci95'][1]:.2f}]")
            for k, e in O["head_only_two_level_vs"].items():
                print(f"head-only two-level vs {k:16s} W/T/L {e['wins']}/{e['ties']}/{e['losses']}  win rate {e['win_rate_ties_half']:.2f} "
                      f"[{e['win_rate_ci95'][0]:.2f}, {e['win_rate_ci95'][1]:.2f}]  diff {e['mean_difference_overall']:+.2f} "
                      f"[{e['mean_difference_overall_ci95'][0]:+.2f}, {e['mean_difference_overall_ci95'][1]:+.2f}]  p {e['sign_test_p']:.3f}")
