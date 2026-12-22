"""q9j: agreement between the two blind graders (worker q9).

  python experiments/q9j_agreement.py
In : results/q9_grades.jsonl (grader 1: this session), results/q9_grades2.jsonl (grader 2: fresh model instances that
     saw only the rubric and one batch each), both from experiments/q9g_grades.py
Out: results/q9_grader_agreement.json
Per criterion (G, C, P) and for the overall score: Pearson and Spearman correlation over the 780 items, exact agreement,
agreement within one point, mean difference (grader 2 - grader 1), quadratic-weighted kappa; per source the two means;
and the correlation of the 13 per-source means.
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9_common import cells  # noqa: E402


def rank(x):
    o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):                                   # average ranks of ties
        m = x == v; r[m] = r[m].mean()
    return r


def qwk(a, b, k=5):
    """quadratic-weighted Cohen's kappa for integer scores 1..k."""
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[int(x) - 1, int(y) - 1] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], dtype=float) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum())


if __name__ == "__main__":
    g1 = {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, "results", "q9_grades.jsonl")))}
    g2 = {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, "results", "q9_grades2.jsonl")))}
    assert set(g1) == set(g2)
    ids = sorted(g1)
    R = {"items": len(ids), "criteria": {}, "sources": {}}
    for k in ("G", "C", "P", "overall"):
        ok = [i for i in ids if g1[i][k] is not None and g2[i][k] is not None]
        a = np.array([g1[i][k] for i in ok], dtype=float); b = np.array([g2[i][k] for i in ok], dtype=float)
        e = {"n": len(ok), "pearson": float(np.corrcoef(a, b)[0, 1]), "spearman": float(np.corrcoef(rank(a), rank(b))[0, 1]),
             "mean_grader1": float(a.mean()), "mean_grader2": float(b.mean()), "mean_difference_2_minus_1": float((b - a).mean()),
             "mean_abs_difference": float(np.abs(b - a).mean())}
        if k != "overall":
            e.update(exact_agreement=float((a == b).mean()), within_one=float((np.abs(a - b) <= 1).mean()), quadratic_weighted_kappa=qwk(a, b))
        R["criteria"][k] = e
    # Batches 12-15 were graded by grader 1 only after grader 2 had finished and its files had been committed unread,
    # and grader 2 worked before grader 1's files for these batches existed: neither could have seen the other's grades.
    R["by_batches"] = {}
    for name, lo, hi in (("batches_01_11", 1, 11), ("batches_12_15", 12, 15)):
        sub = [i for i in ids if lo <= g1[i]["batch"] <= hi]
        e = {"items": len(sub)}
        for k in ("G", "C", "P"):
            ok = [i for i in sub if g1[i][k] is not None and g2[i][k] is not None]
            x = np.array([g1[i][k] for i in ok], dtype=float); y = np.array([g2[i][k] for i in ok], dtype=float)
            e[k] = {"exact_agreement": float((x == y).mean()), "within_one": float((np.abs(x - y) <= 1).mean()),
                    "quadratic_weighted_kappa": qwk(x, y), "pearson": float(np.corrcoef(x, y)[0, 1])}
        R["by_batches"][name] = e
    m1, m2 = [], []
    for src in cells():
        sel = [i for i in ids if (g1[i]["model"], g1[i]["temperature"]) == src]
        a = float(np.mean([g1[i]["overall"] for i in sel])); b = float(np.mean([g2[i]["overall"] for i in sel]))
        R["sources"][f"{src[0]}|{src[1]}"] = {"n": len(sel), "overall_grader1": a, "overall_grader2": b}
        m1.append(a); m2.append(b)
    R["pearson_of_source_means"] = float(np.corrcoef(m1, m2)[0, 1])
    R["spearman_of_source_means"] = float(np.corrcoef(rank(np.array(m1)), rank(np.array(m2)))[0, 1])
    json.dump(R, open(os.path.join(ROOT, "results", "q9_grader_agreement.json"), "w"), indent=1)
    for k, e in R["criteria"].items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in e.items()})
    for name, e in R["by_batches"].items():
        print(name, e["items"], "items;", "  ".join(f"{k}: exact {e[k]['exact_agreement']:.3f}, kappa {e[k]['quadratic_weighted_kappa']:.3f}" for k in ("G", "C", "P")))
    print("source means: pearson", round(R["pearson_of_source_means"], 3), "spearman", round(R["spearman_of_source_means"], 3))
    for k, e in R["sources"].items():
        print(f"{k:24s} grader1 {e['overall_grader1']:.2f}  grader2 {e['overall_grader2']:.2f}")
