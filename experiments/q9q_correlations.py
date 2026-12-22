"""q9q: do the automatic measures and the blind grades tell the same story? (worker q9; explanatory)

Spearman rank correlations over the graded samples (60 prompts; the reference continuations are left out):
  * bits/byte under TinyStories-28M (q9d) against the blind overall grade: all model samples of a temperature
    together, and inside each model;
  * for the two-level model: share of the sample's tokens drawn from the tail (after ESCAPE), and share not drawn
    from a 3-token context, against the overall grade and the grammar grade.
Correlations only: nothing here says what causes what.
In : results/q9_grades.jsonl, results/q9_grades2.jsonl (q9g), results/q9_measures_per_sample.jsonl (q9e)
Out: results/q9_correlations.json
  python experiments/q9q_correlations.py
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9_common import MODELS, TEMPS  # noqa: E402


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v; r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    R = os.path.join(ROOT, "results")
    key = lambda r: (r["model"], r["temperature"], r["prompt_id"])
    M = {key(r): r for r in map(json.loads, open(os.path.join(R, "q9_measures_per_sample.jsonl")))}
    OUT = {"note": "Spearman rank correlations over graded samples; correlations, not causes", "graders": {}}
    for gname, fn in (("grader1", "q9_grades.jsonl"), ("grader2", "q9_grades2.jsonl")):
        G = {key(r): r for r in map(json.loads, open(os.path.join(R, fn)))}
        O = {"plausibility_vs_overall_grade": {}, "two_level": {}}
        for t in TEMPS:
            ks = [k for k in G if k[1] == t and M[k]["bytes"] > 0]
            bpb = lambda kk: [M[k]["bits_28M"] / M[k]["bytes"] for k in kk]
            O["plausibility_vs_overall_grade"][f"all models, T={t}"] = {"n": len(ks), "spearman": spearman(bpb(ks), [G[k]["overall"] for k in ks])}
            for m in MODELS:
                km = [k for k in ks if k[0] == m]
                O["plausibility_vs_overall_grade"][f"{m}, T={t}"] = {"n": len(km), "spearman": spearman(bpb(km), [G[k]["overall"] for k in km])}
            km = [k for k in ks if k[0] == "two_level_40M"]
            tot = lambda k: max(sum(M[k]["source_counts"].values()), 1)
            tail = [M[k]["source_counts"]["-1"] / tot(k) for k in km]
            low = [1 - M[k]["source_counts"]["3"] / tot(k) for k in km]
            O["two_level"][f"T={t}"] = {
                "n": len(km), "mean_share_of_tokens_from_the_tail": float(np.mean(tail)),
                "mean_share_not_from_a_3_token_context": float(np.mean(low)),
                "spearman_tail_share_vs_overall": spearman(tail, [G[k]["overall"] for k in km]),
                "spearman_tail_share_vs_grammar": spearman(tail, [G[k]["G"] for k in km]),
                "spearman_not_3_context_share_vs_overall": spearman(low, [G[k]["overall"] for k in km]),
                "spearman_nonword_rate_vs_grammar": spearman([M[k]["nonword_rate"] for k in km], [G[k]["G"] for k in km])}
        OUT["graders"][gname] = O
    json.dump(OUT, open(os.path.join(R, "q9_correlations.json"), "w"), indent=1)
    for gname, O in OUT["graders"].items():
        print(gname)
        for k, e in O["plausibility_vs_overall_grade"].items():
            print(f"   plausibility vs grade, {k:28s} n={e['n']:3d} rho={e['spearman']:+.2f}")
        for k, e in O["two_level"].items():
            print("   two-level", k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in e.items()})
