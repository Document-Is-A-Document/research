"""q9o: the automatic measures of q9e per prompt group (worker q9; added after the data-contamination notice).

Groups (results/q9_prompt_flags.json, made by q9l):
    all        the 200 prompts (clean and memorised mixed; equal to results/q9_measures.json, checked)
    clean      the prompt's validation story is NOT in the raw train file                           (headline)
    strict     clean, and no train story shares the story's first 120 normalised characters
    memorised  the story is verbatim in the raw train file
    memorised_copy_in_index / memorised_only_outside_index:  is a verbatim copy inside train tokens [0, 200M)?
In : results/q9_measures_per_sample.jsonl (q9e), results/q9_samples.jsonl
Out: results/q9_measures_groups.json   {group: {prompts, sources: {...same fields as results/q9_measures.json...}}}
  python experiments/q9o_groups.py [per=results/q9_measures_per_sample.jsonl] [samples=results/q9_samples.jsonl]
                                   [out=results/q9_measures_groups.json] [check=results/q9_measures.json]
"""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9_common import canon  # noqa: E402
from q9e_measures import summarise  # noqa: E402

GROUPS = {"all": lambda f: True, "clean": lambda f: f["dup"] == 0, "strict": lambda f: f["strict"],
          "memorised": lambda f: f["dup"] == 1,
          "memorised_copy_in_index": lambda f: f["n_copies_whole_in_index"] > 0,
          "memorised_only_outside_index": lambda f: f["dup"] == 1 and f["n_copies_whole_in_index"] == 0}

if __name__ == "__main__":
    A = dict(per="results/q9_measures_per_sample.jsonl", samples="results/q9_samples.jsonl",
             out="results/q9_measures_groups.json", check="results/q9_measures.json")
    for kv in sys.argv[1:]:
        k, v = kv.split("=", 1); A[k] = v
    per = [json.loads(l) for l in open(os.path.join(ROOT, A["per"]))]
    raw = {(r["model"], r["temperature"], r["prompt_id"]): canon(r["text"])
           for r in map(json.loads, open(os.path.join(ROOT, A["samples"])))}
    flags = {r["prompt_id"]: r for r in json.load(open(os.path.join(ROOT, "results", "q9_prompt_flags.json")))["prompts"]}
    scores = sorted({m.group(1) for k in per[0] for m in [re.fullmatch(r"bits_(\d+M)", k)] if m})
    orders = sorted(int(m.group(1)) for k in per[0] for m in [re.fullmatch(r"copy(\d+)", k)] if m)
    all_pids = sorted({e["prompt_id"] for e in per})
    OUT = {"per_sample_file": A["per"], "scorers": scores, "copy_orders": orders, "groups": {}}
    for i, (g, pred) in enumerate(GROUPS.items()):
        pids = [p for p in all_pids if pred(flags[p])]
        if pids:
            OUT["groups"][g] = {"prompts": len(pids), "sources": summarise(per, raw, pids, scores, orders, seed=i)}
    if A["check"] != "none":
        ref = json.load(open(os.path.join(ROOT, A["check"])))["sources"]
        same = json.dumps(ref, sort_keys=True) == json.dumps(OUT["groups"]["all"]["sources"], sort_keys=True)
        OUT["all_group_identical_to_" + os.path.basename(A["check"])] = same
        print("group 'all' identical to", A["check"], ":", same)
    json.dump(OUT, open(os.path.join(ROOT, A["out"]), "w"), indent=1)
    for g, G in OUT["groups"].items():
        print(g, G["prompts"], "prompts")
