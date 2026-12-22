"""EXP-q2n (worker q2): re-score the finished runs on the coordinator's clean subsets WITHOUT retraining.

The parent's notice (experiments/tasks/COMMON.md on branch main-io9rgj, read at the stop) offers, for work already
done on the raw files, the flags file results/tinystories_eval_v1_flags.json (branch main-io9rgj): for each of the
1,891 original evaluation stories, dup = 1 if it is verbatim in the raw train file, near = 1 if it shares its first
120 normalised characters with a train story. This script sums the per-story bits of every finished run
(results/expq2_perstory_<RUN>.json, q2i_per_story.py) over
    all      the 1,891 original stories (the metric of the task as written)
    clean    dup = 0                  (1,289 stories)
    strict   dup = 0 and near = 0     (1,133 stories)
IMPORTANT: the models, indexes and tokenizers are the ones built on the RAW files (the index text still holds
repeated train stories and the copies of the excluded evaluation stories); only the scoring subset changes.
  python experiments/q2n_clean_subsets.py FLAGS.json        Out: results/expq2_clean_subsets.json, table on stdout
"""
import glob, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = json.load(open(sys.argv[1]))
dup, near = np.array(F["dup"], dtype=bool), np.array(F["near"], dtype=bool)
clean, strict = ~dup, ~dup & ~near
mine = np.array(json.load(open(os.path.join(ROOT, "results", "expq2_eval_duplicates.json")))["copy_of_any_train_story"])
out = {"flags_file": "results/tinystories_eval_v1_flags.json on branch main-io9rgj", "stories": {"all": int(len(dup)), "clean": int(clean.sum()), "strict": int(strict.sum())},
       "dup_flags_equal_my_copy_of_any_train_story_flags": bool((mine == dup).all()), "runs": {}}
rows = []
for p in sorted(glob.glob(os.path.join(ROOT, "results", "expq2_perstory_*.json"))):
    P = json.load(open(p))
    b, nb = np.array(P["story_bits"]), np.array(P["story_bytes"], dtype=np.float64)
    assert int(nb[clean].sum()) == F["bytes_clean"] and int(nb[strict].sum()) == F["bytes_strict"], "story order differs from the flags file"
    r = {"all": float(b.sum() / nb.sum()), "clean": float(b[clean].sum() / nb[clean].sum()), "strict": float(b[strict].sum() / nb[strict].sum()),
         "dup_stories": float(b[dup].sum() / nb[dup].sum())}
    out["runs"][P["run"]] = r
    rows.append((P["run"], r))
json.dump(out, open(os.path.join(ROOT, "results", "expq2_clean_subsets.json"), "w"), indent=1)
print("dup flags equal my own 'copy of any train story' flags:", out["dup_flags_equal_my_copy_of_any_train_story_flags"])
print("| run | all 1,891 stories | clean (1,289) | strict (1,133) | the 602 stories that are in train |")
print("|---|---|---|---|---|")
for n, r in rows:
    print(f"| {n} | {r['all']:.4f} | {r['clean']:.4f} | {r['strict']:.4f} | {r['dup_stories']:.4f} |")
