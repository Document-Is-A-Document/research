"""q9: check grade files against the batch files WITHOUT the key (worker q9).

  python experiments/q9_check_grades.py [prefix=grades] [dir=results/q9_blind]
For every <dir>/<prefix>_XX.jsonl: every item id of batch_XX.txt graded exactly once, scores in 1..5
(g may be null only together with c = p = 1). Prints counts only.
"""
import glob, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = dict(prefix="grades", dir="results/q9_blind")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1); A[k] = v
D = os.path.join(ROOT, A["dir"])
done = 0
for fp in sorted(glob.glob(os.path.join(D, f"{A['prefix']}_[0-9][0-9].jsonl"))):
    b = fp[-8:-6]
    ids = re.findall(r"### ITEM (\w+)\n", open(os.path.join(D, f"batch_{b}.txt")).read())
    rows = [json.loads(l) for l in open(fp) if l.strip()]
    got = [r["id"] for r in rows]
    problems = []
    if sorted(got) != sorted(ids):
        problems.append(f"missing {sorted(set(ids) - set(got))[:5]} extra {sorted(set(got) - set(ids))[:5]} duplicates {len(got) - len(set(got))}")
    for r in rows:
        ok = r["c"] in (1, 2, 3, 4, 5) and r["p"] in (1, 2, 3, 4, 5) and (r["g"] in (1, 2, 3, 4, 5) or (r["g"] is None and r["c"] == 1 and r["p"] == 1))
        if not ok:
            problems.append(f"bad scores for {r['id']}")
    print(f"batch {b}: {len(rows)} grades", "OK" if not problems else "PROBLEMS: " + "; ".join(problems))
    done += not problems
print(done, "complete batches")
