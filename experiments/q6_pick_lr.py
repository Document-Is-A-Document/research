"""Task q6: the learning rate with the lowest loss on the DEV slice of the added text (never an evaluation set).
  python experiments/q6_pick_lr.py DOM KIND      KIND: two | full (condition d), e | scalars (condition e)
prints the rate; with a third argument "table" prints all dev scores instead."""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dom, kind = sys.argv[1], sys.argv[2]
rates = ["1e-2", "3e-2", "1e-1", "3e-1"] if kind == "scalars" else ["1e-4", "3e-4", "1e-3", "3e-3", "1e-2", "3e-2"]   # the first and the last two: only run when the edge won
sc = {}
for lr in rates:
    p = os.path.join(ROOT, "results", f"q6_ft_{dom}_dev_{kind}_lr{lr}.json")
    if os.path.exists(p):
        sc[lr] = json.load(open(p))["final"]["dev_bits_per_token"]
if len(sys.argv) > 3:
    print(dom, kind, sc)
else:
    print(min(sc, key=sc.get) if sc else '1e-3')
