"""Worker n3: where does a run differ from the baseline? Per-position comparison on identical test tokens.

Positions are split by whether the true token is in the baseline's 64 literal candidates and whether it is in the
run's 64 candidates: kept (both), gained (run only), lost (baseline only), neither. For each group: share of positions,
bits in the baseline, bits in the run, and the group's contribution to the difference in bits/token.
  python experiments/n3_decompose.py BASE RUN [RUN2 ...] [split=test]     (needs data/n3/lp/<NAME>_<split>.npz)
Out: results/n3_decompose.json (appended), a table on stdout.
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from n3_common import DN3, overlap_masks  # noqa: E402

args = [a for a in sys.argv[1:] if "=" not in a]
split = ([a.split("=")[1] for a in sys.argv[1:] if a.startswith("split=")] or ["test"])[0]
LN2 = math.log(2)
ld = lambda n: np.load(os.path.join(DN3, "lp", f"{n}_{split}.npz"))
base = ld(args[0])
bl = -base["lp"].astype(np.float64) / LN2
ov = overlap_masks(32)[split]
f = os.path.join(ROOT, "results", "n3_decompose.json")
out = json.load(open(f)) if os.path.exists(f) else {}
for run in args[1:]:
    r = ld(run)
    rl = -r["lp"].astype(np.float64) / LN2
    inb, inr = base["in_sl"], r["in_sl"]
    assert np.array_equal(inb, r["in_base"]), "the run's 04g-shortlist flags must equal the baseline's shortlist"
    n = len(bl)
    rows = []
    for label, m in (("kept (in both lists)", inb & inr), ("gained (only in the run's list)", ~inb & inr),
                     ("lost (only in the baseline's list)", inb & ~inr), ("in neither list", ~inb & ~inr)):
        for sub, w in (("all", np.ones(n, bool)), ("outside_overlap32", ~ov)):
            mm = m & w
            rows.append({"group": label, "tokens": sub, "share_of_positions": float(mm.sum() / w.sum()),
                         "bits_baseline": float(bl[mm].mean()) if mm.any() else None, "bits_run": float(rl[mm].mean()) if mm.any() else None,
                         "contribution_to_diff_bits_per_token": float((rl[mm] - bl[mm]).sum() / w.sum())})
    out[f"{run} vs {args[0]} ({split})"] = {"diff_all": float(rl.mean() - bl.mean()), "diff_outside_overlap32": float(rl[~ov].mean() - bl[~ov].mean()), "rows": rows}
    print(f"\n{run} vs {args[0]} on {split}: {rl.mean() - bl.mean():+.4f} bits/token (outside overlap {rl[~ov].mean() - bl[~ov].mean():+.4f})")
    print("| group | share of positions | bits, baseline | bits, run | contribution to the difference |")
    print("|---|---|---|---|---|")
    for x in rows:
        if x["tokens"] == "all" and x["bits_baseline"] is not None:
            print(f"| {x['group']} | {100 * x['share_of_positions']:.2f}% | {x['bits_baseline']:.3f} | {x['bits_run']:.3f} | {x['contribution_to_diff_bits_per_token']:+.4f} |")
json.dump(out, open(f, "w"), indent=1)
