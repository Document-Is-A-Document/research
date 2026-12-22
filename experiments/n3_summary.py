"""Worker n3: collect the n3 result files into tables (markdown on stdout, results/n3_summary.json).

  python experiments/n3_summary.py                      all results/n3_*.json training runs
  python experiments/n3_summary.py pair A B [A2 B2 ..]  paired comparison of runs on identical test tokens (bootstrap over
                                                        blocks of 2,048 consecutive tokens, 2,000 resamples): bits(A) - bits(B)
Per-position log-probabilities come from data/n3/lp/<NAME>_<split>.npz (written by n3_train.py).
"""
import glob, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from n3_common import DN3, overlap_masks  # noqa: E402

LN2 = math.log(2)


def lp_of(name, split="test"):
    with np.load(os.path.join(DN3, "lp", f"{name}_{split}.npz")) as z:
        return z["lp"].astype(np.float64)


def paired(a, b, split="test", block=2048, B=2000, seed=0):
    """bits(a) - bits(b) on identical tokens, with a block-bootstrap 95% interval; all / outside overlap / inside."""
    la, lb = lp_of(a, split), lp_of(b, split)
    assert len(la) == len(lb)
    ov = overlap_masks(32)[split]
    d = (lb - la) / LN2                                   # per-token bits(a) - bits(b)
    rng = np.random.default_rng(seed)
    nb = len(d) // block
    out = {}
    for label, w in (("all", np.ones(len(d))), ("outside_overlap32", (~ov).astype(float)), ("inside_overlap32", ov.astype(float))):
        num = (d * w)[:nb * block].reshape(nb, block).sum(1); den = w[:nb * block].reshape(nb, block).sum(1)
        idx = rng.integers(0, nb, size=(B, nb))
        bs = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
        out[label] = {"diff_bits": float((d * w).sum() / w.sum()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      "tokens": int(w.sum())}
    return out


if len(sys.argv) > 1 and sys.argv[1] == "pair":
    names = sys.argv[2:]
    res = {}
    for a, b in zip(names[0::2], names[1::2]):
        r = paired(a, b)
        res[f"{a} - {b}"] = r
        print(f"{a} - {b}: " + "; ".join(f"{k}: {v['diff_bits']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] ({v['tokens']} tokens)" for k, v in r.items()))
    f = os.path.join(ROOT, "results", "n3_paired.json")
    old = json.load(open(f)) if os.path.exists(f) else {}
    old.update(res)
    json.dump(old, open(f, "w"), indent=1)
    sys.exit(0)

rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results", "n3_*.json"))):
    R = json.load(open(f))
    if not isinstance(R, dict) or "args" not in R or "test" not in R and "valid" not in R:
        continue
    a = R["args"]
    if a.get("mode", "train") != "train":
        continue
    t, v, g = R.get("test", {}), R.get("valid", {}), R.get("gradient_text_last_400k", {})
    cur = R.get("curve", [])
    rows.append({"name": R["name"], "src": a.get("src", ""), "c": R.get("keyed_slots_c", a.get("c")), "seed": int(a.get("seed", 0)),
                 "index_frac": a.get("index_frac"), "tokens": a.get("tokens"), "frozen_core": int(a.get("freeze_core", 0)),
                 "init": a.get("init", ""), "valid_bits": v.get("bits_per_token"), "test_bits": t.get("bits_per_token"),
                 "test_bits_outside_overlap": t.get("outside_overlap32", {}).get("bits_per_token"),
                 "test_bits_inside_overlap": t.get("inside_overlap32", {}).get("bits_per_token"),
                 "test_bits_first_half": t.get("first_half", {}).get("bits_per_token"), "test_bits_second_half": t.get("second_half", {}).get("bits_per_token"),
                 "test_coverage": t.get("true_token_in_shortlist"), "test_coverage_outside_overlap": t.get("outside_overlap32", {}).get("true_token_in_shortlist"),
                 "test_top1": t.get("top1_acc_exact_greedy"), "test_needs_tail": t.get("frac_positions_greedy_needs_tail"),
                 "test_in_keyed_slot": t.get("true_token_in_keyed_slot"), "test_bits_not_in_shortlist": t.get("bits_where_true_not_in_shortlist"),
                 "test_bits_in_shortlist": t.get("bits_where_true_in_shortlist"),
                 "step0_train_bits": R.get("step0_train_bits"), "step0_valid_bits": cur[0].get("valid_bits") if cur else None,
                 "end_train_bits_running": cur[-1].get("train_bits") if cur else None, "gradient_text_bits": g.get("bits_per_token"),
                 "train_seconds": R.get("train_seconds"), "threads": R.get("threads"), "keyed_bytes": R.get("keyed_lists_bytes")})
json.dump(rows, open(os.path.join(ROOT, "results", "n3_summary.json"), "w"), indent=1)
f3 = lambda x: "-" if x is None else f"{x:.3f}"
pc = lambda x: "-" if x is None else f"{100 * x:.2f}%"
print("| run | source | c | seed | index | tokens | valid | test | test outside overlap | inside | coverage | top-1 | needs tail | step-0 train / valid | end train (running) | gradient text |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['name']} | {r['src'] or '(none)'}{' [frozen core]' if r['frozen_core'] else ''} | {r['c']} | {r['seed']} | {r['index_frac']} | {r['tokens']:.0e} | "
          f"{f3(r['valid_bits'])} | {f3(r['test_bits'])} | {f3(r['test_bits_outside_overlap'])} | {f3(r['test_bits_inside_overlap'])} | {pc(r['test_coverage'])} | "
          f"{pc(r['test_top1'])} | {pc(r['test_needs_tail'])} | {f3(r['step0_train_bits'])} / {f3(r['step0_valid_bits'])} | {f3(r['end_train_bits_running'])} | {f3(r['gradient_text_bits'])} |")
