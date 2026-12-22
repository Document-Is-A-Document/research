"""Task n2: print the tables of results/worker_n2_notes.md from the result files (nothing is computed here).

  .venv/bin/python experiments/n2_tables.py pilots            # dev-slice numbers of the pilot runs (results/n2_p*.json)
  .venv/bin/python experiments/n2_tables.py runs NAME ...     # evaluation-set numbers (all stories and strict subset)
  .venv/bin/python experiments/n2_tables.py curve NAME ...    # the periodic evaluations of long runs
  .venv/bin/python experiments/n2_tables.py usage NAME ...    # unit usage per selection site
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load = lambda n: json.load(open(os.path.join(ROOT, "results", f"n2_{n}.json")))
mode, names = sys.argv[1], sys.argv[2:]


def desc(A):
    if A["arm"] == "dense":
        return f"dense d={int(A['d'])} L={int(A['L'])}"
    extra = []
    for key, default, fmt in (("strict", 0, "strict"), ("anneal", 1.0, "anneal {}"), ("st_read", 1.0, "st_read {}"), ("st_out", 1.0, "st_out {}"),
                              ("st_final", 1.0, "st_final {}"), ("mix_affine", 0, "mixture gain/bias"), ("out_bias", 0, "output bias"),
                              ("kf", 0, "kf {}"), ("relb_scale", 1.0, "relB x{}"), ("lr", 3e-3, "lr {}"), ("pos_std", 0.0, "pos_std {}"), ("L", 2, "L {}")):
        v = A.get(key, default)
        if float(v) != float(default):
            extra.append(fmt.format(int(v) if float(v) == int(float(v)) else v))
    if A.get("head", "direct") != "direct":
        extra.append("head " + A["head"])
    return f"sparse d={int(A['d'])} k={int(A['k'])}" + (", " + ", ".join(extra) if extra else "")


if mode == "pilots":
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "n2_p*.json"))):
        R = json.load(open(p))
        if "dev" not in R:
            continue
        rows.append((R["dev"]["bits_per_token_all"], R["name"], desc(R["args"]), R))
    ref = {int(float(r[3]["args"]["tokens"])): r[0] for r in rows if r[3]["args"]["arm"] == "dense"}
    print("| Run | file | tokens | dev bits/token | vs dense, same tokens | top-1 | train s (threads) |")
    print("|---|---|---|---|---|---|---|")
    for b, n, d, R in sorted(rows, key=lambda r: (float(r[3]["args"]["tokens"]), r[0])):
        tk = int(float(R["args"]["tokens"]))
        print(f"| {d} | `n2_{n}` | {tk / 1e6:.1f}M | {b:.4f} | {b - ref[tk]:+.3f} | {R['dev']['top1_acc_exact_greedy_all']:.3f} | "
              f"{R.get('train_seconds', 0):.0f} ({R['threads']}) |" if tk in ref else f"| {d} | `n2_{n}` | {tk / 1e6:.1f}M | {b:.4f} | | | |")
elif mode == "runs":
    print("| Run | tokens | bits/byte, all 1,888 stories (tokens 2..) | strict subset | bits/byte incl. first token | bits/token | dev bits/token | top-1 | "
          "true token in list | exact greedy needs tail | core madds/token | train s (threads) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        R = load(n); E = R["eval"]; S = E["strict_subset"]
        print(f"| {desc(R['args'])} (`n2_{n}`) | {E.get('tokens', 0) / 1e6:.1f}M | {E['bits_per_byte_excl_first_token']:.4f} | {S['bits_per_byte_excl_first_token']:.4f} | "
              f"{E['bits_per_byte_content']:.4f} / {S['bits_per_byte_content']:.4f} | {E['bits_per_token_all']:.4f} | {E['dev_bits_per_token']:.4f} | "
              f"{E['top1_acc_exact_greedy_content']:.4f} | {E['true_token_in_shortlist']:.4f} | {E['frac_positions_greedy_needs_tail']:.4f} | "
              f"{R['madds_per_token_core']:,} | {R.get('train_seconds', 0):.0f} ({R['threads']}) |")
elif mode == "curve":
    for n in names:
        R = load(n)
        print(f"\n{desc(R['args'])} (`n2_{n}`)\n| tokens | bits/byte all | strict | dev bits/token | train s |\n|---|---|---|---|---|")
        for E in R.get("evals", []) + ([dict(R["eval"], train_seconds=R.get("train_seconds", 0))] if "eval" in R else []):
            print(f"| {E['tokens'] / 1e6:.0f}M | {E['bits_per_byte_excl_first_token']:.4f} | {E['strict_subset']['bits_per_byte_excl_first_token']:.4f} | "
                  f"{E['dev_bits_per_token']:.4f} | {E.get('train_seconds', 0):.0f} |")
elif mode == "usage":
    for n in names:
        R = load(n)
        E = R.get("eval") or (R.get("evals") or [None])[-1] or R.get("dev")   # unfinished run: its last periodic evaluation
        U = E.get("unit_usage_on_eval_set") or (R.get("dev") or {}).get("unit_usage_on_dev_slice")
        when = "" if "eval" in R or "evals" not in R else f", UNFINISHED RUN: at {E['tokens'] / 1e6:.0f}M tokens"
        print(f"\n{desc(R['args'])} (`n2_{n}`{when})\n| selection site | units | ever active | effective units exp(H) | used at >= 10% of the uniform rate |\n|---|---|---|---|---|")
        for site, v in U.items():
            if "units" in v:
                print(f"| {site} | {v['units']} | {v['frac_ever_active']:.3f} | {v['effective_units']:.0f} | {v['frac_active_above_tenth_of_uniform']:.3f} |")
            else:
                print(f"| {site} (per head) | {v['units_per_head']} | {' / '.join(f'{x:.3f}' for x in v['frac_ever_active_by_head'])} | "
                      f"{' / '.join(f'{x:.0f}' for x in v['effective_units_by_head'])} | |")
