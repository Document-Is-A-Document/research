"""Worker n3: assemble results/worker_n3_notes.md from the result files, so that no number in the notes is typed by hand.
The prose lives in experiments/n3_notes_text.py (HEAD, DESIGN, READING ...); tables and inline numbers are computed here.
  python experiments/n3_write_notes.py
A run that has not finished is shown as "pending".
"""
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def J(name):
    f = os.path.join(RES, name)
    return json.load(open(f)) if os.path.exists(f) else None


def run(name):
    r = J(f"n3_{name}.json")
    return r if r and "test" in r else None


def tb(name, key="bits_per_token", sub=None):
    r = run(name)
    if not r:
        return None
    t = r["test"] if sub is None else r["test"][sub]
    return t[key]


def f4(x, sign=False):
    return "pending" if x is None else (f"{x:+.4f}" if sign else f"{x:.4f}")


def pct(x):
    return "pending" if x is None else f"{100 * x:.2f}%"


def d(a, b):
    return None if a is None or b is None else a - b


def table(cmd):
    out = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "n3_tables.py")] + cmd, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else f"(table not available yet: {out.stderr.strip().splitlines()[-1] if out.stderr.strip() else ''})"


def main_rows(names, base="base_s0"):
    """rows of the main table for the runs that exist; differences against `base` on identical tokens."""
    b = run(base)
    rows = ["| run | keyed source | slots | seed | test bits/token | Δ baseline | outside overlap | Δ baseline | inside overlap | coverage | top-1 | needs tail | extra lists |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, label in names:
        r = run(n)
        if not r:
            rows.append(f"| {n} | {label} | | | pending | | | | | | | | |")
            continue
        t, a = r["test"], r["args"]
        o = t["outside_overlap32"]["bits_per_token"]
        rows.append(f"| {n} | {label} | {r.get('keyed_slots_c', 0)} | {int(a['seed'])} | {t['bits_per_token']:.4f} | {t['bits_per_token'] - b['test']['bits_per_token']:+.4f} | "
                    f"{o:.4f} | {o - b['test']['outside_overlap32']['bits_per_token']:+.4f} | {t['inside_overlap32']['bits_per_token']:.3f} | {pct(t['true_token_in_shortlist'])} | "
                    f"{pct(t['top1_acc_exact_greedy'])} | {pct(t['frac_positions_greedy_needs_tail'])} | {r.get('keyed_lists_bytes', 0) / 1e9:.2f} GB |")
    return "\n".join(rows)


def decomp(key):
    D = J("n3_decompose.json") or {}
    if key not in D:
        return "(pending)"
    out = ["| group of test positions | share | bits, baseline | bits, run | contribution to the difference |", "|---|---|---|---|---|"]
    for x in D[key]["rows"]:
        if x["tokens"] == "all" and x["bits_baseline"] is not None:
            out.append(f"| {x['group']} | {100 * x['share_of_positions']:.2f}% | {x['bits_baseline']:.3f} | {x['bits_run']:.3f} | {x['contribution_to_diff_bits_per_token']:+.4f} |")
    return "\n".join(out)


def paired(key):
    P = J("n3_paired.json") or {}
    if key not in P:
        return "pending"
    v = P[key]
    return (f"{v['all']['diff_bits']:+.4f} [{v['all']['ci95'][0]:+.4f}, {v['all']['ci95'][1]:+.4f}] all tokens; "
            f"{v['outside_overlap32']['diff_bits']:+.4f} [{v['outside_overlap32']['ci95'][0]:+.4f}, {v['outside_overlap32']['ci95'][1]:+.4f}] outside overlap")


if __name__ == "__main__":
    import n3_notes_text as T
    text = T.build(sys.modules[__name__])
    if T.STATUS.startswith("STOPPED"):                     # nothing is pending any more: what is missing was not run
        text = text.replace("pending", "not run")
    open(os.path.join(RES, "worker_n3_notes.md"), "w").write(text)
    print("written", len(text), "characters;", text.count("pending"), "pending marks")
