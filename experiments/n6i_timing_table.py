"""Markdown table of results/n6i_decode_timing_<OUT>.json and results/n6l_lookup_timing*.json (worker n6).
  python experiments/n6i_timing_table.py [OUT=main]
Out: results/n6i_decode_timing_<OUT>.md
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else "main"
r = json.load(open(os.path.join(ROOT, "results", f"n6i_decode_timing_{OUT}.json")))
P = {p["pass"]: p["configs"] for p in r["passes"]}
names = list(r["models"].keys())
rows = [("whole index, unpaged engine (tiny_infer.generate_escape)", "full(unpaged engine)", "full")] + [(None, n, n) for n in names]
L = ["Single thread, greedy, 112 new tokens after a 16-token prompt, 200 prompts, best of 3; first pass / repeat pass. Cloud CPU child container, not target hardware. "
     "Ratios are to the whole-index model in the unpaged engine in the same pass.\n",
     "| model | index tables in RAM | test bits/token | exact greedy: µs/token | tokens/s | time ratio | head-only: µs/token | tokens/s | time ratio | tail evaluations per token (exact) | head-only continuations identical to exact | tables consulted | table rows read per token |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
ref = {p: (P[p]["full(unpaged engine)|exact"]["microseconds_per_token"], P[p]["full(unpaged engine)|head_only"]["microseconds_per_token"]) for p in P}
for label, key, n in rows:
    m = r["models"][n]
    if label is None:
        label = {"full": "whole index, paged engine with 1 table", "paged": f"paged {100 * m['f']:g}%", "random": f"fixed random shards {100 * m['f']:g}%, one merged table"}[m["mode"]]
    ex = [P[p][f"{key}|exact"] for p in ("first", "repeat")]
    ho = [P[p][f"{key}|head_only"] for p in ("first", "repeat")]
    byt = m.get("merged_table_bytes", m["mean_loaded_table_bytes"])
    ident = r["checks"].get(f"{n}: head-only sequences identical to exact")
    groups = 1 if (m["mode"] != "paged") else m["mean_groups_loaded"]
    L.append(f"| {label} | {byt / 1e6:.0f} MB | {m['test_bits_per_token']:.3f} | {ex[0]['microseconds_per_token']:.0f} / {ex[1]['microseconds_per_token']:.0f} | {ex[0]['new_tokens_per_s']:.0f} / {ex[1]['new_tokens_per_s']:.0f} | "
             f"{ex[0]['microseconds_per_token'] / ref['first'][0]:.2f} / {ex[1]['microseconds_per_token'] / ref['repeat'][0]:.2f} | {ho[0]['microseconds_per_token']:.0f} / {ho[1]['microseconds_per_token']:.0f} | "
             f"{ho[0]['new_tokens_per_s']:.0f} / {ho[1]['new_tokens_per_s']:.0f} | {ho[0]['microseconds_per_token'] / ref['first'][1]:.2f} / {ho[1]['microseconds_per_token'] / ref['repeat'][1]:.2f} | "
             f"{ex[0]['tail_evaluations_per_new_token']:.3f} | {100 * ident:.1f}% | {groups:.1f} | {ex[0].get('table_rows_read_per_new_token', 0):.0f} |")
dk = [k for k in P["first"] if "full softmax" in k]
for k in dk:
    L.append(f"| full softmax, same core, no index | 0 | | {P['first'][k]['microseconds_per_token']:.0f} / {P['repeat'][k]['microseconds_per_token']:.0f} | {P['first'][k]['new_tokens_per_s']:.0f} / {P['repeat'][k]['new_tokens_per_s']:.0f} | "
             f"{P['first'][k]['microseconds_per_token'] / ref['first'][0]:.2f} / {P['repeat'][k]['microseconds_per_token'] / ref['repeat'][0]:.2f} | | | | | | | |")
L.append("\nChecks: " + "; ".join(f"{k}: {v}" for k, v in r["checks"].items() if "head-only" not in k) + ".\n")
L.append("The candidate-list lookup alone (µs per list, 8,192 teacher-forced test positions, one thread, best of 3, first / repeat):\n")
L.append("| lookup | µs per list | table rows read per list |")
L.append("|---|---|---|")
for k, v in r["lookup_only"].items():
    lab = k if k not in r["models"] else {"full": "whole index through the paged code (1 table)", "paged": f"paged {100 * r['models'][k]['f']:g}%", "random": f"fixed random {100 * r['models'][k]['f']:g}%, one merged table through the paged code"}[r["models"][k]["mode"]]
    L.append(f"| {lab} | {v['first']['microseconds_per_list']:.1f} / {v['repeat']['microseconds_per_list']:.1f} | {v['first'].get('table_rows_read_per_list', 0):.0f} |")
for fn in ("n6l_lookup_timing.json", "n6l_lookup_timing_K4096.json"):
    p = os.path.join(ROOT, "results", fn)
    if not os.path.exists(p):
        continue
    q = json.load(open(p))
    L.append(f"\nLookup cost by shard size ({fn}; same protocol, its own session):\n")
    L.append("| configuration | shard tables consulted | table bytes loaded | µs per list (first / repeat) | table rows read per list | true token in 64 on these 8,192 positions |")
    L.append("|---|---|---|---|---|---|")
    cfgs = []
    for row in q["rows"]:
        if row["config"] not in cfgs:
            cfgs.append(row["config"])
    for c in cfgs:
        a = [x for x in q["rows"] if x["config"] == c]
        L.append(f"| {c} | {a[0]['groups']:.1f} | {a[0]['table_bytes_loaded'] / 1e6:.0f} MB | {a[0]['microseconds_per_list']:.1f} / {a[1]['microseconds_per_list']:.1f} | {a[0].get('table_rows_read_per_list', 0):.0f} | {100 * a[0]['true_token_in_64_on_these_positions']:.1f}% |")
open(os.path.join(ROOT, "results", f"n6i_decode_timing_{OUT}.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
