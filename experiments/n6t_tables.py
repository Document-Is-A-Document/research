"""N6 on TinyStories, tables (worker n6): count tier (Kneser-Ney 5 on the first 200M tokens of the clean train stream)
read through a paged working set, on the fixed evaluation stories; all evaluation tokens and the strict subset of
stories that are not flagged as near-duplicates of a train story (data/tinystories/valid_clean_neardup_flags.json).
Rows are compared on identical positions (runs made on a prefix of the evaluation stream are compared with the full
index on that prefix).
  python experiments/n6t_tables.py
Out: results/n6t_tables.json, results/n6t_tables.md
"""
import glob, json, math, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LN2 = math.log(2)
LP = os.path.join(ROOT, "data", "n6", "lp")
q = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_eval.npy"))
flags = np.asarray(json.load(open(os.path.join(ROOT, "data", "tinystories", "valid_clean_neardup_flags.json"))))
story = np.cumsum(q == 0) - 1                             # story index of every token (the separator before a story opens it)
n_st = int(story.max())                                   # the stream ends with a separator
strict_tok = np.zeros(len(q), dtype=bool)
ok = (story >= 0) & (story < n_st)
strict_tok[ok] = flags[story[ok]] == 0
full = np.load(os.path.join(LP, "ts_full_eval.npz"))["lp"].astype(np.float64)
bits = lambda x: float(-x.mean() / LN2)
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results", "n6c_ts_*.json"))):
    r = json.load(open(f))
    if "name" not in r:
        continue
    lp = np.load(os.path.join(LP, r["name"] + ".npz"))["lp"].astype(np.float64)
    n = len(lp)
    pos = np.arange(5, n)
    st = strict_tok[pos]
    a = r["args"]
    same = {}                                              # other runs of the same budget on the same positions
    for other in ("prefix", "sel"):
        tag = {0.002: "f002", 0.01: "f01", 0.05: "f05", 0.2: "f20"}.get(float(a["f"]))
        po = os.path.join(LP, f"ts_{other}_{tag}.npz")
        if tag and os.path.exists(po):
            lo = np.load(po)["lp"].astype(np.float64)
            if len(lo) >= n:
                same[other] = bits(lo[pos])
    rows.append({"unpaged_prefix_same_budget_same_positions": same.get("prefix"), "main_policy_same_budget_same_positions": same.get("sel"),"name": r["name"], "sel": a["sel"], "f": float(a["f"]), "K": a["K"], "block": int(a["block"]), "W": int(a["W"]), "reset": int(a["reset"]),
                 "hold": int(a.get("hold", 0)), "keep": float(a["keep"]), "seed": int(a["seed"]), "eval_tokens": int(len(pos)),
                 "bits_all": bits(lp[pos]), "full_bits_same_positions": bits(full[pos]), "delta_vs_full": bits(lp[pos]) - bits(full[pos]),
                 "bits_strict": bits(lp[pos][st]), "full_bits_strict": bits(full[pos][st]), "delta_vs_full_strict": bits(lp[pos][st]) - bits(full[pos][st]),
                 "strict_tokens": int(st.sum()), "loaded_fraction_tokens": r["mean_loaded_fraction"], "mean_shards_loaded": r["mean_shards_loaded"],
                 "index_tokens_loaded_per_text_token": r["mean_tokens_loaded_new_per_block_after_first"] / int(a["block"])})
pos = np.arange(5, len(q))
OUT = {"evaluation_tokens": int(len(pos)), "stories": n_st, "stories_flagged_near_duplicate": int(flags[:n_st].sum()),
       "full_index_bits_all": bits(full[pos]), "full_index_bits_strict": bits(full[pos][strict_tok[pos]]), "rows": rows}
json.dump(OUT, open(os.path.join(ROOT, "results", "n6t_tables.json"), "w"), indent=1)
L = [f"TinyStories (clean), index = first 200M train tokens, evaluation stream {OUT['evaluation_tokens']} tokens, {n_st} stories ({OUT['stories_flagged_near_duplicate']} flagged as near-duplicates and excluded from 'strict').",
     f"Full index: {OUT['full_index_bits_all']:.4f} bits/token on all, {OUT['full_index_bits_strict']:.4f} on the strict subset.\n",
     "| run | selection | f | loaded | eval tokens | bits all | full on same | diff | bits strict | full strict | diff | unpaged prefix of the same size, same positions | main policy, same positions | index tokens loaded per text token |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda r: (r["sel"] not in ("lsa", "sticky"), r["f"], r["name"])):
    name = {"random": "random shards", "prefix": "prefix of the index (unpaged)"}.get(r["sel"], f"topic, every {r['block']}, W={r['W']}, keep={r['keep']:g}" + (", hold" if r["hold"] else "") + ("" if r["reset"] else ", no reset"))
    L.append(f"| {r['name']} | {name} | {100 * r['f']:g}% | {100 * r['loaded_fraction_tokens']:.2f}% | {r['eval_tokens']} | {r['bits_all']:.4f} | {r['full_bits_same_positions']:.4f} | {r['delta_vs_full']:+.4f} | "
             f"{r['bits_strict']:.4f} | {r['full_bits_strict']:.4f} | {r['delta_vs_full_strict']:+.4f} | "
             f"{(r['unpaged_prefix_same_budget_same_positions'] or float('nan')):.4f} | {(r['main_policy_same_budget_same_positions'] or float('nan')):.4f} | {r['index_tokens_loaded_per_text_token']:.0f} |")
open(os.path.join(ROOT, "results", "n6t_tables.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
