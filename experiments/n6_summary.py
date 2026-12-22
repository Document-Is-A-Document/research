"""Print a table of the n6c working-set runs whose names start with the given prefixes (worker n6).
  python experiments/n6_summary.py v_ t_
"""
import glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results", "n6c_*.json"))):
    r = json.load(open(f))
    if "name" not in r:
        continue
    if not any(r["name"].startswith(p) for p in sys.argv[1:] or [""]):
        continue
    rows.append(r)
rows.sort(key=lambda r: (r["args"]["split"], float(r["args"]["f"]), r["name"]))
for r in rows:
    print(f"{r['name']:34s} bits {r['bits_per_token']:.4f}  loaded {100 * r['mean_loaded_fraction']:.2f}%  shards {r['mean_shards_loaded']:.1f} "
          f" new tok/block {r['mean_tokens_loaded_new_per_block_after_first']:.0f} ({100 * r['mean_tokens_loaded_new_per_block_after_first'] / max(r['mean_loaded_tokens'], 1):.2f}% of set)"
          f"  new shards/block {r['mean_shards_loaded_new_per_block_after_first']:.2f}  {r['seconds']:.0f}s")
