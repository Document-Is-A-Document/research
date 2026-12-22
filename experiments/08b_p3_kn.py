"""Worker p3: count-only Kneser-Ney baseline on train[:N] with the lean builder (same scoring as 06c).

  python experiments/08b_p3_kn.py N ORDER [threads=4 start=0]     (start=S: counts from train[S : S+N])
Out: results/p3_kn<ORDER>_<N>.json   (same fields as results/exp06_kn<ORDER>_<N>.json)
"""
import json, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from lean_index import KneserNeyLean  # noqa: E402

N, order = int(float(sys.argv[1])), int(sys.argv[2])
OPT = dict(kv.split("=", 1) for kv in sys.argv[3:])
threads, START = int(OPT.get("threads", 4)), int(float(OPT.get("start", 0)))
inf = tc.info()
V, sep = inf["vocab"], inf["sep_id"]
t0 = time.time()
tr = tc.load_slice(START, N)
kn = KneserNeyLean(tr, order, V, threads=threads)
build_s = time.time() - t0
ev = tc.load_eval().astype(np.int64)
evx = np.concatenate([np.full(order - 1, sep, dtype=np.int64), ev])
pos = np.arange(order, len(evx))                       # every token after the leading separator
res = [kn.logprob(evx, pos[i:i + 100000]) for i in range(0, len(pos), 100000)]
lp = np.concatenate([r[0] for r in res]); hit = np.concatenate([r[1] for r in res])
R = {"order": order, "train_tokens": N, "train_start": START, "builder": "lean_index.KneserNeyLean", "table_bytes": int(kn.nbytes()), "n_grams": kn.n_grams(),
     "discounts": {str(k): v for k, v in kn.D.items()}, "build_seconds": build_s,
     "eval": tc.split_bits(lp, evx[pos], sep, inf["eval"]["utf8_bytes_story_text"], evx[pos - 1]),
     "frac_eval_tokens_by_highest_matched_order": {str(k): float((hit == k).mean()) for k in range(order + 1)},
     "eval_per_story": tc.per_story(evx[pos], evx[pos - 1], sep, {"bits": -lp / np.log(2), "matched_top_order": hit == order}),
     "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "seconds": time.time() - t0,
     "machine": "cloud CPU child container, not target hardware"}
print(R, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"p3_kn{order}_{N}" + (f"_start{START}" if START else "") + ".json"), "w"), indent=1)
