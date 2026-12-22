"""EXP-q2b3 (worker q2): count-only Kneser-Ney bits per evaluation STORY (so that the count baseline can be split into
stories that are verbatim copies of index-text stories and the others, like the trained runs).

  python experiments/q2b3_kn_split.py NAME ORDER      Out: results/expq2_perstory_kn<ORDER>_<NAME>.json
Scoring exactly as q2b / 06c (context = preceding ORDER-1 tokens, separator-padded). Uses the saved table
data/idx/q2_<NAME>_kn<ORDER> if it exists, else builds the table (9-12 GB peak at 1e8-2e8 tokens: one job at a time).
"""
import json, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import bigvocab as bv  # noqa: E402
import q2_common as qc  # noqa: E402
from ngram import KneserNey  # noqa: E402

NAME, order = sys.argv[1], int(sys.argv[2])
M = qc.meta(NAME)
V, sep = M["vocab"], M["sep_id"]
t0 = time.time()
if os.path.exists(os.path.join(qc.kn_dir(NAME, order), "meta.json")):
    kn = bv.load_kn(qc.kn_dir(NAME, order))
else:
    kn = KneserNey(qc.stream(NAME, "index"), order, V)
ev = qc.stream(NAME, "eval").astype(np.int64)
toklen = qc.toklen(NAME).astype(np.int64)
evx = np.concatenate([np.full(order - 1, sep, dtype=np.int64), ev])
pos = np.arange(order, len(evx))
lp = np.concatenate([kn.logprob(evx, pos[i:i + 100000])[0] for i in range(0, len(pos), 100000)])
bits = -lp / np.log(2)
tg = ev[1:]
story = np.cumsum(ev[:-1] == sep) - 1
ns = int(story.max()) + 1
cont = tg != sep
R = {"run": f"kn{order}_{NAME}", "stories": ns, "story_bits": np.bincount(story[cont], weights=bits[cont], minlength=ns).tolist(),
     "story_bytes": np.bincount(story[cont], weights=toklen[tg[cont]], minlength=ns).astype(np.int64).tolist(),
     "end_marker_bits": bits[~cont].tolist(), "seconds": time.time() - t0, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
R["bits_per_byte_content"] = float(sum(R["story_bits"]) / sum(R["story_bytes"]))
print(R["run"], R["bits_per_byte_content"], round(R["seconds"]), "s", R["peak_rss_gb"], "GB", flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"expq2_perstory_kn{order}_{NAME}.json"), "w"))
