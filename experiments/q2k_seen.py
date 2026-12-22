"""EXP-q2k (worker q2): how much of each evaluation story has been "seen" in the index text, and how the per-story
bits/byte of trained runs depend on it (to explain which stories a vocabulary / index wins on).

For n in NS: the share of the story's reference-token positions whose n-gram (the token and the n-1 before it,
separator-delimited stream as everywhere) occurs anywhere in the index text (reference tokens [0, 2e8)).
  python experiments/q2k_seen.py build [ns=4,8,16]        -> results/expq2_seen.json  (one job; ~4 GB)
  python experiments/q2k_seen.py table N RUN_A RUN_B ...   -> per quartile of the n-gram seen-rate: bits/byte of each run
Runs need results/expq2_perstory_<RUN>.json (q2i_per_story.py).
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import q2_common as qc  # noqa: E402
from ngram import keys_all, keys_at  # noqa: E402

out = os.path.join(ROOT, "results", "expq2_seen.json")
if sys.argv[1] == "build":
    ns = [int(v) for v in (sys.argv[2].split("=", 1)[1] if len(sys.argv) > 2 else "4,8,16").split(",")]
    tr = qc.stream("w8k", "index")
    ev = qc.stream("w8k", "eval").astype(np.int64)
    sep = qc.meta("w8k")["sep_id"]
    story = np.cumsum(ev[:-1] == sep) - 1                       # story of every target position 1..len-1
    cont = ev[1:] != sep
    nst = int(story.max()) + 1
    R = {"ns": ns, "stories": nst, "seen_rate_by_story": {}, "overall": {}}
    for n in ns:
        t0 = time.time()
        K = keys_all(tr, n)
        K.sort()
        evx = np.concatenate([np.full(n - 1, sep, dtype=np.int64), ev])
        pos = np.arange(n, len(evx))                             # every token after the leading separator
        q = keys_at(evx, pos, n)
        i = np.searchsorted(K, q); i[i == len(K)] = 0
        seen = (K[i] == q) & cont
        del K
        rate = np.bincount(story[cont], weights=seen[cont].astype(np.float64), minlength=nst) / np.bincount(story[cont], minlength=nst)
        R["seen_rate_by_story"][str(n)] = rate.tolist()
        R["overall"][str(n)] = float(seen[cont].mean())
        print(n, "-gram seen rate over all story tokens", R["overall"][str(n)], round(time.time() - t0), "s", flush=True)
    json.dump(R, open(out, "w"))
else:
    n, runs = sys.argv[2], sys.argv[3:]
    S = json.load(open(out))
    rate = np.array(S["seen_rate_by_story"][n])
    D = {r: json.load(open(os.path.join(ROOT, "results", f"expq2_perstory_{r}.json"))) for r in runs}
    nb = np.array(D[runs[0]]["story_bytes"], dtype=np.float64)
    order = np.argsort(rate)
    k = len(rate) // 4
    T = {"n": int(n), "quartiles": []}
    print(f"quartile of the {n}-gram seen-rate | seen-rate range | bytes share | " + " | ".join(runs))
    for qi in range(4):
        ix = order[qi * k:(qi + 1) * k] if qi < 3 else order[qi * k:]
        row = {"seen_rate_range": [float(rate[ix].min()), float(rate[ix].max())], "bytes_share": float(nb[ix].sum() / nb.sum()),
               "bits_per_byte": {r: float(np.array(D[r]["story_bits"])[ix].sum() / nb[ix].sum()) for r in runs}}
        T["quartiles"].append(row)
        print(f"{qi + 1} | {row['seen_rate_range'][0]:.2f}-{row['seen_rate_range'][1]:.2f} | {100 * row['bytes_share']:.1f}% | "
              + " | ".join(f"{row['bits_per_byte'][r]:.3f}" for r in runs))
    json.dump(T, open(os.path.join(ROOT, "results", f"expq2_seen_table_{n}.json"), "w"), indent=1)
