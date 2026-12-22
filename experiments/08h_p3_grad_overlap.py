"""Worker p3: the remaining training-side flaw, measured for this task's split of the RAW stream: how many stories of
the gradient slice (train tokens 408,320,100 .. end) also occur verbatim inside the index train[:N], for each N.

  python experiments/08h_p3_grad_overlap.py
Out: results/p3_grad_overlap.json
"""
import hashlib, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402

sep = tc.info()["sep_id"]
tr = np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
G0 = 408_320_100
h = lambda a: hashlib.blake2b(np.ascontiguousarray(a).tobytes(), digest_size=12).digest()


def stories(lo, hi, W=50_000_000):
    """(hash, start position, tokens) of every story that lies wholly inside train[lo:hi]."""
    x = np.asarray(tr[lo:hi]); seps = np.flatnonzero(x == sep); prev = -1 if lo == 0 else None
    for e in seps:
        if prev is not None:
            yield h(x[prev + 1:e]), lo + prev + 1, int(e - prev - 1)
        prev = e


grad = {}
gtok = {}
for d, p, n in stories(G0, len(tr)):
    grad.setdefault(d, []).append(p); gtok[d] = n
n_g = sum(len(v) for v in grad.values()); t_g = sum(gtok[d] * len(v) for d, v in grad.items())
first = {}
for d, p, n in stories(0, G0):
    if d in grad and d not in first:
        first[d] = p
R = {"gradient_slice": [G0, int(len(tr))], "gradient_stories": n_g, "gradient_story_tokens": t_g,
     "distinct_gradient_stories": len(grad), "by_index_tokens": {}}
for N in (10**7, 3 * 10**7, 10**8, 2 * 10**8, 4 * 10**8):
    ins = [d for d, p in first.items() if p + gtok[d] <= N]
    R["by_index_tokens"][str(N)] = {"gradient_stories_also_in_index": int(sum(len(grad[d]) for d in ins)),
                                    "share_of_gradient_stories": sum(len(grad[d]) for d in ins) / n_g,
                                    "share_of_gradient_tokens": sum(gtok[d] * len(grad[d]) for d in ins) / t_g}
print(json.dumps(R, indent=1))
json.dump(R, open(os.path.join(ROOT, "results", "p3_grad_overlap.json"), "w"), indent=1)
