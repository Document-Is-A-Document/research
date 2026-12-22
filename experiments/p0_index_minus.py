"""P0 step 5, direct measurement: the clean index WITHOUT the copies of the old evaluation stories.

The old evaluation set (first 1,891 stories of the raw validation file) contains 602 stories that occur verbatim in
the train file; de-duplication keeps one copy of each, and for 552 of them that copy lies in the indexed first 2e8
tokens of the clean stream. This script removes exactly those 552 token spans (story + its separator) from
train[:n_index] and builds the same successor index from what is left. Scoring the SAME model weights and the SAME
stories with the two indexes (experiments/p0_score_stream.py ... index=minus) isolates what the verbatim copies in
the index are worth; nothing else changes.

  python experiments/p0_index_minus.py [n_index=2e8]        (peak memory ~9 GB: run it alone)
Out: data/tok/ts_bpe8k_train_minus_oldeval_<n_index>.npy, data/idx/ts_bpe8k_succ4_<n_index>_minus_oldeval.npz,
     results/exp06clean_index_minus_<n_index>.json
"""
import json, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import p0_common as pc  # noqa: E402
from escape_lm import build_index  # noqa: E402

n_index = int(float(sys.argv[1])) if len(sys.argv) > 1 else 200_000_000
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
E = pc.evalsets()
assert E["n_index"] == n_index
t0 = time.time()
tr, _ = tc.load_train(n_index)
ends = np.flatnonzero(tr == SEP)                           # separator that ends story j (stories wholly inside the slice)
keep = np.ones(n_index, dtype=bool)
removed_stories = removed_tokens = 0
old = pc.streams()["old"]
osep = np.flatnonzero(old == SEP)
for i, e in enumerate(E["old"]):
    if e["group"] != "index":
        continue
    j = e["clean_train_story"]
    lo = 0 if j == 0 else int(ends[j - 1]) + 1
    hi = int(ends[j]) + 1                                   # exclusive, includes the closing separator
    # the span must be token-identical to the evaluation story (same tokenizer, same stripped text)
    assert np.array_equal(tr[lo:hi - 1], old[osep[i] + 1:osep[i + 1]]), f"old story {i} is not token-identical to its train copy"
    keep[lo:hi] = False
    removed_stories += 1; removed_tokens += hi - lo
tm = np.ascontiguousarray(tr[keep])
del tr, keep
np.save(os.path.join(ROOT, "data", "tok", f"ts_bpe8k_train_minus_oldeval_{n_index}.npy"), tm)
IDX = build_index(tm, V)
p = os.path.join(ROOT, "data", "idx", f"ts_bpe8k_succ4_{n_index}_minus_oldeval.npz")
np.savez(p, **{f"a{i}": a for i, a in enumerate(IDX)})
R = {"n_index": n_index, "removed_stories": removed_stories, "removed_tokens": int(removed_tokens), "tokens_left": int(len(tm)),
     "every_removed_span_token_identical_to_its_evaluation_story": True,
     "index_bytes": int(sum(a.nbytes for a in IDX)),
     "successor_entries_by_context_length_1_2_3": [int(len(IDX[1])), int(len(IDX[4])), int(len(IDX[7]))],
     "seconds": time.time() - t0, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
print(R, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"exp06clean_index_minus_{n_index}.json"), "w"), indent=1)
