"""Task q6, step 0: the counts behind the cached main index (train[:2e8]), needed to merge new text into it.

  python experiments/q6_main_index.py [N=2e8]
Rebuilds the index with implementations/memwrite.build_index_counts (same computation as escape_lm.build_index),
checks every array against the cached index of tinystories_common.cached_index, and stores only the counts.
Out: data/idx/ts_bpe8k_succ4_counts_<N>.npz, results/q6_main_index.json.  Peak memory ~8.6 GB: run alone.
"""
import json, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import memwrite as mw  # noqa: E402

N = int(float(sys.argv[1])) if len(sys.argv) > 1 else 200_000_000
V = tc.info()["vocab"]
t0 = time.time()
tr, _ = tc.load_train(N)
IDX, CNT = mw.build_index_counts(tr, V)
build_s = time.time() - t0
ref = tc.cached_index(N, V)
same = all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(ref, IDX))
assert same and len(ref) == len(IDX), "rebuilt index differs from the cached one"
np.savez(os.path.join(ROOT, "data", "idx", f"ts_bpe8k_succ4_counts_{N}.npz"), **CNT)
R = {"index_tokens": N, "identical_to_cached_index": bool(same), "build_seconds": build_s,
     "count_bytes": int(sum(a.nbytes for a in CNT.values())), "index_bytes": int(sum(a.nbytes for a in IDX)),
     "entries_by_context_length_1_2_3": [int(len(IDX[0])), int(len(IDX[3])), int(len(IDX[6]))],
     "singleton_share_of_entries_by_context_length_1_2_3": [float((CNT[f"cn{n}"] == 1).mean()) for n in (2, 3, 4)],
     "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "seconds": time.time() - t0}
print(R, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"q6_main_index{'' if N == 200_000_000 else '_' + str(N)}.json"), "w"), indent=1)
