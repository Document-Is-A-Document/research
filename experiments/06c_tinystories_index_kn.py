"""EXP-06c: successor index (cached) and count-only Kneser-Ney baselines on TinyStories (worker w7).

  python experiments/06c_tinystories_index_kn.py index N_INDEX          build + cache the order-4 successor index
  python experiments/06c_tinystories_index_kn.py kn N_INDEX ORDER       Kneser-Ney of that order on train[:N_INDEX]
Each call reports its own peak resident memory (ru_maxrss), so a small slice can be measured before a big one.
Out: results/exp06_index_<N>.json, results/exp06_kn<ORDER>_<N>.json
KN scoring: every evaluation token after the leading separator (story tokens and the separator that ends each
story), context = the preceding ORDER-1 tokens of the stream (the stream is padded on the left with separators).
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402



def peak_rss_gb():
    """peak resident memory of this process; the Unix-only `resource` module does not exist on Windows (worker r2)."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6          # Linux reports kilobytes
    except ImportError:
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e9                    # Windows: peak working set, bytes


mode, N = sys.argv[1], int(float(sys.argv[2]))
inf = tc.info()
V, sep = inf["vocab"], inf["sep_id"]
t0 = time.time()
if mode == "index":
    IDX = tc.cached_index(N, V)
    R = {"index_tokens": N, "index_bytes": int(sum(a.nbytes for a in IDX)), "bytes_per_index_token": sum(a.nbytes for a in IDX) / N,
         "successor_entries_by_context_length_1_2_3": [int(len(IDX[1])), int(len(IDX[4])), int(len(IDX[7]))],
         "seconds": time.time() - t0, "peak_rss_gb": peak_rss_gb()}
    out = f"exp06_index_{N}.json"
else:
    from ngram import KneserNey
    order = int(sys.argv[3])
    tr, _ = tc.load_train(N)
    kn = KneserNey(tr, order, V)
    build_s = time.time() - t0
    ev = tc.load_eval().astype(np.int64)
    evx = np.concatenate([np.full(order - 1, sep, dtype=np.int64), ev])
    pos = np.arange(order, len(evx))                       # every token after the leading separator
    lp = np.concatenate([kn.logprob(evx, pos[i:i + 100000])[0] for i in range(0, len(pos), 100000)])
    R = {"order": order, "train_tokens": N, "table_bytes": int(kn.nbytes()), "n_grams": kn.n_grams(), "build_seconds": build_s,
         "eval": tc.split_bits(lp, evx[pos], sep, inf["eval"]["utf8_bytes_story_text"], evx[pos - 1]),
         "peak_rss_gb": peak_rss_gb(), "seconds": time.time() - t0}
    out = f"exp06_kn{order}_{N}.json"
print(R, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", out), "w"), indent=1)
