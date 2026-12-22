"""p6: successor index (cached, memory-mapped) and count-only Kneser-Ney baselines on TinyStories in the published
models' tokens (gpt2c stream of 06h). 06c_tinystories_index_kn.py ported to that stream.

  python experiments/p6_index.py index N_INDEX          build + cache the order-4 successor index over train[:N_INDEX]
  python experiments/p6_index.py kn N_INDEX ORDER       Kneser-Ney of that order on train[:N_INDEX]
Out: results/p6_index_<N>.json, results/p6_kn<ORDER>_<N>.json
KN scoring as 06c: every evaluation token after the leading separator, context = the preceding ORDER-1 tokens of the
stream. An UNK target is charged -log2 P(UNK) + log2(#GPT-2 tokens unseen in train), as for the neural models.
"""
import json, math, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_gpt2c as tg  # noqa: E402
import tinystories_common as tc  # noqa: E402

mode, N = sys.argv[1], int(float(sys.argv[2]))
inf = tg.info()
V, sep = inf["compact_vocab"], 0
t0 = time.time()
if mode == "index":
    IDX = tg.cached_index(N, V)
    R = {"index_tokens": N, "vocab": V, "index_bytes": int(sum(a.nbytes for a in IDX)), "bytes_per_index_token": sum(a.nbytes for a in IDX) / N,
         "successor_entries_by_context_length_1_2_3": [int(len(IDX[1])), int(len(IDX[4])), int(len(IDX[7]))],
         "seconds": time.time() - t0, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    out = f"p6_index_{N}.json"
else:
    from ngram import KneserNey
    order = int(sys.argv[3])
    tr = np.ascontiguousarray(tg.train_stream()[:N])
    kn = KneserNey(tr, order, V)
    build_s = time.time() - t0
    ev = tg.load_eval().astype(np.int64)
    evx = np.concatenate([np.full(order - 1, sep, dtype=np.int64), ev])
    pos = np.arange(order, len(evx))                       # every token after the leading separator
    lp = np.concatenate([kn.logprob(evx, pos[i:i + 100000])[0] for i in range(0, len(pos), 100000)])
    lp = lp - (evx[pos] == 1) * tg.unk_extra_bits(V) * math.log(2)
    R = {"order": order, "train_tokens": N, "vocab": V, "table_bytes": int(kn.nbytes()), "n_grams": kn.n_grams(), "build_seconds": build_s,
         "eval": tc.split_bits(lp, evx[pos], sep, inf["eval"]["utf8_bytes_story_text"], evx[pos - 1]),
         "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "seconds": time.time() - t0}
    out = f"p6_kn{order}_{N}.json"
print(R, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", out), "w"), indent=1)
