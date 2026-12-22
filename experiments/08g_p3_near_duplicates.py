"""Worker p3: near-duplicates. For every evaluation story, the fraction of its 16-token windows that occur verbatim
in the train stream, by position of first occurrence (so the fraction inside any index train[:N] can be derived).

  python experiments/08g_p3_near_duplicates.py [K=16]
Windows lie inside one story (no separator). Keys are the 64-bit n-gram hashes of implementations/ngram.py.
Out: results/p3_near_duplicates.json  (per story: number of windows, and how many of them first occur in train before
     each of 1e7, 3e7, 1e8, 2e8, 4e8, 408320100 (start of the gradient slice), end of stream)
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from ngram import keys_all  # noqa: E402

K = int(sys.argv[1]) if len(sys.argv) > 1 else 16
inf = tc.info(); sep = inf["sep_id"]
tr = np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
ev = tc.load_eval()
t0 = time.time()
ke = keys_all(ev, K)                                        # window starting at i covers ev[i : i+K]
cs = np.cumsum(np.r_[0, ev == sep])
ok = (cs[K:] - cs[:-K])[:len(ke)] == 0                      # no separator inside the window
story = cs[:len(ke)] - 1                                    # story index of the window's first token
uk = np.unique(ke[ok])
firstpos = np.full(len(uk), 2 ** 62, dtype=np.int64)        # 2**62 = never seen (no overflow when K is added)
C = 1 << 24
for s in range(0, len(tr) - K + 1, C):
    x = np.asarray(tr[s:min(len(tr), s + C + K - 1)])
    kt = keys_all(x, K)
    i = np.searchsorted(uk, kt); i[i == len(uk)] = 0
    hit = np.flatnonzero(uk[i] == kt)
    if len(hit):
        np.minimum.at(firstpos, i[hit], s + hit)            # start position of the window in the train stream
    print(s, len(hit), round(time.time() - t0), "s", flush=True)
fp = firstpos[np.searchsorted(uk, ke[ok])]
st = story[ok]
ns = int(cs[-1]) - 1
CUT = [10**7, 3 * 10**7, 10**8, 2 * 10**8, 4 * 10**8, 408320100, len(tr)]
R = {"K": K, "eval_stories": ns, "windows_per_story": np.bincount(st, minlength=ns).tolist(),
     "windows_first_seen_before": {str(c): np.bincount(st[fp + K <= c], minlength=ns).tolist() for c in CUT},
     "windows_seen_in_gradient_slice_408320100_onward": None, "seconds": time.time() - t0}
tot = np.array(R["windows_per_story"], dtype=np.float64)
for c in CUT:
    f = np.array(R["windows_first_seen_before"][str(c)]) / np.maximum(tot, 1)
    print(c, "stories with >=50% / >=90% / 100% of windows in train[:N]:", int((f >= 0.5).sum()), int((f >= 0.9).sum()), int(((f >= 1) & (tot > 0)).sum()),
          " share of all windows:", round(float(np.array(R["windows_first_seen_before"][str(c)]).sum() / tot.sum()), 4))
json.dump(R, open(os.path.join(ROOT, "results", "p3_near_duplicates.json"), "w"), indent=1)
