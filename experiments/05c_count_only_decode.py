"""EXP-05c: the count tier alone as a generator: greedy = most frequent successor of the longest matching context
(order-4 index, first 80% of the corpus, the same index EXP-04g uses). Gives the speed and top-1 accuracy of
"no neural network at all", the baseline any core must beat to justify its cost.
Out: results/exp05c_count_only_decode.json.  Timing: 1 thread, machine label passed as argv[1].
"""
import json, os, sys, time
import numpy as np
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
from escape_lm import build_index  # noqa: E402

machine = sys.argv[1] if len(sys.argv) > 1 else "unlabelled"
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
V = 8192
IDX = build_index(train[:int(len(train) * 0.8)], V)


@njit(cache=True)
def gen(prompt, n_new, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    toks = np.zeros(len(prompt) + n_new, dtype=np.int64)
    toks[:len(prompt)] = prompt
    stamp = np.full(8192, -1, dtype=np.int64)
    cand = np.zeros(1, dtype=np.int64); feat = np.zeros(1, dtype=np.float32); lev = np.zeros(1, dtype=np.int64)
    for t in range(len(prompt) - 1, len(prompt) + n_new - 1):
        ti._cands(toks, t, 1, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand, feat, lev)
        toks[t + 1] = cand[0]
    return toks


@njit(cache=True)
def top1(seq, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    stamp = np.full(8192, -1, dtype=np.int64)
    cand = np.zeros(1, dtype=np.int64); feat = np.zeros(1, dtype=np.float32); lev = np.zeros(1, dtype=np.int64)
    ok = 0
    for t in range(3, len(seq) - 1):
        ti._cands(seq, t, 1, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand, feat, lev)
        ok += 1 if cand[0] == seq[t + 1] else 0
    return ok, len(seq) - 4


PROMPT, NEW, NSEQ = 16, 112, 200
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)
gen(test[:PROMPT], 4, *IDX)
best = 1e9
for rep in range(5):
    t0 = time.perf_counter()
    for s in starts:
        gen(test[s:s + PROMPT], NEW, *IDX)
    best = min(best, time.perf_counter() - t0)
ok, n = top1(test, *IDX)
R = {"machine": machine, "threads": 1, "index_tokens": int(len(train) * 0.8), "index_bytes": int(sum(a.nbytes for a in IDX)),
     "new_tokens_per_s": NSEQ * NEW / best, "top1_acc_test": ok / n, "positions": int(n),
     "note": "greedy free-running generation from counts loops quickly; speed is for the lookup path, top-1 is teacher-forced"}
print(R)
json.dump(R, open(os.path.join(ROOT, "results", "exp05c_count_only_decode.json"), "w"), indent=1)
