"""N6 (worker n6): every index result split into SEEN and UNSEEN test text, with the definition of
arXiv:2612.08392 as quoted by worker r3 (results/prior_art_round3.md): a target is "seen" if it ends a span of
N tokens (default 8) that occurs verbatim in the training tokens. Training tokens here = the whole WikiText-103
train split (index portion and gradient portion), 8k BPE. The coarser split used elsewhere in the notes (32-token
windows, worker a1's mask) is kept beside it.

  python experiments/n6n_seen_unseen.py [n=8]
Out: results/n6n_seen_unseen.json, results/n6n_seen_unseen.md
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from overlap_mask import TrainWindowIndex  # noqa: E402

N = int(sys.argv[1].split("=")[1]) if len(sys.argv) > 1 else 8
LN2 = math.log(2)
LP = os.path.join(ROOT, "data", "n6", "lp")
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy"))
idx = TrainWindowIndex(train, N, vocab=8192)
m = idx.window_matches(test)                              # m[s]: test[s:s+N] occurs in train
seen = np.zeros(len(test), dtype=bool)
seen[N - 1:] = m                                          # the target at p ends the window that starts at p - N + 1
del idx, train
bits = lambda x: float(-np.asarray(x, dtype=np.float64).mean() / LN2)
R = {"n": N, "definition": f"target ends a span of {N} tokens that occurs verbatim in the train split", "test_tokens": int(len(test)),
     "fraction_seen": float(seen.mean()), "count_tier": {}, "two_level": {}}
pos = np.arange(5, len(test))
s = seen[pos]
full = np.load(os.path.join(LP, "full_test.npz"))["lp"].astype(np.float64)[pos]
for label, fn in (("full index", None), ("selected 0.5%", "t_sel_f005"), ("selected 1%", "t_sel_f01"), ("selected 2%", "t_sel_f02"), ("selected 5%", "t_sel_f05"),
                  ("selected 10%", "t_sel_f10"), ("selected 20%", "t_sel_f20"), ("random shards 5%", "t_rand_f05_s0"), ("random articles 5%", "t_randart_f05_s0"),
                  ("random shards 20%", "t_rand_f20_s0"), ("random articles 20%", "t_randart_f20_s0")):
    lp = full if fn is None else np.load(os.path.join(LP, fn + ".npz"))["lp"].astype(np.float64)[pos]
    R["count_tier"][label] = {"bits_all": bits(lp), "bits_seen": bits(lp[s]), "bits_unseen": bits(lp[~s]),
                              "vs_full_all": bits(lp) - bits(full), "vs_full_seen": bits(lp[s]) - bits(full[s]), "vs_full_unseen": bits(lp[~s]) - bits(full[~s])}
R["count_tier_positions"] = {"all": int(len(pos)), "seen": int(s.sum()), "unseen": int((~s).sum())}
ref = None
for label, fn in (("whole index", "full"), ("paged 1%", "paged_f01"), ("paged 5%", "paged_f05"), ("paged 20%", "paged_f20"),
                  ("whole index + boosted selected 5%", "boost_f05"), ("fixed random shards 5%", "rand_f05"), ("fixed random shards 20%", "rand_f20")):
    p = os.path.join(LP, f"n6e_{fn}_test.npz")
    if not os.path.exists(p):
        continue
    z = np.load(p)
    lp, sp = z["lp"].astype(np.float64), seen[z["pos"]]
    if ref is None:
        ref = lp
    R["two_level"][label] = {"bits_all": bits(lp), "bits_seen": bits(lp[sp]), "bits_unseen": bits(lp[~sp]),
                             "vs_whole_index_all": bits(lp) - bits(ref), "vs_whole_index_seen": bits(lp[sp]) - bits(ref[sp]), "vs_whole_index_unseen": bits(lp[~sp]) - bits(ref[~sp])}
    R["two_level_positions"] = {"all": int(len(lp)), "seen": int(sp.sum()), "unseen": int((~sp).sum())}
json.dump(R, open(os.path.join(ROOT, "results", "n6n_seen_unseen.json"), "w"), indent=1)
L = [f"Seen = the target ends a span of {N} tokens that occurs verbatim in the WikiText-103 train split: {100 * R['fraction_seen']:.1f}% of test tokens.\n",
     "| count tier (Kneser-Ney 5) | bits all | seen | unseen | vs full: all | seen | unseen |", "|---|---|---|---|---|---|---|"]
for k, v in R["count_tier"].items():
    L.append(f"| {k} | {v['bits_all']:.4f} | {v['bits_seen']:.4f} | {v['bits_unseen']:.4f} | {v['vs_full_all']:+.4f} | {v['vs_full_seen']:+.4f} | {v['vs_full_unseen']:+.4f} |")
L += ["", "| two-level model | bits all | seen | unseen | vs whole index: all | seen | unseen |", "|---|---|---|---|---|---|---|"]
for k, v in R["two_level"].items():
    L.append(f"| {k} | {v['bits_all']:.4f} | {v['bits_seen']:.4f} | {v['bits_unseen']:.4f} | {v['vs_whole_index_all']:+.4f} | {v['vs_whole_index_seen']:+.4f} | {v['vs_whole_index_unseen']:+.4f} |")
open(os.path.join(ROOT, "results", "n6n_seen_unseen.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
