"""Worker w1, run C: count-only baselines on exactly the index data of the 60M two-level run
(first 50% of WikiText-103 train, bpe8k). Kneser-Ney order 4 and order 5, test bits/token on positions 5..end.
One order at a time (memory). Same format as results/exp04g_count_baseline.json.

  python experiments/w1_count_baseline_50pct.py [frac=0.5]
Out: results/w1_count_baseline_50pct.json

If data/ckpt/w1_d128L2_dense_60M.pt exists (run A, full softmax, trained on the whole corpus), each count tier is
also interpolated with that model's test log-probs, same protocol as 04e_core_memory.py (weight chosen on the first
half of the scored test positions, reported on the second half). 04e only does this with a 5-gram on the WHOLE
corpus; this is the like-for-like mixture for the two-level head, which sees only this index.
"""
import gc, json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from ngram import KneserNey  # noqa: E402

frac = float(sys.argv[1].split("=")[1]) if len(sys.argv) > 1 else 0.5
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy"))
n = int(len(train) * frac)                      # same expression as 04g_escape_softmax.py (n_index)
pos = np.arange(5, len(test))
tag = f"first{int(round(frac * 100))}pct"
R = {"train_tokens": n, "test_positions_scored": int(len(pos)),
     "note": f"count tier built on exactly the index portion used by the w1 60M two-level run (first {frac:.0%} of "
             "WikiText-103 train, bpe8k); test positions 5..end", "build_and_score_seconds": {}}
out = os.path.join(ROOT, "results", f"w1_count_baseline_{int(round(frac * 100))}pct.json")
lm = None
ck = os.path.join(ROOT, "data", "ckpt", "w1_d128L2_dense_60M.pt")
if os.path.exists(ck):
    import torch
    from tiny_lm import LM
    T = 128
    model = LM(8192, 128, 2, T)
    model.load_state_dict(torch.load(ck, map_location="cpu")); model.eval()
    arr = torch.from_numpy(test.astype(np.int64)); half = T // 2
    starts = list(range(0, len(arr) - T - 1, half)); lps = []
    with torch.no_grad():                           # identical windowing to evaluate() in 04e_core_memory.py
        for b in range(0, len(starts), 256):
            st = starts[b:b + 256]
            x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
            lp = torch.log_softmax(model(x).double(), -1).gather(2, y[..., None])[..., 0]
            lps += [lp[i] if s == 0 else lp[i, half:] for i, s in enumerate(st)]
    lp_test = torch.cat(lps).numpy()                # lp_test[i] = log P(test[i+1])
    lm = lp_test[4:]                                # aligned with positions 5 .. len(lp_test)
    R["dense_60M_model"] = {"test_bits_per_token_all_scored": float(-lp_test.mean() / math.log(2)), "tokens_scored": int(len(lp_test)),
                            "bits_positions_5_on": float(-lm.mean() / math.log(2))}
    print(R["dense_60M_model"], flush=True)
for order in (4, 5):
    t0 = time.time()
    kn = KneserNey(train[:n], order, 8192)
    lk = kn.logprob(test, pos)
    lk = lk[0] if isinstance(lk, tuple) else lk
    R[f"kn{order}_{tag}_test_bits_per_token"] = float(-np.asarray(lk).mean() / math.log(2))
    if lm is not None:
        lkm = np.asarray(lk)[:len(lm)]; hlf = len(lm) // 2
        mixf = lambda w, sl: np.logaddexp(np.log(max(w, 1e-12)) + lkm[sl], np.log(max(1 - w, 1e-12)) + lm[sl])
        best = min(np.linspace(0, 1, 21), key=lambda w: -mixf(w, slice(0, hlf)).mean())
        R[f"interp_dense60M_with_kn{order}_{tag}"] = {
            "kn_weight": float(best), "positions": int(len(lm)),
            "second_half_bits_model": float(-lm[hlf:].mean() / math.log(2)),
            "second_half_bits_kn": float(-lkm[hlf:].mean() / math.log(2)),
            "second_half_bits_mix": float(-mixf(best, slice(hlf, None)).mean() / math.log(2)),
            "all_positions_bits_mix_weight_from_first_half": float(-mixf(best, slice(0, None)).mean() / math.log(2))}
        print(R[f"interp_dense60M_with_kn{order}_{tag}"], flush=True)
    R["build_and_score_seconds"][f"kn{order}"] = time.time() - t0
    print(order, R[f"kn{order}_{tag}_test_bits_per_token"], round(time.time() - t0), "s", flush=True)
    json.dump(R, open(out, "w"), indent=1)
    del kn, lk
    gc.collect()
