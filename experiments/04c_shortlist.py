"""EXP-04c (nodes E3, H4): can the successors of matching corpus n-grams replace the full softmax?

For each test position of WikiText-103 (SmolLM2 tokenizer) build a shortlist of m candidate next tokens
from an n-gram index of the training set (successors of the longest matching context first, then
shorter contexts, then frequent unigrams). Compare with a pretrained model's full-vocabulary output:
  recall_argmax(m) : fraction of positions whose full-softmax argmax is inside the shortlist
                     (= fraction of greedy decisions left unchanged by restricting the softmax)
  recall_true(m)   : fraction whose actual next token is inside
  mass(m)          : model probability mass inside the shortlist
  gating (H4)      : how often the n-gram tier's first candidate equals the model argmax, by confidence.
Everything here is a count/probability statistic: hardware-independent. No timing is reported.

  python experiments/04c_shortlist.py [model_dir] [n_positions] [order] [train_tokens or 0=all]
Out: results/exp04c_shortlist_<model>_<train_tokens>.json
"""
import json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from ngram import KneserNey  # noqa: E402

model_dir = sys.argv[1] if len(sys.argv) > 1 else "models/SmolLM2-135M-Instruct"
P = int(sys.argv[2]) if len(sys.argv) > 2 else 50000
ORDER = int(sys.argv[3]) if len(sys.argv) > 3 else 5
NTRAIN = int(sys.argv[4]) if len(sys.argv) > 4 else 0
name = os.path.basename(model_dir.rstrip("/\\"))
MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
MMAX, WIN, STRIDE = 1024, 512, 256
V = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_smol.json")))["vocab"]
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_smol_train.npy"))
if NTRAIN:
    train = train[:NTRAIN]
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_smol_test.npy"))[:P + 1].astype(np.int64)
P = len(test) - 1                      # predict test[i+1] from test[:i+1], i = 0..P-1 ; scored: i >= ORDER
t0 = time.time()
kn = KneserNey(train, ORDER, V, keep_successors=True)
print("index built", f"{time.time() - t0:.0f}s", {n: len(kn.G[n]) for n in kn.G}, flush=True)

# shortlists
SL = np.full((P, MMAX), -1, dtype=np.int32)
top_order = np.zeros(P, dtype=np.int8); share = np.zeros(P, dtype=np.float32)
t0 = time.time()
for i in range(P):
    s, o, sh = kn.successors(test[max(0, i - ORDER + 2):i + 1], MMAX)
    SL[i, :len(s)] = s; top_order[i] = o; share[i] = sh
print("shortlists", f"{time.time() - t0:.0f}s", flush=True)
lp_kn, _ = kn.logprob(test.astype(np.uint16), np.arange(ORDER, P + 1))
uni = np.asarray(kn.top_unigrams[:MMAX], dtype=np.int64)
del kn

model = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, model_dir), dtype=torch.float32).eval()
torch.manual_seed(0)
argmax = np.zeros(P, dtype=np.int64); lp_true = np.zeros(P); rank_arg = np.full(P, MMAX, dtype=np.int32)
rank_true = np.full(P, MMAX, dtype=np.int32); mass = np.zeros((P, len(MS))); uni_mass = np.zeros((P, len(MS)))
uni_rank_arg = np.full(P, MMAX, dtype=np.int32)
SLt = torch.from_numpy(SL.astype(np.int64)); unit = torch.from_numpy(uni)
t0 = time.time()
with torch.no_grad():
    start = 0
    while start < P:
        lo = max(0, start - (WIN - STRIDE)) if start else 0
        hi = min(P, lo + WIN)
        logits = model(torch.from_numpy(test[lo:hi])[None]).logits[0]          # predicts test[lo+1 .. hi]
        lsm = torch.log_softmax(logits.double(), -1)
        sl_ = slice(start - lo, hi - lo); idx = np.arange(start, hi)
        L = lsm[sl_]
        am = L.argmax(-1)
        argmax[idx] = am.numpy()
        tgt = torch.from_numpy(test[idx + 1])
        lp_true[idx] = L.gather(1, tgt[:, None])[:, 0].numpy()
        S = SLt[idx]; valid = S >= 0
        g = torch.where(valid, L.gather(1, S.clamp(min=0)), torch.tensor(-1e30, dtype=torch.double)).exp().cumsum(1)
        gu = L[:, unit].exp().cumsum(1)
        for j, m in enumerate(MS):
            mass[idx, j] = g[:, m - 1].numpy(); uni_mass[idx, j] = gu[:, m - 1].numpy()
        for arr, ref in ((rank_arg, am), (rank_true, tgt)):
            eq = (S == ref[:, None])
            r = torch.where(eq.any(1), eq.float().argmax(1), torch.tensor(MMAX))
            arr[idx] = r.numpy()
        equ = (unit[None, :] == am[:, None])
        uni_rank_arg[idx] = torch.where(equ.any(1), equ.float().argmax(1), torch.tensor(MMAX)).numpy()
        start = hi
        if (start // STRIDE) % 20 == 0:
            print("model", start, P, f"{time.time() - t0:.0f}s", flush=True)

sc = np.arange(ORDER, P)                 # scored positions
tgt_all = test[1:P + 1]
R = {"model": name, "positions": int(len(sc)), "order": ORDER, "train_tokens": int(len(train)), "vocab": V,
     "model_bits_per_token": float(-lp_true[sc].mean() / np.log(2)),
     "kn_bits_per_token": float(-lp_kn[:len(sc)].mean() / np.log(2)),
     "model_top1_acc": float((argmax[sc] == tgt_all[sc]).mean()),
     "ngram_top1_acc": float((SL[sc, 0] == tgt_all[sc]).mean()),
     "ngram_top1_equals_model_argmax": float((SL[sc, 0] == argmax[sc]).mean()),
     "by_m": [], "gating": []}
for j, m in enumerate(MS):
    in_arg = rank_arg[sc] < m
    R["by_m"].append({"m": m, "recall_argmax": float(in_arg.mean()), "recall_true": float((rank_true[sc] < m).mean()),
                      "mean_model_mass": float(mass[sc, j].mean()),
                      "unigram_shortlist_recall_argmax": float((uni_rank_arg[sc] < m).mean()),
                      "unigram_shortlist_mass": float(uni_mass[sc, j].mean()),
                      # recall weighted by how confident the model is: misses concentrate where the model is unsure?
                      "recall_argmax_when_model_p_ge_0.5": float(in_arg[np.exp(np.max(np.stack([lp_true[sc]]), 0)) >= 0.0].mean())})
pmax_ok = None
# gating table: positions where the n-gram tier is "confident"
for o0 in (1, 2, 3, 4):
    for s0 in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0):
        msk = (top_order[sc] >= o0) & (share[sc] >= s0)
        if msk.sum() < 20:
            continue
        R["gating"].append({"min_context_order": o0, "min_share": s0, "coverage": float(msk.mean()), "n": int(msk.sum()),
                            "agree_model_argmax": float((SL[sc, 0] == argmax[sc])[msk].mean()),
                            "ngram_top1_acc": float((SL[sc, 0] == tgt_all[sc])[msk].mean()),
                            "model_top1_acc": float((argmax[sc] == tgt_all[sc])[msk].mean()),
                            "model_bits_per_token_here": float(-lp_true[sc][msk].mean() / np.log(2))})
for r in R["by_m"]:
    r.pop("recall_argmax_when_model_p_ge_0.5")
out = os.path.join(ROOT, "results", f"exp04c_shortlist_{name}_{len(train)}.json")
json.dump(R, open(out, "w"), indent=1)
for r in R["by_m"]:
    print(r)
print("done", out)
