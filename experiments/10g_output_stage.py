"""EXP-10g (worker p10): how cheap can the head's output stage be?

The frozen output projection (49,152 x 576 = 28.3 M multiply-adds, 113 MB read per drafted token) dominates
the cost of the head.  A wrong argmax only breaks a draft chain (the output stays exact), so the argmax can be
approximated.  On the held-out store prompts this script measures, for the head's predicted states at draft
depths 1..K (true tokens fed), the mean number of leading correct drafted tokens per start position when the
drafted token is
  exact       : argmax over the full vocabulary
  freq N      : argmax over the N most frequent answer tokens of the training part of the store (static shortlist),
                optionally plus the tokens of the prompt (dynamic, free)
  lowrank r/M : top-M tokens under a rank-r factorisation of the projection (r x 49,152 multiply-adds), rescored
                exactly (M x 576); the factorisation is the truncated SVD of W * std, plain or weighted by the
                covariance of the head's predicted states on other held-out prompts ("data-aware")
and reports multiply-adds per drafted token of each output stage.

  python experiments/10g_output_stage.py <head tag> [n_docs] [depth] [model]
Out: results/exp10g_output_stage_<model>_<tag>.json
"""
import gzip, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from draft_head import load_head  # noqa: E402

tag = sys.argv[1]
n_docs = int(sys.argv[2]) if len(sys.argv) > 2 else 150
K = int(sys.argv[3]) if len(sys.argv) > 3 else 8
name = sys.argv[4] if len(sys.argv) > 4 else "SmolLM2-135M-Instruct"
D = os.path.join(ROOT, "data", "p10", name)
from safetensors.torch import load_file  # noqa: E402
emb = load_file(os.path.join(ROOT, "models", name, "model.safetensors"))["model.embed_tokens.weight"].float()
V, d = emb.shape
head, ck = load_head(os.path.join(D, f"head_{tag}.pt"), emb)
feat_names = ck["extra"]["feat_names"]
G = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
hold = json.load(open(os.path.join(D, "heldout_split.json")))
val = hold["val_docs"]
vs = set(val)
M = dict(np.load(os.path.join(D, "store_meta.npz")))
Fs = [np.load(os.path.join(D, f"store_{f}.f16.npy"), mmap_mode="r") for f in feat_names]
start, npos = M["start"], M["npos"]
first_ans = M["prompt_len"] - 1 - M["s0"]
freq = np.zeros(V, np.int64)
for j, dd in enumerate(G["store"]):
    if j not in vs:
        np.add.at(freq, dd["gen"], 1)
forder = np.argsort(-freq)
t0 = time.time()

# 1. predicted states of the head (standardised) for every start of some held-out prompts, depths 1..K
def collect(doc_list):
    Gs, labs, valid, prompt_sets, doc_of = [], [], [], [], []
    with torch.no_grad():
        for b in range(0, len(doc_list), 10):
            js = doc_list[b:b + 10]
            B, S = len(js), int(max(npos[j] for j in js))
            feats = np.zeros((B, S, len(Fs), d), np.float32); tn = np.zeros((B, S), np.int64)
            for r, j in enumerate(js):
                a, n = int(start[j]), int(npos[j])
                for c, f in enumerate(Fs):
                    feats[r, :n, c] = f[a:a + n]
                tn[r, :n] = M["tok_next"][a:a + n].clip(0)
            bases = torch.arange(S)[None].expand(B, S)
            _, Gh = head.tf_rollout(torch.from_numpy(feats), torch.from_numpy(tn), bases, K, dense=False)
            for r, j in enumerate(js):
                a, n, fa = int(start[j]), int(npos[j]), int(first_ans[j])
                bs_ = np.arange(fa, n - 1)                                  # starts: state predicting y[t-1], t >= 1
                lab = np.full((len(bs_), K), -1, np.int64); ok = np.zeros((len(bs_), K), bool)
                for jj in range(1, K + 1):
                    tp = bs_ + jj                                           # local position of the predicted state
                    m = tp <= n - 2                                         # its next token is known
                    lab[m, jj - 1] = M["tok_next"][a + tp[m]]; ok[m, jj - 1] = True
                Gs.append(Gh[r, bs_].numpy()); labs.append(lab); valid.append(ok)
                doc_of += [len(prompt_sets)] * len(bs_)
                prompt_sets.append(np.unique(G["store"][j]["prompt"]))
    return np.concatenate(Gs), np.concatenate(labs), np.concatenate(valid), np.asarray(doc_of), prompt_sets


assert n_docs <= 240
Gs, labs, valid, doc_of, prompt_sets = collect(val[:n_docs])
G_cov = collect(val[-60:])[0].reshape(-1, d)        # OTHER held-out prompts: covariance for the data-aware factorisation
NS = len(Gs)
print("starts", NS, "depth", K, f"{time.time() - t0:.0f}s", flush=True)
Wd = (emb * head.std[0]).numpy(); bias = (emb @ head.mean[0]).numpy()
Gf = torch.from_numpy(Gs.reshape(-1, d))
Wt = torch.from_numpy(Wd); bt = torch.from_numpy(bias)


def lead_mean(pred):
    okm = (pred.reshape(NS, K) == labs) & valid
    return float(np.cumprod(okm, axis=1).sum(1).mean()), float(okm[:, 0].sum() / valid[:, 0].sum())


def chunks(n=4096):
    for c in range(0, len(Gf), n):
        yield slice(c, c + n)


exact = np.concatenate([(Gf[c] @ Wt.T + bt).argmax(-1).numpy() for c in chunks()])
R = {"tag": tag, "model": name, "held_out_docs": n_docs, "starts": NS, "depth": K, "body_mult_adds": head.mult_adds_per_drafted_token()["body"],
     "note": "mean leading-correct drafted tokens per start position (all starts, true tokens fed), held-out store prompts",
     "stages": []}
le, a1 = lead_mean(exact)
R["stages"].append({"stage": "exact", "output_mult_adds": V * d, "mean_leading_correct": le, "depth1_agreement": a1, "argmax_recall": 1.0})
print("exact", round(le, 4), round(a1, 4), flush=True)

# 2. frequency shortlists
for N in (1024, 2048, 4096, 8192, 16384, int((freq > 0).sum())):
    for dyn in (False, True):
        ids = forder[:N]
        allow = np.zeros(V, bool); allow[ids] = True
        pred = np.zeros(len(Gf), np.int64)
        sub = torch.from_numpy(ids)
        Ws, bs2 = Wt[sub], bt[sub]
        for c in chunks():
            pred[c] = ids[(Gf[c] @ Ws.T + bs2).argmax(-1).numpy()]
        if dyn:                                                     # add the prompt's own tokens (per document)
            pr = pred.reshape(NS, K)
            for di, ps in enumerate(prompt_sets):
                rows = np.nonzero(doc_of == di)[0]
                extra = ps[~allow[ps]]
                if not len(extra) or not len(rows):
                    continue
                g = torch.from_numpy(Gs[rows].reshape(-1, d))
                se = (g @ Wt[torch.from_numpy(extra)].T + bt[torch.from_numpy(extra)])
                sb = (g * Wt[torch.from_numpy(pr[rows].reshape(-1))]).sum(-1) + bt[torch.from_numpy(pr[rows].reshape(-1))]
                mx, am = se.max(-1)
                better = (mx > sb).numpy()
                flat = pr[rows].reshape(-1)
                flat[better] = extra[am.numpy()[better]]
                pr[rows] = flat.reshape(len(rows), K)
            pred = pr.reshape(-1)
        le, a1 = lead_mean(pred)
        R["stages"].append({"stage": f"freq{N}" + ("+prompt" if dyn else ""), "output_mult_adds": N * d + (int(np.mean([len(p) for p in prompt_sets])) * d if dyn else 0),
                            "mean_leading_correct": le, "depth1_agreement": a1, "argmax_recall": float((pred == exact).mean())})
        print(R["stages"][-1], flush=True)

# 3. low-rank prefilter + exact rescoring
C = (G_cov.T @ G_cov) / len(G_cov)
ev, evec = np.linalg.eigh(C.astype(np.float64))
ev = np.maximum(ev, 1e-8)
Ch = (evec * np.sqrt(ev)) @ evec.T; Cih = (evec / np.sqrt(ev)) @ evec.T
for aware in (False, True):
    Mx = Wd.astype(np.float64) @ Ch if aware else Wd.astype(np.float64)
    U, Sv, Vt = np.linalg.svd(Mx, full_matrices=False)
    for r in (16, 32, 64, 128):
        A_ = torch.from_numpy((U[:, :r] * Sv[:r]).astype(np.float32))                 # [V, r]
        B_ = torch.from_numpy(((Vt[:r] @ Cih) if aware else Vt[:r]).astype(np.float32))  # [r, d]
        for Mtop in (8, 32, 128):
            pred = np.zeros(len(Gf), np.int64)
            for c in chunks():
                g = Gf[c]
                approx = (g @ B_.T) @ A_.T + bt
                top = approx.topk(Mtop, -1).indices                                    # [n, M]
                ex = (Wt[top] * g[:, None, :]).sum(-1) + bt[top]
                pred[c] = top.gather(1, ex.argmax(-1, keepdim=True))[:, 0].numpy()
            le, a1 = lead_mean(pred)
            R["stages"].append({"stage": f"lowrank r={r} M={Mtop}" + (" data-aware" if aware else ""), "output_mult_adds": r * V + r * d + Mtop * d,
                                "mean_leading_correct": le, "depth1_agreement": a1, "argmax_recall": float((pred == exact).mean())})
            print(R["stages"][-1], flush=True)
R["seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", f"exp10g_output_stage_{name}_{tag}.json"), "w"), indent=1)
print("done", round(R["seconds"]), "s")
